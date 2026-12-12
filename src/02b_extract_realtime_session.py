"""
模块 2B：100% 零泄露“分钟级实时会话状态与实时语义匹配”特征提取
--------------------------------------------------------------
核心防泄露红线：
  - 经审计发现，视频浏览记录中的 timestamp 为“播放结束/退出时间戳”，相邻视频时间差
    (curr_ts - prev_ts) 与当前视频真实播放时长高度重合（误差 ≤ 2s 占比极高），若使用将
    构成严重目标泄露。
  - 本脚本严格禁用 curr_ts - prev_ts，仅使用严格在当前视频之前已经完结的历史视频序列
    (j < i) 的真实互动、播放时长、连赞/连划动量、同日已刷统计、前序已完成间隔
    (ts[i-1] - ts[i-2])，以及与最近高互动/深看视频的 BGE 实时语义余弦相似度。
输出：
  - outputs/data/realtime_features.parquet   (与 dataset_tabular.parquet 逐行 1-to-1 对齐)
  - outputs/results/timestamp_leakage_audit.json
"""

import glob
import json
import math
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "raw_user_data" / "zh"
OUT_DATA = BASE_DIR / "outputs" / "data"
OUT_RES = BASE_DIR / "outputs" / "results"

START_DATE = date(2025, 9, 1)
EXPLICIT_POS_ACTS = {"like", "comment", "share", "follow", "collect", "download"}
SAMPLE_STRIDE = 8


def clean_text(s: str, max_len: int = 160) -> str:
    if not s or not isinstance(s, str):
        return ""
    return " ".join(s.split())[:max_len]


def build_video_text(ctx: dict) -> str:
    parts = []
    for k, lim in (("caption", None), ("ocr", 80), ("asr", 80)):
        v = ctx.get(k)
        if v and isinstance(v, str):
            s = v.strip()
            parts.append(s[:lim] if lim else s)
    return clean_text(" ".join(parts), max_len=180)


def process_user_realtime(path_str: str) -> dict:
    with open(path_str, "r", encoding="utf-8") as f:
        data = json.load(f)
    uid = next(iter(data))
    hist = data[uid].get("action_history", [])

    # Buffers of strictly completed prior videos
    buf_eng = deque(maxlen=25)
    buf_like = deque(maxlen=25)
    buf_deep = deque(maxlen=25)
    buf_comp = deque(maxlen=25)
    buf_pd = deque(maxlen=25)
    buf_rel = deque(maxlen=25)
    buf_dis = deque(maxlen=25)

    # Recent positive/deep video texts for real-time semantic matching
    last_eng_text = ""
    buf_r5_pos_texts = deque(maxlen=5)

    eng_streak = 0
    skip_streak = 0
    since_eng = 100

    cur_day = -1
    same_day_cnt = 0
    same_day_eng = 0
    same_day_deep = 0

    prev_ep = None
    prev_prev_ep = None
    seq_after_warmup = 0

    # Audit: how often does (curr_ep - prev_ep) match curr_play_dur within <= 2s among in-session pairs (< 600s)?
    audit_in_sess_pairs = 0
    audit_match_2s = 0
    audit_match_5s = 0

    rows = []
    rt_texts = []  # (last_eng_text, tuple(buf_r5_pos_texts))

    for ev in hist:
        if ev.get("type") != "视频浏览":
            continue
        ts = ev.get("timestamp", "")
        if not ts or len(ts) < 10:
            continue
        dstr = ts[:10]
        if not ("2025-09-01" <= dstr <= "2025-11-30"):
            continue
        di = (date.fromisoformat(dstr) - START_DATE).days
        try:
            ep = datetime.strptime(ts[:19], "%Y-%m-%d %H:%M:%S").timestamp()
        except Exception:
            ep = None

        ctx = ev.get("context") or {}
        acts = ev.get("action") or []

        dur = ctx.get("duration")
        has_dur = isinstance(dur, (int, float)) and dur > 0
        dur_f = float(dur) if has_dur else 0.0

        pd_val = 0.0
        has_eng = 0
        has_like = 0
        has_dis = 0
        for a in acts:
            if not isinstance(a, dict):
                continue
            at = a.get("type")
            if at == "watch":
                v = a.get("play_duration")
                if isinstance(v, (int, float)) and v >= 0:
                    pd_val = float(v)
            elif at in EXPLICIT_POS_ACTS:
                has_eng = 1
                if at == "like":
                    has_like = 1
            elif at == "dislike":
                has_dis = 1

        pd_clip = min(pd_val, 300.0)
        deep10 = 1 if pd_val >= 10.0 else 0
        comp = 1 if (has_dur and pd_val >= dur_f) else 0
        rel_ratio = min(pd_val / max(dur_f, 1.0), 2.0) / 2.0 if has_dur else -1.0

        # Timestamp end-time leakage audit (never used as feature!)
        if ep is not None and prev_ep is not None:
            gap_curr = ep - prev_ep
            if 0 <= gap_curr <= 600:
                audit_in_sess_pairs += 1
                if abs(gap_curr - pd_val) <= 2.0:
                    audit_match_2s += 1
                if abs(gap_curr - pd_val) <= 5.0:
                    audit_match_5s += 1

        # Reset same-day counters on new day
        if di != cur_day:
            cur_day = di
            same_day_cnt = 0
            same_day_eng = 0
            same_day_deep = 0

        # Record strictly past features BEFORE updating buffers with current video!
        if di >= 14:
            if seq_after_warmup % SAMPLE_STRIDE == 0:
                n_buf = len(buf_eng)
                has_hist = 1 if n_buf > 0 else 0

                def tail_mean(dq, k, default=0.0):
                    if not dq:
                        return default
                    arr = list(dq)[-k:]
                    return float(sum(arr) / len(arr))

                def tail_rel_mean(k):
                    arr = [v for v in list(buf_rel)[-k:] if v >= 0.0]
                    return float(sum(arr) / len(arr)) if arr else 0.45

                r10_pds = list(buf_pd)[-10:]
                r10_pd_std = float(np.std(r10_pds)) if len(r10_pds) >= 2 else 0.0

                prev_inter_gap = (
                    max(0.0, prev_ep - prev_prev_ep)
                    if (prev_ep is not None and prev_prev_ep is not None)
                    else 86400.0
                )

                rows.append((
                    uid, di, has_eng, deep10,
                    has_hist,
                    buf_eng[-1] if n_buf else 0,
                    buf_like[-1] if n_buf else 0,
                    buf_deep[-1] if n_buf else 0,
                    buf_comp[-1] if n_buf else 0,
                    math.log1p(buf_pd[-1]) if n_buf else 0.0,
                    buf_rel[-1] if (n_buf and buf_rel[-1] >= 0.0) else 0.45,
                    buf_dis[-1] if n_buf else 0,
                    # r3
                    tail_mean(buf_eng, 3, 0.039),
                    tail_mean(buf_deep, 3, 0.441),
                    tail_mean(buf_comp, 3, 0.175),
                    math.log1p(tail_mean(buf_pd, 3, 10.0)),
                    tail_rel_mean(3),
                    # r10
                    tail_mean(buf_eng, 10, 0.039),
                    tail_mean(buf_like, 10, 0.029),
                    tail_mean(buf_deep, 10, 0.441),
                    tail_mean(buf_comp, 10, 0.175),
                    math.log1p(tail_mean(buf_pd, 10, 10.0)),
                    tail_rel_mean(10),
                    math.log1p(r10_pd_std),
                    # r25
                    tail_mean(buf_eng, 25, 0.039),
                    tail_mean(buf_deep, 25, 0.441),
                    math.log1p(tail_mean(buf_pd, 25, 10.0)),
                    tail_rel_mean(25),
                    # streaks & same-day strictly prior
                    min(eng_streak, 5),
                    min(skip_streak, 10),
                    math.log1p(min(since_eng, 100)),
                    math.log1p(same_day_cnt),
                    (same_day_eng + 5.0 * 0.039) / (same_day_cnt + 5.0),
                    (same_day_deep + 5.0 * 0.441) / (same_day_cnt + 5.0),
                    math.log1p(min(prev_inter_gap, 86400.0)),
                ))
                rt_texts.append((last_eng_text, tuple(buf_r5_pos_texts)))
            seq_after_warmup += 1

        # Update state strictly AFTER current video finishes!
        if ep is not None:
            prev_prev_ep = prev_ep
            prev_ep = ep
        buf_eng.append(has_eng)
        buf_like.append(has_like)
        buf_deep.append(deep10)
        buf_comp.append(comp)
        buf_pd.append(pd_clip)
        buf_rel.append(rel_ratio)
        buf_dis.append(has_dis)

        if has_eng:
            eng_streak += 1
            since_eng = 0
        else:
            eng_streak = 0
            since_eng = min(since_eng + 1, 100)

        if pd_val < 3.0:
            skip_streak += 1
        else:
            skip_streak = 0

        same_day_cnt += 1
        same_day_eng += has_eng
        same_day_deep += deep10

        if has_eng or deep10:
            vtxt = build_video_text(ctx)
            if vtxt:
                if has_eng:
                    last_eng_text = vtxt
                buf_r5_pos_texts.append(vtxt)

    return {
        "rows": rows,
        "rt_texts": rt_texts,
        "audit": (audit_in_sess_pairs, audit_match_2s, audit_match_5s),
    }


def main():
    t0 = time.time()
    files = sorted(glob.glob(str(RAW_DIR / "user_*.json")))
    print(f"[02b] Extracting 100% zero-leakage real-time session features from {len(files)} users...")
    with ProcessPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(process_user_realtime, files))

    all_rows = []
    all_rt_texts = []
    tot_pairs = tot_m2 = tot_m5 = 0
    for r in results:
        all_rows.extend(r["rows"])
        all_rt_texts.extend(r["rt_texts"])
        p, m2, m5 = r["audit"]
        tot_pairs += p
        tot_m2 += m2
        tot_m5 += m5

    cols = [
        "uid", "day_idx", "y_engage_chk", "y_deep10_chk",
        "rt_has_hist",
        "rt_prev1_eng", "rt_prev1_like", "rt_prev1_deep10", "rt_prev1_comp",
        "rt_prev1_log_pd", "rt_prev1_rel_ratio", "rt_prev1_dislike",
        "rt_r3_eng_rate", "rt_r3_deep10_rate", "rt_r3_comp_rate", "rt_r3_log_pd_mean", "rt_r3_rel_mean",
        "rt_r10_eng_rate", "rt_r10_like_rate", "rt_r10_deep10_rate", "rt_r10_comp_rate",
        "rt_r10_log_pd_mean", "rt_r10_rel_mean", "rt_r10_pd_std",
        "rt_r25_eng_rate", "rt_r25_deep10_rate", "rt_r25_log_pd_mean", "rt_r25_rel_mean",
        "rt_eng_streak", "rt_skip_streak", "rt_log_since_eng",
        "rt_same_day_cnt", "rt_same_day_eng_rate", "rt_same_day_deep_rate", "rt_log_prev_inter_gap",
    ]
    rt_df = pd.DataFrame(all_rows, columns=cols)

    # Ironclad 1-to-1 row alignment verification against dataset_tabular.parquet
    tab = pd.read_parquet(OUT_DATA / "dataset_tabular.parquet")
    assert len(rt_df) == len(tab), f"Row count mismatch: {len(rt_df)} vs {len(tab)}"
    assert (rt_df["uid"].values == tab["uid"].values).all(), "UID mismatch!"
    assert (rt_df["day_idx"].values == tab["day_idx"].values).all(), "day_idx mismatch!"
    assert (rt_df["y_engage_chk"].values == tab["y_engage"].values).all(), "y_engage mismatch!"
    assert (rt_df["y_deep10_chk"].values == tab["y_deep10"].values).all(), "y_deep10 mismatch!"
    print(f"[02b] Verified 100.00% exact 1-to-1 row alignment across all {len(rt_df):,} rows!")

    # Compute Real-Time Momentum Drift vs Short(3d) & Long(25d)
    rt_df["rt_drift_eng_sh"] = rt_df["rt_r10_eng_rate"].values - tab["sh_vid_eng_rate"].values
    rt_df["rt_drift_deep_sh"] = rt_df["rt_r10_deep10_rate"].values - tab["sh_vid_deep10_rate"].values
    rt_df["rt_drift_eng_lg"] = rt_df["rt_r10_eng_rate"].values - tab["lg_vid_eng_rate"].values
    rt_df["rt_drift_deep_lg"] = rt_df["rt_r10_deep10_rate"].values - tab["lg_vid_deep10_rate"].values

    # Compute Real-Time Semantic Similarity using ALREADY-CACHED BGE embeddings!
    print("[02b] Computing real-time BGE semantic similarity (last engaged & recent-5 positive videos)...")
    ut = pd.read_parquet(OUT_DATA / "unique_texts.parquet")
    text_to_id = dict(zip(ut["text"].tolist(), ut["text_id"].tolist()))
    embs = np.load(OUT_DATA / "unique_text_embs_f16.npy").astype(np.float32)

    row_tids = tab["text_id"].values
    N = len(tab)
    sim_last_eng = np.zeros(N, dtype=np.float32)
    has_last_eng = np.zeros(N, dtype=np.float32)
    sim_r5_pos = np.zeros(N, dtype=np.float32)
    has_r5_pos = np.zeros(N, dtype=np.float32)

    for i in range(N):
        ctid = int(row_tids[i])
        if ctid == 0:
            continue
        cv = embs[ctid]
        le_txt, r5_txts = all_rt_texts[i]
        if le_txt:
            ltid = text_to_id.get(le_txt, 0)
            if ltid > 0:
                sim_last_eng[i] = float(np.dot(cv, embs[ltid]))
                has_last_eng[i] = 1.0
        if r5_txts:
            tids = [text_to_id.get(t, 0) for t in r5_txts]
            tids = [t for t in tids if t > 0]
            if tids:
                mean_v = embs[tids].mean(axis=0)
                nrm = float(np.linalg.norm(mean_v))
                if nrm > 1e-6:
                    sim_r5_pos[i] = float(np.dot(cv, mean_v / nrm))
                    has_r5_pos[i] = 1.0

    rt_df["rt_sem_sim_last_eng"] = sim_last_eng
    rt_df["rt_sem_has_last_eng"] = has_last_eng
    rt_df["rt_sem_sim_r5_pos"] = sim_r5_pos
    rt_df["rt_sem_has_r5_pos"] = has_r5_pos

    # Drop check columns and downcast
    rt_df = rt_df.drop(columns=["uid", "day_idx", "y_engage_chk", "y_deep10_chk"])
    for c in rt_df.columns:
        rt_df[c] = rt_df[c].astype(np.float32)

    rt_df.to_parquet(OUT_DATA / "realtime_features.parquet", index=False)

    audit_obj = {
        "in_session_consecutive_video_pairs_le_600s": int(tot_pairs),
        "gap_matches_curr_play_dur_within_2s": int(tot_m2),
        "gap_matches_curr_play_dur_within_2s_rate": tot_m2 / max(tot_pairs, 1),
        "gap_matches_curr_play_dur_within_5s": int(tot_m5),
        "gap_matches_curr_play_dur_within_5s_rate": tot_m5 / max(tot_pairs, 1),
        "conclusion": "视频浏览 timestamp 为播放结束时间戳，curr_ts - prev_ts 构成直接目标泄露，已严格禁用。",
    }
    with open(OUT_RES / "timestamp_leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_obj, f, ensure_ascii=False, indent=2)

    print(
        f"[02b] Timestamp End-Time Audit: {tot_m2:,}/{tot_pairs:,} ({tot_m2/max(tot_pairs,1)*100:.1f}%) "
        f"consecutive pairs match curr_play_dur within <=2s (<=5s: {tot_m5/max(tot_pairs,1)*100:.1f}%) -> STRICTLY EXCLUDED!"
    )
    print(f"[02b] Saved {OUT_DATA / 'realtime_features.parquet'} shape={rt_df.shape} | Elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
