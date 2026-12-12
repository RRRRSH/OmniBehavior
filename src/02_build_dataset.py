"""
模块 2：全量零泄露历史特征提取与黄金规模建模数据集构建
-------------------------------------------------------
策略：
  1. 全量扫描 200 人、212 万条事件，在日粒度构建严格零泄露历史状态（所有特征仅使用 < target_date）。
  2. 对 2025-09-15 ~ 2025-11-30 的视频浏览按单用户等步长抽样（1/8，约 20 万条），保证
     Train / Val / Test 全部保持真实自然正负样本分布，PR-AUC、NMAE 与校准度完全无偏。
  3. 同步导出：
     - outputs/data/dataset_tabular.parquet     (约 20 万行建模样本 + 多任务标签 + 全套分组特征)
     - outputs/data/unique_texts.parquet        (去重文本词典，供步骤 3 GPU 编码)
     - outputs/data/daily_text_events.parquet   (用户逐日高互动/深看/跨场景文本 ID，供步骤 3 构造严格因果兴趣向量)
"""

import glob
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "raw_user_data" / "zh"
OUT_DATA = BASE_DIR / "outputs" / "data"

START_DATE = date(2025, 9, 1)
EXPLICIT_POS_ACTS = {"like", "comment", "share", "follow", "collect", "download"}
SAMPLE_STRIDE = 8  # ~205k samples across days 14..90 (natural class balance preserved)
MAX_DEEP_TEXTS_PER_DAY = 12  # cap deep-watch history texts per user-day for speed

# Global smoothing priors for Bayesian rate smoothing (computed from 91d overview)
PRIOR_ENG = 0.039
PRIOR_LIKE = 0.029
PRIOR_DEEP = 0.441
PRIOR_COMP = 0.248
PRIOR_REL = 0.45
PRIOR_DIS = 0.003
PRIOR_M = 15.0  # smoothing pseudo-count


def clean_text(s: str, max_len: int = 160) -> str:
    if not s or not isinstance(s, str):
        return ""
    s = " ".join(s.split())
    return s[:max_len]


def build_video_text(ctx: dict) -> str:
    parts = []
    cap = ctx.get("caption")
    ocr = ctx.get("ocr")
    asr = ctx.get("asr")
    if cap and isinstance(cap, str):
        parts.append(cap.strip())
    if ocr and isinstance(ocr, str):
        parts.append(ocr.strip()[:80])
    if asr and isinstance(asr, str):
        parts.append(asr.strip()[:80])
    return clean_text(" ".join(parts), max_len=180)


def parse_hour_and_age(ts: str, upload_ts) -> tuple:
    hr = 12
    if len(ts) >= 13:
        try:
            hr = int(ts[11:13])
        except Exception:
            hr = 12
    age_days = -1.0
    has_up = 0
    if upload_ts and isinstance(upload_ts, str) and len(upload_ts) >= 10:
        try:
            d_ev = date.fromisoformat(ts[:10])
            d_up = date.fromisoformat(upload_ts[:10])
            diff = (d_ev - d_up).days
            if 0 <= diff <= 3650:
                age_days = float(diff)
                has_up = 1
        except Exception:
            pass
    return hr, age_days, has_up


def process_single_user(path_str: str) -> dict:
    with open(path_str, "r", encoding="utf-8") as f:
        data = json.load(f)
    uid = next(iter(data))
    hist = data[uid].get("action_history", [])

    # 1. First pass: aggregate daily full-volume stats (91 days, idx 0..90)
    # daily_vid[d] = [cnt, dur_sum, eng, like, deep10, comp, dur_valid_cnt, rel_ratio_sum, dislike]
    daily_vid = np.zeros((91, 9), dtype=np.float64)
    # daily_cross[d] = [search_cnt, search_click, mall_cnt, mall_nonord, mall_pay, ad_cnt, ad_conv, cs_cnt]
    daily_cross = np.zeros((91, 8), dtype=np.float64)

    # Collect text events per (day, kind) for causal user semantic centers
    # kind: 0 = engaged video, 1 = deep-watch video (capped), 2 = cross-scene (search/mall)
    daily_texts = defaultdict(list)  # (day, kind) -> list[str]

    sampled_videos = []
    vid_seq_after_warmup = 0

    for ev in hist:
        t = ev.get("type")
        ts = ev.get("timestamp", "")
        if not ts or len(ts) < 10:
            continue
        dstr = ts[:10]
        if not ("2025-09-01" <= dstr <= "2025-11-30"):
            continue
        di = (date.fromisoformat(dstr) - START_DATE).days
        ctx = ev.get("context") or {}
        acts = ev.get("action") or []

        if t == "视频浏览":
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

            daily_vid[di, 0] += 1.0
            daily_vid[di, 1] += pd_clip
            daily_vid[di, 2] += has_eng
            daily_vid[di, 3] += has_like
            daily_vid[di, 4] += deep10
            daily_vid[di, 5] += comp
            if has_dur:
                daily_vid[di, 6] += 1.0
                daily_vid[di, 7] += rel_ratio
            daily_vid[di, 8] += has_dis

            # Store historical interest texts
            vtxt = None
            if has_eng:
                vtxt = build_video_text(ctx)
                if vtxt:
                    daily_texts[(di, 0)].append(vtxt)
            elif deep10 and len(daily_texts[(di, 1)]) < MAX_DEEP_TEXTS_PER_DAY:
                vtxt = build_video_text(ctx)
                if vtxt:
                    daily_texts[(di, 1)].append(vtxt)

            # Sample modeling targets (days 14..90 = Sep 15 .. Nov 30)
            if di >= 14:
                if vid_seq_after_warmup % SAMPLE_STRIDE == 0:
                    if vtxt is None:
                        vtxt = build_video_text(ctx)
                    hr, age_days, has_up = parse_hour_and_age(ts, ctx.get("upload_timestamp"))
                    cap_s = ctx.get("caption") or ""
                    ocr_s = ctx.get("ocr") or ""
                    asr_s = ctx.get("asr") or ""
                    pc = float(ctx.get("play_cnt") or 0.0)
                    sc = float(ctx.get("show_cnt") or 0.0)
                    lc = float(ctx.get("like_cnt") or 0.0)
                    cc = float(ctx.get("comment_cnt") or 0.0)
                    cpc = float(ctx.get("complete_play_cnt") or 0.0)
                    shc = float(ctx.get("share_cnt") or 0.0)
                    clc = float(ctx.get("collect_cnt") or 0.0)
                    flc = float(ctx.get("follow_cnt") or 0.0)
                    fans = float(ctx.get("fans_user_num") or 0.0)
                    is_ver = ctx.get("is_verified")
                    ver_num = 1 if is_ver is True else (0 if is_ver is False else -1)
                    pt_vid = 1 if ctx.get("photo_type") == "VIDEO" else 0

                    # Duration bin for stratified analysis
                    if not has_dur:
                        dur_bin = 0
                    elif dur_f <= 15:
                        dur_bin = 1
                    elif dur_f <= 30:
                        dur_bin = 2
                    elif dur_f <= 60:
                        dur_bin = 3
                    elif dur_f <= 180:
                        dur_bin = 4
                    else:
                        dur_bin = 5

                    sampled_videos.append({
                        "uid": uid,
                        "day_idx": di,
                        "date": dstr,
                        "split": "train" if di <= 55 else ("val" if di <= 62 else "test"),
                        # Targets
                        "y_engage": has_eng,
                        "y_like": has_like,
                        "y_deep10": deep10,
                        "y_comp": comp,
                        "y_rel_ratio": rel_ratio,  # -1 if duration missing
                        "y_log_play_dur": math.log1p(pd_clip),
                        "y_dislike": has_dis,
                        # Intrinsic pre-exposure features
                        "has_meta": 1 if has_dur else 0,
                        "duration": dur_f,
                        "log_duration": math.log1p(dur_f),
                        "duration_bin": dur_bin,
                        "is_video_type": pt_vid,
                        "is_verified": ver_num,
                        "log_fans": math.log1p(max(fans, 0.0)),
                        "has_upload_ts": has_up,
                        "log_video_age": math.log1p(max(age_days, 0.0)) if has_up else -1.0,
                        "has_caption": 1 if cap_s else 0,
                        "has_ocr": 1 if ocr_s else 0,
                        "has_asr": 1 if asr_s else 0,
                        "log_caption_len": math.log1p(len(cap_s)),
                        "log_ocr_len": math.log1p(len(ocr_s)),
                        "log_asr_len": math.log1p(len(asr_s)),
                        "n_hashtags": min(cap_s.count("#"), 10),
                        "hour_sin": math.sin(2.0 * math.pi * hr / 24.0),
                        "hour_cos": math.cos(2.0 * math.pi * hr / 24.0),
                        "dow": di % 7,
                        "is_weekend": 1 if (di % 7) >= 5 else 0,
                        # Platform popularity stats (ablated separately)
                        "pop_log_show": math.log1p(max(sc, 0.0)),
                        "pop_log_play": math.log1p(max(pc, 0.0)),
                        "pop_log_like": math.log1p(max(lc, 0.0)),
                        "pop_log_comment": math.log1p(max(cc, 0.0)),
                        "pop_log_comp": math.log1p(max(cpc, 0.0)),
                        "pop_log_share": math.log1p(max(shc, 0.0)),
                        "pop_log_collect": math.log1p(max(clc, 0.0)),
                        "pop_log_follow": math.log1p(max(flc, 0.0)),
                        "pop_like_rate": lc / (pc + 20.0),
                        "pop_comp_rate": cpc / (pc + 20.0),
                        "pop_comm_rate": cc / (pc + 20.0),
                        "pop_collect_rate": clc / (pc + 20.0),
                        "pop_play_show_rate": pc / (sc + 20.0),
                        "video_text": vtxt,
                    })
                vid_seq_after_warmup += 1

        elif t == "搜索行为":
            daily_cross[di, 0] += 1.0
            for a in acts:
                if not isinstance(a, dict):
                    continue
                if a.get("type") == "click" and (a.get("click_cnt") or 0) > 0:
                    daily_cross[di, 1] += 1.0
                elif a.get("type") == "search" and a.get("keyword"):
                    kw = clean_text(str(a["keyword"]), 80)
                    if kw:
                        daily_texts[(di, 2)].append(kw)

        elif t == "商城购物":
            daily_cross[di, 2] += 1.0
            src = ctx.get("product_source")
            if src not in ("订单列表页", "订单详情页", "物流详情页"):
                daily_cross[di, 3] += 1.0
            for a in acts:
                if isinstance(a, dict) and a.get("type") == "purchase" and a.get("is_pay") is True:
                    daily_cross[di, 4] += 1.0
            ititle = ctx.get("item_title") or ctx.get("category_level2_name")
            if ititle:
                it = clean_text(str(ititle), 80)
                if it:
                    daily_texts[(di, 2)].append(it)

        elif t == "广告推荐":
            daily_cross[di, 5] += 1.0
            if any(isinstance(a, dict) and a.get("type") in ("conversion", "purchase") for a in acts):
                daily_cross[di, 6] += 1.0

        elif t == "电商客服对话":
            daily_cross[di, 7] += 1.0

    # 2. Second pass: attach STRICTLY CAUSAL (< day_idx) historical features for each day 14..90
    first_active_day = None
    for d in range(91):
        if daily_vid[d, 0] > 0 or daily_cross[d].sum() > 0:
            first_active_day = d
            break

    day_feat_cache = {}
    for di in range(14, 91):
        # Helper for window [lo, hi) exclusive of hi (so hi == di means strictly < di)
        def win_vid(lo, hi):
            lo = max(0, lo)
            hi = max(lo, hi)
            sl = daily_vid[lo:hi]
            if len(sl) == 0:
                return np.zeros(9), 0, 0.0, 0.0
            tot = sl.sum(axis=0)
            act_d = int((sl[:, 0] > 0).sum())
            # daily engagement/deep std across active days
            mask = sl[:, 0] >= 5
            if mask.sum() >= 2:
                er_std = float(np.std(sl[mask, 2] / sl[mask, 0]))
                dr_std = float(np.std(sl[mask, 4] / sl[mask, 0]))
            else:
                er_std = 0.0
                dr_std = 0.0
            return tot, act_d, er_std, dr_std

        def smooth(num, den, prior, m=PRIOR_M):
            return (num + m * prior) / (den + m)

        # Short window: [di-3, di) -> 3 days
        sh_v, sh_ad, _, _ = win_vid(di - 3, di)
        # Long window: [di-28, di-3) -> 25 days (non-overlapping with short!)
        lg_v, lg_ad, lg_er_std, lg_dr_std = win_vid(di - 28, di - 3)
        # Extra windows for cold-start curve: 1d [di-1, di) and 7d [di-7, di)
        d1_v, d1_ad, _, _ = win_vid(di - 1, di)
        d7_v, d7_ad, _, _ = win_vid(di - 7, di)

        sh_eng_r = smooth(sh_v[2], sh_v[0], PRIOR_ENG)
        sh_like_r = smooth(sh_v[3], sh_v[0], PRIOR_LIKE)
        sh_deep_r = smooth(sh_v[4], sh_v[0], PRIOR_DEEP)
        sh_comp_r = smooth(sh_v[5], sh_v[6], PRIOR_COMP)
        sh_rel_m = smooth(sh_v[7], sh_v[6], PRIOR_REL)
        sh_dis_r = smooth(sh_v[8], sh_v[0], PRIOR_DIS)
        sh_dur_m = math.log1p(sh_v[1] / sh_v[0]) if sh_v[0] > 0 else math.log1p(12.0)

        lg_eng_r = smooth(lg_v[2], lg_v[0], PRIOR_ENG)
        lg_like_r = smooth(lg_v[3], lg_v[0], PRIOR_LIKE)
        lg_deep_r = smooth(lg_v[4], lg_v[0], PRIOR_DEEP)
        lg_comp_r = smooth(lg_v[5], lg_v[6], PRIOR_COMP)
        lg_rel_m = smooth(lg_v[7], lg_v[6], PRIOR_REL)
        lg_dis_r = smooth(lg_v[8], lg_v[0], PRIOR_DIS)
        lg_dur_m = math.log1p(lg_v[1] / lg_v[0]) if lg_v[0] > 0 else math.log1p(12.0)

        d1_eng_r = smooth(d1_v[2], d1_v[0], PRIOR_ENG)
        d1_deep_r = smooth(d1_v[4], d1_v[0], PRIOR_DEEP)
        d1_rel_m = smooth(d1_v[7], d1_v[6], PRIOR_REL)

        d7_eng_r = smooth(d7_v[2], d7_v[0], PRIOR_ENG)
        d7_deep_r = smooth(d7_v[4], d7_v[0], PRIOR_DEEP)
        d7_rel_m = smooth(d7_v[7], d7_v[6], PRIOR_REL)

        # Cross-scene windows (strictly < di)
        sh_c = daily_cross[max(0, di - 3):di].sum(axis=0)
        lg_c = daily_cross[max(0, di - 28):max(0, di - 3)].sum(axis=0)
        tot_c28 = sh_c + lg_c
        tot_v28 = sh_v[0] + lg_v[0]

        # Recency of search & mall in past 28d (strictly < di)
        rec_search = 29
        rec_mall = 29
        for k in range(1, min(di, 28) + 1):
            if rec_search == 29 and daily_cross[di - k, 0] > 0:
                rec_search = k
            if rec_mall == 29 and daily_cross[di - k, 2] > 0:
                rec_mall = k
            if rec_search < 29 and rec_mall < 29:
                break

        hist_span = min(28, di - first_active_day) if (first_active_day is not None and di > first_active_day) else 0
        sh_cnt_l = math.log1p(sh_v[0])
        lg_cnt_l = math.log1p(lg_v[0])
        lg_cnt_scaled = math.log1p(lg_v[0] * 3.0 / 25.0)

        day_feat_cache[di] = {
            # Short-term (3d)
            "sh_has_hist": 1 if sh_v[0] > 0 else 0,
            "sh_active_days": sh_ad,
            "sh_vid_cnt": sh_cnt_l,
            "sh_vid_dur_mean": sh_dur_m,
            "sh_vid_eng_rate": sh_eng_r,
            "sh_vid_like_rate": sh_like_r,
            "sh_vid_deep10_rate": sh_deep_r,
            "sh_vid_comp_rate": sh_comp_r,
            "sh_vid_rel_mean": sh_rel_m,
            "sh_vid_dis_rate": sh_dis_r,
            # Long-term (25d, non-overlapping)
            "lg_has_hist": 1 if lg_v[0] > 0 else 0,
            "lg_active_days": lg_ad,
            "lg_vid_cnt": lg_cnt_l,
            "lg_vid_dur_mean": lg_dur_m,
            "lg_vid_eng_rate": lg_eng_r,
            "lg_vid_like_rate": lg_like_r,
            "lg_vid_deep10_rate": lg_deep_r,
            "lg_vid_comp_rate": lg_comp_r,
            "lg_vid_rel_mean": lg_rel_m,
            "lg_vid_dis_rate": lg_dis_r,
            "lg_eng_rate_std": lg_er_std,
            "lg_deep_rate_std": lg_dr_std,
            # Extra cold-start windows (1d & 7d)
            "d1_vid_cnt": math.log1p(d1_v[0]),
            "d1_vid_eng_rate": d1_eng_r,
            "d1_vid_deep10_rate": d1_deep_r,
            "d1_vid_rel_mean": d1_rel_m,
            "d7_active_days": d7_ad,
            "d7_vid_cnt": math.log1p(d7_v[0]),
            "d7_vid_eng_rate": d7_eng_r,
            "d7_vid_deep10_rate": d7_deep_r,
            "d7_vid_rel_mean": d7_rel_m,
            # Gate context / short-vs-long drift
            "gate_hist_span": hist_span / 28.0,
            "gate_drift_eng": sh_eng_r - lg_eng_r,
            "gate_drift_deep": sh_deep_r - lg_deep_r,
            "gate_drift_rel": sh_rel_m - lg_rel_m,
            "gate_drift_vol": sh_cnt_l - lg_cnt_scaled,
            "gate_ratio_days": sh_ad / (lg_ad + 1.0),
            # Cross-scene stable features (Search, Mall, Ad, CS)
            "cross_sh_search": math.log1p(sh_c[0]),
            "cross_lg_search": math.log1p(lg_c[0]),
            "cross_search_click_rate": (tot_c28[1] + 2.0 * 0.39) / (tot_c28[0] + 2.0),
            "cross_sh_mall": math.log1p(sh_c[2]),
            "cross_lg_mall": math.log1p(lg_c[2]),
            "cross_lg_mall_nonord": math.log1p(lg_c[3]),
            "cross_lg_mall_pay": math.log1p(lg_c[4]),
            "cross_sh_ad": math.log1p(sh_c[5]),
            "cross_lg_ad": math.log1p(lg_c[5]),
            "cross_lg_ad_conv": math.log1p(lg_c[6]),
            "cross_lg_cs": math.log1p(lg_c[7]),
            "cross_nonvid_ratio": (tot_c28[0] + tot_c28[2] + tot_c28[5] + tot_c28[7]) / (tot_v28 + 20.0),
            "cross_n_scenes_28d": int(tot_c28[0] > 0) + int(tot_c28[2] > 0) + int(tot_c28[5] > 0) + int(tot_c28[7] > 0),
            "cross_rec_search": rec_search / 29.0,
            "cross_rec_mall": rec_mall / 29.0,
        }

    # Merge day features into each sampled video row
    for row in sampled_videos:
        row.update(day_feat_cache[row["day_idx"]])

    # Convert daily_texts to lightweight tuples
    dt_records = []
    for (di, kind), tlist in daily_texts.items():
        for txt in tlist:
            dt_records.append((uid, di, kind, txt))

    return {
        "uid": uid,
        "sampled_videos": sampled_videos,
        "daily_text_records": dt_records,
    }


def main():
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    profiles = pd.read_parquet(OUT_DATA / "user_profiles.parquet")

    # Assign balanced 5-fold user_fold (stratified by vid_cnt rank)
    profiles_sorted = profiles.sort_values("vid_cnt", ascending=False).reset_index(drop=True)
    profiles_sorted["user_fold"] = np.arange(len(profiles_sorted)) % 5
    fold_map = dict(zip(profiles_sorted["uid"], profiles_sorted["user_fold"]))

    # Encode profile features cleanly
    prof_keep = profiles[["uid", "has_profile", "age_group", "gender", "edu", "marital", "has_children"]].copy()
    prof_keep["user_fold"] = prof_keep["uid"].map(fold_map)
    cat_cols = ["age_group", "gender", "edu", "marital", "has_children"]
    prof_ohe = pd.get_dummies(prof_keep, columns=cat_cols, prefix=[f"prof_{c}" for c in cat_cols], dtype=np.int8)
    prof_ohe = prof_ohe.rename(columns={"has_profile": "prof_has_profile"})

    files = sorted(glob.glob(str(RAW_DIR / "user_*.json")))
    print(f"[02] Building zero-leakage dataset from {len(files)} users (stride=1/{SAMPLE_STRIDE})...")
    with ProcessPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(process_single_user, files))

    all_rows = []
    all_dt = []
    for r in results:
        all_rows.extend(r["sampled_videos"])
        all_dt.extend(r["daily_text_records"])

    df = pd.DataFrame(all_rows)
    df = df.merge(prof_ohe, on="uid", how="left")

    # Build deduplicated text dictionary across sampled videos AND historical daily texts
    print(f"[02] Deduplicating texts across {len(df):,} sampled videos and {len(all_dt):,} history text events...")
    text_to_id = {"": 0}
    texts_list = [""]

    def get_tid(s: str) -> int:
        if not s:
            return 0
        tid = text_to_id.get(s)
        if tid is None:
            tid = len(texts_list)
            text_to_id[s] = tid
            texts_list.append(s)
        return tid

    df["text_id"] = [get_tid(s) for s in df["video_text"].tolist()]
    # Keep a small snippet for case studies later, drop full duplicate string to save RAM/disk
    df["video_text_snippet"] = df["video_text"].str.slice(0, 80)
    df = df.drop(columns=["video_text"])

    dt_df = pd.DataFrame(all_dt, columns=["uid", "day_idx", "kind", "text"])
    dt_df["text_id"] = [get_tid(s) for s in dt_df["text"].tolist()]
    dt_df = dt_df.drop(columns=["text"])

    # Downcast float64 -> float32 for speed & compact storage
    for c in df.select_dtypes(include=["float64"]).columns:
        df[c] = df[c].astype(np.float32)
    for c in df.select_dtypes(include=["int64"]).columns:
        if c not in ("text_id",):
            df[c] = df[c].astype(np.int32)

    df.to_parquet(OUT_DATA / "dataset_tabular.parquet", index=False)
    pd.DataFrame({"text_id": np.arange(len(texts_list), dtype=np.int32), "text": texts_list}).to_parquet(
        OUT_DATA / "unique_texts.parquet", index=False
    )
    dt_df.to_parquet(OUT_DATA / "daily_text_events.parquet", index=False)

    print(f"[02] Saved dataset_tabular.parquet: shape={df.shape}")
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        print(
            f"     split={sp:5s}: n={len(sub):7,d} ({sub['uid'].nunique():3d}u) | "
            f"engage={sub['y_engage'].mean()*100:.2f}% | deep10={sub['y_deep10'].mean()*100:.2f}% | "
            f"comp(all)={sub['y_comp'].mean()*100:.2f}% | has_text={(sub['text_id']>0).mean()*100:.1f}%"
        )
    print(f"[02] Saved unique_texts.parquet: {len(texts_list):,} unique texts | daily_text_events: {len(dt_df):,} rows")


if __name__ == "__main__":
    main()
