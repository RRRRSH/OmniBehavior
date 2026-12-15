"""
模块 2B（全场景统一序列升级版）：只用曝光前已结束行为的分钟级实时视频 + 跨场景统一序列特征 & 层级 1 全场景动态统计
---------------------------------------------------------------------------------------------------
核心防泄露红线：
  1. 视频浏览 timestamp 为播放结束/退出时间戳（73.8% 相邻视频时间差与播放时长误差 ≤ 2s），
     因此严格禁用任何涉及 curr_ep 的时间差（包括 curr_ep - prev_ep 与 curr_ep - last_cross_ep）。
  2. 将 4 大全程平稳场景（视频浏览、搜索行为、商城购物、电商客服对话）按秒混排，所有特征严格
     取自当前视频之前已经完结的历史事件（j < i）：
     - 视频侧实时状态（39 维）：前 1/3/10/25 条已完成视频、连赞/连划动量、同日已刷、实时视频 BGE 语义
     - 跨场景统一实时顺序（25 维，新增）：
         * 紧邻前 1 条非视频是什么场景、是否刚从搜索/商城/客服切回（步数=0）
         * 距最近一次搜索/商城/客服的“视频步数间隔”（完全独立于当前播放时长！）
         * 前 20 条全场景事件中搜索/商城/客服各出现几次、今日已发生的搜索/商城/客服次数
         * 先后顺序标记（近 50 条事件内先搜索后商城 vs 先商城后搜索）
         * 上一条已结束视频时刻距上次跨场景事件的时间间隔（严格用 prev_vid_ep，不用 curr_ep）
         * 最近一次搜索是否点击、是否查询型；最近一次逛商城价格与是否主动逛
         * 当前视频与“最近一次搜索词 / 最近一次逛的商品 / 近 3 条跨场景文本”的实时 BGE 语义相似度
  3. 同步导出层级 1 全场景分析数据 outputs/results/cross_scene_dynamics.json（24h 节律、30m 转移矩阵、
     刚搜/刚逛/刚找客服后 30m 瞬时行为效应）。
"""

import glob
import json
import math
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from utils_eval import in_post_event_window

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "raw_user_data" / "zh"
OUT_DATA = BASE_DIR / "outputs" / "data"
OUT_RES = BASE_DIR / "outputs" / "results"

START_DATE = date(2025, 9, 1)
EXPLICIT_POS_ACTS = {"like", "comment", "share", "follow", "collect", "download"}
STABLE_4 = {"视频浏览", "搜索行为", "商城购物", "电商客服对话"}
TRAIN_STRIDE = 2
EVAL_STRIDE = 8
SEQ_LEN = 12
SEQ_DIM = 10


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


def process_user_unified(path_str: str) -> dict:
    with open(path_str, "r", encoding="utf-8") as f:
        data = json.load(f)
    uid = next(iter(data))
    hist = data[uid].get("action_history", [])

    # Tier 1 stats (24h rhythm across scenes, incl. live in stable Oct19-Nov4 window)
    hour_cnt = defaultdict(Counter)

    # Parse all 4 stable timestamped scenes while preserving exact video index order
    unified_events = []
    vid_order_idx = 0
    vid_seq_after_warmup = 0
    for ev_i, ev in enumerate(hist):
        t = ev.get("type")
        ts = ev.get("timestamp", "")
        if not ts or len(ts) < 10:
            continue
        dstr = ts[:10]
        if not ("2025-09-01" <= dstr <= "2025-11-30"):
            continue
        if len(ts) >= 19:
            hr = int(ts[11:13])
            if t in STABLE_4 or (t == "直播间" and "2025-10-19" <= dstr <= "2025-11-04"):
                hour_cnt[t][hr] += 1

        if t not in STABLE_4:
            continue
        di = (date.fromisoformat(dstr) - START_DATE).days
        try:
            ep = datetime.strptime(ts[:19], "%Y-%m-%d %H:%M:%S").timestamp()
        except Exception:
            ep = float(di * 86400)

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
            vtxt = build_video_text(ctx) if (has_eng or pd_val >= 10.0) else ""
            is_sampled = False
            if di >= 14:
                stride = TRAIN_STRIDE if di <= 55 else EVAL_STRIDE
                is_sampled = (vid_seq_after_warmup % stride == 0)
                vid_seq_after_warmup += 1
            unified_events.append((ep, ev_i, t, di, (dur_f, has_dur, pd_val, has_eng, has_like, has_dis, vtxt, vid_order_idx, is_sampled)))
            vid_order_idx += 1
        elif t == "搜索行为":
            kw = ""
            is_query = 0
            clicked = 0
            for a in acts:
                if not isinstance(a, dict):
                    continue
                if a.get("type") == "search":
                    kw = clean_text(str(a.get("keyword") or ""), 80)
                    if str(a.get("query_category")) == "查询型":
                        is_query = 1
                elif a.get("type") == "click" and (a.get("click_cnt") or 0) > 0:
                    clicked = 1
            unified_events.append((ep, ev_i, t, di, (kw, is_query, clicked)))
        elif t == "商城购物":
            ititle = clean_text(str(ctx.get("item_title") or ctx.get("category_level2_name") or ""), 80)
            pr = ctx.get("item_price")
            price_f = float(pr) if isinstance(pr, (int, float)) and pr > 0 else 0.0
            nonord = 0 if ctx.get("product_source") in ("订单列表页", "订单详情页", "物流详情页") else 1
            unified_events.append((ep, ev_i, t, di, (ititle, price_f, nonord)))
        elif t == "电商客服对话":
            pname = clean_text(str(ctx.get("product_name") or ""), 80)
            unified_events.append((ep, ev_i, t, di, (pname,)))

    # Sort chronologically by timestamp, breaking ties by original JSON order
    unified_events.sort(key=lambda x: (x[0], x[1]))

    # Video rolling buffers
    buf_eng = deque(maxlen=25)
    buf_like = deque(maxlen=25)
    buf_deep = deque(maxlen=25)
    buf_comp = deque(maxlen=25)
    buf_pd = deque(maxlen=25)
    buf_rel = deque(maxlen=25)
    buf_dis = deque(maxlen=25)
    buf_seq = deque(maxlen=SEQ_LEN)  # Strictly completed last 12 videos for GRU + Target Attention
    last_eng_text = ""
    buf_r5_pos_texts = deque(maxlen=5)
    eng_streak = 0
    skip_streak = 0
    since_eng = 100

    # Cross-scene unified sequence state
    buf_last20_types = deque(maxlen=20)  # 0=vid, 1=search, 2=mall, 3=cs
    buf_last50_nonvid = deque(maxlen=50)  # sequence of 1/2/3 for order check
    last_nonvid_type = 0  # 0=none, 1=search, 2=mall, 3=cs
    prev_ev_type = 0      # immediate previous event type
    steps_since_search = 100
    steps_since_mall = 100
    steps_since_cs = 100

    last_search_ep = -1e18
    last_mall_ep = -1e18
    last_cs_ep = -1e18
    last_cross_ep = -1e18

    last_search_text = ""
    last_search_clicked = 0
    last_search_is_query = 0
    last_mall_text = ""
    last_mall_price = 0.0
    last_mall_nonord = 0
    buf_r3_cross_texts = deque(maxlen=3)

    cur_day = -1
    same_day_vid = same_day_eng = same_day_deep = 0
    same_day_search = same_day_mall = same_day_cs = 0

    prev_vid_ep = None
    prev_prev_vid_ep = None
    prev_any_ep = None
    prev_any_type = None

    # Tier 1 descriptive stats (transitions & post-cross-scene 30m video behavior)
    trans_30m = Counter()
    post_stats = {
        "normal": [0, 0, 0],
        "after_search": [0, 0, 0],
        "after_mall": [0, 0, 0],
        "after_cs": [0, 0, 0],
    }
    audit_pairs = audit_m2 = audit_m5 = 0

    sampled_records = []  # keyed by vid_order_idx for exact verification

    for ep, ev_i, t, di, payload in unified_events:
        # Tier 1: 30-min cross-scene transition count
        if prev_any_ep is not None and (ep - prev_any_ep) <= 1800 and prev_any_type != t:
            trans_30m[(prev_any_type, t)] += 1

        if di != cur_day:
            cur_day = di
            same_day_vid = same_day_eng = same_day_deep = 0
            same_day_search = same_day_mall = same_day_cs = 0

        if t == "视频浏览":
            dur_f, has_dur, pd_val, has_eng, has_like, has_dis, vtxt, v_ord, is_sampled = payload
            pd_clip = min(pd_val, 300.0)
            deep10 = 1 if pd_val >= 10.0 else 0
            comp = 1 if (has_dur and pd_val >= dur_f) else 0
            rel_ratio = min(pd_val / max(dur_f, 1.0), 2.0) / 2.0 if has_dur else -1.0

            # End-time audit
            if prev_vid_ep is not None:
                gap_v = ep - prev_vid_ep
                if 0 <= gap_v <= 600:
                    audit_pairs += 1
                    if abs(gap_v - pd_val) <= 2.0:
                        audit_m2 += 1
                    if abs(gap_v - pd_val) <= 5.0:
                        audit_m5 += 1

            # Tier 1 descriptive post-cross-scene video behavior (30m)
            dt_s = ep - last_search_ep
            dt_m = ep - last_mall_ep
            dt_c = ep - last_cs_ep
            if dt_s <= 1800:
                post_stats["after_search"][0] += 1; post_stats["after_search"][1] += has_eng; post_stats["after_search"][2] += deep10
            elif dt_m <= 1800:
                post_stats["after_mall"][0] += 1; post_stats["after_mall"][1] += has_eng; post_stats["after_mall"][2] += deep10
            elif dt_c <= 1800:
                post_stats["after_cs"][0] += 1; post_stats["after_cs"][1] += has_eng; post_stats["after_cs"][2] += deep10
            else:
                post_stats["normal"][0] += 1; post_stats["normal"][1] += has_eng; post_stats["normal"][2] += deep10

            # Sampled modeling features (strictly BEFORE updating state!)
            if is_sampled:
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

                def tail_rel_med(k):
                    arr = [v for v in list(buf_rel)[-k:] if v >= 0.0]
                    return float(np.median(arr)) if arr else 0.35

                r10_pds = list(buf_pd)[-10:]
                r25_pds = list(buf_pd)
                r10_pd_std = float(np.std(r10_pds)) if len(r10_pds) >= 2 else 0.0
                r10_log_pd_med = math.log1p(float(np.median(r10_pds))) if r10_pds else math.log1p(10.0)
                r25_log_pd_med = math.log1p(float(np.median(r25_pds))) if r25_pds else math.log1p(10.0)
                r3_log_pd_m = math.log1p(tail_mean(buf_pd, 3, 10.0))
                r10_log_pd_m = math.log1p(tail_mean(buf_pd, 10, 10.0))
                r3_eng_m = tail_mean(buf_eng, 3, 0.039)
                r25_eng_m = tail_mean(buf_eng, 25, 0.039)
                prev_inter_gap = (
                    max(0.0, prev_vid_ep - prev_prev_vid_ep)
                    if (prev_vid_ep is not None and prev_prev_vid_ep is not None)
                    else 86400.0
                )

                # STRICTLY ZERO-LEAKAGE cross-scene temporal & order features!
                # Never use curr_ep - last_cross_ep; use prev_vid_ep - last_cross_ep (strictly completed!)
                if prev_vid_ep is not None and last_cross_ep > -1e17:
                    prev_vid_to_cross = max(0.0, prev_vid_ep - last_cross_ep)
                    cross_after_prev_vid = 1 if last_cross_ep >= prev_vid_ep else 0
                else:
                    prev_vid_to_cross = 86400.0
                    cross_after_prev_vid = 1 if (prev_ev_type in (1, 2, 3)) else 0

                l20 = list(buf_last20_types)
                cnt20_s = sum(1 for x in l20 if x == 1)
                cnt20_m = sum(1 for x in l20 if x == 2)
                cnt20_c = sum(1 for x in l20 if x == 3)

                # Order feature in last 50 non-video events: +1 if latest Search before latest Mall (Search->Mall), -1 if Mall->Search, 0 else
                nv50 = list(buf_last50_nonvid)
                idx_s = max((k for k, v in enumerate(nv50) if v == 1), default=-1)
                idx_m = max((k for k, v in enumerate(nv50) if v == 2), default=-1)
                if idx_s >= 0 and idx_m >= 0:
                    order_sm = 1.0 if idx_s < idx_m else -1.0
                else:
                    order_sm = 0.0

                row_tuple = (
                    v_ord, uid, di, has_eng, deep10,
                    # Original 31 + 6 new median/trend video real-time features (37)
                    has_hist,
                    buf_eng[-1] if n_buf else 0,
                    buf_like[-1] if n_buf else 0,
                    buf_deep[-1] if n_buf else 0,
                    buf_comp[-1] if n_buf else 0,
                    math.log1p(buf_pd[-1]) if n_buf else 0.0,
                    buf_rel[-1] if (n_buf and buf_rel[-1] >= 0.0) else 0.45,
                    buf_dis[-1] if n_buf else 0,
                    r3_eng_m,
                    tail_mean(buf_deep, 3, 0.441),
                    tail_mean(buf_comp, 3, 0.175),
                    r3_log_pd_m,
                    tail_rel_mean(3),
                    tail_mean(buf_eng, 10, 0.039),
                    tail_mean(buf_like, 10, 0.029),
                    tail_mean(buf_deep, 10, 0.441),
                    tail_mean(buf_comp, 10, 0.175),
                    r10_log_pd_m,
                    tail_rel_mean(10),
                    math.log1p(r10_pd_std),
                    r25_eng_m,
                    tail_mean(buf_deep, 25, 0.441),
                    math.log1p(tail_mean(buf_pd, 25, 10.0)),
                    tail_rel_mean(25),
                    min(eng_streak, 5),
                    min(skip_streak, 10),
                    math.log1p(min(since_eng, 100)),
                    math.log1p(same_day_vid),
                    (same_day_eng + 5.0 * 0.039) / (same_day_vid + 5.0),
                    (same_day_deep + 5.0 * 0.441) / (same_day_vid + 5.0),
                    math.log1p(min(prev_inter_gap, 86400.0)),
                    # 6 new robust median & trend features for NMAE & session momentum
                    r10_log_pd_med,
                    r25_log_pd_med,
                    tail_rel_med(10),
                    tail_rel_med(25),
                    r3_log_pd_m - r10_log_pd_m,
                    r3_eng_m - r25_eng_m,
                    # 22 unified cross-scene real-time sequence & order features (100% zero leakage!)
                    1 if prev_ev_type == 1 else 0,  # imm_after_search
                    1 if prev_ev_type == 2 else 0,  # imm_after_mall
                    1 if prev_ev_type == 3 else 0,  # imm_after_cs
                    1 if last_nonvid_type == 1 else 0,
                    1 if last_nonvid_type == 2 else 0,
                    1 if last_nonvid_type == 3 else 0,
                    math.log1p(min(steps_since_search, 100)),
                    math.log1p(min(steps_since_mall, 100)),
                    math.log1p(min(steps_since_cs, 100)),
                    cnt20_s,
                    cnt20_m,
                    cnt20_c,
                    order_sm,
                    math.log1p(same_day_search),
                    math.log1p(same_day_mall),
                    math.log1p(same_day_cs),
                    math.log1p(min(prev_vid_to_cross, 86400.0)),
                    cross_after_prev_vid,
                    last_search_clicked,
                    last_search_is_query,
                    math.log1p(last_mall_price),
                    last_mall_nonord,
                )
                text_tuple = (
                    last_eng_text,
                    tuple(buf_r5_pos_texts),
                    last_search_text,
                    last_mall_text,
                    tuple(buf_r3_cross_texts),
                )
                # Snapshot ordered sequence of up to last 12 completed videos (left-padded with zeros)
                seq_arr = np.zeros((SEQ_LEN, SEQ_DIM), dtype=np.float16)
                if buf_seq:
                    k_s = len(buf_seq)
                    seq_arr[SEQ_LEN - k_s:] = np.asarray(buf_seq, dtype=np.float16)
                sampled_records.append((row_tuple, text_tuple, seq_arr))

            # Update video state AFTER recording
            cross_tag = 1.0 if prev_ev_type == 1 else (-1.0 if prev_ev_type == 2 else (0.5 if prev_ev_type == 3 else 0.0))
            buf_seq.append((
                1.0,
                float(has_eng),
                float(has_like),
                float(deep10),
                float(comp),
                float(has_dis),
                math.log1p(pd_clip) / 6.0,
                rel_ratio if rel_ratio >= 0.0 else 0.35,
                (math.log1p(dur_f) / 6.0) if has_dur else 0.5,
                cross_tag,
            ))
            prev_prev_vid_ep = prev_vid_ep
            prev_vid_ep = ep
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
            skip_streak = (skip_streak + 1) if pd_val < 3.0 else 0
            same_day_vid += 1
            same_day_eng += has_eng
            same_day_deep += deep10
            if vtxt:
                if has_eng:
                    last_eng_text = vtxt
                buf_r5_pos_texts.append(vtxt)
            buf_last20_types.append(0)
            prev_ev_type = 0
            steps_since_search = min(steps_since_search + 1, 100)
            steps_since_mall = min(steps_since_mall + 1, 100)
            steps_since_cs = min(steps_since_cs + 1, 100)

        elif t == "搜索行为":
            kw, is_query, clicked = payload
            buf_last20_types.append(1)
            buf_last50_nonvid.append(1)
            last_nonvid_type = 1
            prev_ev_type = 1
            steps_since_search = 0
            last_search_ep = ep
            last_cross_ep = ep
            same_day_search += 1
            last_search_clicked = clicked
            last_search_is_query = is_query
            if kw:
                last_search_text = kw
                buf_r3_cross_texts.append(kw)

        elif t == "商城购物":
            ititle, price_f, nonord = payload
            buf_last20_types.append(2)
            buf_last50_nonvid.append(2)
            last_nonvid_type = 2
            prev_ev_type = 2
            steps_since_mall = 0
            last_mall_ep = ep
            last_cross_ep = ep
            same_day_mall += 1
            last_mall_price = price_f
            last_mall_nonord = nonord
            if ititle:
                last_mall_text = ititle
                buf_r3_cross_texts.append(ititle)

        elif t == "电商客服对话":
            (pname,) = payload
            buf_last20_types.append(3)
            buf_last50_nonvid.append(3)
            last_nonvid_type = 3
            prev_ev_type = 3
            steps_since_cs = 0
            last_cs_ep = ep
            last_cross_ep = ep
            same_day_cs += 1
            if pname:
                buf_r3_cross_texts.append(pname)

        prev_any_ep = ep
        prev_any_type = t

    # Sort sampled_records by vid_order_idx so row order matches 02_build_dataset.py 100%!
    sampled_records.sort(key=lambda x: x[0][0])
    seq_block = (
        np.stack([x[2] for x in sampled_records], axis=0)
        if sampled_records
        else np.zeros((0, SEQ_LEN, SEQ_DIM), dtype=np.float16)
    )
    return {
        "rows": [x[0][1:] for x in sampled_records],
        "texts": [x[1] for x in sampled_records],
        "seqs": seq_block,
        "audit": (audit_pairs, audit_m2, audit_m5),
        "hour_cnt": {k: dict(v) for k, v in hour_cnt.items()},
        "trans_30m": dict(trans_30m),
        "post_stats": post_stats,
    }


def main():
    t0 = time.time()
    files = sorted(glob.glob(str(RAW_DIR / "user_*.json")))
    print(f"[02b] Extracting UNIFIED 4-scene real-time sequence + rt_seq_12 tensor across {len(files)} users...")
    with ProcessPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(process_user_unified, files))

    all_rows = []
    all_texts = []
    all_seq_blocks = []
    tot_pairs = tot_m2 = tot_m5 = 0
    hr_tot = defaultdict(Counter)
    trans_tot = Counter()
    post_tot = {k: [0, 0, 0] for k in ("normal", "after_search", "after_mall", "after_cs")}

    for r in results:
        all_rows.extend(r["rows"])
        all_texts.extend(r["texts"])
        all_seq_blocks.append(r["seqs"])
        p, m2, m5 = r["audit"]
        tot_pairs += p; tot_m2 += m2; tot_m5 += m5
        for sc, hc in r["hour_cnt"].items():
            hr_tot[sc].update(hc)
        trans_tot.update(r["trans_30m"])
        for k in post_tot:
            for i in range(3):
                post_tot[k][i] += r["post_stats"][k][i]

    rt_seq_all = np.concatenate(all_seq_blocks, axis=0)
    np.savez_compressed(OUT_DATA / "rt_seq_12.npz", rt_seq=rt_seq_all)
    print(f"[02b] Saved rt_seq_12.npz: shape={rt_seq_all.shape}, dtype={rt_seq_all.dtype}")
    del all_seq_blocks, rt_seq_all

    cols = [
        "uid", "day_idx", "y_engage_chk", "y_deep10_chk",
        # 31 + 6 video RT features
        "rt_has_hist",
        "rt_prev1_eng", "rt_prev1_like", "rt_prev1_deep10", "rt_prev1_comp",
        "rt_prev1_log_pd", "rt_prev1_rel_ratio", "rt_prev1_dislike",
        "rt_r3_eng_rate", "rt_r3_deep10_rate", "rt_r3_comp_rate", "rt_r3_log_pd_mean", "rt_r3_rel_mean",
        "rt_r10_eng_rate", "rt_r10_like_rate", "rt_r10_deep10_rate", "rt_r10_comp_rate",
        "rt_r10_log_pd_mean", "rt_r10_rel_mean", "rt_r10_pd_std",
        "rt_r25_eng_rate", "rt_r25_deep10_rate", "rt_r25_log_pd_mean", "rt_r25_rel_mean",
        "rt_eng_streak", "rt_skip_streak", "rt_log_since_eng",
        "rt_same_day_cnt", "rt_same_day_eng_rate", "rt_same_day_deep_rate", "rt_log_prev_inter_gap",
        "rt_r10_log_pd_med", "rt_r25_log_pd_med", "rt_r10_rel_med", "rt_r25_rel_med",
        "rt_pd_trend_3_vs_10", "rt_eng_trend_3_vs_25",
        # 22 unified cross-scene sequence & order features
        "rt_x_imm_after_search", "rt_x_imm_after_mall", "rt_x_imm_after_cs",
        "rt_x_last_is_search", "rt_x_last_is_mall", "rt_x_last_is_cs",
        "rt_x_steps_since_search", "rt_x_steps_since_mall", "rt_x_steps_since_cs",
        "rt_x_cnt20_search", "rt_x_cnt20_mall", "rt_x_cnt20_cs",
        "rt_x_order_search_before_mall",
        "rt_x_same_day_search", "rt_x_same_day_mall", "rt_x_same_day_cs",
        "rt_x_log_prev_vid_to_cross", "rt_x_cross_after_prev_vid",
        "rt_x_last_search_clicked", "rt_x_last_search_is_query",
        "rt_x_last_mall_log_price", "rt_x_last_mall_nonord",
    ]
    rt_df = pd.DataFrame(all_rows, columns=cols)

    # 100.00% row alignment assertion against dataset_tabular.parquet
    tab = pd.read_parquet(OUT_DATA / "dataset_tabular.parquet")
    assert len(rt_df) == len(tab), f"Row count mismatch: {len(rt_df)} vs {len(tab)}"
    assert (rt_df["uid"].values == tab["uid"].values).all(), "UID mismatch!"
    assert (rt_df["day_idx"].values == tab["day_idx"].values).all(), "day_idx mismatch!"
    assert (rt_df["y_engage_chk"].values == tab["y_engage"].values).all(), "y_engage mismatch!"
    assert (rt_df["y_deep10_chk"].values == tab["y_deep10"].values).all(), "y_deep10 mismatch!"
    print(f"[02b] Verified 100.00% exact 1-to-1 row alignment across all {len(rt_df):,} rows!")

    # Momentum drift features
    rt_df["rt_drift_eng_sh"] = rt_df["rt_r10_eng_rate"].values - tab["sh_vid_eng_rate"].values
    rt_df["rt_drift_deep_sh"] = rt_df["rt_r10_deep10_rate"].values - tab["sh_vid_deep10_rate"].values
    rt_df["rt_drift_eng_lg"] = rt_df["rt_r10_eng_rate"].values - tab["lg_vid_eng_rate"].values
    rt_df["rt_drift_deep_lg"] = rt_df["rt_r10_deep10_rate"].values - tab["lg_vid_deep10_rate"].values

    # Compute real-time BGE semantic similarities (video + exact last Search + exact last Mall + recent 3 cross-scene!)
    print("[02b] Computing real-time BGE semantic matching (video + last search + last mall + recent-3 cross)...")
    ut = pd.read_parquet(OUT_DATA / "unique_texts.parquet")
    text_to_id = dict(zip(ut["text"].tolist(), ut["text_id"].tolist()))
    embs = np.load(OUT_DATA / "unique_text_embs_f16.npy").astype(np.float32)

    row_tids = tab["text_id"].values
    N = len(tab)
    sim_last_eng = np.zeros(N, dtype=np.float32)
    has_last_eng = np.zeros(N, dtype=np.float32)
    sim_r5_pos = np.zeros(N, dtype=np.float32)
    max_r5_pos = np.zeros(N, dtype=np.float32)
    has_r5_pos = np.zeros(N, dtype=np.float32)
    sim_last_search = np.zeros(N, dtype=np.float32)
    has_last_search = np.zeros(N, dtype=np.float32)
    sim_last_mall = np.zeros(N, dtype=np.float32)
    has_last_mall = np.zeros(N, dtype=np.float32)
    sim_r3_cross = np.zeros(N, dtype=np.float32)
    max_r3_cross = np.zeros(N, dtype=np.float32)
    has_r3_cross = np.zeros(N, dtype=np.float32)

    for i in range(N):
        ctid = int(row_tids[i])
        if ctid == 0:
            continue
        cv = embs[ctid]
        le_txt, r5_txts, ls_txt, lm_txt, r3c_txts = all_texts[i]

        if le_txt:
            tid = text_to_id.get(le_txt, 0)
            if tid > 0:
                sim_last_eng[i] = float(np.dot(cv, embs[tid])); has_last_eng[i] = 1.0
        if r5_txts:
            tids = [t for t in (text_to_id.get(x, 0) for x in r5_txts) if t > 0]
            if tids:
                mat = embs[tids]
                dots = mat @ cv
                max_r5_pos[i] = float(dots.max())
                mv = mat.mean(axis=0); nrm = float(np.linalg.norm(mv))
                if nrm > 1e-6:
                    sim_r5_pos[i] = float(np.dot(cv, mv / nrm)); has_r5_pos[i] = 1.0
        if ls_txt:
            tid = text_to_id.get(ls_txt, 0)
            if tid > 0:
                sim_last_search[i] = float(np.dot(cv, embs[tid])); has_last_search[i] = 1.0
        if lm_txt:
            tid = text_to_id.get(lm_txt, 0)
            if tid > 0:
                sim_last_mall[i] = float(np.dot(cv, embs[tid])); has_last_mall[i] = 1.0
        if r3c_txts:
            tids = [t for t in (text_to_id.get(x, 0) for x in r3c_txts) if t > 0]
            if tids:
                mat = embs[tids]
                dots = mat @ cv
                max_r3_cross[i] = float(dots.max())
                mv = mat.mean(axis=0); nrm = float(np.linalg.norm(mv))
                if nrm > 1e-6:
                    sim_r3_cross[i] = float(np.dot(cv, mv / nrm)); has_r3_cross[i] = 1.0

    rt_df["rt_sem_sim_last_eng"] = sim_last_eng
    rt_df["rt_sem_has_last_eng"] = has_last_eng
    rt_df["rt_sem_sim_r5_pos"] = sim_r5_pos
    rt_df["rt_sem_max_r5_pos"] = max_r5_pos
    rt_df["rt_sem_has_r5_pos"] = has_r5_pos
    rt_df["rt_x_sem_sim_last_search"] = sim_last_search
    rt_df["rt_x_sem_has_last_search"] = has_last_search
    rt_df["rt_x_sem_sim_last_mall"] = sim_last_mall
    rt_df["rt_x_sem_has_last_mall"] = has_last_mall
    rt_df["rt_x_sem_sim_r3_cross"] = sim_r3_cross
    rt_df["rt_x_sem_max_r3_cross"] = max_r3_cross
    rt_df["rt_x_sem_has_r3_cross"] = has_r3_cross

    rt_df = rt_df.drop(columns=["uid", "day_idx", "y_engage_chk", "y_deep10_chk"])
    for c in rt_df.columns:
        rt_df[c] = rt_df[c].astype(np.float32)

    rt_df.to_parquet(OUT_DATA / "realtime_features.parquet", index=False)

    # Save Tier 1 Cross-Scene Dynamics JSON
    scene_order = ["视频浏览", "搜索行为", "商城购物", "电商客服对话"]
    trans_mat = [[int(trans_tot[(a, b)]) for b in scene_order] for a in scene_order]
    hourly_dist = {}
    for sc in ["视频浏览", "搜索行为", "商城购物", "电商客服对话", "直播间"]:
        hc = hr_tot[sc]
        tot = max(sum(hc.values()), 1)
        hourly_dist[sc] = {
            "total": int(sum(hc.values())),
            "hourly_pct": [hc[h] / tot * 100.0 for h in range(24)],
            "peak_hour": int(max(range(24), key=lambda h: hc[h])),
        }
    post_summary = {}
    for k, (n, e, d) in post_tot.items():
        post_summary[k] = {
            "n": int(n),
            "engage_rate": e / max(n, 1),
            "deep10_rate": d / max(n, 1),
        }
    dyn_obj = {
        "scene_order": scene_order,
        "transitions_30m_matrix": trans_mat,
        "transitions_30m_pairs": {f"{a}->{b}": int(c) for (a, b), c in trans_tot.most_common()},
        "hourly_rhythm": hourly_dist,
        "post_cross_scene_30m_video_behavior": post_summary,
    }
    with open(OUT_RES / "cross_scene_dynamics.json", "w", encoding="utf-8") as f:
        json.dump(dyn_obj, f, ensure_ascii=False, indent=2)

    audit_obj = {
        "in_session_consecutive_video_pairs_le_600s": int(tot_pairs),
        "gap_matches_curr_play_dur_within_2s": int(tot_m2),
        "gap_matches_curr_play_dur_within_2s_rate": tot_m2 / max(tot_pairs, 1),
        "gap_matches_curr_play_dur_within_5s": int(tot_m5),
        "gap_matches_curr_play_dur_within_5s_rate": tot_m5 / max(tot_pairs, 1),
        "conclusion": "视频浏览 timestamp 为播放结束时间戳，所有 curr_ep 差值均已严格禁用。",
    }
    with open(OUT_RES / "timestamp_leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_obj, f, ensure_ascii=False, indent=2)

    # Check how many Nov test rows fall in our leak-free "recent cross-scene slice" (strictly <10 videos after event)
    te_mask = tab["split"].values == "test"
    s_search = rt_df["rt_x_steps_since_search"].values
    s_mall = rt_df["rt_x_steps_since_mall"].values
    s_cs = rt_df["rt_x_steps_since_cs"].values
    recent_x = in_post_event_window(s_search, 10) | in_post_event_window(s_mall, 10) | in_post_event_window(s_cs, 10)
    print(f"[02b] Nov test rows within strict 10 videos after Search/Mall/CS: {(te_mask & recent_x).sum():,}/{te_mask.sum():,} ({(te_mask & recent_x).sum()/te_mask.sum()*100:.2f}%)")
    print(f"[02b] Saved realtime_features.parquet shape={rt_df.shape} & cross_scene_dynamics.json | Elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
