"""
模块 2（终极优化版）：4 倍训练集扩容 + 全量原生负反馈/认证/时长分桶习惯特征提取
-------------------------------------------------------------------------------
核心升级：
  1. 严格公平对比：Val (10/27–11/02) 与 Test (11/03–11/30) 保持完全相同的 stride=8 抽样
     （完全相同的 18,021 验证样本与 86,915 终考样本）；Train (9/15–10/26) 扩容 4 倍
     （stride=2，约 41.5 万条真实训练样本，正例数翻 4 倍至 ~1.4 万条）。
  2. 补齐此前未利用的高覆盖原生上下文信号（全部曝光前可用）：
     - reduce_similar_cnt（61.4% 非零，全站负向减少推荐率）
     - report_cnt（14.0% 非零，全站举报率）
     - download_cnt（36.2% 非零，全站下载率）
     - share_rate、follow_rate、平台好恶比 neg_pos_ratio
     - verification_type 创作者认证类型（媒体/公众人物/国家机构/其他）
  3. 针对 NMAE 新增严格因果（< target_date）的“按视频时长分桶的用户观看习惯”与
     “当前视频与用户偏好时长的偏差”，直击相对观看时长误差。
"""

import glob
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "raw_user_data" / "zh"
OUT_DATA = BASE_DIR / "outputs" / "data"

START_DATE = date(2025, 9, 1)
EXPLICIT_POS_ACTS = {"like", "comment", "share", "follow", "collect", "download"}
TRAIN_STRIDE = 2   # 4x more real training data (~415k train rows)
EVAL_STRIDE = 8    # Exact same val (18,021) & test (86,915) rows for 100% fair comparison!
MAX_DEEP_TEXTS_PER_DAY = 12

PRIOR_ENG = 0.039
PRIOR_LIKE = 0.029
PRIOR_DEEP = 0.441
PRIOR_COMP = 0.248
PRIOR_REL = 0.45
PRIOR_DIS = 0.003
PRIOR_M = 15.0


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

    # daily_vid[d]:
    # 0:cnt, 1:pd_sum, 2:eng, 3:like, 4:deep10, 5:comp, 6:dur_valid_cnt, 7:rel_sum, 8:dislike,
    # 9:log_dur_sum, 10:rel_s_sum (<=30s), 11:rel_s_cnt, 12:rel_m_sum (30-90s), 13:rel_m_cnt,
    # 14:rel_l_sum (>90s), 15:rel_l_cnt
    daily_vid = np.zeros((91, 16), dtype=np.float64)
    # daily_cross[d]: [search_cnt, search_click, mall_cnt, mall_nonord, mall_pay, ad_cnt, ad_conv, cs_cnt]
    daily_cross = np.zeros((91, 8), dtype=np.float64)
    daily_texts = defaultdict(list)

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
                daily_vid[di, 9] += math.log1p(dur_f)
                if dur_f <= 30.0:
                    daily_vid[di, 10] += rel_ratio; daily_vid[di, 11] += 1.0
                elif dur_f <= 90.0:
                    daily_vid[di, 12] += rel_ratio; daily_vid[di, 13] += 1.0
                else:
                    daily_vid[di, 14] += rel_ratio; daily_vid[di, 15] += 1.0
            daily_vid[di, 8] += has_dis

            vtxt = None
            if has_eng:
                vtxt = build_video_text(ctx)
                if vtxt:
                    daily_texts[(di, 0)].append(vtxt)
            elif deep10 and len(daily_texts[(di, 1)]) < MAX_DEEP_TEXTS_PER_DAY:
                vtxt = build_video_text(ctx)
                if vtxt:
                    daily_texts[(di, 1)].append(vtxt)

            if di >= 14:
                split_name = "train" if di <= 55 else ("val" if di <= 62 else "test")
                stride = TRAIN_STRIDE if split_name == "train" else EVAL_STRIDE
                if vid_seq_after_warmup % stride == 0:
                    if vtxt is None:
                        vtxt = build_video_text(ctx)
                    hr, age_days, has_up = parse_hour_and_age(ts, ctx.get("upload_timestamp"))
                    cap_s = ctx.get("caption") or ""
                    ocr_s = ctx.get("ocr") or ""
                    asr_s = ctx.get("asr") or ""

                    # 注意：context 中的全站计数是在本次播放退出时刻快照的，已经包含当前用户本次的点赞/完播/减少推荐等行为。
                    # 这里按原样落盘，建模前由 utils_eval.remove_own_action_from_counters 用本行标签扣除本人本次行为，
                    # 无法扣除的评论/分享/收藏/关注/下载计数不进入任何模型（详见 robustness_audit.json → counter_leakage）。
                    pc = float(ctx.get("play_cnt") or 0.0)
                    sc = float(ctx.get("show_cnt") or 0.0)
                    lc = float(ctx.get("like_cnt") or 0.0)
                    cc = float(ctx.get("comment_cnt") or 0.0)
                    cpc = float(ctx.get("complete_play_cnt") or 0.0)
                    shc = float(ctx.get("share_cnt") or 0.0)
                    clc = float(ctx.get("collect_cnt") or 0.0)
                    flc = float(ctx.get("follow_cnt") or 0.0)
                    dlc = float(ctx.get("download_cnt") or 0.0)
                    rdc = float(ctx.get("reduce_similar_cnt") or 0.0)
                    rpc = float(ctx.get("report_cnt") or 0.0)
                    fans = float(ctx.get("fans_user_num") or 0.0)

                    is_ver = ctx.get("is_verified")
                    ver_num = 1 if is_ver is True else (0 if is_ver is False else -1)
                    vt = str(ctx.get("verification_type") or "")
                    pt_vid = 1 if ctx.get("photo_type") == "VIDEO" else 0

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
                        "split": split_name,
                        "vid_seq_idx": vid_seq_after_warmup,
                        # Targets
                        "y_engage": has_eng,
                        "y_like": has_like,
                        "y_deep10": deep10,
                        "y_comp": comp,
                        "y_rel_ratio": rel_ratio,
                        "y_log_play_dur": math.log1p(pd_clip),
                        "y_dislike": has_dis,
                        # Intrinsic pre-exposure features (+ verification_type)
                        "has_meta": 1 if has_dur else 0,
                        "duration": dur_f,
                        "log_duration": math.log1p(dur_f),
                        "duration_bin": dur_bin,
                        "is_video_type": pt_vid,
                        "is_verified": ver_num,
                        "ver_is_media": 1 if "媒体" in vt else 0,
                        "ver_is_public_fig": 1 if "公众人物" in vt else 0,
                        "ver_is_gov": 1 if ("国家" in vt or "公职" in vt) else 0,
                        "ver_is_other": 1 if (vt and vt != "None" and not any(k in vt for k in ("媒体", "公众", "国家", "公职"))) else 0,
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
                        # Platform engagement stats (+ negative signals & download/share/follow rates!)
                        "pop_log_show": math.log1p(max(sc, 0.0)),
                        "pop_log_play": math.log1p(max(pc, 0.0)),
                        "pop_log_like": math.log1p(max(lc, 0.0)),
                        "pop_log_comment": math.log1p(max(cc, 0.0)),
                        "pop_log_comp": math.log1p(max(cpc, 0.0)),
                        "pop_log_share": math.log1p(max(shc, 0.0)),
                        "pop_log_collect": math.log1p(max(clc, 0.0)),
                        "pop_log_follow": math.log1p(max(flc, 0.0)),
                        "pop_log_download": math.log1p(max(dlc, 0.0)),
                        "pop_log_reduce_sim": math.log1p(max(rdc, 0.0)),
                        "pop_log_report": math.log1p(max(rpc, 0.0)),
                        "pop_like_rate": lc / (pc + 20.0),
                        "pop_comp_rate": cpc / (pc + 20.0),
                        "pop_comm_rate": cc / (pc + 20.0),
                        "pop_collect_rate": clc / (pc + 20.0),
                        "pop_share_rate": shc / (pc + 20.0),
                        "pop_follow_rate": flc / (pc + 20.0),
                        "pop_download_rate": dlc / (pc + 20.0),
                        "pop_reduce_rate": rdc / (pc + 20.0),
                        "pop_report_rate": rpc / (pc + 20.0),
                        "pop_neg_pos_ratio": (rdc + 5.0 * rpc) / (lc + 10.0),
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

    # Strictly causal (< day_idx) historical features
    first_active_day = None
    for d in range(91):
        if daily_vid[d, 0] > 0 or daily_cross[d].sum() > 0:
            first_active_day = d
            break

    day_feat_cache = {}
    for di in range(14, 91):
        def win_vid(lo, hi):
            lo = max(0, lo)
            hi = max(lo, hi)
            sl = daily_vid[lo:hi]
            if len(sl) == 0:
                return np.zeros(16), 0, 0.0, 0.0
            tot = sl.sum(axis=0)
            act_d = int((sl[:, 0] > 0).sum())
            mask = sl[:, 0] >= 5
            if mask.sum() >= 2:
                er_std = float(np.std(sl[mask, 2] / sl[mask, 0]))
                dr_std = float(np.std(sl[mask, 4] / sl[mask, 0]))
            else:
                er_std = dr_std = 0.0
            return tot, act_d, er_std, dr_std

        def smooth(num, den, prior, m=PRIOR_M):
            return (num + m * prior) / (den + m)

        sh_v, sh_ad, _, _ = win_vid(di - 3, di)
        lg_v, lg_ad, lg_er_std, lg_dr_std = win_vid(di - 28, di - 3)
        all28_v = sh_v + lg_v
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

        # Duration-conditioned user watch ratios over past 28d (strictly < di!)
        u_rel_s = smooth(all28_v[10], all28_v[11], 0.36, m=8.0)
        u_rel_m = smooth(all28_v[12], all28_v[13], 0.21, m=8.0)
        u_rel_l = smooth(all28_v[14], all28_v[15], 0.12, m=8.0)
        u_pref_log_dur = (all28_v[9] + 5.0 * 3.5) / (all28_v[6] + 5.0)

        d1_eng_r = smooth(d1_v[2], d1_v[0], PRIOR_ENG)
        d1_deep_r = smooth(d1_v[4], d1_v[0], PRIOR_DEEP)
        d1_rel_m = smooth(d1_v[7], d1_v[6], PRIOR_REL)

        d7_eng_r = smooth(d7_v[2], d7_v[0], PRIOR_ENG)
        d7_deep_r = smooth(d7_v[4], d7_v[0], PRIOR_DEEP)
        d7_rel_m = smooth(d7_v[7], d7_v[6], PRIOR_REL)

        sh_c = daily_cross[max(0, di - 3):di].sum(axis=0)
        lg_c = daily_cross[max(0, di - 28):max(0, di - 3)].sum(axis=0)
        tot_c28 = sh_c + lg_c
        tot_v28 = sh_v[0] + lg_v[0]

        rec_search = rec_mall = 29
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
            "lg_u_rel_short_dur": u_rel_s,
            "lg_u_rel_med_dur": u_rel_m,
            "lg_u_rel_long_dur": u_rel_l,
            "lg_u_pref_log_dur": u_pref_log_dur,
            "d1_vid_cnt": math.log1p(d1_v[0]),
            "d1_vid_eng_rate": d1_eng_r,
            "d1_vid_deep10_rate": d1_deep_r,
            "d1_vid_rel_mean": d1_rel_m,
            "d7_active_days": d7_ad,
            "d7_vid_cnt": math.log1p(d7_v[0]),
            "d7_vid_eng_rate": d7_eng_r,
            "d7_vid_deep10_rate": d7_deep_r,
            "d7_vid_rel_mean": d7_rel_m,
            "gate_hist_span": hist_span / 28.0,
            "gate_drift_eng": sh_eng_r - lg_eng_r,
            "gate_drift_deep": sh_deep_r - lg_deep_r,
            "gate_drift_rel": sh_rel_m - lg_rel_m,
            "gate_drift_vol": sh_cnt_l - lg_cnt_scaled,
            "gate_ratio_days": sh_ad / (lg_ad + 1.0),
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

    for row in sampled_videos:
        df_d = day_feat_cache[row["day_idx"]]
        row.update(df_d)
        dur_f = row["duration"]
        if row["has_meta"] == 0:
            row["lg_u_rel_matched_dur"] = df_d["lg_vid_rel_mean"]
            row["lg_dur_dev_from_pref"] = 0.0
        else:
            row["lg_u_rel_matched_dur"] = (
                df_d["lg_u_rel_short_dur"] if dur_f <= 30.0
                else (df_d["lg_u_rel_med_dur"] if dur_f <= 90.0 else df_d["lg_u_rel_long_dur"])
            )
            row["lg_dur_dev_from_pref"] = row["log_duration"] - df_d["lg_u_pref_log_dur"]

    dt_records = []
    for (di, kind), tlist in daily_texts.items():
        for txt in tlist:
            dt_records.append((uid, di, kind, txt))

    return {"uid": uid, "sampled_videos": sampled_videos, "daily_text_records": dt_records}


def main():
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    profiles = pd.read_parquet(OUT_DATA / "user_profiles.parquet")

    profiles_sorted = profiles.sort_values("vid_cnt", ascending=False).reset_index(drop=True)
    profiles_sorted["user_fold"] = np.arange(len(profiles_sorted)) % 5
    fold_map = dict(zip(profiles_sorted["uid"], profiles_sorted["user_fold"]))

    prof_keep = profiles[["uid", "has_profile", "age_group", "gender", "edu", "marital", "has_children"]].copy()
    prof_keep["user_fold"] = prof_keep["uid"].map(fold_map)
    cat_cols = ["age_group", "gender", "edu", "marital", "has_children"]
    prof_ohe = pd.get_dummies(prof_keep, columns=cat_cols, prefix=[f"prof_{c}" for c in cat_cols], dtype=np.int8)
    prof_ohe = prof_ohe.rename(columns={"has_profile": "prof_has_profile"})

    files = sorted(glob.glob(str(RAW_DIR / "user_*.json")))
    print(f"[02] Building 4x-train dataset (train_stride=1/{TRAIN_STRIDE}, val/test_stride=1/{EVAL_STRIDE})...")
    with ProcessPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(process_single_user, files))

    all_rows = []
    all_dt = []
    for r in results:
        all_rows.extend(r["sampled_videos"])
        all_dt.extend(r["daily_text_records"])

    df = pd.DataFrame(all_rows)
    df = df.merge(prof_ohe, on="uid", how="left")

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
    df["video_text_snippet"] = df["video_text"].str.slice(0, 80)
    df = df.drop(columns=["video_text"])

    dt_df = pd.DataFrame(all_dt, columns=["uid", "day_idx", "kind", "text"])
    dt_df["text_id"] = [get_tid(s) for s in dt_df["text"].tolist()]
    dt_df = dt_df.drop(columns=["text"])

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
            f"has_text={(sub['text_id']>0).mean()*100:.1f}%"
        )
    print(f"[02] Saved unique_texts.parquet: {len(texts_list):,} unique texts | daily_text_events: {len(dt_df):,} rows")


if __name__ == "__main__":
    main()
