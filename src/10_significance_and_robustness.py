"""
模块 10：显著性检验与稳健性审计（outputs/results/robustness_audit.json）
------------------------------------------------------------------------
回答“这些提升是不是真的”这一类问题，全部基于 04 / 05 落盘的逐样本测试集预测：
  A. 热度计数泄露审计：退出时刻快照的点赞/完播/减少推荐计数是否包含本人本次行为；修正前后对比；
     并用与 04 完全相同的标准 LightGBM 在“原始（含泄露）计数”上重训，量化原结果被抬高的幅度
  B. 11 月重复曝光审计：逐日占比、正例占比、Top 1% 占比与用户集中度
  C. 按视频曝光量分桶的模型表现（低曝光桶曾是泄露最严重的区域）
  D. 测试期逐周稳定性
  E. “刚搜索后互动率下降”的用户内检验（辛普森悖论排查）
  F. 跨场景语义鸿沟的用户级 bootstrap 置信区间
  G. 主结果、模型阶梯与 12 组消融的用户级配对检验（Within-User AUC：配对 bootstrap + Wilcoxon；
     Global AUC / PR-AUC：用户整群 bootstrap）
用法：python src/10_significance_and_robustness.py [--skip-retrain]
"""

import json
import os
import sys
import time
from collections import defaultdict, deque
from datetime import date, datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from utils_eval import (
    BASE_DIR,
    INTERACT_POP_COLS,
    OUT_DATA,
    OUT_RES,
    OWN_ACTION_UNCORRECTABLE_COLS,
    POP_COLS,
    bootstrap_mean_ci,
    cluster_bootstrap_metric_diff,
    evaluate_predictions,
    get_feature_sets,
    in_post_event_window,
    load_full_dataframe,
    paired_within_user_test,
    per_user_auc,
    within_user_auc_ci,
)

PLAY_BUCKETS = [
    ("0（无统计）", 0, 0),
    ("1–50", 1, 50),
    ("51–200", 51, 200),
    ("201–1千", 201, 1_000),
    ("1千–1万", 1_001, 10_000),
    ("1万–10万", 10_001, 100_000),
    ("10万以上", 100_001, np.inf),
]


def counts_from_log(values) -> np.ndarray:
    return np.round(np.expm1(np.asarray(values, dtype=np.float64)))


def rate(mask_num, mask_den) -> float:
    d = int(mask_den.sum())
    return float((mask_num & mask_den).sum() / d) if d else float("nan")


# ---------------------------------------------------------------------------------------------
# A. 热度计数泄露
# ---------------------------------------------------------------------------------------------
def audit_counter_leakage(raw: pd.DataFrame, df: pd.DataFrame) -> dict:
    play = counts_from_log(raw["pop_log_play"].values)
    pairs = [
        ("like", "pop_log_like", "y_like"),
        ("complete_play", "pop_log_comp", "y_comp"),
        ("reduce_similar", "pop_log_reduce_sim", "y_dislike"),
    ]
    out = {"note": "P(计数≥1 | 本人做了该动作) 在各曝光量分桶都应与“没做”的样本接近；若前者恒为 100%，说明计数快照包含本人本次行为。"}
    by_bucket = {}
    for name, lo, hi in PLAY_BUCKETS:
        mb = (play >= lo) & (play <= hi)
        rec = {"n": int(mb.sum())}
        for short, col, lab in pairs:
            c = counts_from_log(raw[col].values)
            y = raw[lab].values == 1
            rec[f"{short}_p_cnt_ge1_if_action"] = rate(c >= 1, mb & y)
            rec[f"{short}_p_cnt_ge1_if_no_action"] = rate(c >= 1, mb & ~y)
            rec[f"{short}_n_action"] = int((mb & y).sum())
        by_bucket[name] = rec
    out["raw_by_play_bucket"] = by_bucket

    low = (play >= 1) & (play <= 200)
    like_raw = counts_from_log(raw["pop_log_like"].values)
    zero_like = low & (like_raw == 0)
    out["raw_low_exposure_like_cnt_zero"] = {
        "n_rows": int(zero_like.sum()),
        "n_liked": int((zero_like & (raw["y_like"].values == 1)).sum()),
        "meaning": "低曝光（1–200 次播放）且点赞计数为 0 的样本中，本人点赞的条数（若为 0，则“计数=0”等价于“本人没点赞”）",
    }
    liked = raw["y_like"].values == 1
    out["raw_liked_with_like_cnt_zero"] = {
        "n": int((liked & (like_raw == 0)).sum()),
        "share_with_play_cnt_zero": rate(play == 0, liked & (like_raw == 0)),
        "meaning": "“点赞视频中 30.83% 的 like_cnt=0”这一旧论据里，这些样本的播放计数是否同样为 0（即统计缺失，而非真实 0 赞）",
    }

    # 修正后（df 已扣除本人本次行为）
    play_c = counts_from_log(df["pop_log_play"].values)
    low_c = (play_c >= 1) & (play_c <= 200)
    corr = {}
    for short, col, lab in pairs:
        c = counts_from_log(df[col].values)
        y = df[lab].values == 1
        corr[short] = {
            "p_cnt_ge1_if_action": rate(c >= 1, low_c & y),
            "p_cnt_ge1_if_no_action": rate(c >= 1, low_c & ~y),
        }
    out["corrected_low_exposure_1_200"] = corr
    out["dropped_uncorrectable_columns"] = OWN_ACTION_UNCORRECTABLE_COLS
    return out


def build_raw_counter_features(df: pd.DataFrame, raw: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """复原修正前（含本人行为）的热度特征与 3 个热度交叉特征，用于量化泄露对结果的抬高。"""
    extra = ["split", "y_engage", "y_deep10", "y_rel_ratio", "duration", "rt_r10_log_pd_med", "rt_r10_eng_rate", "lg_vid_like_rate"]
    d = df[list(dict.fromkeys([c for c in feat_cols if c in df.columns] + extra))].copy()
    for c in POP_COLS + OWN_ACTION_UNCORRECTABLE_COLS:
        d[c] = raw[c].values
    dur = np.maximum(d["duration"].values.astype(np.float32), 1.0)
    exp_rel_med = np.clip(np.expm1(d["rt_r10_log_pd_med"].values.astype(np.float32)) / dur, 0.0, 2.0) / 2.0
    d["pop_comp_x_exp_rel_med"] = (d["pop_comp_rate"].values * exp_rel_med).astype(np.float32)
    d["pop_like_x_rt10_eng"] = (d["pop_like_rate"].values * d["rt_r10_eng_rate"].values).astype(np.float32)
    d["pop_like_vs_user_lg"] = (np.log1p(d["pop_like_rate"].values * 100.0) - np.log1p(d["lg_vid_like_rate"].values * 100.0)).astype(np.float32)
    return d


def fit_std_lgb(df_tr, df_te, cols):
    """与 04.fit_eval_lgb 完全相同的标准 LightGBM（train 内部随机 10% 早停）。"""
    base_kw = dict(n_estimators=450, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.8, reg_lambda=2.0, n_jobs=-1, verbosity=-1, force_col_wise=True, random_state=42)
    X = df_tr[cols].values.astype(np.float32)
    Xt = df_te[cols].values.astype(np.float32)

    def split(n):
        perm = np.random.RandomState(42).permutation(n)
        k = int(n * 0.10)
        return perm[k:], perm[:k]

    def fit(y, mask=None, reg=False):
        Xm, ym = (X, y) if mask is None else (X[mask], y[mask])
        a, b = split(len(Xm))
        m = lgb.LGBMRegressor(objective="regression_l1", **base_kw) if reg else lgb.LGBMClassifier(**base_kw)
        m.fit(Xm[a], ym[a], eval_set=[(Xm[b], ym[b])], callbacks=[lgb.early_stopping(30, verbose=False)])
        return np.clip(m.predict(Xt), 0.0, 1.0) if reg else m.predict_proba(Xt)[:, 1]

    pe = fit(df_tr["y_engage"].values)
    pdp = fit(df_tr["y_deep10"].values)
    yr = df_tr["y_rel_ratio"].values
    pr = fit(yr, mask=yr >= 0, reg=True)
    return pe, pdp, pr


# ---------------------------------------------------------------------------------------------
# B / C / D. 重复曝光、曝光量分桶、逐周稳定性
# ---------------------------------------------------------------------------------------------
def audit_repeat_exposure(df: pd.DataFrame, df_te: pd.DataFrame, p_hyb: np.ndarray) -> dict:
    rep = df["is_repeat_exposure"].values == 1
    dates = pd.to_datetime(df["date"])
    daily = pd.Series(rep).groupby(dates.dt.strftime("%Y-%m-%d").values).mean()
    monthly = pd.Series(rep).groupby(dates.dt.strftime("%Y-%m").values).mean()
    by_split = pd.Series(rep).groupby(df["split"].values).mean()

    r_te = df_te["is_repeat_exposure"].values == 1
    ye = df_te["y_engage"].values == 1
    k1 = max(1, len(df_te) // 100)
    top1 = np.zeros(len(df_te), dtype=bool)
    top1[np.argsort(-p_hyb)[:k1]] = True
    per_user = pd.Series(r_te).groupby(df_te["uid"].values).sum().sort_values(ascending=False)
    oct_daily = daily[[d for d in daily.index if d.startswith("2025-10")]]
    nov_daily = daily[[d for d in daily.index if d.startswith("2025-11")]]
    return {
        "definition": "当前视频文本与“上一条互动视频”或“最近 5 条正反馈视频”之一完全相同（BGE 余弦 ≥ 0.999）",
        "share_by_month": {k: float(v) for k, v in monthly.items()},
        "share_by_split": {k: float(v) for k, v in by_split.items()},
        "daily_share": {k: float(v) for k, v in daily.items()},
        "oct_daily_mean": float(oct_daily.mean()) if len(oct_daily) else float("nan"),
        "nov_daily_mean": float(nov_daily.mean()) if len(nov_daily) else float("nan"),
        "test_engage_rate_repeat": float(ye[r_te].mean()) if r_te.any() else float("nan"),
        "test_engage_rate_non_repeat": float(ye[~r_te].mean()),
        "test_share_of_positives_from_repeat": float((ye & r_te).sum() / max(ye.sum(), 1)),
        "test_share_of_hybrid_top1pct_from_repeat": float(r_te[top1].mean()),
        "test_n_users_with_repeat": int((per_user > 0).sum()),
        "test_top5_users_share_of_repeat": float(per_user.iloc[:5].sum() / max(per_user.sum(), 1)),
    }


def bucket_performance(df_te: pd.DataFrame, models: dict) -> dict:
    play = counts_from_log(df_te["pop_log_play"].values)
    ye = df_te["y_engage"].values
    out = {}
    for name, lo, hi in PLAY_BUCKETS:
        m = (play >= lo) & (play <= hi)
        if m.sum() < 200 or ye[m].sum() < 5:
            continue
        sub = df_te.loc[m].reset_index(drop=True)
        rec = {"n": int(m.sum()), "engage_rate": float(ye[m].mean()), "share_of_test_positives": float(ye[m].sum() / ye.sum())}
        for mk, (pe, pdp, pr) in models.items():
            ev = evaluate_predictions(sub, pe[m], pdp[m], pr[m])
            rec[mk] = {k: ev[k] for k in ("eng_global_auc", "eng_within_user_auc", "eng_within_users", "eng_pr_auc", "deep_within_user_auc")}
        out[name] = rec
    return out


def weekly_stability(df_te: pd.DataFrame, models: dict) -> dict:
    dates = pd.to_datetime(df_te["date"])
    weeks = [("11/03–11/09", "2025-11-03", "2025-11-09"), ("11/10–11/16", "2025-11-10", "2025-11-16"),
             ("11/17–11/23", "2025-11-17", "2025-11-23"), ("11/24–11/30", "2025-11-24", "2025-11-30")]
    out = {}
    for wname, a, b in weeks:
        m = ((dates >= a) & (dates <= b)).values
        sub = df_te.loc[m].reset_index(drop=True)
        rec = {"n": int(m.sum()), "repeat_share": float(sub["is_repeat_exposure"].mean())}
        for mk, (pe, pdp, pr) in models.items():
            ev = evaluate_predictions(sub, pe[m], pdp[m], pr[m])
            rec[mk] = {k: ev[k] for k in ("eng_global_auc", "eng_within_user_auc", "eng_pr_auc", "deep_within_user_auc", "rel_nmae")}
        out[wname] = rec
    return out


# ---------------------------------------------------------------------------------------------
# E. 刚搜索后的互动率 / 深看率：池化 vs 用户内 + 敏感性矩阵 + 逐用户分布
# ---------------------------------------------------------------------------------------------
def _user_diff_stats(diffs: np.ndarray) -> dict:
    if len(diffs) == 0:
        return {}
    return {
        "share_higher": float((diffs > 0).mean()),
        "share_lower": float((diffs < 0).mean()),
        "share_equal": float((diffs == 0).mean()),
        "min": float(np.min(diffs)),
        "q25": float(np.percentile(diffs, 25)),
        "median": float(np.median(diffs)),
        "q75": float(np.percentile(diffs, 75)),
        "max": float(np.max(diffs)),
        "std": float(np.std(diffs)),
    }


def search_effect(df: pd.DataFrame, max_videos: int = 10, min_rows: int = 20) -> dict:
    after = in_post_event_window(df["rt_x_steps_since_search"].values, max_videos)
    out = {"definition": f"刚搜索后前 {max_videos} 条视频（steps < {max_videos}）vs 其余视频（全部 train/val/test 样本，按用户分层）"}
    valid_tables = {}
    for lab, col in (("engage", "y_engage"), ("deep10", "y_deep10")):
        y = df[col].values.astype(np.float64)
        pooled_a, pooled_b = float(y[after].mean()), float(y[~after].mean())
        tmp = pd.DataFrame({"uid": df["uid"].values, "after": after, "y": y})
        g = tmp.groupby(["uid", "after"])["y"].agg(["mean", "size"]).unstack("after").dropna()
        g = g[(g[("size", True)] >= min_rows) & (g[("size", False)] >= min_rows)]
        valid_tables[lab] = g
        diffs = (g[("mean", True)] - g[("mean", False)]).values
        m, lo, hi = bootstrap_mean_ci(diffs, n_boot=2000, seed=11)
        out[lab] = {
            "pooled_rate_after_search": pooled_a,
            "pooled_rate_other": pooled_b,
            "pooled_ratio": pooled_a / max(pooled_b, 1e-12),
            "n_rows_after_search": int(after.sum()),
            "within_user_mean_diff": m,
            "within_user_diff_ci": [lo, hi],
            "n_users": int(len(diffs)),
            "share_users_lower_after_search": float((diffs < 0).mean()) if len(diffs) else float("nan"),
            "per_user_distribution": _user_diff_stats(diffs),
        }
    tmp = pd.DataFrame({"uid": df["uid"].values, "after": after, "y": df["y_engage"].values.astype(np.float64)})
    g = tmp.groupby(["uid", "after"])["y"].agg(["mean", "size"]).unstack("after")
    g = g[g[("size", True)].fillna(0) > 0].dropna()
    out["engage"]["composition_expected_rate_after_search"] = float(
        (g[("size", True)] * g[("mean", False)]).sum() / g[("size", True)].sum()
    )
    top10 = g[("size", True)].sort_values(ascending=False).index[:10]
    out["engage"]["top10_users_share_of_after_search_rows"] = float(g.loc[top10, ("size", True)].sum() / g[("size", True)].sum())

    # 固定同一批严格前 10 条有效用户，对照前 10 条 vs 前 11 条（排查窗口改变 vs 用户集合改变的混淆）
    after_11 = in_post_event_window(df["rt_x_steps_since_search"].values, max_videos + 1)
    fixed_users = sorted(valid_tables["engage"].index)
    fixed_cmp = {"n_users": len(fixed_users)}
    for lab, col in (("engage", "y_engage"), ("deep10", "y_deep10")):
        y = df[col].values.astype(np.float64)
        g10 = valid_tables[lab].loc[fixed_users]
        d10 = (g10[("mean", True)] - g10[("mean", False)]).values
        tmp11 = pd.DataFrame({"uid": df["uid"].values, "after": after_11, "y": y})
        g11 = tmp11.groupby(["uid", "after"])["y"].mean().unstack("after").loc[fixed_users]
        d11 = (g11[True] - g11[False]).values
        m10, lo10, hi10 = bootstrap_mean_ci(d10, n_boot=2000, seed=11)
        m11, lo11, hi11 = bootstrap_mean_ci(d11, n_boot=2000, seed=11)
        md, lod, hid = bootstrap_mean_ci(d11 - d10, n_boot=2000, seed=12)
        fixed_cmp[lab] = {
            "w10_diff": m10, "w10_ci": [lo10, hi10],
            "w11_diff": m11, "w11_ci": [lo11, hi11],
            "w11_minus_w10_diff": md, "w11_minus_w10_ci": [lod, hid],
        }
    out["fixed_users_10_vs_11"] = fixed_cmp

    # 窗口长度 × 最低样本门槛敏感性矩阵（共 12 组 × 2 任务 = 24 项未校正探索性检验）
    sens_rows = []
    for mr in (10, 20, 30):
        for W in (5, 10, 15, 20):
            aft = in_post_event_window(df["rt_x_steps_since_search"].values, W)
            row = {"min_rows": mr, "window_videos": W}
            for lab, col in (("engage", "y_engage"), ("deep10", "y_deep10")):
                y = df[col].values.astype(np.float64)
                t_df = pd.DataFrame({"uid": df["uid"].values, "after": aft, "y": y})
                gw = t_df.groupby(["uid", "after"])["y"].agg(["mean", "size"]).unstack("after").dropna()
                gw = gw[(gw[("size", True)] >= mr) & (gw[("size", False)] >= mr)]
                dw = (gw[("mean", True)] - gw[("mean", False)]).values
                mw, low, hiw = bootstrap_mean_ci(dw, n_boot=2000, seed=11)
                row["n_users"] = int(len(dw))
                row[lab] = {"diff": mw, "ci": [low, hiw], "significant_95": bool(low > 0 or hiw < 0)}
            sens_rows.append(row)
    out["sensitivity_matrix_note"] = "共 12 组窗口/门槛 × 2 任务 = 24 次探索性检验（未作多重比较校正），展示结果对分析设定的敏感性。"
    out["sensitivity_matrix"] = sens_rows
    return out


# ---------------------------------------------------------------------------------------------
# F. 语义鸿沟置信区间（自然可用样本 + 严格共同有效样本）
# ---------------------------------------------------------------------------------------------
def semantic_gap_ci(df_te: pd.DataFrame) -> dict:
    specs = [("sem_sim_sh_comb", "sem_has_sh_comb", "短期综合视频语义 (近3天)"),
             ("sem_sim_lg_eng", "sem_has_lg_eng", "长期互动视频语义 (前25天)"),
             ("sem_sim_lg_comb", "sem_has_lg_comb", "长期综合视频语义 (前25天)"),
             ("sem_sim_cross", "sem_has_cross", "跨场景文本语义 (搜索+商城)")]
    has_txt = df_te["text_id"].values > 0
    out, per_user = {}, {}
    for col, hcol, label in specs:
        m = has_txt & (df_te[hcol].values > 0.5)
        rec = {"label": label, "n_rows": int(m.sum())}
        for lab, ycol in (("engage", "y_engage"), ("deep10", "y_deep10")):
            pu = per_user_auc(df_te.loc[m, "uid"].values, df_te.loc[m, ycol].values, df_te.loc[m, col].values, min_rows=15)
            per_user[(col, lab)] = {u: a for u, (a, _) in pu.items()}
            mean, lo, hi = bootstrap_mean_ci(np.array([a for a, _ in pu.values()]), n_boot=2000, seed=5)
            rec[lab] = {"within_user_auc": mean, "ci": [lo, hi], "n_users": len(pu), "ci_excludes_0.5": bool(lo > 0.5 or hi < 0.5)}
        out[col] = rec
    diffs = {}
    for lab in ("engage", "deep10"):
        a, b = per_user[("sem_sim_cross", lab)], per_user[("sem_sim_sh_comb", lab)]
        users = sorted(set(a) & set(b))
        d = np.array([a[u] - b[u] for u in users])
        mean, lo, hi = bootstrap_mean_ci(d, n_boot=2000, seed=6)
        diffs[f"cross_minus_short_{lab}"] = {"diff": mean, "ci": [lo, hi], "n_users": len(users)}
    out["paired_differences"] = diffs

    # 共同有效曝光样本：完全相同的候选视频与用户集合上比较 sem_sim_cross vs sem_sim_sh_comb
    m_common = has_txt & (df_te["sem_has_cross"].values > 0.5) & (df_te["sem_has_sh_comb"].values > 0.5)
    common = {"n_common_rows": int(m_common.sum()), "note": "仅保留同时具备视频文本、近 3 天语义与跨场景语义的共同曝光样本（每用户 ≥15 条）。"}
    for lab, ycol in (("engage", "y_engage"), ("deep10", "y_deep10")):
        pu_c = per_user_auc(df_te.loc[m_common, "uid"].values, df_te.loc[m_common, ycol].values, df_te.loc[m_common, "sem_sim_cross"].values, min_rows=15)
        pu_s = per_user_auc(df_te.loc[m_common, "uid"].values, df_te.loc[m_common, ycol].values, df_te.loc[m_common, "sem_sim_sh_comb"].values, min_rows=15)
        users = sorted(set(pu_c) & set(pu_s))
        vc = np.array([pu_c[u][0] for u in users])
        vs = np.array([pu_s[u][0] for u in users])
        mc, loc, hic = bootstrap_mean_ci(vc, n_boot=2000, seed=5)
        ms, los, his = bootstrap_mean_ci(vs, n_boot=2000, seed=5)
        md, lod, hid = bootstrap_mean_ci(vc - vs, n_boot=2000, seed=6)
        common[lab] = {
            "n_users": len(users),
            "cross": {"within_user_auc": mc, "ci": [loc, hic], "ci_excludes_0.5": bool(loc > 0.5 or hic < 0.5)},
            "short": {"within_user_auc": ms, "ci": [los, his], "ci_excludes_0.5": bool(los > 0.5 or his < 0.5)},
            "diff_cross_minus_short": md,
            "diff_ci": [lod, hid],
            "significant_95": bool(lod > 0 or hid < 0),
        }
    out["common_sample_paired"] = common
    return out


# ---------------------------------------------------------------------------------------------
# H. 近期滚动序列实际时间跨度 & 大模型 600 条切片 5 类互动敏感性
# ---------------------------------------------------------------------------------------------
def audit_rolling_sequence_timespan(df: pd.DataFrame) -> dict:
    raw_dir = BASE_DIR / "raw_user_data" / "zh"
    g1 = np.expm1(df["rt_log_prev_inter_gap"].values.astype(np.float64))
    out = {
        "rt_log_prev_inter_gap_sec": {
            "n": int(len(g1)),
            "median_sec": float(np.median(g1)),
            "p75_sec": float(np.percentile(g1, 75)),
            "p90_sec": float(np.percentile(g1, 90)),
            "share_gt_30m": float((g1 > 1800.0).mean()),
        }
    }
    if not raw_dir.exists():
        out["raw_user_data_available"] = False
        return out

    files = sorted(raw_dir.glob("*.json"))
    all_hist_12, all_look_12, all_xday_12 = [], [], 0
    all_hist_25, all_look_25, all_xday_25 = [], [], 0
    samp_hist_12, samp_look_12, samp_xday_12 = [], [], 0
    samp_hist_25, samp_look_25, samp_xday_25 = [], [], 0
    start_date = date(2025, 9, 1)

    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            u = json.load(f)
        uid = next(iter(u))
        vids = []
        for i, e in enumerate(u[uid].get("action_history", [])):
            if e.get("type") != "视频浏览":
                continue
            ts = e.get("timestamp", "")
            if not ts or len(ts) < 19:
                continue
            dstr = ts[:10]
            if not ("2025-09-01" <= dstr <= "2025-11-30"):
                continue
            try:
                ep = datetime.strptime(ts[:19], "%Y-%m-%d %H:%M:%S").timestamp()
            except Exception:
                continue
            vids.append((ep, i, dstr))
        vids.sort(key=lambda x: (x[0], x[1]))
        q_ep, q_day = deque(maxlen=25), deque(maxlen=25)
        vid_seq = 0
        for ep, _, dstr in vids:
            di = (date.fromisoformat(dstr) - start_date).days
            if di >= 14:
                stride = 2 if di <= 55 else 8
                is_samp = (vid_seq % stride == 0)
                vid_seq += 1
                if len(q_ep) >= 12:
                    h12 = (q_ep[-1] - q_ep[-12]) / 60.0
                    l12 = (ep - q_ep[-12]) / 60.0
                    xd12 = int(q_day[-12] != dstr)
                    all_hist_12.append(h12)
                    all_look_12.append(l12)
                    all_xday_12 += xd12
                    if is_samp:
                        samp_hist_12.append(h12)
                        samp_look_12.append(l12)
                        samp_xday_12 += xd12
                if len(q_ep) >= 25:
                    h25 = (q_ep[-1] - q_ep[0]) / 60.0
                    l25 = (ep - q_ep[0]) / 60.0
                    xd25 = int(q_day[0] != dstr)
                    all_hist_25.append(h25)
                    all_look_25.append(l25)
                    all_xday_25 += xd25
                    if is_samp:
                        samp_hist_25.append(h25)
                        samp_look_25.append(l25)
                        samp_xday_25 += xd25
            q_ep.append(ep)
            q_day.append(dstr)

    def _span_summary(hist_list, look_list, xd):
        ha = np.asarray(hist_list, dtype=np.float64)
        la = np.asarray(look_list, dtype=np.float64)
        n = len(ha)
        def _stats(arr):
            return {
                "median_min": float(np.median(arr)),
                "p75_min": float(np.percentile(arr, 75)),
                "p90_min": float(np.percentile(arr, 90)),
                "share_gt_30m": float((arr > 30.0).mean()),
                "share_gt_60m": float((arr > 60.0).mean()),
                "share_gt_24h": float((arr > 1440.0).mean()),
            }
        return {
            "n": int(n),
            "history_span": _stats(ha),
            "lookback_to_curr_exit": _stats(la),
            "cross_day_share": float(xd / max(n, 1)),
        }

    out["raw_user_data_available"] = True
    out["n_raw_files"] = len(files)
    out["definition"] = {
        "history_span": "输入历史序列自身覆盖的时间范围（q_ep[-1] - oldest_ep，分钟）",
        "lookback_to_curr_exit": "当前视频退出时刻距最早历史视频的时间距离（curr_exit_ep - oldest_ep，分钟）",
        "population_all": "预热期后（Sep 15–Nov 30）全部短视频曝光",
        "population_sampled": "按 02_build_dataset.py 抽样规则（train stride=2, val/test stride=8）进入建模表的样本",
    }
    out["all_post_warmup_videos"] = {
        "last_12_seq": _span_summary(all_hist_12, all_look_12, all_xday_12),
        "last_25_buf": _span_summary(all_hist_25, all_look_25, all_xday_25),
    }
    out["sampled_modeling_videos"] = {
        "last_12_seq": _span_summary(samp_hist_12, samp_look_12, samp_xday_12),
        "last_25_buf": _span_summary(samp_hist_25, samp_look_25, samp_xday_25),
    }
    return out


def audit_llm_slice_5act(df_te: pd.DataFrame) -> dict:
    raw_dir = BASE_DIR / "raw_user_data" / "zh"
    sl_path = OUT_RES / "llm_benchmark_slice_600.parquet"
    if not raw_dir.exists() or not sl_path.exists():
        return {"available": False}

    sl = pd.read_parquet(sl_path)
    lp = pd.read_parquet(OUT_RES / "llm_benchmark_preds.parquet")
    cp = pd.read_parquet(OUT_RES / "cloud_llm_preds.parquet")
    mm = pd.read_parquet(OUT_RES / "mmoe_test_preds_and_gates.parquet")
    s_idx = sl["te_row_idx"].values.astype(np.int64)
    assert np.array_equal(df_te.iloc[s_idx]["uid"].values, sl["uid"].values), "Slice uid mismatch vs df_te"
    assert np.array_equal(df_te.iloc[s_idx]["y_engage"].values, sl["y_engage"].values), "Slice y_engage mismatch vs df_te"
    if "te_row_idx" in lp.columns:
        assert np.array_equal(lp["te_row_idx"].values.astype(np.int64), s_idx), "local preds te_row_idx mismatch"
    if "te_row_idx" in cp.columns:
        assert np.array_equal(cp["te_row_idx"].values.astype(np.int64), s_idx), "cloud preds te_row_idx mismatch"

    start_date = date(2025, 9, 1)
    other5 = {"like", "comment", "share", "follow", "collect"}
    te_y5 = df_te["y_engage"].values.copy()
    te_dl = np.zeros(len(df_te), dtype=np.int32)
    for uid in sorted(sl["uid"].unique()):
        with open(raw_dir / f"{uid}.json", "r", encoding="utf-8") as f:
            u = json.load(f)
        vid_seq = 0
        rows = []
        for ev in u[uid].get("action_history", []):
            if ev.get("type") != "视频浏览":
                continue
            ts = ev.get("timestamp", "")
            if not ts or len(ts) < 10:
                continue
            dstr = ts[:10]
            if not ("2025-09-01" <= dstr <= "2025-11-30"):
                continue
            di = (date.fromisoformat(dstr) - start_date).days
            if di < 14:
                continue
            split_name = "train" if di <= 55 else ("val" if di <= 62 else "test")
            stride = 2 if split_name == "train" else 8
            if vid_seq % stride == 0 and split_name == "test":
                acts = ev.get("action") or []
                aset = set(a.get("type") for a in acts if isinstance(a, dict) and a.get("type"))
                has_o5 = int(bool(aset & other5))
                has_dl = int("download" in aset)
                rows.append((di, int(has_o5 or has_dl), has_o5, has_dl))
            vid_seq += 1
        idx = np.where(df_te["uid"].values == uid)[0]
        assert len(idx) == len(rows), f"Row count mismatch for {uid}"
        assert (df_te.loc[idx, "day_idx"].values == np.array([r[0] for r in rows])).all()
        assert (df_te.loc[idx, "y_engage"].values == np.array([r[1] for r in rows])).all()
        te_y5[idx] = np.array([r[2] for r in rows], dtype=np.int32)
        te_dl[idx] = np.array([r[3] for r in rows], dtype=np.int32)

    y6 = sl["y_engage"].values.astype(np.int32)
    y5 = te_y5[s_idx].astype(np.int32)
    dl_only = (y6 == 1) & (y5 == 0)
    uids = sl["uid"].values
    preds = {
        "hybrid_50_50": mm["p_eng_hybrid"].values[s_idx].astype(np.float64),
        "local_short": lp["llm_short_eng_prob"].values.astype(np.float64),
        "local_full": lp["llm_full_eng_prob"].values.astype(np.float64),
        "cloud_deepseek_short": cp["cloud_deepseek_short_eng_prob"].values.astype(np.float64),
        "cloud_deepseek_full": cp["cloud_deepseek_full_eng_prob"].values.astype(np.float64),
    }

    def _eval_slice(mask, yy):
        res = {"n": int(mask.sum()), "n_pos": int(yy[mask].sum()), "models": {}}
        for mk, pv in preds.items():
            pu = per_user_auc(uids[mask], yy[mask], pv[mask])
            wu_m, wu_lo, wu_hi = bootstrap_mean_ci(np.array([v[0] for v in pu.values()]), n_boot=2000, seed=7)
            res["models"][mk] = {
                "eng_global_auc": float(roc_auc_score(yy[mask], pv[mask])),
                "eng_pr_auc": float(average_precision_score(yy[mask], pv[mask])),
                "eng_within_user_auc": wu_m,
                "eng_within_user_auc_ci": [wu_lo, wu_hi],
                "eng_within_users": int(len(pu)),
            }
        return res

    keep_all = np.ones(len(sl), dtype=bool)
    drop_dl = ~dl_only
    return {
        "available": True,
        "n_slice": int(len(sl)),
        "n_pos_6act": int(y6.sum()),
        "n_pos_5act": int(y5.sum()),
        "any_download_count": int(te_dl[s_idx].sum()),
        "download_only_count": int(dl_only.sum()),
        "download_only_by_uid": {str(k): int(v) for k, v in sl.loc[dl_only, "uid"].value_counts().to_dict().items()},
        "orig_6act_600": _eval_slice(keep_all, y6),
        "relabel_5act_600": _eval_slice(keep_all, y5),
        "drop_dl_only_598": _eval_slice(drop_dl, y5),
    }


# ---------------------------------------------------------------------------------------------
# G. 配对显著性
# ---------------------------------------------------------------------------------------------
def nmae_diff_cluster(uids, y, p_a, p_b, n_boot=1000, seed=0) -> dict:
    valid = y >= 0
    uids, y, p_a, p_b = uids[valid], y[valid], p_a[valid], p_b[valid]
    err = pd.DataFrame({"u": uids, "ea": np.abs(y - p_a), "eb": np.abs(y - p_b)}).groupby("u").agg(["sum", "count"])
    sa, sb, cnt = err[("ea", "sum")].values, err[("eb", "sum")].values, err[("ea", "count")].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cnt), size=(n_boot, len(cnt)))
    boot = (sa[idx].sum(1) - sb[idx].sum(1)) / cnt[idx].sum(1)
    point = float((sa.sum() - sb.sum()) / cnt.sum())
    lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    return {"diff": point, "ci_low": lo, "ci_high": hi, "n_boot": n_boot, "significant_95": bool(lo > 0 or hi < 0)}


def compare(df_te, a, b, full: bool = True, n_boot: int = 1000) -> dict:
    """a、b 为 (p_eng, p_deep, p_rel)；差值 = a − b（NMAE 越低越好，负值表示 a 更好）。"""
    u = df_te["uid"].values
    ye, yd, yr = df_te["y_engage"].values, df_te["y_deep10"].values, df_te["y_rel_ratio"].values
    keep = df_te["is_repeat_exposure"].values == 0
    res = {
        "eng_within_user_auc": paired_within_user_test(u, ye, a[0], b[0]),
        "deep_within_user_auc": paired_within_user_test(u, yd, a[1], b[1]),
        "eng_within_user_auc_norepeat": paired_within_user_test(u[keep], ye[keep], a[0][keep], b[0][keep]),
    }
    if full:
        res["eng_global_auc"] = cluster_bootstrap_metric_diff(u, ye, a[0], b[0], "roc_auc", n_boot=n_boot, seed=1)
        res["eng_pr_auc"] = cluster_bootstrap_metric_diff(u, ye, a[0], b[0], "pr_auc", n_boot=n_boot, seed=2)
        res["rel_nmae"] = nmae_diff_cluster(u, yr, a[2], b[2], n_boot=n_boot, seed=3)
    return res


def fmt_cmp(name, r) -> str:
    e = r["eng_within_user_auc"]
    s = f"  {name:44s} | ΔEngWU={e['diff']:+.4f} [{e['ci_low']:+.4f},{e['ci_high']:+.4f}] p={e['wilcoxon_p']:.3f} win={e['share_users_a_better']*100:.0f}%"
    if "eng_global_auc" in r:
        g = r["eng_global_auc"]
        s += f" | ΔGlobal={g['diff']:+.4f} [{g['ci_low']:+.4f},{g['ci_high']:+.4f}]"
    d = r["deep_within_user_auc"]
    s += f" | ΔDeepWU={d['diff']:+.4f} [{d['ci_low']:+.4f},{d['ci_high']:+.4f}]"
    return s


def compute_refit_comparison(df_te: pd.DataFrame, P: dict, n_boot: int = 1000) -> tuple[dict, dict]:
    """正式 train+val 重训模型五向对比指标与用户级配对显著性检验。"""
    refit_keys = ["gbdt_full", "mlp_gru_refit", "mmoe_refit", "hybrid_mlp_gru", "hybrid"]
    metrics = {}
    for mk in refit_keys:
        ev = evaluate_predictions(df_te, *P[mk])
        metrics[mk] = {
            k: ev.get(k) for k in ("eng_global_auc", "eng_pr_auc", "eng_within_user_auc", "eng_within_user_auc_norepeat",
                                   "deep_global_auc", "deep_within_user_auc", "rel_nmae")
        }
    pairs = [
        ("hybrid_mlp_gru_vs_gbdt_full", "hybrid_mlp_gru", "gbdt_full"),
        ("hybrid_mlp_gru_vs_mlp_gru_refit", "hybrid_mlp_gru", "mlp_gru_refit"),
        ("hybrid_mlp_gru_vs_hybrid_mmoe", "hybrid_mlp_gru", "hybrid"),
        ("mlp_gru_refit_vs_mmoe_refit", "mlp_gru_refit", "mmoe_refit"),
        ("mlp_gru_refit_vs_gbdt_full", "mlp_gru_refit", "gbdt_full"),
        ("hybrid_mlp_gru_vs_heuristic_realtime", "hybrid_mlp_gru", "heuristic_realtime_r10"),
    ]
    sig_refit = {}
    for idx, (name, a, b) in enumerate(pairs, 1):
        tp0 = time.time()
        sig_refit[name] = compare(df_te, P[a], P[b], full=True, n_boot=n_boot)
        print(f"  [refit_cmp {idx}/{len(pairs)}] ({time.time()-tp0:.1f}s) " + fmt_cmp(name, sig_refit[name]), flush=True)
    return metrics, sig_refit


def main():
    t0 = time.time()
    skip_retrain = "--skip-retrain" in sys.argv
    df, prof_cols = load_full_dataframe()
    fsets = get_feature_sets(prof_cols)
    raw = pd.read_parquet(OUT_DATA / "dataset_tabular.parquet", columns=["y_like", "y_comp", "y_dislike"] + POP_COLS + OWN_ACTION_UNCORRECTABLE_COLS)
    assert len(raw) == len(df)
    df_te = df[df["split"] == "test"].reset_index(drop=True)
    out = {}

    # ---- 预测载入 ----
    gb = np.load(OUT_RES / "gbdt_test_preds.npz")
    mm = pd.read_parquet(OUT_RES / "mmoe_test_preds_and_gates.parquet")
    abl = np.load(OUT_RES / "ablation_test_preds.npz")
    lad = np.load(OUT_RES / "mmoe_ladder_test_preds.npz")
    mres = json.loads((OUT_RES / "mmoe_results.json").read_text(encoding="utf-8"))
    assert len(mm) == len(df_te) == len(gb["p_eng"])

    def trip(npz, key):
        return tuple(np.asarray(npz[f"{key}__{t}"], dtype=np.float64) for t in ("eng", "deep", "rel"))

    P = {
        "hybrid": (mm["p_eng_hybrid"].values.astype(np.float64), mm["p_deep_hybrid"].values.astype(np.float64), mm["p_rel_hybrid"].values.astype(np.float64)),
        "gbdt_full": (gb["p_eng"].astype(np.float64), gb["p_deep"].astype(np.float64), gb["p_rel"].astype(np.float64)),
        "mmoe_refit": (mm["p_eng_mmoe"].values.astype(np.float64), mm["p_deep_mmoe"].values.astype(np.float64), mm["p_rel_mmoe"].values.astype(np.float64)),
        "gbdt_std": trip(abl, "abl_full_all"),
        "gbdt_tuned_tronly": trip(abl, "gbdt_tuned_tronly"),
        "linear_full": trip(abl, "linear_full"),
        "heuristic_realtime_r10": (df_te["rt_r10_eng_rate"].values.astype(np.float64), df_te["rt_r10_deep10_rate"].values.astype(np.float64),
                                   df_te["exp_rel_r10_med"].values.astype(np.float64)),
        "soft_gated_mmoe_tronly": trip(lad, "soft_gated_mmoe"),
        "fixed_blend_tronly": trip(lad, "fixed_blend_dual_expert"),
        "single_mlp_tronly": trip(lad, "single_mlp"),
    }
    has_mlp_gru = "single_mlp_gru_attn__eng" in lad.files
    if "--require-four-stage" in sys.argv:
        required = {f"single_mlp_gru_attn__{t}" for t in ("eng", "deep", "rel")}
        missing = required - set(lad.files)
        if missing:
            raise RuntimeError(f"Missing four-stage model predictions in mmoe_ladder_test_preds.npz: {sorted(missing)}")
    if has_mlp_gru:
        P["single_mlp_gru_attn_tronly"] = trip(lad, "single_mlp_gru_attn")
    refit_b_path = OUT_RES / "single_mlp_gru_attn_refit_preds.npz"
    has_mlp_gru_refit = refit_b_path.exists()
    if "--require-mlp-gru-refit" in sys.argv and not has_mlp_gru_refit:
        raise RuntimeError(f"Missing formal refit predictions: {refit_b_path}")
    if has_mlp_gru_refit:
        with np.load(refit_b_path) as zb:
            req_b = {"p_eng_nn", "p_deep_nn", "p_rel_nn", "p_eng_hybrid", "p_deep_hybrid", "p_rel_hybrid"}
            missing_b = req_b - set(zb.files)
            if missing_b:
                raise RuntimeError(f"Missing keys in {refit_b_path}: {sorted(missing_b)}")
            for key in sorted(req_b):
                arr = zb[key]
                assert arr.shape == (len(df_te),), f"Shape mismatch for {key}: {arr.shape} vs {(len(df_te),)}"
                assert np.isfinite(arr).all(), f"Non-finite values in {key}"
                assert ((arr >= 0.0) & (arr <= 1.0)).all(), f"Out-of-range [0,1] values in {key}"
            P["mlp_gru_refit"] = tuple(zb[f"p_{t}_nn"].astype(np.float64) for t in ("eng", "deep", "rel"))
            P["hybrid_mlp_gru"] = tuple(zb[f"p_{t}_hybrid"].astype(np.float64) for t in ("eng", "deep", "rel"))
            for i in range(3):
                assert np.allclose(P["hybrid_mlp_gru"][i], 0.5 * (P["gbdt_full"][i] + P["mlp_gru_refit"][i]), atol=1e-5), (
                    f"hybrid_mlp_gru[{i}] does not match 50/50 average of gbdt_full and mlp_gru_refit"
                )

    if "--only-refit-comparison" in sys.argv:
        if not has_mlp_gru_refit:
            raise RuntimeError(f"Missing formal refit predictions: {refit_b_path}")
        audit_path = OUT_RES / "robustness_audit.json"
        existing_audit = json.loads(audit_path.read_text(encoding="utf-8"))
        print("[10] Running incremental --only-refit-comparison (n_boot=1000 cluster / 2000 user)...", flush=True)
        refit_metrics, sig_refit = compute_refit_comparison(df_te, P, n_boot=1000)
        existing_audit["refit_comparison_metrics"] = refit_metrics
        existing_audit.setdefault("significance", {})["main_refit_comparison"] = sig_refit
        tmp_audit = OUT_RES / "robustness_audit.tmp.json"
        with open(tmp_audit, "w", encoding="utf-8") as f:
            json.dump(existing_audit, f, ensure_ascii=False, indent=2)
        os.replace(tmp_audit, audit_path)
        print(f"[10] Merged main_refit_comparison into robustness_audit.json | Elapsed: {time.time() - t0:.1f}s")
        return
    # 严格同协议 train-only 50/50 简单融合基线（均搭配同一 gbdt_tuned_tronly）
    nn_ladder_keys = [("single_mlp_tronly", "blend_mlp_tronly")]
    if has_mlp_gru:
        nn_ladder_keys.append(("single_mlp_gru_attn_tronly", "blend_mlp_gru_tronly"))
    nn_ladder_keys.extend([
        ("fixed_blend_tronly", "blend_fixed_tronly"),
        ("soft_gated_mmoe_tronly", "blend_mmoe_tronly"),
    ])
    for nn_k, bl_k in nn_ladder_keys:
        P[bl_k] = tuple(0.5 * (P["gbdt_tuned_tronly"][i] + P[nn_k][i]) for i in range(3))

    bw = mres["blend_weights_val_tuned"]
    P["hybrid_valtuned"] = tuple(
        bw[f"w_gbdt_{t}"] * P["gbdt_full"][i] + (1.0 - bw[f"w_gbdt_{t}"]) * P["mmoe_refit"][i] for i, t in enumerate(("eng", "deep", "rel"))
    )

    # ---- A. 计数泄露 ----
    print("[10] A. Counter leakage audit...", flush=True)
    out["counter_leakage"] = audit_counter_leakage(raw, df)
    lk = out["counter_leakage"]
    b = lk["raw_by_play_bucket"]["1–50"]
    print(f"     raw 1–50 plays: P(like≥1|liked)={b['like_p_cnt_ge1_if_action']:.3f} vs {b['like_p_cnt_ge1_if_no_action']:.3f} | "
          f"corrected 1–200: {lk['corrected_low_exposure_1_200']['like']['p_cnt_ge1_if_action']:.3f} vs "
          f"{lk['corrected_low_exposure_1_200']['like']['p_cnt_ge1_if_no_action']:.3f}", flush=True)
    prev_audit_path = OUT_RES / "robustness_audit.json"
    if skip_retrain and prev_audit_path.exists():
        prev_audit = json.loads(prev_audit_path.read_text(encoding="utf-8"))
        if "retrain_standard_lgbm" in prev_audit.get("counter_leakage", {}):
            lk["retrain_standard_lgbm"] = prev_audit["counter_leakage"]["retrain_standard_lgbm"]
    if not skip_retrain:
        print("[10]    Retraining standard LightGBM on the ORIGINAL (leaky) counters for comparison...", flush=True)
        cols_raw = fsets["full_all"] + OWN_ACTION_UNCORRECTABLE_COLS
        d_raw = build_raw_counter_features(df, raw, cols_raw)
        tr_raw = d_raw[d_raw["split"] == "train"].reset_index(drop=True)
        te_raw = d_raw[d_raw["split"] == "test"].reset_index(drop=True)
        p_raw = fit_std_lgb(tr_raw, te_raw, cols_raw)
        del d_raw, tr_raw, te_raw
        m_raw = evaluate_predictions(df_te, *p_raw)
        m_cor = evaluate_predictions(df_te, *P["gbdt_std"])
        keys = ["eng_global_auc", "eng_within_user_auc", "eng_pr_auc", "eng_within_user_auc_norepeat", "deep_within_user_auc", "rel_nmae"]
        lk["retrain_standard_lgbm"] = {
            "original_leaky_counters": {"n_features": len(cols_raw), **{k: m_raw[k] for k in keys}},
            "corrected_counters": {"n_features": len(fsets["full_all"]), **{k: m_cor[k] for k in keys}},
            "paired_corrected_minus_leaky": compare(df_te, P["gbdt_std"], p_raw, full=True),
        }
        print(f"     standard LGBM engage WU: leaky={m_raw['eng_within_user_auc']:.4f} → corrected={m_cor['eng_within_user_auc']:.4f} | "
              f"Global {m_raw['eng_global_auc']:.4f} → {m_cor['eng_global_auc']:.4f}", flush=True)

    # ---- B/C/D ----
    print("[10] B/C/D. Repeat exposure, exposure buckets, weekly stability...", flush=True)
    out["repeat_exposure"] = audit_repeat_exposure(df, df_te, P["hybrid"][0])
    # 常数基线：对所有测试样本都预测训练集相对时长中位数（L1 最优常数）
    yr_tr = df.loc[df["split"] == "train", "y_rel_ratio"].values
    med_tr = float(np.median(yr_tr[yr_tr >= 0]))
    yr_te = df_te["y_rel_ratio"].values
    v_te = yr_te >= 0
    out["constant_baselines"] = {
        "rel_train_median": med_tr,
        "rel_nmae_const_train_median": float(np.mean(np.abs(yr_te[v_te] - med_tr))),
        "engage_train_rate": float(df.loc[df["split"] == "train", "y_engage"].mean()),
        "deep10_train_rate": float(df.loc[df["split"] == "train", "y_deep10"].mean()),
    }
    main_models = {k: P[k] for k in ("hybrid", "gbdt_full", "mmoe_refit")}
    out["exposure_bucket_performance"] = bucket_performance(df_te, main_models)
    out["weekly_stability"] = weekly_stability(df_te, main_models)

    # ---- E/F/H ----
    print("[10] E/F/H. Search effect, semantic gap CIs, sequence timespan, LLM 5-act audit...", flush=True)
    out["search_effect"] = search_effect(df, max_videos=10, min_rows=20)
    se = out["search_effect"]["engage"]
    print(f"     search (strict <10): pooled ratio={se['pooled_ratio']:.3f} | within-user diff={se['within_user_mean_diff']*100:+.2f}pp "
          f"[{se['within_user_diff_ci'][0]*100:+.2f},{se['within_user_diff_ci'][1]*100:+.2f}] over {se['n_users']} users", flush=True)
    out["semantic_gap_ci"] = semantic_gap_ci(df_te)
    out["rolling_sequence_timespan"] = audit_rolling_sequence_timespan(df)
    out["llm_slice_5act_sensitivity"] = audit_llm_slice_5act(df_te)

    # ---- G. 显著性 ----
    print("[10] G. Paired significance tests (n_boot=1000 cluster / 2000 user)...", flush=True)
    sig = {"model_ci": {}, "main": {}, "ladder_train_only": {}, "unified_blend_train_only": {}, "ablations_vs_full": {}}
    for k in ("hybrid", "gbdt_full", "mmoe_refit", "gbdt_std", "heuristic_realtime_r10"):
        sig["model_ci"][k] = {
            "eng_within_user_auc": within_user_auc_ci(df_te["uid"].values, df_te["y_engage"].values, P[k][0]),
            "deep_within_user_auc": within_user_auc_ci(df_te["uid"].values, df_te["y_deep10"].values, P[k][1]),
        }
    main_pairs = [
        ("hybrid_vs_gbdt_full", "hybrid", "gbdt_full"),
        ("hybrid_vs_mmoe_refit", "hybrid", "mmoe_refit"),
        ("gbdt_full_vs_mmoe_refit", "gbdt_full", "mmoe_refit"),
        ("hybrid_valtuned_vs_hybrid_5050", "hybrid_valtuned", "hybrid"),
        ("hybrid_vs_heuristic_realtime", "hybrid", "heuristic_realtime_r10"),
        ("gbdt_std_vs_linear", "gbdt_std", "linear_full"),
        ("gbdt_full_vs_gbdt_std", "gbdt_full", "gbdt_std"),
    ]
    for idx, (name, a, b) in enumerate(main_pairs, 1):
        tp0 = time.time()
        sig["main"][name] = compare(df_te, P[a], P[b], full=True, n_boot=1000)
        print(f"  [main {idx}/{len(main_pairs)}] ({time.time()-tp0:.1f}s) " + fmt_cmp(name, sig["main"][name]), flush=True)

    ladder_pairs = [
        ("soft_gated_vs_fixed_blend", "soft_gated_mmoe_tronly", "fixed_blend_tronly"),
        ("soft_gated_vs_single_mlp", "soft_gated_mmoe_tronly", "single_mlp_tronly"),
        ("fixed_blend_vs_single_mlp", "fixed_blend_tronly", "single_mlp_tronly"),
        ("gbdt_tuned_tronly_vs_soft_gated_tronly", "gbdt_tuned_tronly", "soft_gated_mmoe_tronly"),
    ]
    if has_mlp_gru:
        ladder_pairs = [
            ("mlp_gru_attn_vs_single_mlp", "single_mlp_gru_attn_tronly", "single_mlp_tronly"),
            ("fixed_blend_vs_mlp_gru_attn", "fixed_blend_tronly", "single_mlp_gru_attn_tronly"),
            ("soft_gated_vs_fixed_blend", "soft_gated_mmoe_tronly", "fixed_blend_tronly"),
            ("soft_gated_vs_mlp_gru_attn", "soft_gated_mmoe_tronly", "single_mlp_gru_attn_tronly"),
            ("fixed_blend_vs_single_mlp", "fixed_blend_tronly", "single_mlp_tronly"),
            ("soft_gated_vs_single_mlp", "soft_gated_mmoe_tronly", "single_mlp_tronly"),
            ("gbdt_tuned_tronly_vs_soft_gated_tronly", "gbdt_tuned_tronly", "soft_gated_mmoe_tronly"),
        ]
    for idx, (name, a, b) in enumerate(ladder_pairs, 1):
        tp0 = time.time()
        sig["ladder_train_only"][name] = compare(df_te, P[a], P[b], full=True, n_boot=1000)
        print(f"  [ladder {idx}/{len(ladder_pairs)}] ({time.time()-tp0:.1f}s) " + fmt_cmp(name, sig["ladder_train_only"][name]), flush=True)

    # 统一 train-only 协议下的 50/50 融合指标与完整配对检验（全部搭配同一 gbdt_tuned_tronly）
    ub_metrics = {}
    for mk in ["gbdt_tuned_tronly"] + [k for pair in nn_ladder_keys for k in pair]:
        ev = evaluate_predictions(df_te, *P[mk])
        ub_metrics[mk] = {
            k: ev[k] for k in ("eng_global_auc", "eng_pr_auc", "eng_within_user_auc", "eng_within_user_auc_norepeat",
                               "deep_global_auc", "deep_within_user_auc", "rel_nmae")
        }
    out["unified_blend_train_only_metrics"] = ub_metrics

    ub_pairs = [
        ("blend_mlp_vs_gbdt", "blend_mlp_tronly", "gbdt_tuned_tronly"),
        ("blend_fixed_vs_gbdt", "blend_fixed_tronly", "gbdt_tuned_tronly"),
        ("blend_mmoe_vs_gbdt", "blend_mmoe_tronly", "gbdt_tuned_tronly"),
        ("blend_fixed_vs_blend_mlp", "blend_fixed_tronly", "blend_mlp_tronly"),
        ("blend_mmoe_vs_blend_mlp", "blend_mmoe_tronly", "blend_mlp_tronly"),
        ("blend_mmoe_vs_blend_fixed", "blend_mmoe_tronly", "blend_fixed_tronly"),
        ("blend_mlp_vs_single_mlp", "blend_mlp_tronly", "single_mlp_tronly"),
        ("blend_fixed_vs_fixed_nn", "blend_fixed_tronly", "fixed_blend_tronly"),
        ("blend_mmoe_vs_mmoe_nn", "blend_mmoe_tronly", "soft_gated_mmoe_tronly"),
    ]
    if has_mlp_gru:
        ub_pairs.extend([
            ("blend_mlp_gru_vs_gbdt", "blend_mlp_gru_tronly", "gbdt_tuned_tronly"),
            ("blend_mlp_gru_vs_blend_mlp", "blend_mlp_gru_tronly", "blend_mlp_tronly"),
            ("blend_fixed_vs_blend_mlp_gru", "blend_fixed_tronly", "blend_mlp_gru_tronly"),
            ("blend_mmoe_vs_blend_mlp_gru", "blend_mmoe_tronly", "blend_mlp_gru_tronly"),
            ("blend_mlp_gru_vs_mlp_gru_nn", "blend_mlp_gru_tronly", "single_mlp_gru_attn_tronly"),
        ])
    for idx, (name, a, b) in enumerate(ub_pairs, 1):
        tp0 = time.time()
        sig["unified_blend_train_only"][name] = compare(df_te, P[a], P[b], full=True, n_boot=1000)
        print(f"  [blend {idx}/{len(ub_pairs)}] ({time.time()-tp0:.1f}s) " + fmt_cmp(f"{name}", sig["unified_blend_train_only"][name]), flush=True)

    abl_keys = [k.split("__")[0] for k in abl.files if k.startswith("abl_") and k.endswith("__eng") and k != "abl_full_all"]
    for idx, key in enumerate(abl_keys, 1):
        tp0 = time.time()
        name = key.replace("abl_", "")
        sig["ablations_vs_full"][name] = compare(df_te, P["gbdt_std"], trip(abl, key), full=True, n_boot=1000)
        print(f"  [abl {idx}/{len(abl_keys)}] ({time.time()-tp0:.1f}s) " + fmt_cmp(f"full_all − {name}", sig["ablations_vs_full"][name]), flush=True)
    if has_mlp_gru_refit:
        refit_metrics, sig_refit = compute_refit_comparison(df_te, P, n_boot=1000)
        out["refit_comparison_metrics"] = refit_metrics
        sig["main_refit_comparison"] = sig_refit
    sig["note"] = (
        "差值 = 前者 − 后者。Within-User AUC 为用户等权均值，置信区间来自按用户重抽样的 2000 次 bootstrap，p 为 Wilcoxon 符号秩检验；"
        "Global AUC / PR-AUC / NMAE 置信区间为用户整群 1000 次 bootstrap。所列显著性均为未作多重比较校正的探索性 95% 区间。"
    )
    out["significance"] = sig

    with open(OUT_RES / "robustness_audit.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[10] Saved {OUT_RES / 'robustness_audit.json'} | Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
