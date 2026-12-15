"""
共享评估工具与统一特征分组定义（三时间尺度升级版）
--------------------------------------------------
涵盖：实时会话（分钟级，只用曝光前已结束的行为）× 短期习惯（近 3 天）× 长期人格（前 25 天）
      × 跨场景行为与语义 × 静态画像 × 多模态内容上下文。
确保所有基线、消融、三时间尺度 MMoE 与五折未见用户泛化使用完全一致的无泄露口径与多维/业务指标。
"""

from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DATA = BASE_DIR / "outputs" / "data"
OUT_RES = BASE_DIR / "outputs" / "results"
OUT_FIG = BASE_DIR / "outputs" / "figures"

INTRINSIC_COLS = [
    "has_meta", "log_duration", "duration_bin", "is_video_type", "is_verified",
    "ver_is_media", "ver_is_public_fig", "ver_is_gov", "ver_is_other",
    "log_fans", "has_upload_ts", "log_video_age", "has_caption", "has_ocr", "has_asr",
    "log_caption_len", "log_ocr_len", "log_asr_len", "n_hashtags",
    "hour_sin", "hour_cos", "dow", "is_weekend",
]

# ---------------------------------------------------------------------------------------------
# 视频全站计数的“本人本次行为”泄露修正（见 outputs/results/robustness_audit.json → counter_leakage）
#   context 中的 like/complete_play/reduce_similar 等计数是在退出时刻快照的，已经包含当前用户本次的
#   点赞 / 完播 / 减少推荐：低曝光视频（≤200 次播放）中 P(like_cnt≥1 | 本人点赞) = 100%，
#   而 like_cnt=0 的 21,760 条里本人点赞 0 条。
#   处理：用本行自身标签扣除本人本次行为，重建“曝光前”计数（remove_own_action_from_counters）；
#   评论/分享/收藏/关注/下载的逐动作标签不在内置特征表中、无法扣除，这 5 类计数及其比率不进入任何模型。
#   report_cnt 无对应标签、无法核验，保留并在报告中注明为残余风险。
# ---------------------------------------------------------------------------------------------
OWN_ACTION_UNCORRECTABLE_COLS = [
    "pop_log_comment", "pop_log_share", "pop_log_collect", "pop_log_follow", "pop_log_download",
    "pop_comm_rate", "pop_collect_rate", "pop_share_rate", "pop_follow_rate", "pop_download_rate",
]

POP_COLS = [
    "pop_log_show", "pop_log_play", "pop_log_like",
    "pop_log_comp", "pop_log_reduce_sim", "pop_log_report",
    "pop_like_rate", "pop_comp_rate",
    "pop_reduce_rate", "pop_report_rate", "pop_neg_pos_ratio",
    "pop_play_show_rate",
]

RT_TAB_COLS = [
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
]

RT_SEM_COLS = [
    "rt_sem_sim_last_eng", "rt_sem_has_last_eng",
    "rt_sem_sim_r5_pos", "rt_sem_max_r5_pos", "rt_sem_has_r5_pos",
]

RT_CROSS_TAB_COLS = [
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

RT_CROSS_SEM_COLS = [
    "rt_x_sem_sim_last_search", "rt_x_sem_has_last_search",
    "rt_x_sem_sim_last_mall", "rt_x_sem_has_last_mall",
    "rt_x_sem_sim_r3_cross", "rt_x_sem_max_r3_cross", "rt_x_sem_has_r3_cross",
]

RT_DRIFT_COLS = [
    "rt_drift_eng_sh", "rt_drift_deep_sh",
    "rt_drift_eng_lg", "rt_drift_deep_lg",
]

SHORT_TAB_COLS = [
    "sh_has_hist", "sh_active_days", "sh_vid_cnt", "sh_vid_dur_mean",
    "sh_vid_eng_rate", "sh_vid_like_rate", "sh_vid_deep10_rate",
    "sh_vid_comp_rate", "sh_vid_rel_mean", "sh_vid_dis_rate",
]

LONG_TAB_COLS = [
    "lg_has_hist", "lg_active_days", "lg_vid_cnt", "lg_vid_dur_mean",
    "lg_vid_eng_rate", "lg_vid_like_rate", "lg_vid_deep10_rate",
    "lg_vid_comp_rate", "lg_vid_rel_mean", "lg_vid_dis_rate",
    "lg_eng_rate_std", "lg_deep_rate_std",
    "lg_u_rel_short_dur", "lg_u_rel_med_dur", "lg_u_rel_long_dur",
    "lg_u_pref_log_dur", "lg_u_rel_matched_dur", "lg_dur_dev_from_pref",
]

# Physics-based Expected Relative Duration & User-Video Interaction Features (zero leakage!)
INTERACT_RT_COLS = [
    "exp_rel_prev1", "exp_rel_r3", "exp_rel_r10_mean", "exp_rel_r10_med", "exp_rel_r25_med",
    "dur_minus_r10_pd", "dur_minus_r10_med",
    "ratio_rt3_rt25_eng",
]
INTERACT_LONG_COLS = [
    "exp_rel_sh", "exp_rel_lg", "dur_minus_lg_pd",
    "ratio_rt10_lg_eng", "ratio_rt10_lg_deep",
]
INTERACT_POP_COLS = [
    "pop_comp_x_exp_rel_med", "pop_like_x_rt10_eng", "pop_like_vs_user_lg",
]
INTERACT_SEM_COLS = [
    "sem_eng_minus_deep", "rt_sem_max_x_rt10_eng",
]

GATE_TAB_COLS = [
    "gate_hist_span", "gate_drift_eng", "gate_drift_deep",
    "gate_drift_rel", "gate_drift_vol", "gate_ratio_days",
]

CROSS_TAB_COLS = [
    "cross_sh_search", "cross_lg_search", "cross_search_click_rate",
    "cross_sh_mall", "cross_lg_mall", "cross_lg_mall_nonord", "cross_lg_mall_pay",
    "cross_sh_ad", "cross_lg_ad", "cross_lg_ad_conv", "cross_lg_cs",
    "cross_nonvid_ratio", "cross_n_scenes_28d", "cross_rec_search", "cross_rec_mall",
]

SEM_SHORT_COLS = [
    "sem_sim_sh_eng", "sem_has_sh_eng",
    "sem_sim_sh_deep", "sem_has_sh_deep",
    "sem_sim_sh_comb", "sem_has_sh_comb",
]

SEM_LONG_COLS = [
    "sem_sim_lg_eng", "sem_has_lg_eng",
    "sem_sim_lg_deep", "sem_has_lg_deep",
    "sem_sim_lg_comb", "sem_has_lg_comb",
]

SEM_CROSS_COLS = ["sem_sim_cross", "sem_has_cross"]
SEM_GATE_COLS = ["sem_has_video_vec", "sem_drift_sh_lg", "sem_sim_diff_sh_lg"]
SEM_PCA_COLS = [f"sem_pca_{i:02d}" for i in range(32)]


def remove_own_action_from_counters(df: pd.DataFrame) -> pd.DataFrame:
    """重建曝光前计数：从退出时刻快照的 like / complete_play / reduce_similar 计数中扣除本人本次的
    点赞 / 完播 / 不喜欢，并据此重算对数计数与比率（play/show 只多计本人 1 次、与标签无关，保持不变）。"""
    if "pop_counters_own_action_removed" in df.columns:
        return df

    def counts(col: str) -> np.ndarray:
        return np.round(np.expm1(df[col].values.astype(np.float64)))

    play = counts("pop_log_play")
    like = np.maximum(counts("pop_log_like") - df["y_like"].values, 0.0)
    comp = np.maximum(counts("pop_log_comp") - df["y_comp"].values, 0.0)
    reduce_ = np.maximum(counts("pop_log_reduce_sim") - df["y_dislike"].values, 0.0)
    report = counts("pop_log_report")

    df = df.copy()
    df["pop_log_like"] = np.log1p(like).astype(np.float32)
    df["pop_log_comp"] = np.log1p(comp).astype(np.float32)
    df["pop_log_reduce_sim"] = np.log1p(reduce_).astype(np.float32)
    df["pop_like_rate"] = (like / (play + 20.0)).astype(np.float32)
    df["pop_comp_rate"] = (comp / (play + 20.0)).astype(np.float32)
    df["pop_reduce_rate"] = (reduce_ / (play + 20.0)).astype(np.float32)
    df["pop_neg_pos_ratio"] = ((reduce_ + 5.0 * report) / (like + 10.0)).astype(np.float32)
    df = df.drop(columns=[c for c in OWN_ACTION_UNCORRECTABLE_COLS if c in df.columns])
    df["pop_counters_own_action_removed"] = np.int8(1)
    return df


def repeat_exposure_mask(df: pd.DataFrame) -> np.ndarray:
    """重复曝光：当前视频文本与“上一条互动视频”或“最近 5 条正反馈视频”之一完全相同（BGE 余弦 ≥ 0.999）。
    2025-11-01 起此类样本占比从约 0.6% 跳升到约 7%（日志口径突变），主要指标需同时报告剔除它们后的结果。"""
    has_txt = df["text_id"].values > 0
    dup_last = (df["rt_sem_has_last_eng"].values > 0.5) & (df["rt_sem_sim_last_eng"].values >= 0.999)
    dup_r5 = (df["rt_sem_has_r5_pos"].values > 0.5) & (df["rt_sem_max_r5_pos"].values >= 0.999)
    return has_txt & (dup_last | dup_r5)


def in_post_event_window(log_steps: np.ndarray, max_videos: int = 10) -> np.ndarray:
    """steps_since_* 在跨场景事件发生时置 0、每条视频特征提取后 +1，
    因此严格前 max_videos 条视频对应整数步数 0..max_videos-1（浮点还原容差 0.5）。"""
    steps = np.expm1(np.asarray(log_steps, dtype=np.float64))
    return steps < (max_videos - 0.5)


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """构造 18 维物理期望相对时长 & 用户-视频高阶比值交叉特征（只基于曝光前特征）。"""
    dur = np.maximum(df["duration"].values.astype(np.float32), 1.0)
    log_dur = df["log_duration"].values.astype(np.float32)

    def exp_rel(log_pd_col: str) -> np.ndarray:
        est_pd = np.expm1(df[log_pd_col].values.astype(np.float32))
        return np.clip(est_pd / dur, 0.0, 2.0) / 2.0

    new_cols = {
        "exp_rel_prev1": exp_rel("rt_prev1_log_pd"),
        "exp_rel_r3": exp_rel("rt_r3_log_pd_mean"),
        "exp_rel_r10_mean": exp_rel("rt_r10_log_pd_mean"),
        "exp_rel_r10_med": exp_rel("rt_r10_log_pd_med"),
        "exp_rel_r25_med": exp_rel("rt_r25_log_pd_med"),
        "exp_rel_sh": exp_rel("sh_vid_dur_mean"),
        "exp_rel_lg": exp_rel("lg_vid_dur_mean"),
        "dur_minus_r10_pd": log_dur - df["rt_r10_log_pd_mean"].values.astype(np.float32),
        "dur_minus_r10_med": log_dur - df["rt_r10_log_pd_med"].values.astype(np.float32),
        "dur_minus_lg_pd": log_dur - df["lg_vid_dur_mean"].values.astype(np.float32),
        "ratio_rt3_rt25_eng": (df["rt_r3_eng_rate"].values + 0.01) / (df["rt_r25_eng_rate"].values + 0.01),
        "ratio_rt10_lg_eng": (df["rt_r10_eng_rate"].values + 0.01) / (df["lg_vid_eng_rate"].values + 0.01),
        "ratio_rt10_lg_deep": (df["rt_r10_deep10_rate"].values + 0.05) / (df["lg_vid_deep10_rate"].values + 0.05),
        "pop_comp_x_exp_rel_med": df["pop_comp_rate"].values.astype(np.float32) * exp_rel("rt_r10_log_pd_med"),
        "pop_like_x_rt10_eng": df["pop_like_rate"].values.astype(np.float32) * df["rt_r10_eng_rate"].values.astype(np.float32),
        "pop_like_vs_user_lg": np.log1p(df["pop_like_rate"].values * 100.0) - np.log1p(df["lg_vid_like_rate"].values * 100.0),
        "sem_eng_minus_deep": df["sem_sim_lg_eng"].values.astype(np.float32) - df["sem_sim_lg_deep"].values.astype(np.float32),
        "rt_sem_max_x_rt10_eng": df["rt_sem_max_r5_pos"].values.astype(np.float32) * df["rt_r10_eng_rate"].values.astype(np.float32),
    }
    inter_df = pd.DataFrame({k: v.astype(np.float32) for k, v in new_cols.items()}, index=df.index)
    return pd.concat([df, inter_df], axis=1)


def load_full_dataframe() -> tuple[pd.DataFrame, list[str]]:
    """加载表格特征、GPU 中文文本语义特征、只用曝光前行为的实时会话特征与物理交叉特征。"""
    tab = pd.read_parquet(OUT_DATA / "dataset_tabular.parquet")
    txt = pd.read_parquet(OUT_DATA / "text_features.parquet")
    rt = pd.read_parquet(OUT_DATA / "realtime_features.parquet")
    assert len(tab) == len(txt) == len(rt), f"Row mismatch: {len(tab)} vs {len(txt)} vs {len(rt)}"
    df = pd.concat([tab.reset_index(drop=True), txt.reset_index(drop=True), rt.reset_index(drop=True)], axis=1)
    df = remove_own_action_from_counters(df)
    df["is_repeat_exposure"] = repeat_exposure_mask(df).astype(np.int8)
    df = add_interaction_features(df)
    prof_cols = sorted([c for c in df.columns if c.startswith("prof_")])
    return df, prof_cols


def get_feature_sets(prof_cols: list[str]) -> dict[str, list[str]]:
    """返回各类模型、消融实验与三时间尺度 MMoE 分支的特征列集合。"""
    content_all = INTRINSIC_COLS + POP_COLS
    sem_all = SEM_SHORT_COLS + SEM_LONG_COLS + SEM_CROSS_COLS + SEM_GATE_COLS + SEM_PCA_COLS
    rt_vid_all = RT_TAB_COLS + RT_SEM_COLS + RT_DRIFT_COLS + INTERACT_RT_COLS
    rt_cross_all = RT_CROSS_TAB_COLS + RT_CROSS_SEM_COLS
    interact_full = INTERACT_LONG_COLS + INTERACT_POP_COLS + INTERACT_SEM_COLS

    no_rt_full = (
        INTRINSIC_COLS + POP_COLS + SHORT_TAB_COLS + LONG_TAB_COLS
        + GATE_TAB_COLS + CROSS_TAB_COLS + prof_cols + sem_all
        + ["exp_rel_sh", "exp_rel_lg", "dur_minus_lg_pd", "pop_like_vs_user_lg", "sem_eng_minus_deep"]
    )
    no_rt_cross_seq = (
        INTRINSIC_COLS + POP_COLS + SHORT_TAB_COLS + LONG_TAB_COLS
        + GATE_TAB_COLS + CROSS_TAB_COLS + prof_cols + sem_all
        + rt_vid_all + interact_full
    )
    full_all = no_rt_cross_seq + rt_cross_all
    full_no_pop = [c for c in full_all if c not in set(POP_COLS + INTERACT_POP_COLS)]
    no_text_full = [
        c for c in full_all
        if c not in set(sem_all + RT_SEM_COLS + RT_CROSS_SEM_COLS + INTERACT_SEM_COLS)
    ]
    no_cross_full = [
        c for c in full_all
        if c not in set(CROSS_TAB_COLS + SEM_CROSS_COLS + rt_cross_all)
    ]

    return {
        "content_intrinsic_only": INTRINSIC_COLS,
        "content_only": content_all,
        "content_plus_profile": content_all + prof_cols,
        "realtime_only": content_all + prof_cols + RT_TAB_COLS + RT_SEM_COLS + INTERACT_RT_COLS + rt_cross_all,
        "short_only": content_all + prof_cols + SHORT_TAB_COLS + SEM_SHORT_COLS + ["exp_rel_sh"],
        "long_only": content_all + prof_cols + LONG_TAB_COLS + SEM_LONG_COLS + ["exp_rel_lg", "dur_minus_lg_pd", "pop_like_vs_user_lg"],
        "no_realtime_full": no_rt_full,
        "no_rt_cross_seq": no_rt_cross_seq,
        "no_text_full": no_text_full,
        "no_cross_full": no_cross_full,
        "full_no_pop": full_no_pop,
        "full_all": full_all,
        # 5-Expert Three-Timescale Unified Cross-Scene MMoE branches (clean decoupling, no rare-binary gate spikes)
        "mmoe_content": INTRINSIC_COLS + POP_COLS + SEM_PCA_COLS + ["sem_has_video_vec"],
        "mmoe_rt": RT_TAB_COLS + RT_SEM_COLS + INTERACT_RT_COLS + [
            "rt_x_steps_since_search", "rt_x_steps_since_mall", "rt_x_log_prev_vid_to_cross",
            "pop_comp_x_exp_rel_med", "pop_like_x_rt10_eng", "rt_sem_max_x_rt10_eng",
        ],
        "mmoe_short": SHORT_TAB_COLS + SEM_SHORT_COLS + ["exp_rel_sh"],
        "mmoe_long": LONG_TAB_COLS + SEM_LONG_COLS + ["exp_rel_lg", "dur_minus_lg_pd", "ratio_rt10_lg_eng", "ratio_rt10_lg_deep", "pop_like_vs_user_lg", "sem_eng_minus_deep"],
        "mmoe_cross": CROSS_TAB_COLS + SEM_CROSS_COLS + RT_CROSS_TAB_COLS + RT_CROSS_SEM_COLS,
        "mmoe_profile": prof_cols,
        "mmoe_gate": GATE_TAB_COLS + SEM_GATE_COLS + RT_DRIFT_COLS + [
            "rt_has_hist", "rt_same_day_cnt", "rt_eng_streak", "rt_skip_streak", "rt_log_since_eng",
            "rt_pd_trend_3_vs_10", "rt_eng_trend_3_vs_25",
            "rt_x_steps_since_search", "rt_x_steps_since_mall",
            "sh_has_hist", "lg_has_hist", "sh_vid_cnt", "lg_vid_cnt",
            "sh_active_days", "lg_active_days", "lg_eng_rate_std", "lg_deep_rate_std", "has_meta",
        ],
    }


def per_user_auc(uids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, min_rows: int = 20) -> dict:
    """逐用户 AUC：{uid: (auc, n_rows)}，仅保留样本数 ≥ min_rows 且正负例都存在的用户。"""
    by_u = defaultdict(list)
    for u, yt, yp in zip(uids, y_true, y_pred):
        by_u[u].append((int(yt), float(yp)))
    out = {}
    for u, lst in by_u.items():
        if len(lst) < min_rows:
            continue
        yt_u = [x[0] for x in lst]
        s = sum(yt_u)
        if s == 0 or s == len(yt_u):
            continue
        out[u] = (float(roc_auc_score(yt_u, [x[1] for x in lst])), len(lst))
    return out


def within_user_auc(uids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, min_rows: int = 20) -> tuple[float, int]:
    pu = per_user_auc(uids, y_true, y_pred, min_rows)
    aucs = [a for a, _ in pu.values()]
    return (float(np.mean(aucs)) if aucs else float("nan")), len(aucs)


def within_user_auc_weighted(uids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, min_rows: int = 20) -> float:
    """按用户样本量加权的 GAUC（工业界常用口径），与等权的 Within-User AUC 一起报告。"""
    pu = per_user_auc(uids, y_true, y_pred, min_rows)
    if not pu:
        return float("nan")
    a = np.array([v[0] for v in pu.values()])
    w = np.array([v[1] for v in pu.values()], dtype=np.float64)
    return float(np.sum(a * w) / np.sum(w))


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """对“每个用户一个值”的数组按用户重抽样，返回 (均值, 下界, 上界)。"""
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def within_user_auc_ci(uids, y_true, y_pred, min_rows: int = 20, n_boot: int = 2000, seed: int = 0) -> dict:
    pu = per_user_auc(uids, y_true, y_pred, min_rows)
    m, lo, hi = bootstrap_mean_ci(np.array([v[0] for v in pu.values()]), n_boot, seed)
    return {"mean": m, "ci_low": lo, "ci_high": hi, "n_users": len(pu)}


def paired_within_user_test(uids, y_true, p_a, p_b, min_rows: int = 20, n_boot: int = 2000, seed: int = 0) -> dict:
    """A 与 B 的用户内 AUC 配对比较：按用户重抽样的差值置信区间 + Wilcoxon 符号秩检验。"""
    from scipy.stats import wilcoxon

    pa = per_user_auc(uids, y_true, p_a, min_rows)
    pb = per_user_auc(uids, y_true, p_b, min_rows)
    users = sorted(set(pa) & set(pb))
    d = np.array([pa[u][0] - pb[u][0] for u in users])
    m, lo, hi = bootstrap_mean_ci(d, n_boot, seed)
    p_w = float(wilcoxon(d).pvalue) if len(d) > 0 and np.any(d != 0) else 1.0
    return {
        "diff": m, "ci_low": lo, "ci_high": hi, "n_users": len(users),
        "share_users_a_better": float((d > 0).mean()) if len(d) else float("nan"),
        "wilcoxon_p": p_w,
        "significant_95": bool(lo > 0 or hi < 0),
    }


def _prep_sorted_metric(p: np.ndarray, u_code: np.ndarray, y_true: np.ndarray):
    ord_ = np.argsort(-p, kind="mergesort")
    ps = p[ord_]
    is_new = np.empty(len(ps), dtype=bool)
    is_new[0] = True
    is_new[1:] = ps[1:] != ps[:-1]
    gid = np.cumsum(is_new) - 1
    G = int(gid[-1]) + 1
    return gid, G, u_code[ord_], y_true[ord_].astype(np.float64)


def _weighted_roc_ap(gid: np.ndarray, G: int, uc: np.ndarray, ys: np.ndarray, uw: np.ndarray, metric: str):
    w = uw[uc]
    if G == len(ys):
        wp = w * ys
        tp = np.cumsum(wp)
        P = tp[-1]
        if P == 0.0:
            return None
        if metric == "roc_auc":
            wn = w * (1.0 - ys)
            N = wn.sum()
            if N == 0.0:
                return None
            tp_prev = np.empty_like(tp)
            tp_prev[0] = 0.0
            tp_prev[1:] = tp[:-1]
            return float(np.dot(wn, 0.5 * (tp + tp_prev)) / (P * N))
        ct = np.cumsum(w)
        if P == ct[-1]:
            return None
        nz = w > 0.0
        return float(np.dot(wp[nz], tp[nz] / ct[nz]) / P)

    pos = np.bincount(gid, weights=w * ys, minlength=G)
    if metric == "roc_auc":
        neg = np.bincount(gid, weights=w * (1.0 - ys), minlength=G)
        tp = np.cumsum(pos)
        P, N = tp[-1], neg.sum()
        if P == 0.0 or N == 0.0:
            return None
        tp_prev = np.empty_like(tp)
        tp_prev[0] = 0.0
        tp_prev[1:] = tp[:-1]
        return float(np.dot(neg, 0.5 * (tp + tp_prev)) / (P * N))
    tot = np.bincount(gid, weights=w, minlength=G)
    P = pos.sum()
    if P == 0.0 or P == tot.sum():
        return None
    nz = tot > 0.0
    pos_nz = pos[nz]
    tp = np.cumsum(pos_nz)
    ct = np.cumsum(tot[nz])
    return float(np.dot(pos_nz, tp / ct) / P)


def cluster_bootstrap_metric_diff(uids, y_true, p_a, p_b, metric: str = "roc_auc", n_boot: int = 300, seed: int = 0) -> dict:
    """全局指标（ROC-AUC / PR-AUC）差值的用户级整群 bootstrap 置信区间（预排序精确加权实现）。"""
    fn = roc_auc_score if metric == "roc_auc" else average_precision_score
    uids = np.asarray(uids)
    y_true = np.asarray(y_true)
    p_a = np.asarray(p_a, dtype=np.float64)
    p_b = np.asarray(p_b, dtype=np.float64)
    uniq, u_code = np.unique(uids, return_inverse=True)
    U = len(uniq)
    st_a = _prep_sorted_metric(p_a, u_code, y_true)
    st_b = _prep_sorted_metric(p_b, u_code, y_true)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        uw = np.bincount(rng.integers(0, U, size=U), minlength=U).astype(np.float64)
        va = _weighted_roc_ap(*st_a, uw, metric)
        if va is None:
            continue
        vb = _weighted_roc_ap(*st_b, uw, metric)
        if vb is not None:
            diffs.append(va - vb)
    point = float(fn(y_true, p_a) - fn(y_true, p_b))
    lo, hi = float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))
    return {"diff": point, "ci_low": lo, "ci_high": hi, "n_boot": len(diffs), "significant_95": bool(lo > 0 or hi < 0)}


def within_user_spearman(uids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, min_rows: int = 20) -> tuple[float, int]:
    by_u = defaultdict(list)
    for u, yt, yp in zip(uids, y_true, y_pred):
        by_u[u].append((float(yt), float(yp)))
    corrs = []
    for lst in by_u.values():
        if len(lst) < min_rows:
            continue
        yt_u = [x[0] for x in lst]
        yp_u = [x[1] for x in lst]
        if np.std(yt_u) < 1e-8 or np.std(yp_u) < 1e-8:
            continue
        r = spearmanr(yt_u, yp_u).statistic
        if np.isfinite(r):
            corrs.append(float(r))
    return (float(np.mean(corrs)) if corrs else float("nan")), len(corrs)


def evaluate_business_lift(df_sub: pd.DataFrame, p_eng: np.ndarray, p_deep: np.ndarray) -> dict:
    """计算汇报中最直观的业务 Top-K 命中率、提升倍数（Lift）、累积捕获率与同用户内首尾对比。"""
    ye = df_sub["y_engage"].values.astype(np.int32)
    yd = df_sub["y_deep10"].values.astype(np.int32)
    pe = np.asarray(p_eng, dtype=np.float64)
    pd_ = np.asarray(p_deep, dtype=np.float64)
    n = len(ye)
    base_e = float(ye.mean())
    base_d = float(yd.mean())

    ord_e = np.argsort(-pe)
    uids_all = df_sub["uid"].values
    topk_eng = {}
    for pct in (1, 5, 10, 20, 30, 50):
        k = max(1, int(n * pct / 100.0))
        hr = float(ye[ord_e[:k]].mean())
        rec = float(ye[ord_e[:k]].sum() / max(ye.sum(), 1))
        vc = pd.Series(uids_all[ord_e[:k]]).value_counts()
        topk_eng[f"top_{pct}pct"] = {
            "k": k, "hit_rate": hr, "lift": hr / max(base_e, 1e-9), "recall": rec,
            # 全局 Top-K 往往被少数高互动用户占据：同时报告覆盖用户数与前 10 名用户占比
            "n_users": int(vc.size), "top10_user_share": float(vc.iloc[:10].sum() / k),
        }
    bot50_e = float(ye[ord_e[n // 2:]].mean())

    ord_d = np.argsort(-pd_)
    deep_top10 = float(yd[ord_d[:max(1, n // 10)]].mean())
    deep_top20 = float(yd[ord_d[:max(1, n // 5)]].mean())
    deep_bot20 = float(yd[ord_d[-max(1, n // 5):]].mean())
    deep_acc = float(((pd_ >= 0.5) == yd).mean())

    # Within-user Top 20% vs Bottom 20%
    wu_e_top, wu_e_bot = [], []
    wu_d_top, wu_d_bot = [], []
    tmp = pd.DataFrame({"uid": df_sub["uid"].values, "ye": ye, "yd": yd, "pe": pe, "pd": pd_})
    for _, g in tmp.groupby("uid"):
        if len(g) < 30:
            continue
        k = max(1, len(g) // 5)
        if g["ye"].sum() >= 2:
            ge = g.sort_values("pe", ascending=False)
            wu_e_top.append(float(ge.iloc[:k]["ye"].mean()))
            wu_e_bot.append(float(ge.iloc[-k:]["ye"].mean()))
        gd = g.sort_values("pd", ascending=False)
        wu_d_top.append(float(gd.iloc[:k]["yd"].mean()))
        wu_d_bot.append(float(gd.iloc[-k:]["yd"].mean()))

    return {
        "engage_base_rate": base_e,
        "engage_topk": topk_eng,
        "engage_bottom_50pct_hit_rate": bot50_e,
        "engage_within_user_top20_rate": float(np.mean(wu_e_top)) if wu_e_top else 0.0,
        "engage_within_user_bot20_rate": float(np.mean(wu_e_bot)) if wu_e_bot else 0.0,
        "engage_within_user_ratio": float(np.mean(wu_e_top) / max(np.mean(wu_e_bot), 1e-9)) if wu_e_top else 0.0,
        "deep_base_rate": base_d,
        "deep_top10_rate": deep_top10,
        "deep_top20_rate": deep_top20,
        "deep_bot20_rate": deep_bot20,
        "deep_top_bot_ratio": deep_top20 / max(deep_bot20, 1e-9),
        "deep_accuracy_05": deep_acc,
        "deep_within_user_top20_rate": float(np.mean(wu_d_top)) if wu_d_top else 0.0,
        "deep_within_user_bot20_rate": float(np.mean(wu_d_bot)) if wu_d_bot else 0.0,
        "deep_within_user_ratio": float(np.mean(wu_d_top) / max(np.mean(wu_d_bot), 1e-9)) if wu_d_top else 0.0,
    }


def evaluate_predictions(
    df_sub: pd.DataFrame,
    p_eng: np.ndarray,
    p_deep: np.ndarray,
    p_rel: np.ndarray,
    p_comp: np.ndarray = None,
) -> dict:
    """统一评估三项主任务（显式互动、深度观看、连续相对时长 NMAE）+ 辅助完播任务。
    若 df_sub 带有 is_repeat_exposure 列，额外给出剔除重复曝光样本后的核心指标（键名后缀 _norepeat）。"""
    uids = df_sub["uid"].values
    ye = df_sub["y_engage"].values.astype(np.int32)
    yd = df_sub["y_deep10"].values.astype(np.int32)
    yr = df_sub["y_rel_ratio"].values.astype(np.float64)

    p_eng_c = np.clip(np.asarray(p_eng, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    p_deep_c = np.clip(np.asarray(p_deep, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    p_rel_c = np.clip(np.asarray(p_rel, dtype=np.float64), 0.0, 1.0)

    wu_e, wu_eu = within_user_auc(uids, ye, p_eng_c)
    wu_d, wu_du = within_user_auc(uids, yd, p_deep_c)

    valid_r = yr >= 0.0
    rel_nmae = float(np.mean(np.abs(yr[valid_r] - p_rel_c[valid_r])))
    rel_sp = float(spearmanr(yr[valid_r], p_rel_c[valid_r]).statistic)
    wu_sp, wu_spu = within_user_spearman(uids[valid_r], yr[valid_r], p_rel_c[valid_r])

    res = {
        "n_samples": int(len(df_sub)),
        "eng_global_auc": float(roc_auc_score(ye, p_eng_c)),
        "eng_pr_auc": float(average_precision_score(ye, p_eng_c)),
        "eng_within_user_auc": wu_e,
        "eng_within_users": int(wu_eu),
        "eng_gauc_weighted": within_user_auc_weighted(uids, ye, p_eng_c),
        "eng_brier": float(brier_score_loss(ye, p_eng_c)),
        "deep_global_auc": float(roc_auc_score(yd, p_deep_c)),
        "deep_pr_auc": float(average_precision_score(yd, p_deep_c)),
        "deep_within_user_auc": wu_d,
        "deep_within_users": int(wu_du),
        "deep_gauc_weighted": within_user_auc_weighted(uids, yd, p_deep_c),
        "deep_brier": float(brier_score_loss(yd, p_deep_c)),
        "deep_acc_05": float(((p_deep_c >= 0.5) == yd).mean()),
        "rel_nmae": rel_nmae,
        "rel_spearman": rel_sp,
        "rel_within_user_spearman": wu_sp,
        "rel_within_users": int(wu_spu),
    }

    if "is_repeat_exposure" in df_sub.columns:
        keep = df_sub["is_repeat_exposure"].values == 0
        if keep.sum() >= 200 and 0 < ye[keep].sum() < keep.sum():
            kr = keep & valid_r
            res["n_samples_norepeat"] = int(keep.sum())
            res["eng_global_auc_norepeat"] = float(roc_auc_score(ye[keep], p_eng_c[keep]))
            res["eng_pr_auc_norepeat"] = float(average_precision_score(ye[keep], p_eng_c[keep]))
            res["eng_within_user_auc_norepeat"] = within_user_auc(uids[keep], ye[keep], p_eng_c[keep])[0]
            res["deep_global_auc_norepeat"] = float(roc_auc_score(yd[keep], p_deep_c[keep]))
            res["deep_within_user_auc_norepeat"] = within_user_auc(uids[keep], yd[keep], p_deep_c[keep])[0]
            res["rel_nmae_norepeat"] = float(np.mean(np.abs(yr[kr] - p_rel_c[kr])))

    if p_comp is not None:
        yc = df_sub["y_comp"].values.astype(np.int32)
        p_comp_c = np.clip(np.asarray(p_comp, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        vc = df_sub["has_meta"].values == 1
        wu_c, wu_cu = within_user_auc(uids[vc], yc[vc], p_comp_c[vc])
        res["comp_global_auc"] = float(roc_auc_score(yc[vc], p_comp_c[vc]))
        res["comp_within_user_auc"] = wu_c
        res["comp_within_users"] = int(wu_cu)
        dur_bins = df_sub["duration_bin"].values
        bin_names = {1: "<=15s", 2: "15-30s", 3: "30-60s", 4: "60-180s", 5: ">180s"}
        bin_aucs = {}
        for b, bname in bin_names.items():
            m = dur_bins == b
            if m.sum() >= 50 and 0 < yc[m].sum() < m.sum():
                bin_aucs[bname] = {
                    "n": int(m.sum()),
                    "pos_rate": float(yc[m].mean()),
                    "auc": float(roc_auc_score(yc[m], p_comp_c[m])),
                }
        res["comp_auc_by_dur_bin"] = bin_aucs

    return res
