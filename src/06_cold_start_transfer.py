"""
模块 6：五折完全留出用户（跨用户 × 跨时间双重留出）冷启动迁移曲线
----------------------------------------------------------------
严格评测协议：
  - 每一折 f ∈ {0..4}：
      * 训练集：split == 'train' (9/15–10/26) 且 user_fold != f（仅 80% 用户）
      * 测试集：split == 'test'  (11/03–11/30) 且 user_fold == f（20% 训练从未见过的用户）
  - 汇总 5 折全部留出预测，覆盖同一批 86,915 条 11 月测试样本，严格比较 6 个信息阶梯：
      0. 仅视频内容（含内容 PCA，0 天历史、无画像）
      1. + 静态用户画像 user_profile（纯冷启动）
      2. + 1 天个人历史（行为 + 语义匹配）
      3. + 3 天短期历史（行为 + 语义匹配）
      4. + 7 天一周历史（行为 + 语义匹配）
      5. + 28 天完整长短期 + 跨场景特征（完全留出用户上限）
输出：
  - outputs/results/cold_start_transfer.json
"""

import json
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from utils_eval import (
    INTRINSIC_COLS,
    OUT_RES,
    POP_COLS,
    RT_SEM_COLS,
    RT_TAB_COLS,
    SEM_PCA_COLS,
    SEM_SHORT_COLS,
    SHORT_TAB_COLS,
    evaluate_predictions,
    get_feature_sets,
    load_full_dataframe,
)


def run_5fold_unseen_tier(df_tr, df_te, cols):
    N_te = len(df_te)
    oof_eng = np.zeros(N_te, dtype=np.float64)
    oof_deep = np.zeros(N_te, dtype=np.float64)
    oof_rel = np.zeros(N_te, dtype=np.float64)

    clf_params = dict(
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=18,
        random_state=42,
    )
    reg_params = dict(
        loss="absolute_error",
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=18,
        random_state=42,
    )

    X_tr_all = df_tr[cols].values.astype(np.float32)
    X_te_all = df_te[cols].values.astype(np.float32)
    ye_tr = df_tr["y_engage"].values
    yd_tr = df_tr["y_deep10"].values
    yr_tr = df_tr["y_rel_ratio"].values
    tr_folds = df_tr["user_fold"].values
    te_folds = df_te["user_fold"].values

    for f in range(5):
        m_tr = tr_folds != f
        m_te = te_folds == f
        if not m_te.any():
            continue

        X_tr_f = X_tr_all[m_tr]
        X_te_f = X_te_all[m_te]

        c_eng = HistGradientBoostingClassifier(**clf_params)
        c_eng.fit(X_tr_f, ye_tr[m_tr])
        oof_eng[m_te] = c_eng.predict_proba(X_te_f)[:, 1]

        c_deep = HistGradientBoostingClassifier(**clf_params)
        c_deep.fit(X_tr_f, yd_tr[m_tr])
        oof_deep[m_te] = c_deep.predict_proba(X_te_f)[:, 1]

        m_tr_r = m_tr & (yr_tr >= 0)
        r_rel = HistGradientBoostingRegressor(**reg_params)
        r_rel.fit(X_tr_all[m_tr_r], yr_tr[m_tr_r])
        oof_rel[m_te] = np.clip(r_rel.predict(X_te_f), 0.0, 1.0)

    return evaluate_predictions(df_te, oof_eng, oof_deep, oof_rel)


def main():
    t0 = time.time()
    df, prof_cols = load_full_dataframe()
    fsets = get_feature_sets(prof_cols)

    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_te = df[df["split"] == "test"].reset_index(drop=True)

    base_content = INTRINSIC_COLS + POP_COLS + SEM_PCA_COLS + ["sem_has_video_vec"]
    d1_cols = ["d1_vid_cnt", "d1_vid_eng_rate", "d1_vid_deep10_rate", "d1_vid_rel_mean", "sem_sim_d1_comb"]
    d7_cols = ["d7_active_days", "d7_vid_cnt", "d7_vid_eng_rate", "d7_vid_deep10_rate", "d7_vid_rel_mean", "sem_sim_d7_comb"]

    tiers = [
        ("tier0_content_only", "0 天历史：仅视频内容与多模态文本", 0, base_content),
        ("tier1_plus_profile", "0 天历史：视频内容 + 静态用户画像", 0, base_content + prof_cols),
        ("tier1b_rt_session", "分钟级实时会话：仅前 1–25 条刚看完视频", 0.1, base_content + prof_cols + RT_TAB_COLS + RT_SEM_COLS),
        ("tier2_1d_hist", "1 天历史：+ 实时会话与近 1 天行为语义", 1, base_content + prof_cols + RT_TAB_COLS + RT_SEM_COLS + d1_cols),
        ("tier3_3d_hist", "3 天历史：+ 实时会话与近 3 天短期历史", 3, base_content + prof_cols + RT_TAB_COLS + RT_SEM_COLS + SHORT_TAB_COLS + SEM_SHORT_COLS),
        ("tier4_7d_hist", "7 天历史：+ 实时会话与近 7 天一周历史", 7, base_content + prof_cols + RT_TAB_COLS + RT_SEM_COLS + SHORT_TAB_COLS + SEM_SHORT_COLS + d7_cols),
        ("tier5_28d_full", "28 天完整历史：三时间尺度 + 跨场景全特征", 28, fsets["full_all"]),
    ]

    out = {"protocol": "5-fold unseen-user holdout (train=Sep15-Oct26 80% users, test=Nov3-Nov30 20% unseen users)", "tiers": {}}
    print(f"[06] Running 5-fold unseen-user cold-start curve on {len(df_te):,} Nov test rows ({df_te['uid'].nunique()} unseen users)...")
    for key, label, days_hist, cols in tiers:
        m = run_5fold_unseen_tier(df_tr, df_te, cols)
        out["tiers"][key] = {
            "label": label,
            "history_days": days_hist,
            "n_features": len(cols),
            "test": m,
        }
        print(
            f"  {key:20s} ({str(days_hist):>4s}d, {len(cols):3d}f) | Eng={m['eng_global_auc']:.4f} (WU={m['eng_within_user_auc']:.4f}, PR={m['eng_pr_auc']:.4f}) | "
            f"Deep={m['deep_global_auc']:.4f} (WU={m['deep_within_user_auc']:.4f}) | NMAE={m['rel_nmae']:.4f}"
        )

    with open(OUT_RES / "cold_start_transfer.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[06] Saved {OUT_RES / 'cold_start_transfer.json'} | Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
