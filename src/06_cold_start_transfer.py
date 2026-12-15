"""
模块 6（LightGBM 极速版）：五折未见用户泛化（跨用户 × 跨时间双重留出）信息阶梯
-------------------------------------------------------------------------------------
评测协议：
  - 每一折 f ∈ {0..4}：
      * 训练集：split == 'train' (9/15–10/26) 且 user_fold != f（80% 用户）
      * 测试集：split == 'test'  (11/03–11/30) 且 user_fold == f（训练中从未出现过的 20% 用户）
  - 汇总 5 折留出预测，覆盖同一批 86,915 条 11 月测试样本，比较 7 个信息阶梯；同时报告逐折指标与折间均值±标准差。

口径说明：这是“模型从未见过该用户”的泛化实验，不是真正的新用户冷启动——测试用户本身是 9–11 月持续活跃的成熟账号，
阶梯中的实时会话 / 近 N 天历史特征来自他们自己的真实行为。“0 天历史”两档只使用视频内容与静态画像，
最接近冷启动；其余各档表示“若能拿到这么多该用户的历史，模型能做到多好”。
"""

import json
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np

from utils_eval import (
    INTERACT_RT_COLS,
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

warnings.filterwarnings("ignore", category=UserWarning)


def make_split(n: int, seed: int = 42):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_val = int(n * 0.10)
    return perm[n_val:], perm[:n_val]


def run_5fold_unseen_tier(df_tr, df_te, cols):
    N_te = len(df_te)
    oof_eng = np.zeros(N_te, dtype=np.float64)
    oof_deep = np.zeros(N_te, dtype=np.float64)
    oof_rel = np.zeros(N_te, dtype=np.float64)

    base_kw = dict(
        n_estimators=550,
        learning_rate=0.04,
        num_leaves=47,
        min_child_samples=50,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_lambda=2.5,
        n_jobs=-1,
        verbosity=-1,
        force_col_wise=True,
        random_state=42,
    )
    cb = [lgb.early_stopping(35, verbose=False)]

    X_tr_all = df_tr[cols].values.astype(np.float32)
    X_te_all = df_te[cols].values.astype(np.float32)
    ye_tr = df_tr["y_engage"].values
    yd_tr = df_tr["y_deep10"].values
    yr_tr = df_tr["y_rel_ratio"].values
    tr_folds = df_tr["user_fold"].values
    te_folds = df_te["user_fold"].values
    fold_metrics = []

    for f in range(5):
        m_tr = tr_folds != f
        m_te = te_folds == f
        if not m_te.any():
            continue

        X_tr_f = X_tr_all[m_tr]
        ye_f = ye_tr[m_tr]
        yd_f = yd_tr[m_tr]
        X_te_f = X_te_all[m_te]

        ifit, ies = make_split(len(X_tr_f), seed=42 + f)

        c_eng = lgb.LGBMClassifier(**base_kw)
        c_eng.fit(X_tr_f[ifit], ye_f[ifit], eval_set=[(X_tr_f[ies], ye_f[ies])], callbacks=cb)
        oof_eng[m_te] = c_eng.predict_proba(X_te_f)[:, 1]

        c_deep = lgb.LGBMClassifier(**base_kw)
        c_deep.fit(X_tr_f[ifit], yd_f[ifit], eval_set=[(X_tr_f[ies], yd_f[ies])], callbacks=cb)
        oof_deep[m_te] = c_deep.predict_proba(X_te_f)[:, 1]

        m_tr_r = m_tr & (yr_tr >= 0)
        X_tr_r, y_tr_r = X_tr_all[m_tr_r], yr_tr[m_tr_r]
        irf, ire = make_split(len(X_tr_r), seed=42 + f)
        r_rel = lgb.LGBMRegressor(objective="regression_l1", **base_kw)
        r_rel.fit(X_tr_r[irf], y_tr_r[irf], eval_set=[(X_tr_r[ire], y_tr_r[ire])], callbacks=cb)
        oof_rel[m_te] = np.clip(r_rel.predict(X_te_f), 0.0, 1.0)

        sub = df_te.loc[m_te].reset_index(drop=True)
        fm = evaluate_predictions(sub, oof_eng[m_te], oof_deep[m_te], oof_rel[m_te])
        fold_metrics.append({"fold": f, "n_test_users": int(sub["uid"].nunique()), **fm})

    pooled = evaluate_predictions(df_te, oof_eng, oof_deep, oof_rel)
    keys = ["eng_global_auc", "eng_pr_auc", "eng_within_user_auc", "deep_global_auc", "deep_within_user_auc", "rel_nmae"]
    fold_summary = {
        k: {"mean": float(np.nanmean([fm[k] for fm in fold_metrics])), "std": float(np.nanstd([fm[k] for fm in fold_metrics]))}
        for k in keys
    }
    return pooled, fold_metrics, fold_summary


def main():
    t0 = time.time()
    df, prof_cols = load_full_dataframe()
    fsets = get_feature_sets(prof_cols)

    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_te = df[df["split"] == "test"].reset_index(drop=True)

    base_intrinsic_text = INTRINSIC_COLS + SEM_PCA_COLS + ["sem_has_video_vec"]
    base_content = INTRINSIC_COLS + POP_COLS + SEM_PCA_COLS + ["sem_has_video_vec"]
    d1_cols = ["d1_vid_cnt", "d1_vid_eng_rate", "d1_vid_deep10_rate", "d1_vid_rel_mean", "sem_sim_d1_comb"]
    d7_cols = ["d7_active_days", "d7_vid_cnt", "d7_vid_eng_rate", "d7_vid_deep10_rate", "d7_vid_rel_mean", "sem_sim_d7_comb"]
    rt_bundle = RT_TAB_COLS + RT_SEM_COLS + INTERACT_RT_COLS

    tiers = [
        ("tier0a_intrinsic_text", "0 天历史：仅视频固有属性与文本语义（无全站热度）", 0, base_intrinsic_text),
        ("tier0_content_only", "0 天历史：视频内容 + 全站热度（无个人历史）", 0, base_content),
        ("tier1_plus_profile", "0 天历史：视频内容 + 全站热度 + 静态用户画像", 0, base_content + prof_cols),
        ("tier1b_rt_session", "近期滚动序列：仅前 1–25 条刚看完视频", 0.1, base_content + prof_cols + rt_bundle),
        ("tier2_1d_hist", "1 天历史：+ 近期滚动序列与近 1 天行为语义", 1, base_content + prof_cols + rt_bundle + d1_cols),
        ("tier3_3d_hist", "3 天历史：+ 近期滚动序列与近 3 天短期历史", 3, base_content + prof_cols + rt_bundle + SHORT_TAB_COLS + SEM_SHORT_COLS + ["exp_rel_sh"]),
        ("tier4_7d_hist", "7 天历史：+ 近期滚动序列与近 7 天一周历史", 7, base_content + prof_cols + rt_bundle + SHORT_TAB_COLS + SEM_SHORT_COLS + ["exp_rel_sh"] + d7_cols),
        ("tier5_28d_full", "28 天完整历史：三时间尺度 + 跨场景全特征", 28, fsets["full_all"]),
    ]

    if "--only-tier0a" in sys.argv:
        key, label, days_hist, cols = tiers[0]
        print(f"[06] Incremental run: {key} ({len(cols)}f, no popularity)...")
        m, folds, fsum = run_5fold_unseen_tier(df_tr, df_te, cols)
        with open(OUT_RES / "cold_start_transfer.json", "r", encoding="utf-8") as f:
            existing = json.load(f)
        old_tiers = existing["tiers"]
        new_tiers = {
            key: {
                "label": label, "history_days": days_hist, "n_features": len(cols),
                "test": m, "fold_summary": fsum, "folds": folds,
            }
        }
        label_map = {k: lbl for k, lbl, _, _ in tiers}
        for k, lbl, _, _ in tiers[1:]:
            if k in old_tiers:
                entry = old_tiers[k]
                entry["label"] = label_map[k]
                new_tiers[k] = entry
        existing["tiers"] = new_tiers
        with open(OUT_RES / "cold_start_transfer.json", "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)
        print(
            f"  {key:22s} ({len(cols):3d}f) | Eng={m['eng_global_auc']:.4f} (WU={m['eng_within_user_auc']:.4f}, PR={m['eng_pr_auc']:.4f}) | "
            f"Deep={m['deep_global_auc']:.4f} (WU={m['deep_within_user_auc']:.4f}) | NMAE={m['rel_nmae']:.4f} | "
            f"Elapsed: {time.time() - t0:.1f}s"
        )
        return

    out = {
        "protocol": "5-fold unseen-user holdout (train=Sep15-Oct26 80% users, test=Nov3-Nov30 20% unseen users, LightGBM)",
        "interpretation": (
            "未见用户泛化实验：测试用户未参与训练，但都是成熟活跃账号；除 0 天历史两档外，各档使用了该用户自己的实时会话/历史特征，"
            "不能直接等同于新用户冷启动效果。test 为 5 折留出预测汇总后的指标，fold_summary 为逐折指标的均值±标准差。"
        ),
        "tiers": {},
    }
    print(f"[06] Running 5-fold unseen-user generalization ladder (LightGBM) on {len(df_te):,} Nov test rows ({df_te['uid'].nunique()} unseen users)...")
    for key, label, days_hist, cols in tiers:
        tk0 = time.time()
        m, folds, fsum = run_5fold_unseen_tier(df_tr, df_te, cols)
        out["tiers"][key] = {
            "label": label,
            "history_days": days_hist,
            "n_features": len(cols),
            "test": m,
            "fold_summary": fsum,
            "folds": folds,
        }
        print(
            f"  {key:20s} ({str(days_hist):>4s}d, {len(cols):3d}f, {time.time()-tk0:4.1f}s) | Eng={m['eng_global_auc']:.4f} (WU={m['eng_within_user_auc']:.4f}, PR={m['eng_pr_auc']:.4f}) | "
            f"Deep={m['deep_global_auc']:.4f} (WU={m['deep_within_user_auc']:.4f}) | NMAE={m['rel_nmae']:.4f} | "
            f"fold WU={fsum['eng_within_user_auc']['mean']:.4f}±{fsum['eng_within_user_auc']['std']:.4f}", flush=True
        )

    with open(OUT_RES / "cold_start_transfer.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[06] Saved {OUT_RES / 'cold_start_transfer.json'} | Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
