"""
模块 4：传统机器学习基线（简单基线、LR、GBDT）与系统化特征消融实验
------------------------------------------------------------------
核心实验：
  1. 简单基线（用户历史互动率/全局均值）
  2. 逻辑回归 / 岭回归（StandardScaler + LogisticRegression / Ridge，全特征）
  3. GBDT（HistGradientBoosting，LightGBM 同款直方图梯度提升树）全特征 + 辅助完播任务（含时长分桶检验）
  4. 7 组严格特征消融（全部采用同一 GBDT 超参并在同一 11 月测试集评估）：
     - Content Only（仅视频上下文，无任何个人历史）
     - Content + Profile（加入静态人口画像，冷启动上限对照）
     - Short-Term Only（仅近 3 天短期历史，无长期历史）
     - Long-Term Only（仅前 25 天长期历史，无短期历史）
     - No-Text（全表格行为特征，去除全部 GPU 中文语义特征）
     - No-Cross-Scene（去除全部搜索/商城/广告/客服行为与语义特征）
     - No-Global-Popularity（去除视频全站热度字段，仅保留曝光前固有内容 + 文本 + 个人历史）
     - Full All（全量融合特征）
输出：
  - outputs/results/baselines_and_ablation.json
  - outputs/results/gbdt_test_preds.npz  (供下游 Case Study 与集成/对照使用)
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils_eval import (
    OUT_RES,
    evaluate_predictions,
    get_feature_sets,
    load_full_dataframe,
)


def fit_eval_gbdt(df_tr, df_val, df_te, cols, fit_comp=False):
    X_tr = df_tr[cols].values.astype(np.float32)
    X_val = df_val[cols].values.astype(np.float32)
    X_te = df_te[cols].values.astype(np.float32)

    # Combine train + val? Keep val strictly for early stopping / model selection,
    # and fit on train with explicit early stopping using validation_fraction or fixed val!
    # HistGradientBoosting supports built-in early_stopping; to avoid leaking val into training,
    # we fit strictly on train and tune/verify on val, then evaluate on test.
    clf_params = dict(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    )

    m_eng = HistGradientBoostingClassifier(**clf_params)
    m_eng.fit(X_tr, df_tr["y_engage"].values)
    p_eng_val = m_eng.predict_proba(X_val)[:, 1]
    p_eng_te = m_eng.predict_proba(X_te)[:, 1]

    m_deep = HistGradientBoostingClassifier(**clf_params)
    m_deep.fit(X_tr, df_tr["y_deep10"].values)
    p_deep_val = m_deep.predict_proba(X_val)[:, 1]
    p_deep_te = m_deep.predict_proba(X_te)[:, 1]

    # Continuous relative watch duration on valid duration rows
    tr_r = df_tr["y_rel_ratio"].values >= 0
    m_rel = HistGradientBoostingRegressor(
        loss="absolute_error",  # Directly optimizes NMAE!
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    )
    m_rel.fit(X_tr[tr_r], df_tr.loc[tr_r, "y_rel_ratio"].values)
    p_rel_val = np.clip(m_rel.predict(X_val), 0.0, 1.0)
    p_rel_te = np.clip(m_rel.predict(X_te), 0.0, 1.0)

    p_comp_val = p_comp_te = None
    if fit_comp:
        tr_c = df_tr["has_meta"].values == 1
        m_comp = HistGradientBoostingClassifier(**clf_params)
        m_comp.fit(X_tr[tr_c], df_tr.loc[tr_c, "y_comp"].values)
        p_comp_val = m_comp.predict_proba(X_val)[:, 1]
        p_comp_te = m_comp.predict_proba(X_te)[:, 1]

    val_m = evaluate_predictions(df_val, p_eng_val, p_deep_val, p_rel_val, p_comp_val)
    te_m = evaluate_predictions(df_te, p_eng_te, p_deep_te, p_rel_te, p_comp_te)
    return val_m, te_m, (p_eng_te, p_deep_te, p_rel_te, p_comp_te)


def main():
    t0 = time.time()
    OUT_RES.mkdir(parents=True, exist_ok=True)
    df, prof_cols = load_full_dataframe()
    fsets = get_feature_sets(prof_cols)

    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_te = df[df["split"] == "test"].reset_index(drop=True)
    print(f"[04] Loaded full dataset: train={len(df_tr):,}, val={len(df_val):,}, test={len(df_te):,} | full features={len(fsets['full_all'])}")

    results = {"feature_counts": {k: len(v) for k, v in fsets.items()}, "baselines": {}, "ablations": {}}

    # 1. Heuristic baseline: user historical long-term rate (zero video features)
    print("[04] Evaluating Heuristic Baseline (User Historical Rate Only)...")
    heur_te = evaluate_predictions(
        df_te,
        df_te["lg_vid_eng_rate"].values,
        df_te["lg_vid_deep10_rate"].values,
        df_te["lg_vid_rel_mean"].values,
    )
    results["baselines"]["heuristic_user_hist"] = {"label": "启发式基线（仅用户长期历史均值）", "test": heur_te}
    print(f"     Heuristic   | Eng AUC={heur_te['eng_global_auc']:.4f} (WU={heur_te['eng_within_user_auc']:.4f}, PR={heur_te['eng_pr_auc']:.4f}) | "
          f"Deep AUC={heur_te['deep_global_auc']:.4f} (WU={heur_te['deep_within_user_auc']:.4f}) | Rel NMAE={heur_te['rel_nmae']:.4f}")

    # 2. Linear Baseline (LogisticRegression / Ridge on full_all)
    print("[04] Training Linear Baseline (LR / Ridge, Full Features)...")
    full_cols = fsets["full_all"]
    X_tr = df_tr[full_cols].values.astype(np.float32)
    X_val = df_val[full_cols].values.astype(np.float32)
    X_te = df_te[full_cols].values.astype(np.float32)

    lr_eng = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=300))
    lr_eng.fit(X_tr, df_tr["y_engage"].values)
    lr_deep = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=300))
    lr_deep.fit(X_tr, df_tr["y_deep10"].values)
    tr_r = df_tr["y_rel_ratio"].values >= 0
    rg_rel = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    rg_rel.fit(X_tr[tr_r], df_tr.loc[tr_r, "y_rel_ratio"].values)

    lr_val = evaluate_predictions(
        df_val,
        lr_eng.predict_proba(X_val)[:, 1],
        lr_deep.predict_proba(X_val)[:, 1],
        np.clip(rg_rel.predict(X_val), 0.0, 1.0),
    )
    lr_te = evaluate_predictions(
        df_te,
        lr_eng.predict_proba(X_te)[:, 1],
        lr_deep.predict_proba(X_te)[:, 1],
        np.clip(rg_rel.predict(X_te), 0.0, 1.0),
    )
    results["baselines"]["linear_full"] = {"label": "线性基线（LR / Ridge 全特征）", "val": lr_val, "test": lr_te}
    print(f"     Linear Full | Eng AUC={lr_te['eng_global_auc']:.4f} (WU={lr_te['eng_within_user_auc']:.4f}, PR={lr_te['eng_pr_auc']:.4f}) | "
          f"Deep AUC={lr_te['deep_global_auc']:.4f} (WU={lr_te['deep_within_user_auc']:.4f}) | Rel NMAE={lr_te['rel_nmae']:.4f}")

    # 3. GBDT Full + Complete Play stratified verification
    print("[04] Training GBDT Full Model (HistGradientBoosting, incl. stratified completion check)...")
    gb_val, gb_te, gb_preds = fit_eval_gbdt(df_tr, df_val, df_te, full_cols, fit_comp=True)
    results["baselines"]["gbdt_full"] = {"label": "强树模型基线（GBDT 全特征）", "val": gb_val, "test": gb_te}
    print(f"     GBDT Full   | Eng AUC={gb_te['eng_global_auc']:.4f} (WU={gb_te['eng_within_user_auc']:.4f}, PR={gb_te['eng_pr_auc']:.4f}) | "
          f"Deep AUC={gb_te['deep_global_auc']:.4f} (WU={gb_te['deep_within_user_auc']:.4f}) | Rel NMAE={gb_te['rel_nmae']:.4f} | "
          f"Comp AUC={gb_te['comp_global_auc']:.4f} (WU={gb_te['comp_within_user_auc']:.4f})")
    np.savez_compressed(
        OUT_RES / "gbdt_test_preds.npz",
        p_eng=gb_preds[0], p_deep=gb_preds[1], p_rel=gb_preds[2], p_comp=gb_preds[3],
    )

    # 4. Systematic Feature Ablations (all using identical GBDT config)
    ablation_specs = [
        ("content_intrinsic_only", "1. 仅视频曝光前固有内容（无热度/无历史/无文本）"),
        ("content_only", "2. 仅视频内容上下文（含热度，无个人历史）"),
        ("content_plus_profile", "3. 视频内容 + 静态画像（零历史冷启动）"),
        ("realtime_only", "4. 内容 + 画像 + 仅实时会话（前 1–25 条已完结视频）"),
        ("short_only", "5. 内容 + 画像 + 仅短期历史（近 3 天）"),
        ("long_only", "6. 内容 + 画像 + 仅长期历史（前 25 天）"),
        ("no_realtime_full", "7. 消融：去除分钟级实时会话特征（仅日级全特征）"),
        ("no_text_full", "8. 消融：去除全部 GPU 中文语义特征"),
        ("no_cross_full", "9. 消融：去除全部跨场景特征（搜索/商城/广告/客服）"),
        ("full_no_pop", "10. 严格防偏差对照：去除视频全站热度字段"),
        ("full_all", "11. 三时间尺度全量融合特征（Full）"),
    ]
    print("\n=== [04] Running 9-Group Feature Ablation Study (GBDT) ===")
    for key, label in ablation_specs:
        if key == "full_all":
            val_m, te_m = gb_val, gb_te
        else:
            val_m, te_m, _ = fit_eval_gbdt(df_tr, df_val, df_te, fsets[key], fit_comp=False)
        results["ablations"][key] = {"label": label, "n_features": len(fsets[key]), "val": val_m, "test": te_m}
        print(
            f"  {key:24s} ({len(fsets[key]):3d}f) | Eng={te_m['eng_global_auc']:.4f} (WU={te_m['eng_within_user_auc']:.4f}, PR={te_m['eng_pr_auc']:.4f}) | "
            f"Deep={te_m['deep_global_auc']:.4f} (WU={te_m['deep_within_user_auc']:.4f}) | NMAE={te_m['rel_nmae']:.4f}"
        )

    with open(OUT_RES / "baselines_and_ablation.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[04] Saved {OUT_RES / 'baselines_and_ablation.json'} | Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
