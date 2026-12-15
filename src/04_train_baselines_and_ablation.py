"""
模块 4（LightGBM 极速终极版）：4 倍训练集下的基线对比、12 组特征消融与深度多树集成 LightGBM
---------------------------------------------------------------------------------------------
核心实验：
  1. 启发式基线：(a) 仅用户长期历史均值；(b) 实时会话强启发式（最近 10 条视频的互动/深看率）
  2. 线性基线（LR / Ridge 全特征）
  3. 标准 LightGBM 全特征 + 12 组严格特征消融（全部采用同一树深与超参，严格公平）；
     各组测试集预测保存到 ablation_test_preds.npz，供 10_significance_and_robustness.py 做用户级配对检验
  4. 旗舰深度 3 模型多样化 LightGBM 集成（leaf=63 / leaf=127 / extra_trees leaf=47，原生 L1 回归直击 NMAE）：
     - Stage 1: 严格在 train 内部划分早停、不触碰 val，产出不含 val 信息的 gbdt_val_preds.npz（供 05 做 val 寻优权重的敏感性分析）
     - Stage 2: 按锁定的最佳迭代轮数在 train+val (<=11/02，严格因果) 上全量重训，产出 gbdt_test_preds.npz
  5. 跨场景实时序列局部切片 A/B 对照（带用户级 bootstrap 置信区间）
     + 反事实时间/顺序敏感度（在全部测试样本上扰动，属于“模型敏感度”，不是因果效应估计）

口径说明：视频全站热度计数已扣除本人本次行为（utils_eval.remove_own_action_from_counters），
评估同时给出剔除 11 月重复曝光样本后的指标（*_norepeat）。
"""

import json
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils_eval import (
    OUT_RES,
    cluster_bootstrap_metric_diff,
    evaluate_predictions,
    get_feature_sets,
    in_post_event_window,
    load_full_dataframe,
    paired_within_user_test,
)

warnings.filterwarnings("ignore", category=UserWarning)


def make_internal_split(n: int, seed: int = 42, val_frac: float = 0.10):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_val = int(n * val_frac)
    return perm[n_val:], perm[:n_val]


def fit_eval_lgb(df_tr, df_val, df_te, cols, fit_comp=False):
    """标准单树 LightGBM（用于 12 组特征消融的严格公平对照，严格 train 内部早停）。"""
    X_tr = df_tr[cols].values.astype(np.float32)
    X_val = df_val[cols].values.astype(np.float32)
    X_te = df_te[cols].values.astype(np.float32)

    ye_tr = df_tr["y_engage"].values
    yd_tr = df_tr["y_deep10"].values
    yr_tr = df_tr["y_rel_ratio"].values

    idx_fit, idx_es = make_internal_split(len(X_tr), seed=42, val_frac=0.10)
    base_kw = dict(
        n_estimators=450,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        n_jobs=-1,
        verbosity=-1,
        force_col_wise=True,
        random_state=42,
    )
    cb = [lgb.early_stopping(30, verbose=False)]

    m_eng = lgb.LGBMClassifier(**base_kw)
    m_eng.fit(X_tr[idx_fit], ye_tr[idx_fit], eval_set=[(X_tr[idx_es], ye_tr[idx_es])], callbacks=cb)
    p_eng_val = m_eng.predict_proba(X_val)[:, 1]
    p_eng_te = m_eng.predict_proba(X_te)[:, 1]

    m_deep = lgb.LGBMClassifier(**base_kw)
    m_deep.fit(X_tr[idx_fit], yd_tr[idx_fit], eval_set=[(X_tr[idx_es], yd_tr[idx_es])], callbacks=cb)
    p_deep_val = m_deep.predict_proba(X_val)[:, 1]
    p_deep_te = m_deep.predict_proba(X_te)[:, 1]

    tr_r = yr_tr >= 0
    X_tr_r, y_tr_r = X_tr[tr_r], yr_tr[tr_r]
    ir_fit, ir_es = make_internal_split(len(X_tr_r), seed=42, val_frac=0.10)
    m_rel = lgb.LGBMRegressor(objective="regression_l1", **base_kw)
    m_rel.fit(X_tr_r[ir_fit], y_tr_r[ir_fit], eval_set=[(X_tr_r[ir_es], y_tr_r[ir_es])], callbacks=cb)
    p_rel_val = np.clip(m_rel.predict(X_val), 0.0, 1.0)
    p_rel_te = np.clip(m_rel.predict(X_te), 0.0, 1.0)

    p_comp_val = p_comp_te = None
    if fit_comp:
        tr_c = df_tr["has_meta"].values == 1
        X_tr_c, y_tr_c = X_tr[tr_c], df_tr.loc[tr_c, "y_comp"].values
        ic_fit, ic_es = make_internal_split(len(X_tr_c), seed=42, val_frac=0.10)
        m_comp = lgb.LGBMClassifier(**base_kw)
        m_comp.fit(X_tr_c[ic_fit], y_tr_c[ic_fit], eval_set=[(X_tr_c[ic_es], y_tr_c[ic_es])], callbacks=cb)
        p_comp_val = m_comp.predict_proba(X_val)[:, 1]
        p_comp_te = m_comp.predict_proba(X_te)[:, 1]

    val_m = evaluate_predictions(df_val, p_eng_val, p_deep_val, p_rel_val, p_comp_val)
    te_m = evaluate_predictions(df_te, p_eng_te, p_deep_te, p_rel_te, p_comp_te)
    return val_m, te_m, (p_eng_te, p_deep_te, p_rel_te, p_comp_te), (m_eng, m_deep, m_rel)


def fit_tuned_lgb_ensemble(df_tr, df_val, df_te, cols):
    """
    旗舰深度 3 模型多样化 LightGBM 集成（leaf=63 / leaf=127 / extra_trees leaf=47）：
      Stage 1: 严格在 train 内部早停（完全不触碰 val），生成 val 预测（主结果的融合权重固定 50/50，val 寻优权重只作敏感性分析）
      Stage 2: 使用锁定的精确迭代轮数在 train+val (<=11/02) 上因果重训，生成最终 11 月 test 预测
    """
    X_tr = df_tr[cols].values.astype(np.float32)
    X_val = df_val[cols].values.astype(np.float32)
    X_te = df_te[cols].values.astype(np.float32)
    X_tv = np.vstack([X_tr, X_val])

    ye_tr, ye_val = df_tr["y_engage"].values, df_val["y_engage"].values
    yd_tr, yd_val = df_tr["y_deep10"].values, df_val["y_deep10"].values
    yr_tr, yr_val = df_tr["y_rel_ratio"].values, df_val["y_rel_ratio"].values
    yc_tr, yc_val = df_tr["y_comp"].values, df_val["y_comp"].values
    hm_tr, hm_val = df_tr["has_meta"].values == 1, df_val["has_meta"].values == 1

    ye_tv = np.concatenate([ye_tr, ye_val])
    yd_tv = np.concatenate([yd_tr, yd_val])
    yr_tv = np.concatenate([yr_tr, yr_val])
    yc_tv = np.concatenate([yc_tr, yc_val])
    hm_tv = np.concatenate([hm_tr, hm_val])

    common = dict(subsample=0.80, subsample_freq=1, n_jobs=-1, verbosity=-1, force_col_wise=True)
    configs = [
        dict(num_leaves=63, min_child_samples=50, learning_rate=0.03, n_estimators=1200, colsample_bytree=0.70, reg_alpha=1.0, reg_lambda=3.0, random_state=42, **common),
        dict(num_leaves=127, min_child_samples=80, learning_rate=0.025, n_estimators=1200, colsample_bytree=0.60, reg_alpha=2.0, reg_lambda=6.0, random_state=1024, **common),
        dict(num_leaves=47, min_child_samples=40, learning_rate=0.03, n_estimators=1200, colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=2.0, extra_trees=True, random_state=2026, **common),
    ]

    pe_val_ens = np.zeros(len(df_val), dtype=np.float64)
    pd_val_ens = np.zeros(len(df_val), dtype=np.float64)
    pr_val_ens = np.zeros(len(df_val), dtype=np.float64)

    pe_te_tronly = np.zeros(len(df_te), dtype=np.float64)
    pd_te_tronly = np.zeros(len(df_te), dtype=np.float64)
    pr_te_tronly = np.zeros(len(df_te), dtype=np.float64)

    pe_te_refit = np.zeros(len(df_te), dtype=np.float64)
    pd_te_refit = np.zeros(len(df_te), dtype=np.float64)
    pr_te_refit = np.zeros(len(df_te), dtype=np.float64)
    pc_te_refit = np.zeros(len(df_te), dtype=np.float64)

    n_cfg = len(configs)
    tr_r = yr_tr >= 0
    tv_r = yr_tv >= 0
    X_tr_r, y_tr_r = X_tr[tr_r], yr_tr[tr_r]
    X_tv_r, y_tv_r = X_tv[tv_r], yr_tv[tv_r]
    X_tr_c, y_tr_c = X_tr[hm_tr], yc_tr[hm_tr]
    X_tv_c, y_tv_c = X_tv[hm_tv], yc_tv[hm_tv]
    cb = [lgb.early_stopping(45, verbose=False)]

    for ci, cfg in enumerate(configs):
        tc0 = time.time()
        idx_fit, idx_es = make_internal_split(len(X_tr), seed=cfg["random_state"], val_frac=0.10)
        ir_fit, ir_es = make_internal_split(len(X_tr_r), seed=cfg["random_state"], val_frac=0.10)

        # 1. Engage
        m_e = lgb.LGBMClassifier(**cfg)
        m_e.fit(X_tr[idx_fit], ye_tr[idx_fit], eval_set=[(X_tr[idx_es], ye_tr[idx_es])], callbacks=cb)
        pe_val_ens += m_e.predict_proba(X_val)[:, 1] / n_cfg
        pe_te_tronly += m_e.predict_proba(X_te)[:, 1] / n_cfg
        best_it_e = max(80, int(m_e.best_iteration_ * 1.08))

        m_e_tv = lgb.LGBMClassifier(**{**cfg, "n_estimators": best_it_e})
        m_e_tv.fit(X_tv, ye_tv)
        pe_te_refit += m_e_tv.predict_proba(X_te)[:, 1] / n_cfg

        # 2. Deep10
        m_d = lgb.LGBMClassifier(**cfg)
        m_d.fit(X_tr[idx_fit], yd_tr[idx_fit], eval_set=[(X_tr[idx_es], yd_tr[idx_es])], callbacks=cb)
        pd_val_ens += m_d.predict_proba(X_val)[:, 1] / n_cfg
        pd_te_tronly += m_d.predict_proba(X_te)[:, 1] / n_cfg
        best_it_d = max(80, int(m_d.best_iteration_ * 1.08))

        m_d_tv = lgb.LGBMClassifier(**{**cfg, "n_estimators": best_it_d})
        m_d_tv.fit(X_tv, yd_tv)
        pd_te_refit += m_d_tv.predict_proba(X_te)[:, 1] / n_cfg

        # 3. Continuous Relative Watch Duration (Native LightGBM L1 objective!)
        m_r = lgb.LGBMRegressor(objective="regression_l1", **cfg)
        m_r.fit(X_tr_r[ir_fit], y_tr_r[ir_fit], eval_set=[(X_tr_r[ir_es], y_tr_r[ir_es])], callbacks=cb)
        pr_val_ens += np.clip(m_r.predict(X_val), 0.0, 1.0) / n_cfg
        pr_te_tronly += np.clip(m_r.predict(X_te), 0.0, 1.0) / n_cfg
        best_it_r = max(80, int(m_r.best_iteration_ * 1.08))

        m_r_tv = lgb.LGBMRegressor(objective="regression_l1", **{**cfg, "n_estimators": best_it_r})
        m_r_tv.fit(X_tv_r, y_tv_r)
        pr_te_refit += np.clip(m_r_tv.predict(X_te), 0.0, 1.0) / n_cfg

        # 4. Completion (first 2 configs for clean stratified verification)
        if ci < 2:
            ic_fit, ic_es = make_internal_split(len(X_tr_c), seed=cfg["random_state"], val_frac=0.10)
            m_c = lgb.LGBMClassifier(**cfg)
            m_c.fit(X_tr_c[ic_fit], y_tr_c[ic_fit], eval_set=[(X_tr_c[ic_es], y_tr_c[ic_es])], callbacks=cb)
            best_it_c = max(80, int(m_c.best_iteration_ * 1.08))
            m_c_tv = lgb.LGBMClassifier(**{**cfg, "n_estimators": best_it_c})
            m_c_tv.fit(X_tv_c, y_tv_c)
            pc_te_refit += m_c_tv.predict_proba(X_te)[:, 1] / 2.0

        print(f"     LightGBM #{ci+1} (leaves={cfg['num_leaves']:3d}): iters(eng={best_it_e}, deep={best_it_d}, rel={best_it_r}) | {time.time()-tc0:.1f}s")

    val_m = evaluate_predictions(df_val, pe_val_ens, pd_val_ens, pr_val_ens)
    te_tronly_m = evaluate_predictions(df_te, pe_te_tronly, pd_te_tronly, pr_te_tronly)
    te_refit_m = evaluate_predictions(df_te, pe_te_refit, pd_te_refit, pr_te_refit, pc_te_refit)
    return (
        val_m,
        te_tronly_m,
        te_refit_m,
        (pe_val_ens, pd_val_ens, pr_val_ens),
        (pe_te_refit, pd_te_refit, pr_te_refit, pc_te_refit),
        (pe_te_tronly, pd_te_tronly, pr_te_tronly),
    )


def compute_post_cross_slices(df_te: pd.DataFrame, gb_preds, no_rtx_preds) -> dict:
    s_search = df_te["rt_x_steps_since_search"].values
    s_mall = df_te["rt_x_steps_since_mall"].values
    s_cs = df_te["rt_x_steps_since_cs"].values
    same_day_x = (df_te["rt_x_same_day_search"].values > 0) | (df_te["rt_x_same_day_mall"].values > 0) | (df_te["rt_x_same_day_cs"].values > 0)
    slice_defs = [
        ("post_cross_10v", "刚发生搜索/商城/客服后前 10 条视频内（steps < 10）", in_post_event_window(s_search, 10) | in_post_event_window(s_mall, 10) | in_post_event_window(s_cs, 10)),
        ("post_cross_25v", "刚发生搜索/商城/客服后前 25 条视频内（steps < 25）", in_post_event_window(s_search, 25) | in_post_event_window(s_mall, 25) | in_post_event_window(s_cs, 25)),
        ("post_search_10v", "刚搜索后前 10 条视频内（steps < 10）", in_post_event_window(s_search, 10)),
        ("post_mall_10v", "刚逛商城后前 10 条视频内（steps < 10）", in_post_event_window(s_mall, 10)),
        ("same_day_cross", "当日已发生过搜索/商城/客服后的视频", same_day_x),
    ]
    slice_comp = {}
    for skey, slabel, mask in slice_defs:
        sub = df_te.loc[mask].reset_index(drop=True)
        m_old = evaluate_predictions(sub, no_rtx_preds[0][mask], no_rtx_preds[1][mask], no_rtx_preds[2][mask])
        m_new = evaluate_predictions(sub, gb_preds[0][mask], gb_preds[1][mask], gb_preds[2][mask])
        u_s, ye_s, yd_s = sub["uid"].values, sub["y_engage"].values, sub["y_deep10"].values
        sig = {
            "eng_global_auc_diff": cluster_bootstrap_metric_diff(u_s, ye_s, gb_preds[0][mask], no_rtx_preds[0][mask], "roc_auc", n_boot=1000, seed=1),
            "eng_pr_auc_diff": cluster_bootstrap_metric_diff(u_s, ye_s, gb_preds[0][mask], no_rtx_preds[0][mask], "pr_auc", n_boot=1000, seed=2),
            "deep_global_auc_diff": cluster_bootstrap_metric_diff(u_s, yd_s, gb_preds[1][mask], no_rtx_preds[1][mask], "roc_auc", n_boot=1000, seed=3),
            "eng_within_user_auc_diff": paired_within_user_test(u_s, ye_s, gb_preds[0][mask], no_rtx_preds[0][mask]),
        }
        slice_comp[skey] = {
            "label": slabel, "n": int(mask.sum()), "n_users": int(np.unique(u_s).size),
            "without_rt_cross": m_old, "with_rt_cross": m_new, "significance": sig,
        }
        ea = sig["eng_global_auc_diff"]
        print(
            f"  {skey:16s} (n={mask.sum():5d}) | Eng AUC: {m_old['eng_global_auc']:.4f}->{m_new['eng_global_auc']:.4f} "
            f"[Δ95%CI {ea['ci_low']:+.4f},{ea['ci_high']:+.4f}] "
            f"(PR: {m_old['eng_pr_auc']:.4f}->{m_new['eng_pr_auc']:.4f}) | "
            f"Deep AUC: {m_old['deep_global_auc']:.4f}->{m_new['deep_global_auc']:.4f} | "
            f"NMAE: {m_old['rel_nmae']:.4f}->{m_new['rel_nmae']:.4f}"
        )
    return slice_comp


def main():
    t0 = time.time()
    OUT_RES.mkdir(parents=True, exist_ok=True)
    df, prof_cols = load_full_dataframe()
    fsets = get_feature_sets(prof_cols)

    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_te = df[df["split"] == "test"].reset_index(drop=True)

    if "--only-post-cross-slices" in sys.argv:
        print("[04] Recomputing post_cross_slice_comparison with strict window & n_boot=1000...")
        abl = np.load(OUT_RES / "ablation_test_preds.npz")
        gb_preds = tuple(abl[f"abl_full_all__{t}"].astype(np.float64) for t in ("eng", "deep", "rel"))
        no_rtx_preds = tuple(abl[f"abl_no_rt_cross_seq__{t}"].astype(np.float64) for t in ("eng", "deep", "rel"))
        with open(OUT_RES / "baselines_and_ablation.json", "r", encoding="utf-8") as f:
            results = json.load(f)
        results["post_cross_slice_comparison"] = compute_post_cross_slices(df_te, gb_preds, no_rtx_preds)
        with open(OUT_RES / "baselines_and_ablation.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"[04] Updated post_cross_slice_comparison in baselines_and_ablation.json | Elapsed: {time.time() - t0:.1f}s")
        return
    n_full = len(fsets["full_all"])
    print(f"[04] Loaded 4x-train dataset: train={len(df_tr):,}, val={len(df_val):,}, test={len(df_te):,} | full features={n_full}")

    results = {"feature_counts": {k: len(v) for k, v in fsets.items()}, "baselines": {}, "ablations": {}}

    # 1. Heuristic baseline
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

    # 1b. 强启发式：只看本次会话最近 10 条视频的互动率 / 深看率 / 相对时长中位数（不训练任何模型）
    heur_rt = evaluate_predictions(
        df_te,
        df_te["rt_r10_eng_rate"].values,
        df_te["rt_r10_deep10_rate"].values,
        df_te["exp_rel_r10_med"].values,
    )
    results["baselines"]["heuristic_realtime_r10"] = {"label": "强启发式（最近 10 条视频互动/深看率）", "test": heur_rt}
    print(f"     Heur RT-r10 | Eng AUC={heur_rt['eng_global_auc']:.4f} (WU={heur_rt['eng_within_user_auc']:.4f}, PR={heur_rt['eng_pr_auc']:.4f}) | "
          f"Deep AUC={heur_rt['deep_global_auc']:.4f} (WU={heur_rt['deep_within_user_auc']:.4f}) | Rel NMAE={heur_rt['rel_nmae']:.4f}")
    saved_preds = {}

    # 2. Linear Baseline (LR / Ridge)
    print(f"[04] Training Linear Baseline (LR / Ridge, {n_full}f)...")
    full_cols = fsets["full_all"]
    X_tr = df_tr[full_cols].values.astype(np.float32)
    X_val = df_val[full_cols].values.astype(np.float32)
    X_te = df_te[full_cols].values.astype(np.float32)

    lr_eng = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=150))
    lr_eng.fit(X_tr, df_tr["y_engage"].values)
    lr_deep = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=150))
    lr_deep.fit(X_tr, df_tr["y_deep10"].values)
    tr_r = df_tr["y_rel_ratio"].values >= 0
    rg_rel = make_pipeline(StandardScaler(), Ridge(alpha=150.0))
    rg_rel.fit(X_tr[tr_r], df_tr.loc[tr_r, "y_rel_ratio"].values)

    lr_val = evaluate_predictions(
        df_val,
        lr_eng.predict_proba(X_val)[:, 1],
        lr_deep.predict_proba(X_val)[:, 1],
        np.clip(rg_rel.predict(X_val), 0.0, 1.0),
    )
    lr_te_preds = (
        lr_eng.predict_proba(X_te)[:, 1],
        lr_deep.predict_proba(X_te)[:, 1],
        np.clip(rg_rel.predict(X_te), 0.0, 1.0),
    )
    lr_te = evaluate_predictions(df_te, *lr_te_preds)
    saved_preds["linear_full"] = lr_te_preds
    results["baselines"]["linear_full"] = {"label": f"线性基线（LR / Ridge {n_full}维全特征）", "val": lr_val, "test": lr_te}
    print(f"     Linear Full | Eng AUC={lr_te['eng_global_auc']:.4f} (WU={lr_te['eng_within_user_auc']:.4f}, PR={lr_te['eng_pr_auc']:.4f}) | "
          f"Deep AUC={lr_te['deep_global_auc']:.4f} (WU={lr_te['deep_within_user_auc']:.4f}) | Rel NMAE={lr_te['rel_nmae']:.4f}")

    # 3. Standard LightGBM (for clean ablation benchmark + counterfactual sensitivity)
    print(f"[04] Training Standard LightGBM ({n_full}f, ablation anchor)...")
    gb_val, gb_te, gb_preds, gb_models = fit_eval_lgb(df_tr, df_val, df_te, full_cols, fit_comp=True)
    results["baselines"]["gbdt_std"] = {"label": f"标准单树 LightGBM（{n_full}维，train-only）", "val": gb_val, "test": gb_te}
    print(f"     LGBM Std    | Eng AUC={gb_te['eng_global_auc']:.4f} (WU={gb_te['eng_within_user_auc']:.4f}, PR={gb_te['eng_pr_auc']:.4f}) | "
          f"Deep AUC={gb_te['deep_global_auc']:.4f} (WU={gb_te['deep_within_user_auc']:.4f}, Acc={gb_te['deep_acc_05']*100:.2f}%) | Rel NMAE={gb_te['rel_nmae']:.4f}")

    # 4. Flagship Tuned Multi-Depth LightGBM Ensemble (train-only val + causal train+val refit)
    print(f"\n[04] Training Flagship Tuned Multi-Depth LightGBM Ensemble (3 depths × causal train+val refit, {n_full}f)...")
    t_val_m, t_te_tronly_m, t_te_refit_m, val_preds_t, te_preds_t, te_tronly_preds_t = fit_tuned_lgb_ensemble(df_tr, df_val, df_te, full_cols)
    saved_preds["gbdt_tuned_tronly"] = te_tronly_preds_t
    results["baselines"]["gbdt_tuned_tronly"] = {"label": f"深度多树集成 LightGBM（{n_full}维，train-only）", "val": t_val_m, "test": t_te_tronly_m}
    results["baselines"]["gbdt_full"] = {"label": f"强树模型（深度多树集成 LightGBM · {n_full}维全特征）", "val": t_val_m, "test": t_te_refit_m}
    print(f"     LGBM Tuned (train-only) | Eng={t_te_tronly_m['eng_global_auc']:.4f} (WU={t_te_tronly_m['eng_within_user_auc']:.4f}, PR={t_te_tronly_m['eng_pr_auc']:.4f}) | "
          f"Deep={t_te_tronly_m['deep_global_auc']:.4f} (WU={t_te_tronly_m['deep_within_user_auc']:.4f}, Acc={t_te_tronly_m['deep_acc_05']*100:.2f}%) | NMAE={t_te_tronly_m['rel_nmae']:.4f}")
    print(f"  >> LGBM Tuned (Refit<=11/2)| Eng={t_te_refit_m['eng_global_auc']:.4f} (WU={t_te_refit_m['eng_within_user_auc']:.4f}, PR={t_te_refit_m['eng_pr_auc']:.4f}) | "
          f"Deep={t_te_refit_m['deep_global_auc']:.4f} (WU={t_te_refit_m['deep_within_user_auc']:.4f}, Acc={t_te_refit_m['deep_acc_05']*100:.2f}%) | NMAE={t_te_refit_m['rel_nmae']:.4f} | "
          f"Comp={t_te_refit_m['comp_global_auc']:.4f} (WU={t_te_refit_m['comp_within_user_auc']:.4f})")

    np.savez_compressed(
        OUT_RES / "gbdt_val_preds.npz",
        p_eng=val_preds_t[0], p_deep=val_preds_t[1], p_rel=val_preds_t[2],
    )
    np.savez_compressed(
        OUT_RES / "gbdt_test_preds.npz",
        p_eng=te_preds_t[0], p_deep=te_preds_t[1], p_rel=te_preds_t[2], p_comp=te_preds_t[3],
    )

    # 5. Systematic 12-Group Feature Ablations (identical standard LightGBM config for 100% controlled comparison)
    ablation_specs = [
        ("content_intrinsic_only", "1. 仅视频曝光前固有内容（无热度/无历史/无文本）"),
        ("content_only", "2. 仅视频内容上下文（含热度/负反馈，无个人历史）"),
        ("content_plus_profile", "3. 视频内容 + 静态画像（零历史）"),
        ("realtime_only", "4. 内容 + 画像 + 仅全场景实时序列（分钟级）"),
        ("short_only", "5. 内容 + 画像 + 仅短期历史（近 3 天）"),
        ("long_only", "6. 内容 + 画像 + 仅长期历史（前 25 天）"),
        ("no_realtime_full", "7. 消融：去除全部实时序列（仅日级历史）"),
        ("no_rt_cross_seq", "8. 消融：去除跨场景实时顺序（仅视频实时）"),
        ("no_text_full", "9. 消融：去除全部 GPU 中文语义特征"),
        ("no_cross_full", "10. 消融：去除全部跨场景特征（日级+实时）"),
        ("full_no_pop", "11. 严格防偏差对照：去除视频全站热度字段"),
        ("full_all", f"12. 全场景三时间尺度全量融合（{n_full} 维 Full）"),
    ]
    print("\n=== [04] Running 12-Group Feature Ablation Study (Controlled Standard LightGBM, 4x Train) ===")
    no_rtx_preds = None
    for key, label in ablation_specs:
        if key == "full_all":
            val_m, te_m, pr_k = gb_val, gb_te, gb_preds
        else:
            val_m, te_m, pr_k, _ = fit_eval_lgb(df_tr, df_val, df_te, fsets[key], fit_comp=False)
            if key == "no_rt_cross_seq":
                no_rtx_preds = pr_k
        saved_preds[f"abl_{key}"] = pr_k[:3]
        results["ablations"][key] = {"label": label, "n_features": len(fsets[key]), "val": val_m, "test": te_m}
        print(
            f"  {key:24s} ({len(fsets[key]):3d}f) | Eng={te_m['eng_global_auc']:.4f} (WU={te_m['eng_within_user_auc']:.4f}, PR={te_m['eng_pr_auc']:.4f}) | "
            f"Deep={te_m['deep_global_auc']:.4f} (WU={te_m['deep_within_user_auc']:.4f}) | NMAE={te_m['rel_nmae']:.4f}"
        )

    # 测试集逐样本预测落盘（float32），供显著性脚本做用户级配对检验
    np.savez_compressed(
        OUT_RES / "ablation_test_preds.npz",
        **{f"{k}__{t}": np.asarray(v[i], dtype=np.float32) for k, v in saved_preds.items() for i, t in enumerate(("eng", "deep", "rel"))},
    )
    print(f"[04] Saved per-row test predictions of {len(saved_preds)} models to {OUT_RES / 'ablation_test_preds.npz'}")

    # 6. Local Slice A/B Comparison: Without vs With Unified Cross-Scene Real-Time Order
    print("\n=== [04] Local Slice A/B Comparison (Without vs With Unified Cross-Scene Real-Time Order) ===")
    results["post_cross_slice_comparison"] = compute_post_cross_slices(df_te, gb_preds, no_rtx_preds)

    # 7. Counterfactual Timing/Order Sensitivity Check（模型敏感度：在全部测试样本上做成对特征扰动）
    print(f"\n=== [04] Counterfactual Timing & Order Sensitivity Test (LightGBM {n_full}f, all test rows) ===")
    m_eng_f, m_deep_f, m_rel_f = gb_models
    sample_te = df_te
    col_idx = {c: i for i, c in enumerate(full_cols)}
    X_base = sample_te[full_cols].values.astype(np.float32)
    uid_s = sample_te["uid"].values

    def perturb_diff(updates_a: dict, updates_b: dict):
        Xa = X_base.copy()
        Xb = X_base.copy()
        for k, v in updates_a.items():
            if k in col_idx: Xa[:, col_idx[k]] = v
        for k, v in updates_b.items():
            if k in col_idx: Xb[:, col_idx[k]] = v
        pe_a, pe_b = m_eng_f.predict_proba(Xa)[:, 1], m_eng_f.predict_proba(Xb)[:, 1]
        pd_a, pd_b = m_deep_f.predict_proba(Xa)[:, 1], m_deep_f.predict_proba(Xb)[:, 1]
        per_user_eng = pd.Series(pe_a - pe_b).groupby(uid_s).mean()
        return {
            "mean_signed_diff_eng": float(np.mean(pe_a - pe_b)),
            "mean_abs_diff_eng": float(np.mean(np.abs(pe_a - pe_b))),
            "p90_abs_diff_eng": float(np.percentile(np.abs(pe_a - pe_b), 90)),
            "mean_signed_diff_deep": float(np.mean(pd_a - pd_b)),
            "mean_abs_diff_deep": float(np.mean(np.abs(pd_a - pd_b))),
            "p90_abs_diff_deep": float(np.percentile(np.abs(pd_a - pd_b), 90)),
            "share_users_eng_up": float((per_user_eng > 0).mean()),
            "relative_change_eng": float(np.mean(pe_a - pe_b) / max(np.mean(pe_b), 1e-9)),
        }

    sens = {
        "just_searched_vs_long_ago": perturb_diff(
            {"rt_x_imm_after_search": 1.0, "rt_x_last_is_search": 1.0, "rt_x_steps_since_search": 0.0, "rt_x_cnt20_search": 2.0, "rt_x_same_day_search": np.log1p(2.0), "rt_x_log_prev_vid_to_cross": np.log1p(60.0)},
            {"rt_x_imm_after_search": 0.0, "rt_x_last_is_search": 0.0, "rt_x_steps_since_search": np.log1p(100.0), "rt_x_cnt20_search": 0.0, "rt_x_same_day_search": 0.0, "rt_x_log_prev_vid_to_cross": np.log1p(86400.0)},
        ),
        "just_mall_vs_long_ago": perturb_diff(
            {"rt_x_imm_after_mall": 1.0, "rt_x_last_is_mall": 1.0, "rt_x_steps_since_mall": 0.0, "rt_x_cnt20_mall": 2.0, "rt_x_same_day_mall": np.log1p(2.0), "rt_x_log_prev_vid_to_cross": np.log1p(60.0)},
            {"rt_x_imm_after_mall": 0.0, "rt_x_last_is_mall": 0.0, "rt_x_steps_since_mall": np.log1p(100.0), "rt_x_cnt20_mall": 0.0, "rt_x_same_day_mall": 0.0, "rt_x_log_prev_vid_to_cross": np.log1p(86400.0)},
        ),
        "search_before_mall_vs_mall_before_search": perturb_diff(
            {"rt_x_order_search_before_mall": 1.0, "rt_x_last_is_mall": 1.0, "rt_x_last_is_search": 0.0, "rt_x_steps_since_mall": np.log1p(2.0), "rt_x_steps_since_search": np.log1p(15.0)},
            {"rt_x_order_search_before_mall": -1.0, "rt_x_last_is_mall": 0.0, "rt_x_last_is_search": 1.0, "rt_x_steps_since_search": np.log1p(2.0), "rt_x_steps_since_mall": np.log1p(15.0)},
        ),
    }
    results["timing_order_sensitivity"] = sens
    results["timing_order_sensitivity_meta"] = {
        "n_rows": int(len(sample_te)),
        "n_users": int(np.unique(uid_s).size),
        "model": "gbdt_std (train-only)",
        "interpretation": "成对扰动只反映模型学到的依赖方向与幅度（模型敏感度），不代表真实因果效应；扰动后的特征组合可能偏离真实分布。",
    }
    for sk, sv in sens.items():
        print(f"  {sk:42s}: ΔEng={sv['mean_signed_diff_eng']*100:+.2f}% (|Δ| p90={sv['p90_abs_diff_eng']*100:.2f}%) | ΔDeep={sv['mean_signed_diff_deep']*100:+.2f}% (|Δ| p90={sv['p90_abs_diff_deep']*100:.2f}%)")

    with open(OUT_RES / "baselines_and_ablation.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[04] Saved {OUT_RES / 'baselines_and_ablation.json'} | Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
