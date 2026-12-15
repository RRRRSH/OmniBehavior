"""
模块 12：全站热度特征依赖性与泄露敏感性实验（outputs/results/no_popularity_sensitivity.json）
------------------------------------------------------------------------------------------------
目的：
  video 全站热度计数（like/complete_play/reduce_similar）虽然已用当前行标签扣除本人本次行为，
  但仍来自播放退出时刻快照（播放期间其他用户行为及无法核验的 report_cnt 构成残余风险）。
  本实验彻底剔除全部 POP_COLS（12 维）与含热度的交互特征 INTERACT_POP_COLS（3 维），
  在完全相同的训练协议与 3 种子配置下重训：
    1) 3 深度调参 LightGBM 集成（train-only + 因果 train+val 重训）
    2) 3 种子 GRU-Attn 软门控 MMoE（train-only + 因果 train+val 重训）
    3) 预先固定 50/50 无热度融合模型（hybrid_nopop_50_50）
  并与完整特征版本及近 10 条启发式做用户级配对检验。

口径声明：本实验排除的是“全站热度快照与 report_cnt 残余风险”，并不宣称排除所有潜在时间边界问题
（例如退出小时 hour_sin/cos 或跨场景排序边界），仅作为全站热度特征依赖性与泄露敏感性对照。
"""

import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from utils_eval import (
    INTERACT_POP_COLS,
    OUT_DATA,
    OUT_RES,
    POP_COLS,
    cluster_bootstrap_metric_diff,
    evaluate_predictions,
    get_feature_sets,
    load_full_dataframe,
    paired_within_user_test,
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def nmae_diff_cluster(uids, y, p_a, p_b, n_boot: int = 1000, seed: int = 3) -> dict:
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


def paired_compare(df_te: pd.DataFrame, a: tuple, b: tuple, n_boot: int = 1000) -> dict:
    u = df_te["uid"].values
    ye, yd, yr = df_te["y_engage"].values, df_te["y_deep10"].values, df_te["y_rel_ratio"].values
    keep = df_te["is_repeat_exposure"].values == 0
    return {
        "eng_within_user_auc": paired_within_user_test(u, ye, a[0], b[0]),
        "deep_within_user_auc": paired_within_user_test(u, yd, a[1], b[1]),
        "eng_within_user_auc_norepeat": paired_within_user_test(u[keep], ye[keep], a[0][keep], b[0][keep]),
        "eng_global_auc": cluster_bootstrap_metric_diff(u, ye, a[0], b[0], "roc_auc", n_boot=n_boot, seed=1),
        "eng_pr_auc": cluster_bootstrap_metric_diff(u, ye, a[0], b[0], "pr_auc", n_boot=n_boot, seed=2),
        "rel_nmae": nmae_diff_cluster(u, yr, a[2], b[2], n_boot=n_boot, seed=3),
    }


def main():
    t0 = time.time()
    OUT_RES.mkdir(parents=True, exist_ok=True)
    src_dir = Path(__file__).resolve().parent
    mod04 = _load_module("mod04_lgb", src_dir / "04_train_baselines_and_ablation.py")
    mod05 = _load_module("mod05_mmoe", src_dir / "05_train_mmoe.py")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df, prof_cols = load_full_dataframe()
    fsets = get_feature_sets(prof_cols)

    pop_ban = set(POP_COLS + INTERACT_POP_COLS)
    cols_nopop = fsets["full_no_pop"]
    assert not (set(cols_nopop) & pop_ban), f"Popularity columns leaked into full_no_pop: {set(cols_nopop) & pop_ban}"

    branch_map = {
        "all": cols_nopop,
        "c": [c for c in fsets["mmoe_content"] if c not in pop_ban],
        "rt": [c for c in fsets["mmoe_rt"] if c not in pop_ban],
        "s": [c for c in fsets["mmoe_short"] if c not in pop_ban],
        "l": [c for c in fsets["mmoe_long"] if c not in pop_ban],
        "cr": [c for c in fsets["mmoe_cross"] if c not in pop_ban],
        "p": [c for c in fsets["mmoe_profile"] if c not in pop_ban],
        "g": [c for c in fsets["mmoe_gate"] if c not in pop_ban],
    }
    for bname, bcols in branch_map.items():
        assert len(bcols) > 0 and not (set(bcols) & pop_ban), f"Invalid branch {bname}"

    seq_npz = OUT_DATA / "rt_seq_12.npz"
    rt_seq = np.load(seq_npz)["rt_seq"] if seq_npz.exists() else np.load(OUT_DATA / "rt_seq_12.npy")
    assert len(rt_seq) == len(df)

    m_tr = (df["split"] == "train").values
    m_val = (df["split"] == "val").values
    m_te = (df["split"] == "test").values
    df_tr = df.loc[m_tr].reset_index(drop=True)
    df_val = df.loc[m_val].reset_index(drop=True)
    df_te = df.loc[m_te].reset_index(drop=True)
    seq_tr, seq_val, seq_te = rt_seq[m_tr], rt_seq[m_val], rt_seq[m_te]
    del rt_seq

    print(
        f"[12] Running zero-popularity sensitivity experiment on {device} | "
        f"features={len(cols_nopop)} (removed {len(pop_ban)} pop/interact-pop cols) | "
        "branch dims=" + ", ".join(f"{k}={len(v)}" for k, v in branch_map.items()),
        flush=True,
    )

    # 1. Tuned 3-depth LightGBM ensemble (train-only + causal train+val refit)
    print("\n[12] 1. Training tuned LightGBM ensemble without popularity...", flush=True)
    gb_val_m, gb_tronly_m, gb_refit_m, _, gb_refit_preds, gb_tronly_preds = mod04.fit_tuned_lgb_ensemble(
        df_tr, df_val, df_te, cols_nopop
    )
    print(
        f"  >> GBDT_nopop (refit) | Eng={gb_refit_m['eng_global_auc']:.4f} (WU={gb_refit_m['eng_within_user_auc']:.4f}) | "
        f"Deep WU={gb_refit_m['deep_within_user_auc']:.4f} | NMAE={gb_refit_m['rel_nmae']:.4f}",
        flush=True,
    )

    # 2. 3-seed GRU-Attn soft-gated MMoE (train-only val early stop + causal train+val refit)
    print("\n[12] 2. Training 3-seed GRU-Attn MMoE without popularity...", flush=True)
    tensors = mod05.fit_scalers_and_tensors(df_tr, df_val, df_te, seq_tr, seq_val, seq_te, branch_map, device)
    seeds = [42, 1024, 2026]
    tronly_runs = []
    mm_tronly_te = [np.zeros(len(df_te), dtype=np.float64) for _ in range(3)]
    for sd in seeds:
        r = mod05.train_one_model("soft_gated_mmoe", tensors, df_tr, df_val, df_te, device, seed=sd)
        tronly_runs.append({"seed": sd, "best_epoch": r["best_epoch"], "val": r["val"], "test": r["test"]})
        for i in range(3):
            mm_tronly_te[i] += r["test_preds"][i] / len(seeds)
        print(
            f"     MMoE_nopop tronly seed={sd:4d} (ep={r['best_epoch']:2d}) | "
            f"Eng WU={r['test']['eng_within_user_auc']:.4f} | Deep WU={r['test']['deep_within_user_auc']:.4f} | NMAE={r['test']['rel_nmae']:.4f}",
            flush=True,
        )
    mm_tronly_m = evaluate_predictions(df_te, *mm_tronly_te)

    mm_refit_te = [np.zeros(len(df_te), dtype=np.float64) for _ in range(3)]
    for sr in tronly_runs:
        pe_rf, pd_rf, pr_rf, _, _ = mod05.refit_trainval_mmoe(
            tensors, df_tr, df_val, df_te, device, seed=sr["seed"], n_epochs=max(8, sr["best_epoch"])
        )
        mm_refit_te[0] += pe_rf / len(seeds)
        mm_refit_te[1] += pd_rf / len(seeds)
        mm_refit_te[2] += pr_rf / len(seeds)
    mm_refit_m = evaluate_predictions(df_te, *mm_refit_te)
    print(
        f"  >> MMoE_nopop (refit) | Eng={mm_refit_m['eng_global_auc']:.4f} (WU={mm_refit_m['eng_within_user_auc']:.4f}) | "
        f"Deep WU={mm_refit_m['deep_within_user_auc']:.4f} | NMAE={mm_refit_m['rel_nmae']:.4f}",
        flush=True,
    )

    # 3. Pre-fixed 50/50 hybrids (train-only and train+val refit)
    hyb_tronly_te = tuple(0.5 * (gb_tronly_preds[i] + mm_tronly_te[i]) for i in range(3))
    hyb_refit_te = tuple(0.5 * (gb_refit_preds[i] + mm_refit_te[i]) for i in range(3))
    hyb_tronly_m = evaluate_predictions(df_te, *hyb_tronly_te)
    hyb_refit_m = evaluate_predictions(df_te, *hyb_refit_te)
    print(
        f"  >> Hybrid_nopop 50/50 | Eng={hyb_refit_m['eng_global_auc']:.4f} (WU={hyb_refit_m['eng_within_user_auc']:.4f}, PR={hyb_refit_m['eng_pr_auc']:.4f}) | "
        f"Deep WU={hyb_refit_m['deep_within_user_auc']:.4f} | NMAE={hyb_refit_m['rel_nmae']:.4f}",
        flush=True,
    )

    # 先落盘训练好的无热度预测，防止后续显著性检验意外中断导致重训白费
    tmp_npz = OUT_RES / "nopop_test_preds.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        gbdt_tronly_eng=gb_tronly_preds[0].astype(np.float32),
        gbdt_tronly_deep=gb_tronly_preds[1].astype(np.float32),
        gbdt_tronly_rel=gb_tronly_preds[2].astype(np.float32),
        gbdt_refit_eng=gb_refit_preds[0].astype(np.float32),
        gbdt_refit_deep=gb_refit_preds[1].astype(np.float32),
        gbdt_refit_rel=gb_refit_preds[2].astype(np.float32),
        mmoe_tronly_eng=mm_tronly_te[0].astype(np.float32),
        mmoe_tronly_deep=mm_tronly_te[1].astype(np.float32),
        mmoe_tronly_rel=mm_tronly_te[2].astype(np.float32),
        mmoe_refit_eng=mm_refit_te[0].astype(np.float32),
        mmoe_refit_deep=mm_refit_te[1].astype(np.float32),
        mmoe_refit_rel=mm_refit_te[2].astype(np.float32),
        hybrid_refit_eng=hyb_refit_te[0].astype(np.float32),
        hybrid_refit_deep=hyb_refit_te[1].astype(np.float32),
        hybrid_refit_rel=hyb_refit_te[2].astype(np.float32),
    )
    os.replace(tmp_npz, OUT_RES / "nopop_test_preds.npz")
    print(f"[12] Saved predictions early to {OUT_RES / 'nopop_test_preds.npz'}", flush=True)

    # 4. Paired significance comparisons vs full models & heuristic
    mm_full_df = pd.read_parquet(OUT_RES / "mmoe_test_preds_and_gates.parquet")
    gb_full_npz = np.load(OUT_RES / "gbdt_test_preds.npz")
    p_hyb_full = (
        mm_full_df["p_eng_hybrid"].values.astype(np.float64),
        mm_full_df["p_deep_hybrid"].values.astype(np.float64),
        mm_full_df["p_rel_hybrid"].values.astype(np.float64),
    )
    p_gb_full = (
        gb_full_npz["p_eng"].astype(np.float64),
        gb_full_npz["p_deep"].astype(np.float64),
        gb_full_npz["p_rel"].astype(np.float64),
    )
    p_heur = (
        df_te["rt_r10_eng_rate"].values.astype(np.float64),
        df_te["rt_r10_deep10_rate"].values.astype(np.float64),
        df_te["exp_rel_r10_med"].values.astype(np.float64),
    )

    sig_specs = [
        ("hybrid_nopop_minus_hybrid_full", hyb_refit_te, p_hyb_full),
        ("gbdt_nopop_minus_gbdt_full", gb_refit_preds[:3], p_gb_full),
        ("hybrid_nopop_minus_heuristic_rt10", hyb_refit_te, p_heur),
        ("hybrid_nopop_minus_gbdt_nopop", hyb_refit_te, gb_refit_preds[:3]),
        ("hybrid_nopop_minus_mmoe_nopop", hyb_refit_te, tuple(mm_refit_te)),
    ]
    sig = {}
    for idx, (sname, pa, pb) in enumerate(sig_specs, 1):
        ts0 = time.time()
        r_cmp = paired_compare(df_te, pa, pb, n_boot=1000)
        sig[sname] = r_cmp
        e = r_cmp["eng_within_user_auc"]
        d = r_cmp["deep_within_user_auc"]
        nm = r_cmp["rel_nmae"]
        print(
            f"  [{idx}/{len(sig_specs)}] {sname:35s} | ΔEngWU={e['diff']:+.4f} | ΔDeepWU={d['diff']:+.4f} | "
            f"ΔNMAE={nm['diff']:+.4f} ({time.time() - ts0:.1f}s)",
            flush=True,
        )

    out = {
        "purpose": "全站热度特征依赖性与泄露敏感性实验（剔除 POP_COLS 与 INTERACT_POP_COLS）",
        "scope_caveat": "仅排除全站热度快照与 report_cnt 残余风险，并不声明排除退出时刻小时特征或跨场景排序边界等其他时间问题。",
        "removed_columns": sorted(pop_ban),
        "n_features": len(cols_nopop),
        "branch_dims": {k: len(v) for k, v in branch_map.items()},
        "models": {
            "gbdt_nopop_tronly": {"val": gb_val_m, "test": gb_tronly_m},
            "gbdt_nopop_refit": {"test": gb_refit_m},
            "mmoe_nopop_tronly": {"seeds": tronly_runs, "test": mm_tronly_m},
            "mmoe_nopop_refit": {"test": mm_refit_m},
            "hybrid_nopop_tronly_50_50": {"test": hyb_tronly_m},
            "hybrid_nopop_50_50": {"test": hyb_refit_m},
        },
        "full_model_reference": {
            "hybrid_full_50_50": evaluate_predictions(df_te, *p_hyb_full),
            "gbdt_full_refit": evaluate_predictions(df_te, *p_gb_full),
        },
        "significance": sig,
    }
    tmp_json = OUT_RES / "no_popularity_sensitivity.tmp.json"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    os.replace(tmp_json, OUT_RES / "no_popularity_sensitivity.json")
    print(f"[12] Saved no_popularity_sensitivity.json | Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
