"""
模块 8B（阶段 2 云端大模型并行对照）：通过 magpie OpenAI 网关评测云端大模型并合并全量 fig10 对照图
-----------------------------------------------------------------------------------------------------
调用本地 magpie 网关 (http://127.0.0.1:3540/v1, Bearer magpie)，在完全冻结的同一批
600 条 11 月测试视频 (outputs/results/llm_benchmark_slice_600.parquet) 上并发评测 2 组云端对照：
  1. cloud_deepseek_short : auto/dfmodel (DeepSeek-Flash) + 3天短上下文 Prompt
  2. cloud_deepseek_full  : auto/dfmodel (DeepSeek-Flash) + 全量三尺度跨场景 Prompt
（早期计划中的 SenseNova 对照未运行，任何结果中都不包含它。）

完成后自动（或通过 --merge-only）与端侧 Qwen2.5-7B-Instruct (08) 及专用模型合并：专用模型指标按 te_row_idx
用 04/05 最新落盘的预测重算，附有效 JSON 行对比、同 K 精确率与用户级配对检验，
产出 outputs/results/llm_benchmark_combined.json 与 4 联对照图 fig10_llm_vs_specialized_benchmark.png。
"""

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.metrics import f1_score, precision_score, recall_score

from utils_eval import (
    OUT_FIG,
    OUT_RES,
    cluster_bootstrap_metric_diff,
    evaluate_predictions,
    load_full_dataframe,
    paired_within_user_test,
    within_user_auc_ci,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

GATEWAY_URL = "http://127.0.0.1:3540/v1/chat/completions"
GATEWAY_KEY = "magpie"

CLOUD_SPECS = [
    ("cloud_deepseek_short", "auto/dfmodel", "DeepSeek-Flash(短)", "ctx_short"),
    ("cloud_deepseek_full", "auto/dfmodel", "DeepSeek-Flash(全量)", "ctx_full"),
]


def parse_cloud_json(raw: str):
    cleaned = (raw or "").strip()
    try:
        m = re.search(r"\{.*?\}", cleaned, re.S)
        if m:
            obj = json.loads(m.group(0))
            eng = int(np.clip(int(float(obj["engage"])), 0, 1))
            eng_p = float(np.clip(float(obj.get("engage_prob", eng)), 0.0, 1.0))
            deep = int(np.clip(int(float(obj["deep10"])), 0, 1))
            deep_p = float(np.clip(float(obj.get("deep10_prob", deep)), 0.0, 1.0))
            rel = float(np.clip(float(obj["rel_ratio"]), 0.0, 1.0))
            return eng, eng_p, deep, deep_p, rel, True
    except Exception:
        pass

    me = re.search(r'"engage"\s*:\s*([01])', cleaned)
    mep = re.search(r'"engage_prob"\s*:\s*([0-9]*\.?[0-9]+)', cleaned)
    md = re.search(r'"deep10"\s*:\s*([01])', cleaned)
    mdp = re.search(r'"deep10_prob"\s*:\s*([0-9]*\.?[0-9]+)', cleaned)
    mr = re.search(r'"rel_ratio"\s*:\s*([0-9]*\.?[0-9]+)', cleaned)
    if me and md and mr:
        eng = int(me.group(1))
        deep = int(md.group(1))
        eng_p = float(np.clip(float(mep.group(1)), 0.0, 1.0)) if mep else float(eng)
        deep_p = float(np.clip(float(mdp.group(1)), 0.0, 1.0)) if mdp else float(deep)
        rel = float(np.clip(float(mr.group(1)), 0.0, 1.0))
        return eng, eng_p, deep, deep_p, rel, True
    return 0, 0.04, 0, 0.45, 0.35, False


def call_one_sample(idx: int, model_id: str, ctx: str, retries: int = 3):
    inst = (
        "请客观预测该用户观看该视频后的最终真实行为，必须只输出严格合法的单行 JSON（不要输出任何思考过程或多余文字）：\n"
        '{"engage": 0或1(是否点赞/评论/收藏/分享/关注，注意平台平均仅约4%会互动), '
        '"engage_prob": 0.00到1.00的小数(真实互动概率校准值), '
        '"deep10": 0或1(实际观看是否>=10秒), '
        '"deep10_prob": 0.00到1.00的小数(深看>=10秒概率校准值), '
        '"rel_ratio": 0.00到1.00的小数(定义 min(播放时长/视频时长, 2.0)/2.0：0.05=秒划, 0.50=正好1倍完播, 1.00=重看2倍及以上)}'
    )
    payload = json.dumps({
        "model": model_id,
        "messages": [
            {"role": "system", "content": "你是快手短视频推荐系统用户行为分析专家。请客观预测并只输出严格合法的单行 JSON。"},
            {"role": "user", "content": f"{ctx}\n\n{inst}"},
        ],
        "temperature": 0.0,
        "max_tokens": 220,
    }).encode("utf-8")

    last_err = None
    for attempt in range(retries):
        t0 = time.time()
        req = urllib.request.Request(
            GATEWAY_URL,
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {GATEWAY_KEY}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            txt = data["choices"][0]["message"].get("content") or ""
            dt_ms = (time.time() - t0) * 1000.0
            eng, eng_p, deep, deep_p, rel, ok = parse_cloud_json(txt)
            return idx, eng, eng_p, deep, deep_p, rel, ok, dt_ms, None
        except Exception as e:
            last_err = str(e)
            time.sleep(1.5 * (attempt + 1))
    return idx, 0, 0.04, 0, 0.45, 0.35, False, 0.0, last_err


def run_single_cloud_spec(slice_df: pd.DataFrame, key: str, model_id: str, disp_name: str, ctx_col: str, max_workers: int = 10):
    N = len(slice_df)
    ctxs = slice_df[ctx_col].tolist()
    eng_h = np.zeros(N, dtype=np.int32)
    eng_p = np.zeros(N, dtype=np.float64)
    deep_h = np.zeros(N, dtype=np.int32)
    deep_p = np.zeros(N, dtype=np.float64)
    rel_c = np.zeros(N, dtype=np.float64)
    ok_arr = np.zeros(N, dtype=bool)
    lat_ms = np.zeros(N, dtype=np.float64)
    errs = 0

    print(f"[08b] Running {key} ({model_id}, col={ctx_col}, workers={max_workers}, N={N})...")
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(call_one_sample, i, model_id, ctxs[i]) for i in range(N)]
        for fut in as_completed(futs):
            idx, eh, ep, dh, dp, rc, ok, dms, err = fut.result()
            eng_h[idx] = eh
            eng_p[idx] = ep
            deep_h[idx] = dh
            deep_p[idx] = dp
            rel_c[idx] = rc
            ok_arr[idx] = ok
            lat_ms[idx] = dms
            if err is not None:
                errs += 1
            done += 1
            if done % 100 == 0 or done == N:
                dt = time.time() - t0
                eta = dt / max(done, 1) * (N - done)
                print(f"       [{key}] {done:3d}/{N} | {dt:5.1f}s (ETA {eta:4.1f}s) | valid={ok_arr[:].sum()}/{done} | errs={errs}")

    wall_s = time.time() - t0
    valid_ms = lat_ms[lat_ms > 0]
    mean_single_ms = float(valid_ms.mean()) if len(valid_ms) else 3000.0

    # Evaluate on the exact 600 rows (attach synthetic has_meta/duration_bin compatible columns for evaluate_predictions)
    ev = evaluate_predictions(slice_df, eng_p, deep_p, rel_c)
    ye_true = slice_df["y_engage"].values.astype(np.int32)
    yr_true = slice_df["y_rel_ratio"].values.astype(np.float64)

    stats = {
        "key": key,
        "model_id": model_id,
        "display_name": disp_name,
        "ctx_col": ctx_col,
        "wall_time_sec": float(wall_s),
        "mean_single_call_ms": mean_single_ms,
        "effective_ms_per_sample": float(wall_s / N * 1000.0),
        "json_valid_rate": float(ok_arr.mean()),
        "error_count": int(errs),
        "metrics": ev,
        "hard_pos_rate": float(eng_h.mean()),
        "hard_precision": float(precision_score(ye_true, eng_h, zero_division=0)),
        "hard_recall": float(recall_score(ye_true, eng_h, zero_division=0)),
        "hard_f1": float(f1_score(ye_true, eng_h, zero_division=0)),
        "prob_mean": float(eng_p.mean()),
        "deep_hard_pos_rate": float(deep_h.mean()),
        "rel_mean": float(rel_c.mean()),
        "rel_std": float(rel_c.std()),
        "rel_iqr": float(np.percentile(rel_c, 75) - np.percentile(rel_c, 25)),
        "true_rel_std": float(yr_true.std()),
    }
    print(
        f"  >> {disp_name:18s} | Eng={ev['eng_global_auc']:.4f} (WU={ev['eng_within_user_auc']:.4f}, PR={ev['eng_pr_auc']:.4f}) | "
        f"Deep={ev['deep_global_auc']:.4f} (WU={ev['deep_within_user_auc']:.4f}) | NMAE={ev['rel_nmae']:.4f} | "
        f"HardPos={stats['hard_pos_rate']*100:.1f}% (Prec={stats['hard_precision']*100:.1f}%) | RelStd={stats['rel_std']:.3f}"
    )
    arrays = {
        f"{key}_eng_hard": eng_h,
        f"{key}_eng_prob": eng_p,
        f"{key}_deep_hard": deep_h,
        f"{key}_deep_prob": deep_p,
        f"{key}_rel": rel_c,
        f"{key}_valid": ok_arr.astype(np.int8),
    }
    return stats, arrays


def _slice_frame_and_preds(loc_df: pd.DataFrame, cld_df: pd.DataFrame):
    """用 te_row_idx 把 600 条切片对齐到当前测试集，并用 04/05 最新落盘的预测重算专用模型（不沿用 08 运行时的旧数值）。"""
    assert np.array_equal(loc_df["te_row_idx"].values, cld_df["te_row_idx"].values), "local / cloud slices are not aligned"
    df, _ = load_full_dataframe()
    df_te = df[df["split"] == "test"].reset_index(drop=True)
    idx = loc_df["te_row_idx"].values.astype(np.int64)
    sl = df_te.iloc[idx].reset_index(drop=True)
    assert np.array_equal(sl["y_engage"].values, loc_df["y_engage"].values), "te_row_idx no longer matches the test split"
    assert np.allclose(sl["y_rel_ratio"].values, loc_df["y_rel_ratio"].values, atol=1e-5, equal_nan=True), "te_row_idx no longer matches the test split (y_rel_ratio)"
    gb = np.load(OUT_RES / "gbdt_test_preds.npz")
    mm = pd.read_parquet(OUT_RES / "mmoe_test_preds_and_gates.parquet")
    f64 = lambda a: np.asarray(a, dtype=np.float64)
    preds = {
        "local_short": (f64(loc_df["llm_short_eng_prob"]), f64(loc_df["llm_short_deep_prob"]), f64(loc_df["llm_short_rel"])),
        "local_full": (f64(loc_df["llm_full_eng_prob"]), f64(loc_df["llm_full_deep_prob"]), f64(loc_df["llm_full_rel"])),
        "cloud_deepseek_short": (f64(cld_df["cloud_deepseek_short_eng_prob"]), f64(cld_df["cloud_deepseek_short_deep_prob"]), f64(cld_df["cloud_deepseek_short_rel"])),
        "cloud_deepseek_full": (f64(cld_df["cloud_deepseek_full_eng_prob"]), f64(cld_df["cloud_deepseek_full_deep_prob"]), f64(cld_df["cloud_deepseek_full_rel"])),
        "heuristic_rt": (f64(sl["rt_r10_eng_rate"]), f64(sl["rt_r10_deep10_rate"]), f64(sl["exp_rel_r10_med"])),
        "mmoe_gru": (f64(mm["p_eng_mmoe"].values[idx]), f64(mm["p_deep_mmoe"].values[idx]), f64(mm["p_rel_mmoe"].values[idx])),
        "lgbm_tuned": (f64(gb["p_eng"][idx]), f64(gb["p_deep"][idx]), f64(gb["p_rel"][idx])),
        "hybrid_50_50": (f64(mm["p_eng_hybrid"].values[idx]), f64(mm["p_deep_hybrid"].values[idx]), f64(mm["p_rel_hybrid"].values[idx])),
    }
    hard = {
        "local_short": loc_df["llm_short_eng_hard"].values.astype(np.int32),
        "local_full": loc_df["llm_full_eng_hard"].values.astype(np.int32),
        "cloud_deepseek_short": cld_df["cloud_deepseek_short_eng_hard"].values.astype(np.int32),
        "cloud_deepseek_full": cld_df["cloud_deepseek_full_eng_hard"].values.astype(np.int32),
    }
    valid = {
        "cloud_deepseek_short": cld_df["cloud_deepseek_short_valid"].values.astype(bool),
        "cloud_deepseek_full": cld_df["cloud_deepseek_full_valid"].values.astype(bool),
    }
    return sl, preds, hard, valid


def _precision_at_k(y: np.ndarray, score: np.ndarray, k: int) -> float:
    if k <= 0:
        return float("nan")
    return float(y[np.argsort(-score, kind="stable")[:k]].mean())


def _qualitative_cases(sl: pd.DataFrame, preds: dict, texts: list) -> list:
    """示意性极端对比例：按“差值最大”挑选（公开规则），并成对给出反方向的例子；每例同时列出 Qwen / DeepSeek / 融合三者的预测。"""
    ye = sl["y_engage"].values
    yr = sl["y_rel_ratio"].values
    hy_e, hy_r = preds["hybrid_50_50"][0], preds["hybrid_50_50"][2]
    cases = []

    def pack(i, key, tag, rule):
        return {
            "case_key": key,
            "type": tag,
            "selection_rule": rule,
            "slice_row": int(i),
            "uid": str(sl.iloc[i]["uid"]),
            "date": str(sl.iloc[i]["date"]),
            "text": str(texts[i])[:80],
            "duration_sec": float(sl.iloc[i]["duration"]),
            "rt_skip_streak": int(sl.iloc[i]["rt_skip_streak"]),
            "is_repeat_exposure": int(sl.iloc[i]["is_repeat_exposure"]),
            "true_engage": int(ye[i]),
            "true_rel_ratio": float(yr[i]),
            "qwen_full_prob": float(preds["local_full"][0][i]),
            "qwen_full_rel": float(preds["local_full"][2][i]),
            "deepseek_full_prob": float(preds["cloud_deepseek_full"][0][i]),
            "deepseek_full_rel": float(preds["cloud_deepseek_full"][2][i]),
            "hybrid_prob": float(hy_e[i]),
            "hybrid_rel": float(hy_r[i]),
        }

    for lk, lname in (("local_full", "Qwen2.5-7B"), ("cloud_deepseek_full", "DeepSeek-Flash")):
        le, lr = preds[lk][0], preds[lk][2]
        pos = np.where(ye == 1)[0]
        g = hy_e[pos] - le[pos]
        cases.append(pack(int(pos[np.argmax(g)]), f"eng_llm_missed__{lk}", f"{lname} 漏判、融合模型命中的真实互动",
                          f"真实互动样本中“融合概率 − {lname} 概率”最大的一条"))
        cases.append(pack(int(pos[np.argmin(g)]), f"eng_hybrid_missed__{lk}", f"{lname} 命中、融合模型漏判的真实互动（反方向）",
                          f"真实互动样本中“{lname} 概率 − 融合概率”最大的一条"))
        gap = np.abs(yr - lr) - np.abs(yr - hy_r)
        gap = np.where(yr >= 0, gap, np.nan)
        cases.append(pack(int(np.nanargmax(gap)), f"rel_llm_worse__{lk}", f"相对时长：{lname} 误差远大于融合模型",
                          f"|真实−{lname}| − |真实−融合| 最大的一条"))
        cases.append(pack(int(np.nanargmin(gap)), f"rel_hybrid_worse__{lk}", f"相对时长：融合模型误差远大于 {lname}（反方向）",
                          f"|真实−融合| − |真实−{lname}| 最大的一条"))
    return cases


def merge_and_plot_all():
    """合并端侧 Qwen2.5-7B + 云端 DeepSeek-Flash + 专用模型（同一 600 条），重算指标与置信区间，并绘制 fig10。"""
    cloud_json_p = OUT_RES / "cloud_llm_results.json"
    cloud_preds_p = OUT_RES / "cloud_llm_preds.parquet"
    local_json_p = OUT_RES / "llm_benchmark_results.json"
    local_preds_p = OUT_RES / "llm_benchmark_preds.parquet"

    if not (cloud_json_p.exists() and local_json_p.exists()):
        print("[08b] Waiting for both local (08) and cloud (08b) results before final merge & fig10 plot...")
        return False

    with open(local_json_p, "r", encoding="utf-8") as f:
        loc = json.load(f)
    with open(cloud_json_p, "r", encoding="utf-8") as f:
        cld = json.load(f)
    loc_df = pd.read_parquet(local_preds_p)
    cld_df = pd.read_parquet(cloud_preds_p)
    assert len(loc_df) == len(cld_df), "Row count mismatch between local and cloud benchmark preds!"
    slice_meta = pd.read_parquet(OUT_RES / "llm_benchmark_slice_600.parquet", columns=["te_row_idx", "video_text"])
    assert np.array_equal(slice_meta["te_row_idx"].values, loc_df["te_row_idx"].values)

    loc_name = loc["efficiency"]["llm_short_name"]
    sl, preds, hard, valid = _slice_frame_and_preds(loc_df, cld_df)
    ye = sl["y_engage"].values.astype(np.int32)
    yr = sl["y_rel_ratio"].values.astype(np.float64)
    uids = sl["uid"].values
    k_true = int(ye.sum())

    # 参数量取自 05 最新落盘的模型，避免沿用旧版硬编码
    try:
        n_par = json.loads((OUT_RES / "mmoe_results.json").read_text(encoding="utf-8")).get("n_params_soft_gated_mmoe")
    except (OSError, ValueError):
        n_par = None
    par_txt = f"（约 {n_par / 1e6:.2f}M 参数）" if n_par else ""

    names = {
        "local_short": (f"{loc_name}\n(端侧短)", f"端侧 `{loc_name}`（3天短上下文）"),
        "local_full": (f"{loc_name}\n(端侧全量)", f"端侧 `{loc_name}`（全量三尺度）"),
        "cloud_deepseek_short": ("DeepSeek-Flash\n(云端短)", "云端 `DeepSeek-Flash`（3天短上下文）"),
        "cloud_deepseek_full": ("DeepSeek-Flash\n(云端全量)", "云端 `DeepSeek-Flash`（全量三尺度）"),
        "heuristic_rt": ("强启发式\n近10条互动率", "强启发式（最近 10 条视频互动/深看率，不训练）"),
        "mmoe_gru": ("GRU-Attn\nMMoE", f"自研 `GRU-Attn 软门控 MMoE`{par_txt}"),
        "lgbm_tuned": ("深度\nLightGBM", "自研 `深度多树 LightGBM`"),
        "hybrid_50_50": ("50/50\n融合", "**自研 `LightGBM + GRU-Attn MMoE` 50/50 融合**"),
    }
    ms = {
        "local_short": loc["efficiency"]["llm_short_ms_per_sample_logit"],
        "local_full": loc["efficiency"]["llm_full_ms_per_sample_json"],
        "cloud_deepseek_short": cld["runs"]["cloud_deepseek_short"]["mean_single_call_ms"],
        "cloud_deepseek_full": cld["runs"]["cloud_deepseek_full"]["mean_single_call_ms"],
        "heuristic_rt": None,
        "mmoe_gru": loc["efficiency"]["mmoe_ms_per_sample"],
        "lgbm_tuned": loc["efficiency"]["lgbm_ms_per_sample"],
        "hybrid_50_50": loc["efficiency"]["hybrid_ms_per_sample"],
    }
    json_valid = {
        "local_short": loc["positivity_bias"].get("llm_short_json_valid_rate"),
        "local_full": loc["positivity_bias"].get("llm_full_json_valid_rate"),
        "cloud_deepseek_short": float(valid["cloud_deepseek_short"].mean()),
        "cloud_deepseek_full": float(valid["cloud_deepseek_full"].mean()),
    }

    unified_models = {}
    for k, (pe, pdp, pr) in preds.items():
        ev = evaluate_predictions(sl, pe, pdp, pr)
        wu_ci = within_user_auc_ci(uids, ye, pe, n_boot=2000, seed=7)
        rec = {
            "label": names[k][0],
            "table_name": names[k][1],
            "metrics": ev,
            "eng_within_user_auc_ci": [wu_ci["ci_low"], wu_ci["ci_high"]],
            "ms": ms[k],
            "precision_at_k_true": _precision_at_k(ye, pe, k_true),
            "rel_std": float(np.std(pr)),
            "rel_w1_to_true": float(wasserstein_distance(yr[yr >= 0], pr[yr >= 0])),
            "eng_prob_n_unique": int(np.unique(np.round(pe, 6)).size),
        }
        if k in hard:
            h = hard[k]
            rec.update({
                "json_valid_rate": json_valid[k],
                "hard_pos_rate": float(h.mean()),
                "prec": float(precision_score(ye, h, zero_division=0)),
                "f1": float(f1_score(ye, h, zero_division=0)),
                "hybrid_prec_at_same_k": _precision_at_k(ye, preds["hybrid_50_50"][0], int(h.sum())) if h.sum() > 0 else None,
            })
        unified_models[k] = rec

    # LLM 无效 JSON 的行被填为固定兜底值，单独给出“只看有效行”的对比（专用模型在同一批行上重算）
    valid_only = {}
    for k, vm in valid.items():
        sub = sl.loc[vm].reset_index(drop=True)
        rec = {"n_valid": int(vm.sum()), "n_users_with_wu": None}
        for mk in (k, "hybrid_50_50", "lgbm_tuned"):
            pe, pdp, pr = (a[vm] for a in preds[mk])
            ev = evaluate_predictions(sub, pe, pdp, pr)
            rec[mk] = {m: ev[m] for m in ("eng_global_auc", "eng_within_user_auc", "eng_within_users", "eng_pr_auc", "deep_global_auc", "rel_nmae")}
            rec[mk]["rel_std"] = float(np.std(pr))
        rec["n_users_with_wu"] = rec[k]["eng_within_users"]
        valid_only[k] = rec

    # 融合模型 vs 各 LLM / 启发式 的配对检验（只有约 10 个用户能算用户内 AUC，置信区间很宽）
    significance = {}
    hy = preds["hybrid_50_50"]
    for k in ("local_short", "local_full", "cloud_deepseek_short", "cloud_deepseek_full", "heuristic_rt", "lgbm_tuned", "mmoe_gru"):
        significance[f"hybrid_minus_{k}"] = {
            "eng_within_user_auc": paired_within_user_test(uids, ye, hy[0], preds[k][0], n_boot=2000, seed=3),
            "eng_global_auc": cluster_bootstrap_metric_diff(uids, ye, hy[0], preds[k][0], "roc_auc", n_boot=1000, seed=4),
            "eng_pr_auc": cluster_bootstrap_metric_diff(uids, ye, hy[0], preds[k][0], "pr_auc", n_boot=1000, seed=5),
        }

    combined = {
        "benchmark_slice": {**loc["benchmark_slice"], "n_users_with_within_user_auc": unified_models["hybrid_50_50"]["metrics"]["eng_within_users"]},
        "notes": {
            "recomputed": "专用模型（MMoE / LightGBM / 融合 / 启发式）的指标按 te_row_idx 用 04/05 最新落盘的测试集预测重算；LLM 预测沿用 08/08b 的原始推理结果。",
            "prompt_counters": "LLM 提示词中的“点赞率 / 完播率 / 负反馈率”取自修正前的原始计数（含本人本次行为），专用模型已改用扣除本人行为后的计数，因此本对比对专用模型偏保守。",
            "within_user_auc": "600 条切片里只有约 10 个用户同时有正负例且样本数≥20，用户内 AUC 的置信区间很宽，结论以 Global AUC / PR-AUC 与配对检验为准。",
            "latency": "延迟口径不同：云端为单次 API 往返均值，端侧 LLM 为单条生成耗时，专用模型为批量推理均摊耗时；不宜直接换算“快多少倍”。",
            "not_reported": "08b 原计划中的 SenseNova 对照未运行，未纳入任何结果。",
        },
        "local_efficiency": loc["efficiency"],
        "positivity_bias": {**loc["positivity_bias"], "true_positive_count": k_true},
        "mean_collapse": {
            **loc["mean_collapse"],
            "hybrid_rel_mean": float(np.mean(hy[2])),
            "hybrid_rel_std": float(np.std(hy[2])),
            "cloud_deepseek_short_rel_mean": cld["runs"]["cloud_deepseek_short"]["rel_mean"],
            "cloud_deepseek_short_rel_std": cld["runs"]["cloud_deepseek_short"]["rel_std"],
            "cloud_deepseek_full_rel_mean": cld["runs"]["cloud_deepseek_full"]["rel_mean"],
            "cloud_deepseek_full_rel_std": cld["runs"]["cloud_deepseek_full"]["rel_std"],
            "cloud_deepseek_full_rel_std_valid_only": valid_only["cloud_deepseek_full"]["cloud_deepseek_full"]["rel_std"],
        },
        "cloud_runs": cld["runs"],
        "unified_models": unified_models,
        "valid_only": valid_only,
        "significance": significance,
        "qualitative_cases": _qualitative_cases(sl, preds, slice_meta["video_text"].tolist()),
    }
    with open(OUT_RES / "llm_benchmark_combined.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)
    for k, r in unified_models.items():
        m = r["metrics"]
        print(f"  {k:22s} | Eng={m['eng_global_auc']:.4f} (WU={m['eng_within_user_auc']:.4f} [{r['eng_within_user_auc_ci'][0]:.3f},{r['eng_within_user_auc_ci'][1]:.3f}], "
              f"PR={m['eng_pr_auc']:.4f}, P@{k_true}={r['precision_at_k_true']:.3f}) | Deep={m['deep_global_auc']:.4f} | NMAE={m['rel_nmae']:.4f} | relStd={r['rel_std']:.3f}")

    # ------------------------------------------------------------------ fig10（2x2）
    order_a = ["local_short", "local_full", "cloud_deepseek_short", "cloud_deepseek_full", "heuristic_rt", "mmoe_gru", "lgbm_tuned", "hybrid_50_50"]
    fig, axes = plt.subplots(2, 2, figsize=(17.5, 11.0), facecolor="white")

    # Panel A：AUC + NMAE（用户内 AUC 带 95% 置信区间）
    ax1 = axes[0, 0]
    x = np.arange(len(order_a))
    w = 0.25
    e_gl = [unified_models[k]["metrics"]["eng_global_auc"] for k in order_a]
    d_gl = [unified_models[k]["metrics"]["deep_global_auc"] for k in order_a]
    e_wu = [unified_models[k]["metrics"]["eng_within_user_auc"] for k in order_a]
    wu_err = np.array([[e_wu[i] - unified_models[k]["eng_within_user_auc_ci"][0], unified_models[k]["eng_within_user_auc_ci"][1] - e_wu[i]]
                       for i, k in enumerate(order_a)]).T
    nmae = [unified_models[k]["metrics"]["rel_nmae"] for k in order_a]
    ax1.bar(x - w, e_gl, width=w, color="#2563EB", alpha=0.88, label="显式互动 Global AUC")
    ax1.bar(x, d_gl, width=w, color="#10B981", alpha=0.88, label="深度观看 Global AUC")
    ax1.bar(x + w, e_wu, width=w, color="#F59E0B", alpha=0.88, yerr=wu_err, capsize=2.5, ecolor="#78350F",
            label=f"显式互动 Within-User AUC（95% CI，{unified_models['hybrid_50_50']['metrics']['eng_within_users']} 个用户）")
    ax1_r = ax1.twinx()
    for xi in range(len(order_a)):
        # 柱顶数值画在右轴图层（位于 NMAE 折线之上，避免被折线压住），坐标仍按左轴数据定位
        for xv, yv in ((xi - w, e_gl[xi]), (xi, d_gl[xi])):
            ax1_r.text(xv, yv + 0.008, f"{yv:.3f}", transform=ax1.transData, ha="center", va="bottom", fontsize=6.8,
                       rotation=90, zorder=12, bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.75))
    ax1.axhline(0.50, color="#94A3B8", ls=":", lw=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([unified_models[k]["label"] for k in order_a], fontsize=7.8)
    ax1.set_ylabel("AUC（越高越好）", fontsize=10.0)
    ax1.set_ylim(0.30, 1.08)
    ax1.grid(axis="y", ls="--", alpha=0.32)
    ax1.spines["top"].set_visible(False)
    ax1_r.plot(x, nmae, color="#DC2626", marker="D", lw=2.0, ms=6.0, zorder=10, label="连续时长 NMAE（右轴，越低越好）")
    for xi, nv in enumerate(nmae):
        ax1_r.text(xi, nv + 0.01, f"{nv:.3f}", ha="center", va="bottom", fontsize=7.2, color="#B91C1C", fontweight="bold", zorder=11,
                   bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#FECACA", alpha=0.92))
    ax1_r.set_ylabel("连续相对时长 NMAE（越低越好）", color="#B91C1C", fontsize=9.8)
    ax1_r.tick_params(axis="y", labelcolor="#B91C1C")
    ax1_r.set_ylim(0.0, max(nmae) + 0.08)
    ax1_r.spines["top"].set_visible(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8, frameon=True)
    ax1.set_title(f"(A) 同一 600 条（{loc['benchmark_slice']['n_users']} 个用户）上的 LLM vs 专用模型", fontsize=10.9, fontweight="bold", loc="left", pad=10)

    # Panel B：同 K 精确率（K = 真实正例数），并在标签里给出 LLM 硬判正例占比
    ax2 = axes[0, 1]
    pk = [unified_models[k]["precision_at_k_true"] * 100 for k in order_a]
    cols_b = ["#F97316", "#EF4444", "#F59E0B", "#B91C1C", "#64748B", "#7C3AED", "#10B981", "#2563EB"]
    bars = ax2.bar(x, pk, color=cols_b, alpha=0.9)
    for bar, v in zip(bars, pk):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    base = ye.mean() * 100
    ax2.axhline(base, color="#0F172A", ls="--", lw=1.2, alpha=0.6)
    ax2.text(len(order_a) - 0.5, base + 1.0, f"随机基线 {base:.1f}%", ha="right", va="bottom", fontsize=8.0)
    lbl_b = []
    for k in order_a:
        lab = unified_models[k]["label"]
        if "hard_pos_rate" in unified_models[k]:
            lab += f"\n硬判正例 {unified_models[k]['hard_pos_rate']*100:.1f}%"
        lbl_b.append(lab)
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbl_b, fontsize=7.6)
    ax2.set_ylabel(f"Precision@{k_true}（%）", fontsize=10.0)
    ax2.set_ylim(0, max(pk) + 15)
    ax2.grid(axis="y", ls="--", alpha=0.32)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title(f"(B) 同 K 精确率：各模型按概率取前 {k_true} 条（= 真实正例数）的命中率", fontsize=10.8, fontweight="bold", loc="left", pad=10)

    # Panel C：相对时长预测分布（DeepSeek 只画有效 JSON 行，避免兜底值造成假峰）
    ax3 = axes[1, 0]
    bins = np.linspace(0.0, 1.0, 21)
    centers = 0.5 * (bins[:-1] + bins[1:])
    vr = yr >= 0
    ax3.hist(yr[vr], bins=bins, density=True, color="#CBD5E1", edgecolor="#64748B", alpha=0.5, label=f"真实相对时长（std={np.std(yr[vr]):.3f}）")
    vd = valid["cloud_deepseek_full"]
    for arr, col, mk, lbl in [
        (hy[2][vr], "#2563EB", "o", "50/50 融合"),
        (preds["local_full"][2][vr], "#EF4444", "^", f"端侧 {loc_name}（全量）"),
        (preds["cloud_deepseek_full"][2][vr & vd], "#7C3AED", "s", "云端 DeepSeek-Flash（全量，仅有效 JSON 行）"),
    ]:
        hh, _ = np.histogram(arr, bins=bins, density=True)
        ax3.plot(centers, hh, marker=mk, ms=4.0, lw=2.0, color=col,
                 label=f"{lbl}：std={np.std(arr):.3f}，W1={wasserstein_distance(yr[vr], arr):.3f}")
    ax3.set_xlabel("归一化相对观看比例 rel_ratio（0=秒划, 0.5=1倍完播, 1.0=重看2倍）", fontsize=9.6)
    ax3.set_ylabel("概率密度", fontsize=10.0)
    ax3.grid(True, ls="--", alpha=0.32)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper right", fontsize=7.8, frameon=True)
    ax3.set_title("(C) 连续相对时长的预测分布 vs 真实分布（W1 = Wasserstein 距离，越小越接近）", fontsize=10.6, fontweight="bold", loc="left", pad=10)

    # Panel D：延迟 vs 用户内 AUC（口径不同，只作量级参考）
    ax4 = axes[1, 1]
    pts = [k for k in order_a if ms[k] is not None]
    pcol = dict(zip(order_a, cols_b))
    spec = [k for k in pts if ms[k] < 1.0]  # 毫秒以下的专用模型挤在一起，标签竖排到簇右侧并用引线连接
    for k in pts:
        wu = unified_models[k]["metrics"]["eng_within_user_auc"]
        lo, hi = unified_models[k]["eng_within_user_auc_ci"]
        ax4.errorbar([ms[k]], [wu], yerr=[[wu - lo], [hi - wu]], fmt="o", color=pcol[k], ms=9, capsize=3, zorder=6)
        name = unified_models[k]['label'].replace(chr(10), ' ')
        if k in spec:
            ty = 0.915 - 0.045 * spec.index(k)
            ax4.annotate(f"{name}（{ms[k]:.2g} ms，WU={wu:.3f}）", xy=(ms[k], wu), xytext=(0.15, ty), textcoords="data",
                         ha="left", va="center", fontsize=7.4, color=pcol[k], fontweight="bold",
                         arrowprops=dict(arrowstyle="-", color=pcol[k], lw=0.8, alpha=0.7))
        elif k.startswith("cloud"):
            ax4.annotate(f"{name}\n({ms[k]:.2g} ms, WU={wu:.3f})", xy=(ms[k], wu), xytext=(10, -4), textcoords="offset points",
                         ha="left", va="center", fontsize=7.4, color=pcol[k], fontweight="bold")
        else:
            ax4.annotate(f"{name}\n({ms[k]:.2g} ms, WU={wu:.3f})", xy=(ms[k], wu), xytext=(-10, 4), textcoords="offset points",
                         ha="right", va="center", fontsize=7.4, color=pcol[k], fontweight="bold")
    ax4.set_xscale("log")
    ax4.set_xlim(min(ms[k] for k in pts) / 2.5, max(ms[k] for k in pts) * 60)  # 右侧留白给云端标签
    ax4.set_xlabel("单条推理耗时（ms/sample，对数坐标；云端=API 往返，专用模型=批量均摊）", fontsize=9.4)
    ax4.set_ylabel("显式互动 Within-User AUC（95% CI）", fontsize=9.8)
    ax4.grid(True, which="both", ls="--", alpha=0.30)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.set_title("(D) 推理耗时与用户内排序能力（耗时口径不同，仅作量级参考）", fontsize=10.8, fontweight="bold", loc="left", pad=10)

    fig.suptitle(f"图 10：端侧 {loc_name} / 云端 DeepSeek-Flash vs 专用模型（同一 600 条 11 月测试样本）",
                 fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_FIG / "fig10_llm_vs_specialized_benchmark.png", bbox_inches="tight")
    plt.close(fig)
    print("[08b] Merged local + cloud results into llm_benchmark_combined.json & fig10_llm_vs_specialized_benchmark.png")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--merge-only", action="store_true", help="Only merge local & cloud results and plot fig10")
    args = parser.parse_args()

    if args.merge_only:
        merge_and_plot_all()
        return

    slice_df = pd.read_parquet(OUT_RES / "llm_benchmark_slice_600.parquet")
    # evaluate_predictions reads has_meta / duration_bin optionally only when p_comp is passed; all present safely
    cloud_out = {"gateway": GATEWAY_URL, "n_samples": int(len(slice_df)), "runs": {}}
    preds_cols = {
        "te_row_idx": slice_df["te_row_idx"].values,
        "uid": slice_df["uid"].values,
        "day_idx": slice_df["day_idx"].values,
        "y_engage": slice_df["y_engage"].values,
        "y_deep10": slice_df["y_deep10"].values,
        "y_rel_ratio": slice_df["y_rel_ratio"].values,
    }

    for key, model_id, disp_name, ctx_col in CLOUD_SPECS:
        stats, arrs = run_single_cloud_spec(slice_df, key, model_id, disp_name, ctx_col, max_workers=10)
        cloud_out["runs"][key] = stats
        preds_cols.update(arrs)
        # Incremental checkpoint after each model
        pd.DataFrame(preds_cols).to_parquet(OUT_RES / "cloud_llm_preds.parquet", index=False)
        with open(OUT_RES / "cloud_llm_results.json", "w", encoding="utf-8") as f:
            json.dump(cloud_out, f, ensure_ascii=False, indent=2)

    merge_and_plot_all()


if __name__ == "__main__":
    main()
