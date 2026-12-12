"""
模块 8B（阶段 2 云端大模型并行对照）：通过 magpie OpenAI 网关评测云端大模型并合并全量 fig10 对照图
-----------------------------------------------------------------------------------------------------
调用验证通过的本地 magpie 网关 (http://127.0.0.1:3540/v1, Bearer magpie)，在完全冻结的同一批
600 条 11 月终考视频 (outputs/results/llm_benchmark_slice_600.parquet) 上并发评测 3 组云端对照：
  1. cloud_deepseek_short : auto/dfmodel (DeepSeek-Flash) + 3天短上下文 Prompt
  2. cloud_deepseek_full  : auto/dfmodel (DeepSeek-Flash) + 全量三尺度跨场景 Prompt
  3. cloud_sensenova_full : raccoon/sn-sensenova-6-8-flash-lite (SenseNova-6.8-Lite) + 全量 Prompt

完成后自动（或通过 --merge-only）与端侧 Qwen2.5-7B-Instruct (08) 及专用融合模型合并，
产出 outputs/results/llm_benchmark_combined.json 与出版级 4 联对照图 fig10_llm_vs_specialized_benchmark.png。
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
from sklearn.metrics import f1_score, precision_score, recall_score

from utils_eval import OUT_FIG, OUT_RES, evaluate_predictions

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


def merge_and_plot_all():
    """合并端侧 Qwen2.5-7B + 云端 DeepSeek-Flash + 专用模型（对称 7 模型对比），并绘制终极 fig10。"""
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

    loc_name = loc["efficiency"]["llm_short_name"]

    # Unified 7-model registry (strictly same 600 rows!)
    unified_models = {
        "local_short": {
            "label": f"{loc_name}\n(端侧短)",
            "table_name": f"端侧 `{loc_name}`（3天短上下文）",
            "metrics": loc["models"]["llm_short"],
            "ms": loc["efficiency"]["llm_short_ms_per_sample_logit"],
            "ms_json": loc["efficiency"]["llm_short_ms_per_sample_logit"],
            "hard_pos": loc["positivity_bias"]["llm_short_hard_pos_rate"],
            "prec": loc["positivity_bias"]["llm_short_hard_precision"],
            "f1": loc["positivity_bias"]["llm_short_hard_f1"],
            "rel_std": loc["mean_collapse"]["llm_short_rel_std"],
        },
        "local_full": {
            "label": f"{loc_name}\n(端侧全量)",
            "table_name": f"端侧 `{loc_name}`（全量三尺度）",
            "metrics": loc["models"]["llm_full"],
            "ms": loc["efficiency"]["llm_full_ms_per_sample_logit"],
            "ms_json": loc["efficiency"]["llm_full_ms_per_sample_json"],
            "hard_pos": loc["positivity_bias"]["llm_full_hard_pos_rate"],
            "prec": loc["positivity_bias"]["llm_full_hard_precision"],
            "f1": loc["positivity_bias"]["llm_full_hard_f1"],
            "rel_std": loc["mean_collapse"]["llm_full_rel_std"],
        },
        "cloud_deepseek_short": {
            "label": "DeepSeek-Flash\n(云端短)",
            "table_name": "云端 `DeepSeek-Flash`（3天短上下文）",
            "metrics": cld["runs"]["cloud_deepseek_short"]["metrics"],
            "ms": cld["runs"]["cloud_deepseek_short"]["mean_single_call_ms"],
            "hard_pos": cld["runs"]["cloud_deepseek_short"]["hard_pos_rate"],
            "prec": cld["runs"]["cloud_deepseek_short"]["hard_precision"],
            "f1": cld["runs"]["cloud_deepseek_short"]["hard_f1"],
            "rel_std": cld["runs"]["cloud_deepseek_short"]["rel_std"],
        },
        "cloud_deepseek_full": {
            "label": "DeepSeek-Flash\n(云端全量)",
            "table_name": "云端 `DeepSeek-Flash`（全量三尺度）",
            "metrics": cld["runs"]["cloud_deepseek_full"]["metrics"],
            "ms": cld["runs"]["cloud_deepseek_full"]["mean_single_call_ms"],
            "hard_pos": cld["runs"]["cloud_deepseek_full"]["hard_pos_rate"],
            "prec": cld["runs"]["cloud_deepseek_full"]["hard_precision"],
            "f1": cld["runs"]["cloud_deepseek_full"]["hard_f1"],
            "rel_std": cld["runs"]["cloud_deepseek_full"]["rel_std"],
        },
        "mmoe_gru": {
            "label": "GRU-Attn\nMMoE",
            "table_name": "自研 `GRU-Attn 软门控 MMoE`（~0.4M 参数）",
            "metrics": loc["models"]["mmoe_gru"],
            "ms": loc["efficiency"]["mmoe_ms_per_sample"],
            "rel_std": float(loc_df["mmoe_rel"].std()),
        },
        "lgbm_tuned": {
            "label": "深度\nLightGBM",
            "table_name": "自研 `深度多树 LightGBM`",
            "metrics": loc["models"]["lgbm_tuned"],
            "ms": loc["efficiency"]["lgbm_ms_per_sample"],
            "rel_std": float(loc_df["lgbm_rel"].std()),
        },
        "hybrid_50_50": {
            "label": "最终50/50\n互补融合",
            "table_name": "**自研 `LightGBM + GRU-Attn MMoE` 融合**",
            "metrics": loc["models"]["hybrid_50_50"],
            "ms": loc["efficiency"]["hybrid_ms_per_sample"],
            "hard_pos": loc["positivity_bias"]["hybrid_pred_mean_prob"],
            "prec": loc["positivity_bias"]["hybrid_top_k_matched_precision"],
            "f1": loc["positivity_bias"]["hybrid_top_k_matched_f1"],
            "rel_std": loc["mean_collapse"]["hybrid_rel_std"],
        },
    }

    combined = {
        "benchmark_slice": loc["benchmark_slice"],
        "local_efficiency": loc["efficiency"],
        "positivity_bias": loc["positivity_bias"],
        "mean_collapse": {
            **loc["mean_collapse"],
            "cloud_deepseek_short_rel_mean": cld["runs"]["cloud_deepseek_short"]["rel_mean"],
            "cloud_deepseek_short_rel_std": cld["runs"]["cloud_deepseek_short"]["rel_std"],
            "cloud_deepseek_full_rel_mean": cld["runs"]["cloud_deepseek_full"]["rel_mean"],
            "cloud_deepseek_full_rel_std": cld["runs"]["cloud_deepseek_full"]["rel_std"],
        },
        "cloud_runs": cld["runs"],
        "unified_models": unified_models,
        "qualitative_cases": loc.get("qualitative_cases", []),
    }
    with open(OUT_RES / "llm_benchmark_combined.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)

    # Plot unified 2x2 publication-grade fig10
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.8), facecolor="white")

    # Panel A: Symmetric 7-model multi-metric bar+NMAE comparison
    ax1 = axes[0, 0]
    order_a = [
        "local_short", "local_full",
        "cloud_deepseek_short", "cloud_deepseek_full",
        "mmoe_gru", "lgbm_tuned", "hybrid_50_50",
    ]
    x = np.arange(len(order_a))
    w = 0.25
    e_gl = [unified_models[k]["metrics"]["eng_global_auc"] for k in order_a]
    d_gl = [unified_models[k]["metrics"]["deep_global_auc"] for k in order_a]
    e_wu = [unified_models[k]["metrics"]["eng_within_user_auc"] for k in order_a]
    nmae = [unified_models[k]["metrics"]["rel_nmae"] for k in order_a]

    b1 = ax1.bar(x - w, e_gl, width=w, color="#2563EB", alpha=0.88, label="显式互动 Global AUC（左轴）")
    b2 = ax1.bar(x, d_gl, width=w, color="#10B981", alpha=0.88, label="深度观看 Global AUC（左轴）")
    b3 = ax1.bar(x + w, e_wu, width=w, color="#F59E0B", alpha=0.88, label="显式互动 Within-User AUC（左轴）")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 0.008, f"{h:.3f}",
                     ha="center", va="bottom", fontsize=7.1, fontweight="bold", rotation=90)
    ax1.axhline(0.50, color="#94A3B8", ls=":", lw=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([unified_models[k]["label"] for k in order_a], fontsize=8.3)
    ax1.set_ylabel("AUC（越高越好）", fontsize=10.0)
    ax1.set_ylim(0.40, 1.05)
    ax1.grid(axis="y", ls="--", alpha=0.32)
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, nmae, color="#DC2626", marker="D", lw=2.2, ms=6.4, zorder=10, label="连续时长 NMAE（右轴，越低越好）")
    for xi, nv in enumerate(nmae):
        dy_off = 0.014 if xi < 4 else -0.013
        va_s = "bottom" if xi < 4 else "top"
        ax1_r.text(xi, nv + dy_off, f"{nv:.3f}", ha="center", va=va_s, fontsize=7.6, color="#B91C1C", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#FECACA", alpha=0.92))
    ax1_r.set_ylabel("连续相对时长 NMAE（越低越好）", color="#B91C1C", fontsize=9.8)
    ax1_r.tick_params(axis="y", labelcolor="#B91C1C")
    ax1_r.set_ylim(0.050, max(nmae) + 0.042)
    ax1_r.spines["top"].set_visible(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.9, frameon=True)
    ax1.set_title("(A) 端侧 7B + 云端 DeepSeek-Flash vs 专用模型：600 条同口径终考对比", fontsize=10.9, fontweight="bold", loc="left", pad=10)

    # Panel B: Hard-Label Calibration Bias & Precision/F1 Comparison
    ax2 = axes[0, 1]
    true_rate = loc["benchmark_slice"]["true_engage_rate"] * 100
    pb_keys = ["local_short", "local_full", "cloud_deepseek_short", "cloud_deepseek_full", "hybrid_50_50"]
    cats_b = ["真实自然\n基础率", f"{loc_name}\n(端侧短)", f"{loc_name}\n(端侧全量)", "DeepSeek\nFlash(短)", "DeepSeek\nFlash(全量)", "自研50/50\n融合(同K)"]
    pos_vals = [true_rate] + [unified_models[k]["hard_pos"] * 100 for k in pb_keys]
    prec_vals = [100.0] + [unified_models[k]["prec"] * 100 for k in pb_keys]
    xb = np.arange(len(cats_b))
    wb = 0.36
    bcols = ["#0F172A", "#F97316", "#EF4444", "#F59E0B", "#B91C1C", "#2563EB"]
    br = ax2.bar(xb - wb/2, pos_vals, width=wb, color=bcols, alpha=0.90, label="预测/真实互动占比 (%)")
    for bar, v in zip(br, pos_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    bp = ax2.bar(xb[1:] + wb/2, prec_vals[1:], width=wb, color="#10B981", alpha=0.88, label="预测正例真实精确率 Precision (%)")
    for bar, v in zip(bp, prec_vals[1:]):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#065F46")
    ax2.axhline(true_rate, color="#0F172A", ls="--", lw=1.2, alpha=0.6)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats_b, fontsize=8.3)
    ax2.set_ylabel("百分比 (%)", fontsize=10.0)
    ax2.set_ylim(0, max(max(pos_vals), max(prec_vals[1:])) + 18)
    ax2.grid(axis="y", ls="--", alpha=0.32)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)
    ax2.set_title("(B) 大模型硬判校准偏差与精确率对比（过度保守/失准 vs 自研融合）", fontsize=10.8, fontweight="bold", loc="left", pad=10)

    # Panel C: Mean-Collapse Histogram
    ax3 = axes[1, 0]
    bins = np.linspace(0.0, 1.0, 21)
    y_true_r = loc_df["y_rel_ratio"].values
    p_hyb_r = loc_df["hybrid_rel"].values
    p_loc_r = loc_df["llm_full_rel"].values
    p_ds_r = cld_df["cloud_deepseek_full_rel"].values

    ax3.hist(y_true_r, bins=bins, density=True, color="#CBD5E1", edgecolor="#64748B", alpha=0.50,
             label=f"真实相对时长（双峰分布, std={np.std(y_true_r):.3f}）")
    edges = bins
    centers = 0.5 * (edges[:-1] + edges[1:])
    for arr, col, mk, lbl in [
        (p_hyb_r, "#2563EB", "o", f"自研 50/50 融合（贴合变化, std={np.std(p_hyb_r):.3f}）"),
        (p_loc_r, "#EF4444", "^", f"端侧 {loc_name}（坍缩, std={np.std(p_loc_r):.3f}）"),
        (p_ds_r, "#7C3AED", "s", f"云端 DeepSeek-Flash（坍缩, std={np.std(p_ds_r):.3f}）"),
    ]:
        hh, _ = np.histogram(arr, bins=bins, density=True)
        ax3.plot(centers, hh, marker=mk, ms=4.2, lw=2.2, color=col, label=lbl)
    ax3.set_xlabel("归一化相对观看比例 rel_ratio（0=秒划, 0.5=1倍完播, 1.0=重看2倍）", fontsize=9.6)
    ax3.set_ylabel("概率密度", fontsize=10.0)
    ax3.grid(True, ls="--", alpha=0.32)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax3.set_title("(C) 复现原论文“连续时长均值坍缩”：LLM 预测分布集中扎堆", fontsize=10.9, fontweight="bold", loc="left", pad=10)

    # Panel D: Pareto Speed vs Within-User AUC
    ax4 = axes[1, 1]
    q7_full_ms = unified_models["local_full"].get("ms_json", unified_models["local_full"]["ms"])
    pts = [
        (f"端侧 {loc_name} (短)", unified_models["local_short"]["ms"], unified_models["local_short"]["metrics"]["eng_within_user_auc"], "#F97316", "s", 160, (-14, -26, "right")),
        (f"端侧 {loc_name} (全量JSON)", q7_full_ms, unified_models["local_full"]["metrics"]["eng_within_user_auc"], "#EF4444", "s", 160, (-14, 18, "right")),
        ("DeepSeek-Flash (短)", unified_models["cloud_deepseek_short"]["ms"], unified_models["cloud_deepseek_short"]["metrics"]["eng_within_user_auc"], "#F59E0B", "D", 150, (-14, -20, "right")),
        ("DeepSeek-Flash (全量)", unified_models["cloud_deepseek_full"]["ms"], unified_models["cloud_deepseek_full"]["metrics"]["eng_within_user_auc"], "#991B1B", "D", 160, (-14, 6, "right")),
        ("GRU-Attn MMoE (0.49M)", unified_models["mmoe_gru"]["ms"], unified_models["mmoe_gru"]["metrics"]["eng_within_user_auc"], "#7C3AED", "o", 170, (12, -32, "left")),
        ("深度 LightGBM", unified_models["lgbm_tuned"]["ms"], unified_models["lgbm_tuned"]["metrics"]["eng_within_user_auc"], "#10B981", "^", 180, (10, 18, "left")),
        ("最终 50/50 融合", unified_models["hybrid_50_50"]["ms"], unified_models["hybrid_50_50"]["metrics"]["eng_within_user_auc"], "#2563EB", "*", 300, (55, -2, "left")),
    ]
    for pname, ms, wu, col, mk, sz, (dx, dy, ha) in pts:
        ax4.scatter([ms], [wu], color=col, marker=mk, s=sz, zorder=6, edgecolors="white", linewidths=1.0)
        ax4.annotate(
            f"{pname}\n({ms:.2f}ms, WU={wu:.3f})",
            xy=(ms, wu),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=7.8,
            fontweight="bold",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.65),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, alpha=0.90),
        )
    ax4.set_xscale("log")
    ax4.set_xlabel("单条样本推理延迟（ms/sample，对数坐标，越靠左越快）", fontsize=9.6)
    ax4.set_ylabel("显式互动 Within-User AUC（越靠上越懂单个人）", fontsize=9.8)
    all_ms = [p[1] for p in pts]
    all_wu = [p[2] for p in pts]
    ax4.set_xlim(min(all_ms) * 0.35, max(all_ms) * 2.8)
    ax4.set_ylim(min(all_wu) - 0.065, max(all_wu) + 0.065)
    ax4.grid(True, which="both", ls="--", alpha=0.30)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    sp = unified_models["cloud_deepseek_full"]["ms"] / max(unified_models["hybrid_50_50"]["ms"], 1e-6)
    ax4.set_title(f"(D) 效率-精度帕累托对比：自研融合比云端 DeepSeek-Flash 快 {sp:,.0f} 倍", fontsize=10.8, fontweight="bold", loc="left", pad=10)

    fig.suptitle(f"图 10：端侧 ({loc_name}) + 云端旗舰 (DeepSeek-Flash) vs 自研三尺度融合（600 条同口径终考对比）",
                 fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_FIG / "fig10_llm_vs_specialized_benchmark.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[08b] Merged local + cloud results into llm_benchmark_combined.json & fig10_llm_vs_specialized_benchmark.png!")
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
