"""
模块 7：生成全部汇报高清图表（fig00、fig04–fig09）与实验总报告（experiment_report.md）
--------------------------------------------------------------------------------------
所有图题与报告结论均由 outputs/results/*.json 计算得出（含 10_significance_and_robustness.py 的显著性与稳健性审计），
不在代码里写死任何实验数字；“显著 / 不显著”一律以用户级 bootstrap 95% 置信区间是否跨 0 为准。
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_RES = BASE_DIR / "outputs" / "results"
OUT_FIG = BASE_DIR / "outputs" / "figures"


def load_json(name: str) -> dict:
    with open(OUT_RES / name, "r", encoding="utf-8") as f:
        return json.load(f)


def make_fig00_architecture(base_abl: dict, mmoe_res: dict):
    """图 0：GRU+目标注意力三时间尺度软门控多任务网络（MMoE）整体架构与防泄露训练流程图（PPT 方法论页专用）。"""
    n_full = base_abl["feature_counts"]["full_all"]
    bd = mmoe_res["branch_dims"]
    fig, ax = plt.subplots(figsize=(16.0, 9.2), facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, title, body="", fc="#EFF6FF", ec="#2563EB", tc="#1E3A8A", tsize=10.2, bsize=8.3, lw=1.6):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9", fc=fc, ec=ec, lw=lw)
        ax.add_patch(p)
        if body:
            ax.text(x + w/2, y + h*0.68, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=tc)
            ax.text(x + w/2, y + h*0.28, body, ha="center", va="center", fontsize=bsize, color="#334155", linespacing=1.25)
        else:
            ax.text(x + w/2, y + h/2, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=tc)

    def arrow(x1, y1, x2, y2, color="#475569", lw=1.5, style="-|>", rad=0.0):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                              color=color, lw=lw, connectionstyle=f"arc3,rad={rad}")
        ax.add_patch(arr)

    # Title banner
    ax.text(50, 59.8, "图 0：GRU+目标注意力三时间尺度软门控多任务网络（GRU-Attn MMoE）架构与防泄露全流程",
            ha="center", va="center", fontsize=13.8, fontweight="bold", color="#0F172A")

    # Top strip: Data Audit & Time Split Pipeline
    box(2, 50.0, 22.5, 7.2, "① 原始日志法医级体检", "200人·212万事件 (91天)\n剔除直播断档/items泄露·禁用退出时间差\n热度计数扣除本人本次行为",
        fc="#FEF2F2", ec="#DC2626", tc="#991B1B")
    box(26.8, 50.0, 22.5, 7.2, "② 严格因果切分与4倍扩容", "热身:9/01–14 | 训练:41.5万条(1/2)\n验证:1.8万条(1/8) | 终考:8.69万条\n严格按时间切分·零未来穿越",
        fc="#EFF6FF", ec="#2563EB", tc="#1E40AF")
    box(51.6, 50.0, 22.5, 7.2, "③ GPU 多模态中文语义编码", "RTX 3070 Ti · BGE-Small-ZH\n编码 45.4万去重标题/OCR/ASR\n前缀和+Max池化兴趣余弦匹配",
        fc="#ECFDF5", ec="#059669", tc="#065F46")
    box(76.4, 50.0, 21.6, 7.2, "④ 双重留出泛化评估体系", "跨时间(11月测试) + 5折未见用户\nGlobal / Within-User AUC + 95%CI\nPR-AUC · NMAE · 剔除重复曝光",
        fc="#F5F3FF", ec="#7C3AED", tc="#5B21B6")
    arrow(24.7, 53.6, 26.6, 53.6, "#64748B")
    arrow(49.5, 53.6, 51.4, 53.6, "#64748B")
    arrow(74.3, 53.6, 76.2, 53.6, "#64748B")

    # Divider label
    ax.plot([2, 98], [47.8, 47.8], ls="--", color="#CBD5E1", lw=1.2)
    ax.text(50, 46.5, f"▼ 核心模型架构：{n_full} 维全场景特征 + 12×10 有序实时序列 → 5 专业专家解耦 → 任务专属软门控 → 三任务协同 + 深度GBDT融合 ▼",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color="#334155")

    # Layer 1: 5 Feature Inputs + Gate Context (y = 36.2..43.8)
    in_specs = [
        (2.0,  f"实时有序序列 ({bd['rt']}维+12×10)", "前12条视频序列+中位数趋势\n物理期望时长+Max语义匹配", "#FFF7ED", "#EA580C", "#9A3412"),
        (18.0, f"短期历史特征 ({bd['s']}维)", "近 3 天视频活跃/互动\n+ 短期BGE语义与期望时长", "#FEFCE8", "#CA8A04", "#854D0E"),
        (34.0, f"长期习惯特征 ({bd['l']}维)", "前 25 天基线+分时长桶习惯\n+ 长期BGE语义与偏好偏差", "#EFF6FF", "#2563EB", "#1E40AF"),
        (50.0, f"跨场景+画像 ({bd['cr']+bd['p']}维)", "搜索/商城/客服实时顺序\n商品属性/语义+静态画像", "#ECFDF5", "#059669", "#065F46"),
        (66.0, f"视频内容情境 ({bd['c']}维)", "时长/认证/热度/负反馈率\n+ BGE 32维内容主题向量", "#F5F3FF", "#7C3AED", "#5B21B6"),
        (82.0, f"路况门控信号 ({bd['g']}维)", "实时连划/趋势·刚搜/刚逛\n近3天活跃与长短期语义漂移", "#FDF2F8", "#DB2777", "#9D174D"),
    ]
    for x, t, b, fc, ec, tc in in_specs:
        box(x, 36.2, 14.8, 7.6, t, b, fc=fc, ec=ec, tc=tc, tsize=8.8, bsize=7.6)

    # Layer 2: 5 Experts + Soft Gate Network (y = 24.5..32.0)
    exp_specs = [
        (2.0,  "专家 E0：GRU+目标注意力", "1层GRU + DIN Target Attn\n按候选视频检索近12条心流", "#FFEDD5", "#EA580C", "#9A3412"),
        (18.0, "专家 E1：短期习惯", "Residual MLP (112维)\n捕捉近 3 天兴趣情绪", "#FEF9C3", "#CA8A04", "#854D0E"),
        (34.0, "专家 E2：长期人格", "Residual MLP (112维)\n捕捉分时长桶稳定偏好", "#DBEAFE", "#2563EB", "#1E40AF"),
        (50.0, "专家 E3：跨场景画像", "High-Dropout MLP (112维)\n融合搜索商城与人口特征", "#D1FAE5", "#059669", "#065F46"),
        (66.0, "专家 E4：纯内容情境", "Content Encoder (112维)\n独立表征视频自身吸引力", "#EDE9FE", "#7C3AED", "#5B21B6"),
    ]
    for x, t, b, fc, ec, tc in exp_specs:
        box(x, 24.5, 14.8, 7.5, t, b, fc=fc, ec=ec, tc=tc, tsize=9.0, bsize=7.7)
        arrow(x + 7.4, 36.0, x + 7.4, 32.2, ec, lw=1.6)

    # Gate box on right
    box(82.0, 22.8, 15.8, 9.2, "★ 任务专属软门控 ★", "3 组独立 Gate MLP\nSoftmax 输出 5 维动态权重\n[g_实, g_短, g_长, g_跨, g_容]",
        fc="#FCE7F3", ec="#DB2777", tc="#9D174D", tsize=9.6, bsize=7.9, lw=2.0)
    arrow(89.4, 36.0, 89.4, 32.2, "#DB2777", lw=1.8)

    # Layer 3: Gated Weighted Fusion + Shared Skip (y = 14.2..20.5)
    box(10.0, 14.2, 62.0, 6.2, "按任务动态加权融合 + PLE 轻量化共享残差直通",
        "h_task = Σ g_k(x_gate) · E_k  +  σ(α) · h_shared    （联合损失：2.0·BCE_互动 + 1.0·BCE_深看 + 3.5·SharpL1_时长，3种子集成）",
        fc="#F8FAFC", ec="#0F172A", tc="#0F172A", tsize=10.1, bsize=8.3, lw=1.8)
    for x, _, _, _, ec, _ in exp_specs:
        arrow(x + 7.4, 24.3, x + 7.4 if x > 10 else 15.0, 20.6, ec, lw=1.4)
    arrow(82.0, 26.2, 72.2, 17.5, "#DB2777", lw=2.0, rad=-0.12)

    # Parallel GBDT branch on bottom right
    box(76.5, 12.2, 21.3, 8.2, "深度多树集成 (GBDT)", f"{n_full} 维 3 深度直方图树集成\nL1 损失直击 NMAE 误差\n与 GRU-MMoE 预先固定 50/50 融合",
        fc="#F0FDF4", ec="#15803D", tc="#14532D", tsize=9.5, bsize=7.9, lw=1.7)

    # Layer 4: 3 Multi-Task Outputs (y = 2.2..10.0)
    out_specs = [
        (4.0,  "任务 1：显式正反馈互动", "点赞/评论/收藏/关注 (Binary)\nGlobal/Within-User AUC · PR-AUC", "#EFF6FF", "#2563EB", "#1E3A8A"),
        (29.0, "任务 2：深度观看 ≥10s", "停留吸引力判别 (Binary)\nAUC · Within-User AUC · Acc", "#ECFDF5", "#059669", "#065F46"),
        (54.0, "任务 3：连续相对观看时长", "对齐原论文连续行为 (Continuous)\nNMAE (↓) · Spearman (↑)", "#FFFBEB", "#D97706", "#92400E"),
    ]
    for x, t, b, fc, ec, tc in out_specs:
        box(x, 2.2, 21.5, 7.6, t, b, fc=fc, ec=ec, tc=tc, tsize=9.6, bsize=8.0, lw=1.7)
        arrow(x + 10.7, 14.0, x + 10.7, 10.0, ec, lw=1.7)

    # Hybrid output box
    box(78.5, 2.2, 19.3, 7.6, "★ 最终混合输出 ★", "GBDT + MMoE 概率等权融合\n输出三任务预测\n（与单模型差异见显著性检验）",
        fc="#FEF3C7", ec="#B45309", tc="#78350F", tsize=9.8, bsize=8.0, lw=2.0)
    arrow(87.2, 12.0, 88.0, 10.0, "#15803D", lw=1.7)
    arrow(75.6, 6.0, 78.3, 6.0, "#B45309", lw=1.8)

    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig00_system_architecture.png", bbox_inches="tight")
    plt.close(fig)


def make_fig04_semantic_and_ablation(sem_gap: dict, base_abl: dict, rob: dict):
    """图 4：纯文本语义排序力（带 95% CI）+ 12 组特征消融（标注与全量模型差异是否显著）。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.8), facecolor="white", gridspec_kw={"width_ratios": [1.0, 1.45]})
    sci = rob["semantic_gap_ci"]

    order_a = ["sem_sim_sh_comb", "sem_sim_lg_eng", "sem_sim_lg_comb", "sem_sim_cross"]
    labels_a = ["短期综合视频\n(近 3 天)", "长期互动视频\n(前 25 天)", "长期综合视频\n(前 25 天)", "跨场景文本\n(搜索+商城)"]
    x = np.arange(len(order_a))
    w = 0.35
    for off, task, col, lab in ((-w / 2, "engage", "#2563EB", "显式互动"), (w / 2, "deep10", "#10B981", "深度观看≥10s")):
        vals = [sci[k][task]["within_user_auc"] for k in order_a]
        err = np.array([[v - sci[k][task]["ci"][0], sci[k][task]["ci"][1] - v] for v, k in zip(vals, order_a)]).T
        bars = ax1.bar(x + off, vals, width=w, color=col, alpha=0.90, yerr=err, capsize=3, ecolor="#334155", label=f"{lab} Within-User AUC（95% CI）")
        for bar, v, k in zip(bars, vals, order_a):
            mark = "" if sci[k][task]["ci_excludes_0.5"] else "（含0.5）"
            ax1.text(bar.get_x() + bar.get_width() / 2, sci[k][task]["ci"][1] + 0.004, f"{v:.3f}{mark}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.axhline(0.50, color="#DC2626", ls="--", lw=1.4, label="随机基线 (0.50)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=9.5)
    lo_all = min(sci[k][t]["ci"][0] for k in order_a for t in ("engage", "deep10"))
    hi_all = max(sci[k][t]["ci"][1] for k in order_a for t in ("engage", "deep10"))
    ax1.set_ylim(min(0.45, lo_all - 0.01), hi_all + 0.04)
    ax1.set_ylabel("纯文本余弦相似度 Within-User AUC", fontsize=10.5)
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.2)
    ax1.set_title("(A) BGE 纯文本相似度的用户内排序力（零表格特征）", fontsize=11.5, fontweight="bold", loc="left", pad=10)

    abl = base_abl["ablations"]
    sig = rob["significance"]["ablations_vs_full"]
    n_full = base_abl["feature_counts"]["full_all"]
    abl_order = [
        ("content_intrinsic_only", "1. 仅曝光前固有内容"),
        ("content_only", "2. 视频内容(含热度/负反馈)"),
        ("content_plus_profile", "3. +静态画像(0天)"),
        ("realtime_only", "4. +仅全场景实时序列"),
        ("short_only", "5. +仅短期历史(3天)"),
        ("long_only", "6. +仅长期历史(25天)"),
        ("no_realtime_full", "7. 消融：去全部实时序列"),
        ("no_rt_cross_seq", "8. 消融：去跨场景实时顺序"),
        ("no_text_full", "9. 消融：去中文语义"),
        ("no_cross_full", "10. 消融：去全部跨场景"),
        ("full_no_pop", "11. 消融：去全站热度"),
        ("full_all", f"12. 全量（{n_full}维）"),
    ]

    def lab(k, cn):
        if k not in sig:
            return cn
        d = sig[k]["eng_within_user_auc"]
        return f"{cn}  [Δ={round(-d['diff'], 3) + 0.0:+.3f}{'*' if d['significant_95'] else ''}]"  # +0.0 去掉负零

    y = np.arange(len(abl_order))
    wu_eng = [abl[k]["test"]["eng_within_user_auc"] for k, _ in abl_order]
    gl_eng = [abl[k]["test"]["eng_global_auc"] for k, _ in abl_order]
    wu_deep = [abl[k]["test"]["deep_within_user_auc"] for k, _ in abl_order]
    ax2.plot(gl_eng, y, marker="s", color="#1D4ED8", lw=2.1, ms=7, label="显式互动 Global AUC")
    ax2.plot(wu_deep, y, marker="^", color="#059669", lw=2.0, ms=7, label="深度观看 Within-User AUC")
    ax2.plot(wu_eng, y, marker="o", color="#D97706", lw=2.3, ms=7.5, label="显式互动 Within-User AUC")
    for yi, (g, we, wd) in enumerate(zip(gl_eng, wu_eng, wu_deep)):
        ax2.text(g + 0.006, yi, f"{g:.3f}", va="center", ha="left", fontsize=8.0, color="#1E40AF", fontweight="bold")
        # 互动 WU 标签放在远离深看三角标记的一侧，避免互相遮挡
        if wd < we:
            ax2.text(we + 0.007, yi, f"{we:.3f}", va="center", ha="left", fontsize=8.0, color="#B45309", fontweight="bold")
        else:
            ax2.text(we - 0.007, yi, f"{we:.3f}", va="center", ha="right", fontsize=8.0, color="#B45309", fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([lab(k, cn) for k, cn in abl_order], fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlim(min(min(wu_eng), min(wu_deep)) - 0.07, max(gl_eng) + 0.06)
    ax2.set_xlabel("11 月测试集 AUC（Δ = 该组 − 全量的互动 Within-User AUC，* 表示 95% CI 不含 0）", fontsize=9.6)
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.8, frameon=True)
    ax2.set_title("(B) 12 组特征消融（标准 LightGBM，同一超参，train-only）", fontsize=11.3, fontweight="bold", loc="left", pad=10)

    fig.suptitle("图 4：纯文本语义排序力与特征消融（均带用户级显著性）", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig04_semantic_gap_and_ablation.png", bbox_inches="tight")
    plt.close(fig)


def make_fig05_model_comparison(base_abl: dict, mmoe_res: dict):
    """图 5：全模型阶梯对比（3 任务多维指标）+ 视频时长分桶完播核查。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19.0, 6.6), facecolor="white", gridspec_kw={"width_ratios": [1.9, 1.0]})
    bsl, mm = base_abl["baselines"], mmoe_res["models"]
    models = [
        ("启发式\n长期均值", bsl["heuristic_user_hist"]["test"]),
        ("强启发式\n近10条", bsl["heuristic_realtime_r10"]["test"]),
        ("线性\nLR/Ridge", bsl["linear_full"]["test"]),
        ("GBDT集成\ntrain-only", bsl["gbdt_tuned_tronly"]["test"]),
        ("单塔MLP\n3种子", mm["single_mlp"]["test"]),
        ("固定5专家\n3种子", mm["fixed_blend_dual_expert"]["test"]),
        ("软门控MMoE\n3种子", mm["soft_gated_mmoe_tronly"]["test"]),
        ("GBDT集成\n重训", bsl["gbdt_full"]["test"]),
        ("软门控MMoE\n重训", mm["soft_gated_mmoe"]["test"]),
        ("50/50融合\n重训", mm["hybrid_gbdt_mmoe"]["test"]),
    ]
    n_tronly = 7

    x = np.arange(len(models))
    w = 0.25
    e_gl = [m["eng_global_auc"] for _, m in models]
    e_wu = [m["eng_within_user_auc"] for _, m in models]
    d_wu = [m["deep_within_user_auc"] for _, m in models]
    nmae = [m["rel_nmae"] for _, m in models]

    b1 = ax1.bar(x - w, e_gl, width=w, color="#2563EB", alpha=0.88, label="显式互动 Global AUC（左轴）")
    b2 = ax1.bar(x, d_wu, width=w, color="#10B981", alpha=0.88, label="深度观看 Within-User AUC（左轴）")
    b3 = ax1.bar(x + w, e_wu, width=w, color="#F59E0B", alpha=0.88, label="显式互动 Within-User AUC（左轴）")
    ax1_r = ax1.twinx()
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            # 柱顶数值画在右轴图层（位于 NMAE 折线之上，避免被折线压住），坐标仍按左轴数据定位
            ax1_r.text(bar.get_x() + bar.get_width()/2, h + 0.008, f"{h:.3f}", transform=ax1.transData,
                       ha="center", va="bottom", fontsize=7.0, fontweight="bold", rotation=90, zorder=12,
                       bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.75))
    ax1.axvline(n_tronly - 0.5, color="#64748B", ls="--", lw=1.2)
    ax1.text((n_tronly - 1) / 2, 1.035, "同口径对比：只用 train 训练（val 早停）", ha="center", va="bottom", fontsize=9.0, color="#334155", fontweight="bold")
    ax1.text(n_tronly + 1.0, 1.035, "最终模型：train+val 重训", ha="center", va="bottom", fontsize=9.0, color="#334155", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([n for n, _ in models], fontsize=8.4)
    ax1.set_ylabel("AUC（越高越好）", fontsize=10.5)
    ax1.set_ylim(0.42, 1.08)
    ax1.grid(axis="y", ls="--", alpha=0.32)
    ax1.spines["top"].set_visible(False)

    ax1_r.plot(x, nmae, color="#DC2626", marker="D", lw=2.0, ms=6.0, zorder=10, label="连续观看时长 NMAE（右轴，越低越好）")
    for xi, nv in enumerate(nmae):
        ax1_r.text(xi, nv - 0.006, f"{nv:.4f}", ha="center", va="top", fontsize=7.2, color="#B91C1C", fontweight="bold", zorder=11,
                   bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax1_r.set_ylabel("连续相对时长 NMAE（越低越好）", color="#B91C1C", fontsize=10)
    ax1_r.tick_params(axis="y", labelcolor="#B91C1C")
    ax1_r.set_ylim(min(nmae) - 0.035, max(nmae) + 0.035)
    ax1_r.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.4, frameon=True)
    ax1.set_title("(A) 模型阶梯（11 月测试集；左：同口径 train-only，右：最终重训模型）", fontsize=11.5, fontweight="bold", loc="left", pad=22)

    comp_bins = base_abl["baselines"]["gbdt_full"]["test"]["comp_auc_by_dur_bin"]
    bin_order = ["<=15s", "15-30s", "30-60s", "60-180s", ">180s"]
    bin_cn = ["≤15秒", "15–30秒", "30–60秒", "60–180秒", ">180秒"]
    pos_r = [comp_bins[b]["pos_rate"] * 100 for b in bin_order if b in comp_bins]
    b_auc = [comp_bins[b]["auc"] for b in bin_order if b in comp_bins]
    b_ns = [comp_bins[b]["n"] for b in bin_order if b in comp_bins]
    x2 = np.arange(len(pos_r))

    bars_p = ax2.bar(x2, pos_r, width=0.52, color="#93C5FD", alpha=0.85, label="该时长桶真实完播率（左轴 %）")
    for bar, pv in zip(bars_p, pos_r):
        ax2.text(bar.get_x() + bar.get_width()/2, pv + 1.2, f"{pv:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#1D4ED8", fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{c}\n(n={n:,})" for c, n in zip(bin_cn, b_ns)], fontsize=8.8)
    ax2.set_ylabel("真实完播率 (%)", color="#1D4ED8", fontsize=10)
    ax2.set_ylim(0, max(pos_r) + 16)
    ax2.grid(axis="y", ls="--", alpha=0.32)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(x2, b_auc, color="#059669", marker="o", lw=2.4, ms=8, label="同桶内模型 AUC（右轴）")
    for xi, av in zip(x2, b_auc):
        ax2_r.text(xi, av + 0.015, f"{av:.3f}", ha="center", va="bottom", fontsize=8.8, color="#047857", fontweight="bold")
    ax2_r.set_ylabel("时长受控完播 AUC", color="#047857", fontsize=10)
    ax2_r.tick_params(axis="y", labelcolor="#047857")
    ax2_r.set_ylim(0.55, 0.96)
    ax2_r.spines["top"].set_visible(False)

    hb1, lb1 = ax2.get_legend_handles_labels()
    hb2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(hb1 + hb2, lb1 + lb2, loc="upper right", fontsize=8.5)
    ax2.set_title("(B) 控制视频时长分桶后的完播预测稳健性", fontsize=11.5, fontweight="bold", loc="left", pad=10)

    fig.suptitle("图 5：模型阶梯对比（统一协议）与时长受控的完播核查", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig05_model_comparison_and_dur_strat.png", bbox_inches="tight")
    plt.close(fig)


def make_fig06_gate_interpretability(gate_res: dict):
    """图 6：门控权重与专家屏蔽实验（2×2）：门控分布、屏蔽某专家后的指标变化、随实时状态 / 近 3 天活跃的门控变化。"""
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.0), facecolor="white")
    experts = ["realtime", "short_3d", "long_25d", "cross_prof", "content"]
    exp_cn = ["实时专家(分钟级)", "短期专家(3天)", "长期专家(25天)", "跨场景+画像", "纯内容专家"]
    exp_cols = ["#EA580C", "#F59E0B", "#2563EB", "#10B981", "#8B5CF6"]

    # (A) 任务级平均门控
    ax = axes[0, 0]
    tasks = [("engage", "显式互动"), ("deep10", "深度观看≥10s"), ("rel_ratio", "连续相对时长")]
    xt = np.arange(len(tasks))
    bottom = np.zeros(len(tasks))
    for ek, ecn, col in zip(experts, exp_cn, exp_cols):
        vals = np.array([gate_res["overall_mean_by_task"][tk][ek]["mean"] for tk, _ in tasks])
        ax.bar(xt, vals, bottom=bottom, width=0.52, color=col, alpha=0.90, label=ecn)
        for xi, (v, b) in enumerate(zip(vals, bottom)):
            if v >= 0.07:
                ax.text(xi, b + v/2, f"{v*100:.1f}%", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
        bottom += vals
    ax.set_xticks(xt)
    ax.set_xticklabels([tcn for _, tcn in tasks], fontsize=10)
    ax.set_ylabel("平均软门控权重占比", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8.3)
    ax.set_title("(A) 各任务的平均门控权重（门控≠重要性，见 B）", fontsize=11.3, fontweight="bold", loc="left", pad=8)

    # (B) 专家屏蔽：Δ 用户内 AUC
    ax = axes[0, 1]
    em = gate_res["expert_masking"]
    xe = np.arange(len(experts))
    w = 0.38
    d_eng = [em["mask_one_expert"][e]["delta_eng_within_user_auc"] for e in experts]
    d_deep = [em["mask_one_expert"][e]["delta_deep_within_user_auc"] for e in experts]
    ax.bar(xe - w/2, d_eng, width=w, color="#F59E0B", label="互动 Within-User AUC 变化")
    ax.bar(xe + w/2, d_deep, width=w, color="#10B981", label="深看 Within-User AUC 变化")
    for xi, e in enumerate(experts):
        g_e = em["mask_one_expert"][e]["mean_gate_by_task"]
        ax.text(xi, min(d_eng[xi], d_deep[xi], 0) - 0.002, f"门控 互动{g_e['engage']*100:.0f}%\n深看{g_e['deep10']*100:.0f}%",
                ha="center", va="top", fontsize=7.6, color="#334155")
    ax.axhline(0, color="#334155", lw=1.0)
    ax.set_xticks(xe)
    ax.set_xticklabels([f"屏蔽\n{c}" for c in exp_cn], fontsize=8.6)
    lo = min(min(d_eng), min(d_deep), 0)
    ax.set_ylim(lo - 0.012, max(max(d_eng), max(d_deep), 0) + 0.006)
    ax.set_ylabel("屏蔽后 − 屏蔽前（越负 = 越依赖该专家）", fontsize=9.6)
    so, sk = em["shared_skip_off"], em["all_experts_off_skip_only"]
    ax.text(0.98, 0.04,
            f"关闭共享旁路：互动 {so['delta_eng_within_user_auc']:+.3f} / 深看 {so['delta_deep_within_user_auc']:+.3f}\n"
            f"只留共享旁路（5 专家全关）：互动 {sk['delta_eng_within_user_auc']:+.3f} / 深看 {sk['delta_deep_within_user_auc']:+.3f}\n"
            f"门控大小与屏蔽损失的秩相关：互动 {em['gate_vs_drop_spearman']['engage']:+.2f} · 深看 {em['gate_vs_drop_spearman']['deep10']:+.2f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"))
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.3)
    ax.set_title("(B) 专家屏蔽实验：逐个关掉专家后测试集指标的变化", fontsize=11.3, fontweight="bold", loc="left", pad=8)

    # (C) 互动任务门控随实时刷屏状态
    ax = axes[1, 0]
    flow_keys = list(gate_res["by_rt_flow_state"].keys())
    xf = np.arange(len(flow_keys))
    for ek, ecn, col in zip(experts, exp_cn, exp_cols):
        vals = [gate_res["by_rt_flow_state"][fk]["engage"][ek] for fk in flow_keys]
        ax.plot(xf, vals, marker="o", lw=2.2, ms=6.8, color=col, label=ecn)
        ax.text(xf[-1] + 0.08, vals[-1], f"{vals[-1]*100:.1f}%", va="center", ha="left", fontsize=8.2, color=col, fontweight="bold")
    ax.set_xticks(xf)
    ax.set_xticklabels([f"{fk}\n(n={gate_res['by_rt_flow_state'][fk]['n']:,})" for fk in flow_keys], fontsize=8.2)
    ax.set_xlim(-0.2, len(xf) - 0.25)
    ax.set_ylabel("显式互动任务门控权重", fontsize=10)
    ax.grid(True, ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(C) 互动任务门控随实时刷屏状态的变化", fontsize=11.3, fontweight="bold", loc="left", pad=8)

    # (D) 深看任务门控随近 3 天活跃天数
    ax = axes[1, 1]
    days_keys = [k for k in ("0", "1", "2", "3") if k in gate_res["by_short_active_days"]]
    xd = np.arange(len(days_keys))
    for ek, ecn, col in zip(experts, exp_cn, exp_cols):
        vals = [gate_res["by_short_active_days"][dk]["deep10"][ek] for dk in days_keys]
        ax.plot(xd, vals, marker="s", lw=2.2, ms=6.8, color=col, label=ecn)
        ax.text(xd[-1] + 0.08, vals[-1], f"{vals[-1]*100:.1f}%", va="center", ha="left", fontsize=8.2, color=col, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels([f"{dk} 天\n(n={gate_res['by_short_active_days'][dk]['n']:,})" for dk in days_keys], fontsize=8.8)
    ax.set_xlim(-0.2, len(xd) - 0.25)
    ax.set_ylabel("深度观看任务门控权重", fontsize=10)
    ax.set_xlabel("用户近 3 天活跃天数", fontsize=10)
    ax.grid(True, ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(D) 深看任务门控随近 3 天活跃度的变化", fontsize=11.3, fontweight="bold", loc="left", pad=8)

    fig.suptitle("图 6：5 专家软门控的权重分布与专家屏蔽检验", fontsize=13.5, fontweight="bold", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig06_mmoe_gate_interpretability.png", bbox_inches="tight")
    plt.close(fig)


def make_fig07_cold_start(cs_res: dict, base_abl: dict):
    """图 7：五折未见用户泛化的信息阶梯（误差棒 = 5 折间标准差）。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.6), facecolor="white")
    tiers = cs_res["tiers"]
    order = ["tier0_content_only", "tier1_plus_profile", "tier1b_rt_session", "tier2_1d_hist", "tier3_3d_hist", "tier4_7d_hist", "tier5_28d_full"]
    xlabels = ["0天\n纯内容", "0天\n+画像", "分钟级\n实时会话", "1天\n历史", "3天\n历史", "7天\n历史", "28天\n全特征"]
    x = np.arange(len(order))

    e_gl = [tiers[k]["test"]["eng_global_auc"] for k in order]
    e_wu = [tiers[k]["test"]["eng_within_user_auc"] for k in order]
    d_wu = [tiers[k]["test"]["deep_within_user_auc"] for k in order]
    e_pr = [tiers[k]["test"]["eng_pr_auc"] for k in order]
    nmae = [tiers[k]["test"]["rel_nmae"] for k in order]
    seen_gb = base_abl["baselines"]["gbdt_full"]["test"]

    sd_gl = [tiers[k]["fold_summary"]["eng_global_auc"]["std"] for k in order]
    sd_wu = [tiers[k]["fold_summary"]["eng_within_user_auc"]["std"] for k in order]
    ax1.errorbar(x, e_gl, yerr=sd_gl, fmt="none", ecolor="#2563EB", capsize=3, alpha=0.7)
    ax1.errorbar(x, e_wu, yerr=sd_wu, fmt="none", ecolor="#F59E0B", capsize=3, alpha=0.7)
    ax1.plot(x, e_gl, marker="s", lw=2.4, ms=7.2, color="#2563EB", label="显式互动 Global AUC（未见用户）")
    ax1.axhline(seen_gb["eng_global_auc"], color="#2563EB", ls=":", lw=1.5, alpha=0.75, label=f"已见用户（GBDT 重训）({seen_gb['eng_global_auc']:.4f})")
    ax1.plot(x, e_wu, marker="o", lw=2.4, ms=7.2, color="#F59E0B", label="显式互动 Within-User AUC（未见用户）")
    ax1.plot(x, d_wu, marker="^", lw=2.2, ms=7.2, color="#10B981", label="深度观看 Within-User AUC（未见用户）")

    for xi, (g, d, wv) in enumerate(zip(e_gl, d_wu, e_wu)):
        ax1.text(xi, g + sd_gl[xi] + 0.006, f"{g:.3f}", ha="center", va="bottom", fontsize=8.0, color="#1D4ED8", fontweight="bold")
        if wv >= d:
            ax1.text(xi, wv + 0.010, f"{wv:.3f}", ha="center", va="bottom", fontsize=7.9, color="#B45309", fontweight="bold")
            ax1.text(xi, d - 0.015, f"{d:.3f}", ha="center", va="top", fontsize=7.9, color="#047857", fontweight="bold")
        else:
            ax1.text(xi, d + 0.010, f"{d:.3f}", ha="center", va="bottom", fontsize=7.9, color="#047857", fontweight="bold")
            ax1.text(xi, wv - 0.015, f"{wv:.3f}", ha="center", va="top", fontsize=7.9, color="#B45309", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=9.0)
    ax1.set_ylabel("AUC（11 月测试集，训练未见过的用户）", fontsize=10.5)
    ax1.set_ylim(min(min(e_wu), min(d_wu)) - 0.06, 1.0)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8.0)
    ax1.set_title("(A) 未见用户：随可用信息增加的 AUC（误差棒=折间标准差）", fontsize=11.3, fontweight="bold", loc="left", pad=8)

    ax2.plot(x, e_pr, marker="o", lw=2.5, ms=7.2, color="#7C3AED", label="显式互动 PR-AUC（左轴，越高越好）")
    ax2.axhline(seen_gb["eng_pr_auc"], color="#7C3AED", ls=":", lw=1.5, alpha=0.7, label=f"已见用户 PR-AUC ({seen_gb['eng_pr_auc']:.4f})")
    for xi, pv in enumerate(e_pr):
        rising = xi + 1 < len(e_pr) and e_pr[xi + 1] > pv + 0.05  # 折线陡升时标签放在点下方，避免压线
        ax2.text(xi, pv - 0.012 if rising else pv + 0.012, f"{pv:.3f}", ha="center", va="top" if rising else "bottom",
                 fontsize=8.2, color="#6D28D9", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=9.0)
    ax2.set_ylabel("显式互动 PR-AUC（越高越好）", color="#6D28D9", fontsize=10.5)
    ax2.tick_params(axis="y", labelcolor="#6D28D9")
    ax2.set_ylim(min(e_pr) - 0.04, max(max(e_pr), seen_gb["eng_pr_auc"]) + 0.07)
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, nmae, marker="D", lw=2.3, ms=6.8, color="#DC2626", label="连续相对时长 NMAE（右轴，越低越好）")
    for xi, nv in enumerate(nmae):
        ax2_r.text(xi, nv - 0.004, f"{nv:.4f}", ha="center", va="top", fontsize=8.0, color="#B91C1C", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax2_r.set_ylabel("连续相对观看时长 NMAE（越低越好）", color="#B91C1C", fontsize=10)
    ax2_r.tick_params(axis="y", labelcolor="#B91C1C")
    ax2_r.set_ylim(min(nmae) - 0.020, max(nmae) + 0.020)
    ax2_r.spines["top"].set_visible(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8.0)
    ax2.set_title("(B) 未见用户的 PR-AUC 与时长误差（NMAE）", fontsize=11.3, fontweight="bold", loc="left", pad=8)

    fig.suptitle("图 7：五折未见用户泛化（测试用户均为成熟账号，非真正新用户冷启动）", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig07_cold_start_transfer_curve.png", bbox_inches="tight")
    plt.close(fig)


def make_fig08_business_lift(mmoe_res: dict, rob: dict):
    """图 8：PPT 最直观业务效果展示——Top-K 真实命中率、提升倍数（Lift）与同用户首尾对比。"""
    bl = mmoe_res["business_lift"]["hybrid_gbdt_mmoe"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.6), facecolor="white", gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: Global Top-K Hit Rate & Cumulative Recall for Explicit Engage
    tk = bl["engage_topk"]
    base_pct = bl["engage_base_rate"] * 100
    labels = ["Top 1%", "Top 5%", "Top 10%", "Top 20%", "Top 30%", "后 50%"]
    hits = [
        tk["top_1pct"]["hit_rate"] * 100,
        tk["top_5pct"]["hit_rate"] * 100,
        tk["top_10pct"]["hit_rate"] * 100,
        tk["top_20pct"]["hit_rate"] * 100,
        tk["top_30pct"]["hit_rate"] * 100,
        bl["engage_bottom_50pct_hit_rate"] * 100,
    ]
    lifts = [h / base_pct for h in hits]
    recalls = [
        tk["top_1pct"]["recall"] * 100,
        tk["top_5pct"]["recall"] * 100,
        tk["top_10pct"]["recall"] * 100,
        tk["top_20pct"]["recall"] * 100,
        tk["top_30pct"]["recall"] * 100,
        np.nan,
    ]
    cols = ["#1D4ED8", "#2563EB", "#3B82F6", "#60A5FA", "#93C5FD", "#CBD5E1"]
    x = np.arange(len(labels))
    bars = ax1.bar(x, hits, width=0.55, color=cols, alpha=0.92, label="该分位真实互动命中率（左轴 %）")
    ax1.axhline(base_pct, color="#64748B", ls="--", lw=1.4, label=f"全量自然基础率 ({base_pct:.2f}%)")
    r2l = (max(hits) + 18) / 112.0  # 右轴召回率→左轴单位（两轴 ylim 均从 0 起，见下方 set_ylim）
    for i, (bar, h, lf) in enumerate(zip(bars, hits, lifts)):
        txt = f"{h:.1f}%\n({lf:.1f}x)" if lf >= 1.0 else f"{h:.2f}%"
        xc = bar.get_x() + bar.get_width()/2
        if h >= 25:  # 高柱：标签放在柱内；若召回率折线经过柱顶附近，则把标签下移到折线下方
            y_line = recalls[i] * r2l if not np.isnan(recalls[i]) else -1.0
            top = h - 1.5 if y_line < h - 14 else min(h - 1.5, y_line - 10)
            ax1.text(xc, top, txt, ha="center", va="top", fontsize=8.4, fontweight="bold", color="white")
        else:  # 矮柱：标签放在柱顶与基础率虚线二者较高者之上
            ax1.text(xc, max(h, base_pct) + 1.5, txt, ha="center", va="bottom", fontsize=8.4, fontweight="bold",
                     color="#1E3A8A" if lf >= 1.0 else "#475569")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("真实显式互动命中率 (%)", color="#1D4ED8", fontsize=10.5)
    ax1.set_ylim(0, max(hits) + 18)
    ax1.grid(axis="y", ls="--", alpha=0.32)
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    valid_x = x[:5]
    valid_r = recalls[:5]
    ax1_r.plot(valid_x, valid_r, color="#DC2626", marker="o", lw=2.4, ms=7.5, zorder=10, label="累积捕获真实互动比例（右轴 %）")
    offsets_r = [(0.42, -4.5), (0.0, 5.5), (0.0, 5.5), (0.0, 5.5), (0.0, 4.8)]
    for xi, rv, (dx, dy) in zip(valid_x, valid_r, offsets_r):
        ax1_r.text(xi + dx, rv + dy, f"捕获{rv:.1f}%", ha="center", va="bottom", fontsize=8.2, color="#B91C1C", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#FECACA", alpha=0.92))
    ax1_r.set_ylabel("累积捕获真实互动比例 Recall (%)", color="#B91C1C", fontsize=10)
    ax1_r.tick_params(axis="y", labelcolor="#B91C1C")
    ax1_r.set_ylim(0, 112)
    ax1_r.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.4, frameon=True)
    t1 = tk["top_1pct"]
    ax1.set_title(f"(A) Top-K 命中率与提升倍数（Top 1% 来自 {t1['n_users']} 个用户，前 10 名占 {t1['top10_user_share']*100:.0f}%，"
                  f"重复曝光占 {rob['repeat_exposure']['test_share_of_hybrid_top1pct_from_repeat']*100:.0f}%）", fontsize=10.6, fontweight="bold", loc="left", pad=10)

    # Panel B: Within-User Top 20% vs Bottom 20% & Deep10 Top 10% vs Bottom 20%
    cats = ["同用户内显式互动\n(前20% vs 后20%)", "同用户内深度观看\n(前20% vs 后20%)", "全局深度观看≥10s\n(前10% vs 后20%)"]
    top_v = [bl["engage_within_user_top20_rate"]*100, bl["deep_within_user_top20_rate"]*100, bl["deep_top10_rate"]*100]
    bot_v = [bl["engage_within_user_bot20_rate"]*100, bl["deep_within_user_bot20_rate"]*100, bl["deep_bot20_rate"]*100]
    ratios = [t / max(b, 1e-6) for t, b in zip(top_v, bot_v)]

    x2 = np.arange(len(cats))
    w2 = 0.34
    bt = ax2.bar(x2 - w2/2, top_v, width=w2, color="#10B981", alpha=0.92, label="模型高分头部视频")
    bb = ax2.bar(x2 + w2/2, bot_v, width=w2, color="#94A3B8", alpha=0.85, label="模型低分尾部视频")
    for bar, v in zip(bt, top_v):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#065F46")
    for bar, v in zip(bb, bot_v):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#475569")
    for xi, (tv, r) in enumerate(zip(top_v, ratios)):
        ax2.text(xi, tv + 8.5, f"首尾差距 {r:.1f} 倍", ha="center", va="bottom", fontsize=9.2, fontweight="bold",
                 color="#B45309", bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#F59E0B"))

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=9.5)
    ax2.set_ylabel("真实发生率 (%)", fontsize=10.5)
    ax2.set_ylim(0, max(top_v) + 22)
    ax2.grid(axis="y", ls="--", alpha=0.32)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.8)
    ax2.set_title(f"(B) 个体排序与深看落地效果（深看整体准确率 {bl['deep_accuracy_05']*100:.1f}%）", fontsize=11.3, fontweight="bold", loc="left", pad=10)

    fig.suptitle(f"图 8：GBDT + MMoE 50/50 融合在 11 月测试集上的排序效果（n={mmoe_res['models']['hybrid_gbdt_mmoe']['test']['n_samples']:,}）", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig08_business_topk_lift.png", bbox_inches="tight")
    plt.close(fig)


def make_fig09_cross_scene_dynamics(dyn: dict, base_abl: dict, rob: dict):
    """图 9（层级 1 专属）：全场景 24h 时间节律、30 分钟跨场景转移矩阵与刚搜/刚逛/刚找客服瞬时行为效应。"""
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.5), facecolor="white", gridspec_kw={"width_ratios": [1.18, 1.0, 1.12]})

    # Panel A: 24h rhythm across 4 stable scenes
    ax = axes[0]
    hrs = np.arange(24)
    sc_styles = [
        ("视频浏览", "#2563EB", "-", "o"),
        ("搜索行为", "#0D9488", "--", "s"),
        ("商城购物", "#F59E0B", "-", "^"),
        ("电商客服对话", "#DC2626", "-", "D"),
    ]
    for sc, col, ls, mk in sc_styles:
        vals = dyn["hourly_rhythm"][sc]["hourly_pct"]
        pk = dyn["hourly_rhythm"][sc]["peak_hour"]
        ax.plot(hrs, vals, color=col, ls=ls, marker=mk, ms=4.2, lw=2.0, label=f"{sc} (峰值{pk:02d}点)")
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax.set_xticklabels(["00:00", "04:00", "08:00", "12:00", "16:00", "20:00", "23:00"], fontsize=8.8)
    ax.set_ylabel("占该场景全天事件比例 (%)", fontsize=10)
    ax.set_xlabel("一天内时段（东八区）", fontsize=10)
    ax.grid(True, ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.3, frameon=True)
    ax.set_title("(A) 4 大平稳场景 24 小时行为节律分化", fontsize=11.3, fontweight="bold", loc="left", pad=8)

    # Panel B: 30-min Cross-Scene Transition Heatmap (log1p color scale, exact counts annotated)
    ax = axes[1]
    mat = np.array(dyn["transitions_30m_matrix"], dtype=np.float64)
    log_mat = np.log1p(mat)
    im = ax.imshow(log_mat, cmap="YlGnBu", aspect="auto")
    s_labels = ["视频浏览", "搜索行为", "商城购物", "电商客服"]
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(s_labels, fontsize=9.2, rotation=20, ha="right")
    ax.set_yticklabels(s_labels, fontsize=9.2)
    ax.set_xlabel("下一跳场景（30 分钟内）", fontsize=10)
    ax.set_ylabel("当前场景", fontsize=10)
    vmax = log_mat.max()
    for i in range(4):
        for j in range(4):
            val = int(mat[i, j])
            txt = "—" if i == j else f"{val:,}"
            col = "white" if log_mat[i, j] > vmax * 0.58 else "#0F172A"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9.2, fontweight="bold", color=col)
    ax.set_title("(B) 30 分钟内跨场景切换矩阵（短视频为枢纽）", fontsize=11.3, fontweight="bold", loc="left", pad=8)

    # Panel C: Post-Cross-Scene (<=30m) Immediate Video Behavior Shift
    ax = axes[2]
    ps = dyn["post_cross_scene_30m_video_behavior"]
    cats = [
        ("normal", "平时刷视频\n(>30m无跨场景)"),
        ("after_mall", "刚逛商城后\n(≤30m内)"),
        ("after_cs", "刚找客服后\n(≤30m内)"),
        ("after_search", "刚搜索后\n(≤30m内)"),
    ]
    x = np.arange(len(cats))
    eng_r = [ps[k]["engage_rate"] * 100 for k, _ in cats]
    deep_r = [ps[k]["deep10_rate"] * 100 for k, _ in cats]

    w = 0.36
    b1 = ax.bar(x - w/2, eng_r, width=w, color="#2563EB", alpha=0.90, label="显式互动率（左轴 %）")
    for bar, v in zip(b1, eng_r):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.12, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E40AF")
    ax.set_xticks(x)
    ax.set_xticklabels([cn for _, cn in cats], fontsize=8.6)
    ax.set_ylabel("短视频显式互动率 (%)", color="#1E40AF", fontsize=10)
    ax.tick_params(axis="y", labelcolor="#1E40AF")
    ax.set_ylim(0, max(eng_r) + 1.35)
    ax.grid(axis="y", ls="--", alpha=0.32)
    ax.spines["top"].set_visible(False)

    ax_r = ax.twinx()
    b2 = ax_r.bar(x + w/2, deep_r, width=w, color="#10B981", alpha=0.88, label="深度观看≥10s（右轴 %）")
    for bar, v in zip(b2, deep_r):
        ax_r.text(bar.get_x() + bar.get_width()/2, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#065F46")
    ax_r.set_ylabel("深度观看率 ≥10s (%)", color="#065F46", fontsize=10)
    ax_r.tick_params(axis="y", labelcolor="#065F46")
    ax_r.set_ylim(25, 58)  # 顶部留白给复核文字框与图例
    ax_r.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", bbox_to_anchor=(1.0, 0.78), fontsize=8.0, frameon=True)  # 放在复核文字框下方
    se = rob["search_effect"]["engage"]
    sd = rob["search_effect"]["deep10"]
    ax.text(0.02, 0.97,
            f"用户内复核（刚搜索后≤10条 vs 其余，{se['n_users']} 个用户）：\n"
            f"互动率差 {se['within_user_mean_diff']*100:+.2f}pp [{se['within_user_diff_ci'][0]*100:+.2f}, {se['within_user_diff_ci'][1]*100:+.2f}]\n"
            f"深看率差 {sd['within_user_mean_diff']*100:+.2f}pp [{sd['within_user_diff_ci'][0]*100:+.2f}, {sd['within_user_diff_ci'][1]*100:+.2f}]\n"
            f"池化互动率 {se['pooled_rate_after_search']*100:.2f}% vs {se['pooled_rate_other']*100:.2f}%；若无搜索效应，按用户构成应为 {se['composition_expected_rate_after_search']*100:.2f}%",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.4, bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#F59E0B"))
    ax.set_ylim(0, max(eng_r) * 2.3)
    ax.set_title("(C) 跨场景后的视频行为：池化差异 vs 用户内差异", fontsize=11.3, fontweight="bold", loc="left", pad=8)

    fig.suptitle("图 9：全场景 24 小时节律、跨场景转移与“刚搜索后”效应的用户内复核", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig09_cross_scene_dynamics.png", bbox_inches="tight")
    plt.close(fig)


def _ci(d: dict, fmt="+.4f") -> str:
    return f"{d['diff']:{fmt}} [{d['ci_low']:{fmt}}, {d['ci_high']:{fmt}}]"


def _sig(d: dict) -> str:
    return "**显著**" if d["significant_95"] else "不显著"


def _excl0(ci) -> bool:
    return bool(ci[0] > 0 or ci[1] < 0)


def write_markdown_report(audit: dict, ts_audit: dict, dyn: dict, sem_gap: dict, base_abl: dict, mmoe_res: dict,
                          gate_res: dict, cs_res: dict, cases: list, rob: dict):
    la = audit["live_audit"]
    bsl, mm = base_abl["baselines"], mmoe_res["models"]
    bl = mmoe_res["business_lift"]["hybrid_gbdt_mmoe"]
    n_full = base_abl["feature_counts"]["full_all"]
    lk = rob["counter_leakage"]
    rep = rob["repeat_exposure"]
    sig = rob["significance"]
    hyb = mm["hybrid_gbdt_mmoe"]["test"]
    n_test = hyb["n_samples"]
    bwv = mmoe_res["blend_weights_val_tuned"]
    L = []
    A = L.append

    A("# OmniBehavior 实验结果总报告（复核修正版）")
    A("")
    A("> **题目**：《长周期跨场景视角下的快手用户短视频多维交互预测：内容语义、三时间尺度记忆与未见用户泛化》  ")
    A(f"> 本文档由 `src/07_generate_report_figures.py` 从 `outputs/results/*.json` 自动生成；11 月测试集 n={n_test:,}，全特征 {n_full} 维。"
      "“显著”均指按用户重抽样的 bootstrap 95% 置信区间不跨 0（Within-User AUC 另附 Wilcoxon 符号秩检验 p 值）。")
    A("")
    A("---")
    A("")
    A("## 〇、本版修正说明（复核中发现并已修正的问题）")
    A("")
    rt = lk.get("retrain_standard_lgbm")
    b50 = lk["raw_by_play_bucket"]["1–50"]
    txt = (f"1. **视频热度计数包含本人本次行为（标签泄露）**：`like_cnt / complete_play_cnt / reduce_similar_cnt` 等是播放退出时刻的快照。"
           f"在 1–50 次播放的低曝光视频里，本人点赞时 `like_cnt≥1` 的比例为 {b50['like_p_cnt_ge1_if_action']*100:.0f}%，本人未点赞时只有 {b50['like_p_cnt_ge1_if_no_action']*100:.0f}%。"
           "本版用本行标签扣除本人本次的点赞 / 完播 / 减少推荐后再入模；评论、分享、收藏、关注、下载无法扣除，相应计数全部不再使用。")
    if rt:
        o, c = rt["original_leaky_counters"], rt["corrected_counters"]
        txt += (f"同一标准 LightGBM 的互动 Within-User AUC 由 **{o['eng_within_user_auc']:.4f}（含泄露）→ {c['eng_within_user_auc']:.4f}（修正后）**，"
                f"Global AUC 由 {o['eng_global_auc']:.4f} → {c['eng_global_auc']:.4f}，PR-AUC 由 {o['eng_pr_auc']:.4f} → {c['eng_pr_auc']:.4f}。")
    A(txt)
    A(f"2. **11 月重复曝光口径突变**：当前视频与“上一条互动视频 / 最近 5 条正反馈视频”文本完全相同的样本，10 月日均占 {rep['oct_daily_mean']*100:.2f}%，11 月日均占 {rep['nov_daily_mean']*100:.2f}%。"
      f"这类样本的互动率为 {rep['test_engage_rate_repeat']*100:.1f}%（其余 {rep['test_engage_rate_non_repeat']*100:.1f}%），占测试集正例的 {rep['test_share_of_positives_from_repeat']*100:.1f}%、"
      f"融合模型 Top 1% 的 {rep['test_share_of_hybrid_top1pct_from_repeat']*100:.1f}%。本版所有主要指标同时给出剔除重复曝光后的结果（`*_norepeat`）。")
    A("3. **对比协议统一**：旧版模型阶梯里单塔 MLP、固定权重网络为单种子、只用 train，而软门控 MMoE 为 3 种子、train+val 重训，口径不一致。本版三者统一为相同 3 种子、train-only、val 早停；重训模型单独列出。")
    A("4. **显著性检验**：新增 `src/10_significance_and_robustness.py`，对主结果、模型阶梯、12 组消融、局部切片、语义鸿沟和“刚搜索后”效应做用户级配对检验。")
    A(f"5. **融合权重**：主结果仍为预先固定的 50/50（不在测试集上调参）；同时报告在 val 上逐任务寻优的权重（GBDT 权重：互动 {bwv['w_gbdt_eng']:.2f} / 深看 {bwv['w_gbdt_deep']:.2f} / 时长 {bwv['w_gbdt_rel']:.2f}）作为敏感性分析。"
      "旧版 05 脚本说明与 story_04 图中“在 val 上寻优 / 验证集锁定融合权重”的表述与代码（固定 50/50）不符，已更正。")
    A("6. **案例与门控解读**：案例改为按公开规则选取（每类取预测值中位数的“典型样本”，并给出成对的反方向案例和失败案例）；新增专家屏蔽实验，检验门控权重能否解读为“模型依赖哪个专家”。")
    A("7. **“冷启动”更名为“未见用户泛化”**：测试用户虽未参与训练，但都是 9–11 月持续活跃的成熟账号，阶梯中的实时/历史特征来自他们自己的行为；本版附逐折结果。")
    A("8. **LLM 对照**：专用模型在 600 条切片上的指标按 `te_row_idx` 用最新预测重算；新增有效 JSON 行对比、同 K 精确率与置信区间，并修正与数据不符的表述（见第八节）。")
    A("9. **未在本机重跑的部分**：原始日志 `raw_user_data/` 不在本机，01/02/02b/03 的产物沿用旧版（计数修正在 `utils_eval` 加载数据时完成）；LLM 推理（08/08b）无法重跑，沿用原预测，其提示词中的热度比率仍来自修正前的计数。")
    A("")
    A("---")
    A("")
    A("## 一、数据审计（5 项发现）")
    A("")
    A(f"- **全量资产**：200 名真实快手用户，共 **{audit['total_events_all']:,}** 条事件（91 天主窗口 2025-09-01 至 2025-11-30 共 **{audit['total_events_91d']:,}** 条），**{audit['users_with_profile']}/200** 人包含人口统计画像 `user_profile`。")
    A(f"- **发现 1（直播间采集断档与口径突变）**：`直播间` 在 10/09–10/17 连续 9 天全局断档，末次记录集中截断于 `10-28`（{la['cutoff_10_28_users']} 人）与 `11-04`（{la['cutoff_11_04_users']} 人），"
      f"11/06 后留存记录点击购物车率从 {la['oct19_28_rates']['click_cart']*100:.2f}% 跃升至 {la['nov06_30_rates']['click_cart']*100:.2f}%。")
    A(f"- **发现 2（直播字段事后泄露）**：`context.items` 在 `click_cart=True` 时非空率 {la['items_rate_when_cart']*100:.1f}%，在 `click_cart=False` 时为 0.0%；`is_shop_live` 缺失 {la['isl_none_rate']*100:.1f}%。")
    A(f"- **发现 3（时间戳是播放退出时刻）**：会话内相邻视频中 {ts_audit['gap_matches_curr_play_dur_within_2s_rate']*100:.1f}% 的 `curr_ts - prev_ts` 与当前视频播放时长误差 ≤ 2s，"
      "因此禁用 `curr_ts - prev_ts`，实时特征只取已完结的前序视频（`j < i`）。")
    lz = lk["raw_low_exposure_like_cnt_zero"]
    lw = lk["raw_liked_with_like_cnt_zero"]
    cl = lk["corrected_low_exposure_1_200"]
    act_rates = [v[f"{a}_p_cnt_ge1_if_action"] for b, v in lk["raw_by_play_bucket"].items() if not b.startswith("0")
                 for a in ("like", "complete_play", "reduce_similar") if v[f"{a}_n_action"] > 0]
    A(f"- **发现 4（热度计数含本人本次行为）**：在有播放统计的各曝光量分桶内，P(计数≥1 | 本人做了该动作) 最低为 {min(act_rates)*100:.1f}%（点赞 / 完播 / 减少推荐三类）；"
      f"1–200 次播放且 `like_cnt=0` 的 {lz['n_rows']:,} 条样本中本人点赞 {lz['n_liked']} 条。"
      f"旧版“点赞视频中 30.83% 的 like_cnt=0 → 无泄露”的论据不成立：点赞且 like_cnt=0 的 {lw['n']:,} 条中有 {lw['share_with_play_cnt_zero']*100:.0f}% 同时 play_cnt=0，是统计缺失而非真实 0 赞。"
      f"扣除本人行为后（1–200 次播放），P(like≥1 | 点赞) = {cl['like']['p_cnt_ge1_if_action']:.3f} vs 未点赞 {cl['like']['p_cnt_ge1_if_no_action']:.3f}，"
      f"P(减少推荐≥1 | 本人减少推荐) = {cl['reduce_similar']['p_cnt_ge1_if_action']:.3f} vs {cl['reduce_similar']['p_cnt_ge1_if_no_action']:.3f}"
      "（仍偏高，可能是视频本身的负反馈倾向，也可能有扣除不尽的残留，列为残余风险）。")
    A("- **发现 5（11 月重复曝光口径突变）**：重复曝光占比按月为 " + "、".join(f"{k} {v*100:.2f}%" for k, v in rep["share_by_month"].items())
      + f"；测试集中有 {rep['test_n_users_with_repeat']} 个用户出现重复曝光，前 5 名用户占全部重复曝光的 {rep['test_top5_users_share_of_repeat']*100:.0f}%。验证集（10/27–11/02）也含 11/01–11/02 两天。")
    A("")
    A("关联图：`fig00`–`fig03`。详细数字见 `outputs/results/robustness_audit.json`。")
    A("")
    A("---")
    A("")
    A(f"## 二、模型对比（11 月测试集，n={n_test:,}）")
    A("")
    hdr = "| 模型 | 互动 Global AUC | 互动 Within-User AUC | 互动 WU（剔除重复曝光） | 互动 PR-AUC | 深看 Global AUC | 深看 Within-User AUC | 时长 NMAE (↓) |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|"

    def row(name, m):
        return (f"| {name} | {m['eng_global_auc']:.4f} | **{m['eng_within_user_auc']:.4f}** | {m.get('eng_within_user_auc_norepeat', float('nan')):.4f} | "
                f"{m['eng_pr_auc']:.4f} | {m['deep_global_auc']:.4f} | {m['deep_within_user_auc']:.4f} | {m['rel_nmae']:.4f} |")

    A("### 1. 同口径模型阶梯（只用 train 训练、val 早停）")
    A("")
    A(hdr)
    A(sep)
    for name, m in [
        ("启发式：用户长期历史均值", bsl["heuristic_user_hist"]["test"]),
        ("强启发式：最近 10 条视频互动/深看率（不训练）", bsl["heuristic_realtime_r10"]["test"]),
        (f"线性基线（LR / Ridge，{n_full} 维）", bsl["linear_full"]["test"]),
        (f"标准 LightGBM（{n_full} 维，消融锚点）", bsl["gbdt_std"]["test"]),
        ("深度多树集成 LightGBM（3 配置）", bsl["gbdt_tuned_tronly"]["test"]),
        ("单塔多任务 MLP（3 种子集成）", mm["single_mlp"]["test"]),
        ("固定权重 5 专家网络（3 种子集成）", mm["fixed_blend_dual_expert"]["test"]),
        ("GRU-Attn 软门控 MMoE（3 种子集成）", mm["soft_gated_mmoe_tronly"]["test"]),
    ]:
        A(row(name, m))
    A("")
    ss_lines = []
    for key, nm in (("single_mlp", "单塔 MLP"), ("fixed_blend_dual_expert", "固定权重"), ("soft_gated_mmoe_single_mean", "软门控 MMoE")):
        st = mm[key]["seed_stats"]["eng_within_user_auc"]
        ss_lines.append(f"{nm} {st['mean']:.4f} ± {st['std']:.4f}")
    A("> 单种子互动 Within-User AUC（3 种子均值 ± 标准差）：" + "；".join(ss_lines) + "。")
    A("")
    cb = (rob or {}).get("constant_baselines")
    if cb:
        A(f"> 不看任何特征的常数基线：时长 NMAE {cb['rel_nmae_const_train_median']:.4f}（常数取训练集中位数 {cb['rel_train_median']:.3f}）；"
          f"训练集互动率 {cb['engage_train_rate'] * 100:.2f}%、深看率 {cb['deep10_train_rate'] * 100:.2f}%（常数预测的 AUC 恒为 0.5）。"
          "旧版文档引用的“常数基线 0.2175”与此一致，但此前代码中没有计算出处，现由 10 号脚本给出。")
        A("")
    A("### 2. 最终模型（按 val 锁定轮数在 train+val 上重训）")
    A("")
    A(hdr)
    A(sep)
    for name, m in [
        ("深度多树集成 LightGBM（重训）", bsl["gbdt_full"]["test"]),
        ("GRU-Attn 软门控 MMoE（3 种子重训）", mm["soft_gated_mmoe"]["test"]),
        ("**GBDT + MMoE 50/50 融合（预先固定）**", mm["hybrid_gbdt_mmoe"]["test"]),
        ("GBDT + MMoE（val 寻优权重，敏感性分析）", mm["hybrid_gbdt_mmoe_valtuned"]["test"]),
    ]:
        A(row(name, m))
    A("")
    A("### 3. 关键差异的显著性（差值 = 前者 − 后者）")
    A("")
    A("| 对比 | 互动 WU 差值 [95% CI] | Wilcoxon p | 前者更好的用户占比 | 互动 WU 差值（剔除重复曝光） | 互动 Global AUC 差值 | 互动 PR-AUC 差值 | 深看 WU 差值 | NMAE 差值（负=前者更好） |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    names = {
        "hybrid_vs_gbdt_full": "50/50 融合 vs GBDT 重训",
        "hybrid_vs_mmoe_refit": "50/50 融合 vs MMoE 重训",
        "gbdt_full_vs_mmoe_refit": "GBDT 重训 vs MMoE 重训",
        "hybrid_valtuned_vs_hybrid_5050": "val 寻优融合 vs 50/50 融合",
        "hybrid_vs_heuristic_realtime": "50/50 融合 vs 强启发式（近 10 条）",
        "gbdt_std_vs_linear": "标准 LightGBM vs 线性",
        "gbdt_full_vs_gbdt_std": "GBDT 集成重训 vs 标准 LightGBM",
        "soft_gated_vs_fixed_blend": "软门控 vs 固定权重（train-only）",
        "soft_gated_vs_single_mlp": "软门控 vs 单塔 MLP（train-only）",
        "fixed_blend_vs_single_mlp": "固定权重 vs 单塔 MLP（train-only）",
        "gbdt_tuned_tronly_vs_soft_gated_tronly": "GBDT 集成 vs 软门控（均 train-only）",
    }
    for grp in ("main", "ladder_train_only"):
        for k, r in sig[grp].items():
            e = r["eng_within_user_auc"]
            A(f"| {names.get(k, k)} | {_ci(e)} {_sig(e)} | {e['wilcoxon_p']:.3f} | {e['share_users_a_better']*100:.0f}% | {_ci(r['eng_within_user_auc_norepeat'])} | "
              f"{_ci(r['eng_global_auc'])} {_sig(r['eng_global_auc'])} | {_ci(r['eng_pr_auc'])} | {_ci(r['deep_within_user_auc'])} {_sig(r['deep_within_user_auc'])} | {_ci(r['rel_nmae'])} |")
    A("")
    hv = sig["main"]["hybrid_vs_gbdt_full"]["eng_within_user_auc"]
    sv = sig["ladder_train_only"]["soft_gated_vs_fixed_blend"]["eng_within_user_auc"]
    A(f"**解读**：50/50 融合相对单独的 GBDT，互动 Within-User AUC 差值为 {_ci(hv)}（{_sig(hv)}）；"
      f"同口径下软门控相对固定权重的差值为 {_ci(sv)}（{_sig(sv)}）。凡标注“不显著”的提升，在汇报中不应表述为“超越 / 刷新”。")
    A("")
    A("### 4. 排序效果（50/50 融合）")
    A("")
    tk = bl["engage_topk"]
    A("| 分层 | 命中率 | 提升倍数 | 累积召回 | 覆盖用户数 | 前 10 名用户占比 |")
    A("|---|---:|---:|---:|---:|---:|")
    A(f"| 自然基础率 | {bl['engage_base_rate']*100:.2f}% | 1.00x | 100.0% | — | — |")
    for kk, nm in (("top_1pct", "Top 1%"), ("top_5pct", "Top 5%"), ("top_10pct", "Top 10%"), ("top_20pct", "Top 20%")):
        t = tk[kk]
        A(f"| {nm}（{t['k']:,} 条） | {t['hit_rate']*100:.2f}% | {t['lift']:.2f}x | {t['recall']*100:.1f}% | {t['n_users']} | {t['top10_user_share']*100:.0f}% |")
    A(f"| 同用户内：前 20% vs 后 20% | {bl['engage_within_user_top20_rate']*100:.2f}% vs {bl['engage_within_user_bot20_rate']*100:.2f}% | {bl['engage_within_user_ratio']:.2f}x | — | — | — |")
    A(f"| 深看：前 10% vs 后 20% | {bl['deep_top10_rate']*100:.2f}% vs {bl['deep_bot20_rate']*100:.2f}% | 准确率 {bl['deep_accuracy_05']*100:.2f}% | — | — | — |")
    A("")
    A(f"> 全局 Top-K 被少数高互动用户占据（Top 1% 只覆盖 {tk['top_1pct']['n_users']} 个用户，前 10 名用户占 {tk['top_1pct']['top10_user_share']*100:.0f}%），"
      f"且 Top 1% 中 {rep['test_share_of_hybrid_top1pct_from_repeat']*100:.0f}% 是重复曝光；衡量“懂单个用户”应以 Within-User AUC 为准。")
    A("")
    gb_t = bsl["gbdt_full"]["test"]
    A(f"### 5. 完播核查（GBDT 重训）：总体完播 Global AUC = {gb_t['comp_global_auc']:.4f}，Within-User AUC = {gb_t['comp_within_user_auc']:.4f}")
    A("")
    A("| 视频时长区间 | 测试样本数 | 真实完播率 | 桶内 AUC |")
    A("|---|---:|---:|---:|")
    for b in ("<=15s", "15-30s", "30-60s", "60-180s", ">180s"):
        if b in gb_t["comp_auc_by_dur_bin"]:
            d = gb_t["comp_auc_by_dur_bin"][b]
            A(f"| `{b}` | {d['n']:,} | {d['pos_rate']*100:.2f}% | {d['auc']:.4f} |")
    A("")
    A("关联图：`fig05_model_comparison_and_dur_strat.png`、`fig08_business_topk_lift.png`。")
    A("")
    A("---")
    A("")
    A("## 三、语义鸿沟与特征消融")
    A("")
    sci = rob["semantic_gap_ci"]
    A(f"### 1. 纯文本相似度的用户内排序力（`{sem_gap['model']}`，零表格特征，每用户 ≥15 条）")
    A("")
    A("| 语义兴趣源 | 互动 Within-User AUC [95% CI]（用户数） | 深看 Within-User AUC [95% CI]（用户数） |")
    A("|---|---:|---:|")
    for k in ("sem_sim_sh_comb", "sem_sim_lg_eng", "sem_sim_lg_comb", "sem_sim_cross"):
        d = sci[k]
        e, dd = d["engage"], d["deep10"]
        A(f"| {d['label']} | {e['within_user_auc']:.4f} [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]（{e['n_users']}） | "
          f"{dd['within_user_auc']:.4f} [{dd['ci'][0]:.3f}, {dd['ci'][1]:.3f}]（{dd['n_users']}） |")
    pdif = sci["paired_differences"]
    pe_, pd_ = pdif["cross_minus_short_engage"], pdif["cross_minus_short_deep10"]
    A("")
    concl = []
    for lab, d in (("互动", pe_), ("深看", pd_)):
        if not _excl0(d["ci"]):
            concl.append(f"{lab}任务上跨场景与短期语义没有显著差别")
        elif d["diff"] < 0:
            concl.append(f"{lab}任务上跨场景语义显著弱于短期视频语义（支持“跨场景语义鸿沟”）")
        else:
            concl.append(f"{lab}任务上跨场景语义显著强于短期视频语义（不支持“语义鸿沟”）")
    A(f"> 跨场景 − 短期（同一批用户配对）：互动 {pe_['diff']:+.4f} [{pe_['ci'][0]:+.3f}, {pe_['ci'][1]:+.3f}]，"
      f"深看 {pd_['diff']:+.4f} [{pd_['ci'][0]:+.3f}, {pd_['ci'][1]:+.3f}]。即" + "；".join(concl) + "。")
    A("")
    A("### 2. 12 组特征消融（标准 LightGBM，同一超参，train-only）")
    A("")
    A("| 消融组 | 特征数 | 互动 Global AUC | 互动 Within-User AUC | 相对全量的 WU 差值 [95% CI] | 深看 Within-User AUC | 时长 NMAE (↓) |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    sab = sig["ablations_vs_full"]
    for k, item in base_abl["ablations"].items():
        m = item["test"]
        if k in sab:
            d = sab[k]["eng_within_user_auc"]  # 差值 = 全量 − 消融，这里翻转为 消融 − 全量
            dtxt = f"{-d['diff']:+.4f} [{-d['ci_high']:+.4f}, {-d['ci_low']:+.4f}] {_sig(d)}"
        else:
            dtxt = "—（锚点）"
        A(f"| {item['label'].replace('零历史冷启动', '零历史')} | {item['n_features']} | {m['eng_global_auc']:.4f} | **{m['eng_within_user_auc']:.4f}** | {dtxt} | {m['deep_within_user_auc']:.4f} | {m['rel_nmae']:.4f} |")
    A("")
    A("关联图：`fig04_semantic_gap_and_ablation.png`。")
    A("")
    A("---")
    A("")
    A("## 四、软门控、专家屏蔽与案例")
    A("")
    A("### 1. 各任务平均门控权重（重训集成）")
    A("")
    A("| 任务 | 实时 | 短期 3 天 | 长期 25 天 | 跨场景+画像 | 纯内容 |")
    A("|---|---:|---:|---:|---:|---:|")
    for tk_n, tcn in [("engage", "显式互动"), ("deep10", "深度观看 ≥10s"), ("rel_ratio", "连续相对时长")]:
        g = gate_res["overall_mean_by_task"][tk_n]
        A(f"| {tcn} | " + " | ".join(f"{g[e]['mean']*100:.1f}%" for e in ("realtime", "short_3d", "long_25d", "cross_prof", "content")) + " |")
    A("")
    em = gate_res["expert_masking"]
    A("### 2. 专家屏蔽实验（把某专家的门控权重清零、其余重新归一化）")
    A("")
    A("| 屏蔽对象 | 互动门控均值 | 互动 WU 变化 | 深看门控均值 | 深看 WU 变化 | 时长门控均值 | NMAE 变化 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    cn = {"realtime": "实时专家", "short_3d": "短期专家", "long_25d": "长期专家", "cross_prof": "跨场景+画像专家", "content": "纯内容专家"}
    for e, r in em["mask_one_expert"].items():
        g = r["mean_gate_by_task"]
        A(f"| {cn[e]} | {g['engage']*100:.1f}% | {r['delta_eng_within_user_auc']:+.4f} | {g['deep10']*100:.1f}% | {r['delta_deep_within_user_auc']:+.4f} | "
          f"{g['rel_ratio']*100:.1f}% | {r['delta_rel_nmae']:+.4f} |")
    so, sk = em["shared_skip_off"], em["all_experts_off_skip_only"]
    A(f"| 关闭共享旁路（专家全保留） | — | {so['delta_eng_within_user_auc']:+.4f} | — | {so['delta_deep_within_user_auc']:+.4f} | — | {so['delta_rel_nmae']:+.4f} |")
    A(f"| 5 个专家全关（只剩共享旁路） | — | {sk['delta_eng_within_user_auc']:+.4f} | — | {sk['delta_deep_within_user_auc']:+.4f} | — | {sk['delta_rel_nmae']:+.4f} |")
    A("")
    gs_ = em["gate_vs_drop_spearman"]
    A(f"> 门控均值与屏蔽损失的秩相关：互动 {gs_['engage']:+.2f}、深看 {gs_['deep10']:+.2f}、时长 {gs_['rel_ratio']:+.2f}（每个任务只有 5 个专家，仅作描述）。{em['note']}")
    A("")
    A("### 3. 案例（公开选取规则）")
    A("")
    if cases:
        A(f"> 选取规则：{cases[0]['selection_rule'].rstrip('。')}。为了能展示视频文本，各类别只统计带文本摘要的样本，"
          "因此“该类共 N 条”可能小于描述里的总数（例如假阳性总数含无文本样本）。")
        A("")
    for idx, c in enumerate(cases, 1):
        dur_txt = f"{c['duration_sec']:.0f}s" if c["duration_sec"] > 0 else "时长缺失"
        rel_txt = f"{c['y_rel_ratio']:.2f}" if c["y_rel_ratio"] >= 0 else "缺失（无视频时长）"
        A(f"{idx}. **【{c['case_type']}】** `{c['uid']}`（{c['date']}）— {c['explanation']}  \n"
          f"   该类共 {c['category_n']:,} 条 / {c['category_n_users']} 个用户，类内互动率 {c['category_engage_rate']*100:.1f}%，"
          f"融合模型给这类样本的用户内排序百分位均值 {c['category_mean_user_pct_hybrid']*100:.0f}%（按{c['rank_by']}取中位数样本）  \n"
          f"   视频文本：`{c['video_text_snippet']}`（{dur_txt}）| 真实：互动={c['y_engage']}，深看={c['y_deep10']}，相对时长={rel_txt} | 重复曝光={c['is_repeat_exposure']}  \n"
          f"   预测：互动 MMoE={c['pred_eng_mmoe']:.3f} / GBDT={c['pred_eng_gbdt']:.3f} / 融合={c['pred_eng_hybrid']:.3f}（用户内百分位 {c['user_pct_hybrid']*100:.0f}%），深看 MMoE={c['pred_deep_mmoe']:.3f}  \n"
          f"   互动门控(实/短/长/跨/容)={c['gate_eng_rt']:.2f}/{c['gate_eng_short']:.2f}/{c['gate_eng_long']:.2f}/{c['gate_eng_cross']:.2f}/{c['gate_eng_content']:.2f}；"
          f"深看门控={c['gate_deep_rt']:.2f}/{c['gate_deep_short']:.2f}/{c['gate_deep_long']:.2f}/{c['gate_deep_cross']:.2f}/{c['gate_deep_content']:.2f}")
    A("")
    A("关联图：`fig06_mmoe_gate_interpretability.png`。")
    A("")
    A("---")
    A("")
    A("## 五、五折未见用户泛化")
    A("")
    A(f"> {cs_res.get('interpretation', '')}")
    A("")
    A("| 信息阶梯 | 互动 Global AUC | 互动 Within-User AUC | 折间均值 ± 标准差（互动 WU） | 互动 PR-AUC | 深看 Within-User AUC | 时长 NMAE (↓) |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for k, item in cs_res["tiers"].items():
        m = item["test"]
        fs = item.get("fold_summary", {}).get("eng_within_user_auc")
        ftxt = f"{fs['mean']:.4f} ± {fs['std']:.4f}" if fs else "—"
        A(f"| {item['label']} | {m['eng_global_auc']:.4f} | **{m['eng_within_user_auc']:.4f}** | {ftxt} | {m['eng_pr_auc']:.4f} | {m['deep_within_user_auc']:.4f} | {m['rel_nmae']:.4f} |")
    A("")
    A("关联图：`fig07_cold_start_transfer_curve.png`。")
    A("")
    A("---")
    A("")
    A("## 六、跨场景时序规律")
    A("")
    A("### 1. 刷视频前 30 分钟内的跨场景上下文（池化统计，沿用 02b 产物）")
    A("")
    ps = dyn["post_cross_scene_30m_video_behavior"]
    A("| 上下文 | 视频样本数 | 显式互动率 | 深度观看率 ≥10s |")
    A("|---|---:|---:|---:|")
    for k, lbl in [("normal", "平时（>30 分钟无非视频行为）"), ("after_mall", "刚逛商城后 ≤30 分钟"), ("after_cs", "刚找客服后 ≤30 分钟"), ("after_search", "刚搜索后 ≤30 分钟")]:
        d = ps[k]
        A(f"| {lbl} | {d['n']:,} | {d['engage_rate']*100:.2f}% | {d['deep10_rate']*100:.2f}% |")
    se_all = rob["search_effect"]
    se, sd = se_all["engage"], se_all["deep10"]
    if _excl0(se["within_user_diff_ci"]):
        se_concl = "用户内差异显著，搜索后互动率的变化不能完全归因于用户构成。"
    else:
        se_concl = "用户内差异不显著：池化统计里“刚搜完互动率大幅下降”主要来自哪些用户在搜索（构成差异 / 辛普森悖论），不能解读为搜索本身降低了互动意愿。"
    sd_txt = (f"深看率的用户内差为 {sd['within_user_mean_diff']*100:+.2f}pp [{sd['within_user_diff_ci'][0]*100:+.2f}, {sd['within_user_diff_ci'][1]*100:+.2f}]"
              + ("（显著）" if _excl0(sd["within_user_diff_ci"]) else "（不显著）") + "。")
    A("")
    A(f"> **用户内复核**（{se_all['definition']}）：池化互动率 {se['pooled_rate_after_search']*100:.2f}% vs {se['pooled_rate_other']*100:.2f}%（比值 {se['pooled_ratio']:.2f}）；"
      f"在 {se['n_users']} 个两种情形都有 ≥20 条样本的用户内部，互动率差为 {se['within_user_mean_diff']*100:+.2f}pp [{se['within_user_diff_ci'][0]*100:+.2f}, {se['within_user_diff_ci'][1]*100:+.2f}]，"
      f"{se['share_users_lower_after_search']*100:.0f}% 的用户搜索后更低。若每个用户搜索后的互动率与其平时相同，按用户构成推算的池化值应为 {se['composition_expected_rate_after_search']*100:.2f}%"
      f"（前 10 名用户贡献了 {se['top10_users_share_of_after_search_rows']*100:.0f}% 的搜索后样本）。{se_concl}{sd_txt}")
    A("")
    if "post_cross_slice_comparison" in base_abl:
        n_no_rtx = base_abl["feature_counts"]["no_rt_cross_seq"]
        A(f"### 2. 跨场景局部切片 A/B（去掉跨场景实时顺序 {n_no_rtx} 维 vs 全量 {n_full} 维，标准 LightGBM）")
        A("")
        A("| 切片 | 样本数 / 用户数 | 互动 AUC（去掉→全量） | 差值 [95% CI] | 互动 PR-AUC（去掉→全量） | 深看 AUC（去掉→全量） | NMAE（去掉→全量） |")
        A("|---|---:|---:|---:|---:|---:|---:|")
        for sk_, item in base_abl["post_cross_slice_comparison"].items():
            o, nw = item["without_rt_cross"], item["with_rt_cross"]
            d = item["significance"]["eng_global_auc_diff"]
            A(f"| {item['label']} | {item['n']:,} / {item['n_users']} | {o['eng_global_auc']:.4f} → {nw['eng_global_auc']:.4f} | {_ci(d)} {_sig(d)} | "
              f"{o['eng_pr_auc']:.4f} → {nw['eng_pr_auc']:.4f} | {o['deep_global_auc']:.4f} → {nw['deep_global_auc']:.4f} | {o['rel_nmae']:.4f} → {nw['rel_nmae']:.4f} |")
        A("")
    if "timing_order_sensitivity" in base_abl:
        meta = base_abl.get("timing_order_sensitivity_meta", {})
        A(f"### 3. 模型敏感度：成对扰动跨场景时间/顺序特征（{meta.get('n_rows', 0):,} 条测试样本，{meta.get('n_users', 0)} 个用户）")
        A("")
        A(f"> {meta.get('interpretation', '')}")
        A("")
        A("| 扰动 | 互动概率均值变动 | 相对变动 | 互动概率 |Δ| 90 分位 | 互动概率上升的用户占比 | 深看概率均值变动 |")
        A("|---|---:|---:|---:|---:|---:|")
        for k, lbl in [("just_searched_vs_long_ago", "刚搜索完 vs 很久未搜"), ("just_mall_vs_long_ago", "刚逛完商城 vs 很久未逛"),
                       ("search_before_mall_vs_mall_before_search", "先搜后逛 vs 先逛后搜")]:
            v = base_abl["timing_order_sensitivity"].get(k)
            if v:
                A(f"| {lbl} | {v['mean_signed_diff_eng']*100:+.2f}pp | {v.get('relative_change_eng', float('nan'))*100:+.1f}% | {v['p90_abs_diff_eng']*100:.2f}pp | "
                  f"{v.get('share_users_eng_up', float('nan'))*100:.0f}% | {v['mean_signed_diff_deep']*100:+.2f}pp |")
        A("")
    A("关联图：`fig09_cross_scene_dynamics.png`。")
    A("")
    A("---")
    A("")
    A("## 七、稳健性")
    A("")
    A("### 1. 按视频曝光量分桶（50/50 融合）")
    A("")
    A("| 播放量分桶 | 样本数 | 互动率 | 占测试正例 | 互动 Global AUC | 互动 Within-User AUC（用户数） | 深看 Within-User AUC |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for b, r in rob["exposure_bucket_performance"].items():
        h = r["hybrid"]
        A(f"| {b} | {r['n']:,} | {r['engage_rate']*100:.2f}% | {r['share_of_test_positives']*100:.1f}% | {h['eng_global_auc']:.4f} | "
          f"{h['eng_within_user_auc']:.4f}（{h['eng_within_users']}） | {h['deep_within_user_auc']:.4f} |")
    A("")
    A("### 2. 测试期逐周稳定性（50/50 融合）")
    A("")
    A("| 周 | 样本数 | 重复曝光占比 | 互动 Global AUC | 互动 Within-User AUC | 互动 PR-AUC | 深看 Within-User AUC | NMAE |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for w_, r in rob["weekly_stability"].items():
        h = r["hybrid"]
        A(f"| {w_} | {r['n']:,} | {r['repeat_share']*100:.1f}% | {h['eng_global_auc']:.4f} | {h['eng_within_user_auc']:.4f} | {h['eng_pr_auc']:.4f} | "
          f"{h['deep_within_user_auc']:.4f} | {h['rel_nmae']:.4f} |")
    A("")
    mci = sig["model_ci"]
    A("### 3. 主要模型的互动 Within-User AUC 置信区间")
    A("")
    for k, nm in (("hybrid", "50/50 融合"), ("gbdt_full", "GBDT 重训"), ("mmoe_refit", "MMoE 重训"), ("gbdt_std", "标准 LightGBM"), ("heuristic_realtime_r10", "强启发式")):
        c = mci[k]["eng_within_user_auc"]
        A(f"- {nm}：{c['mean']:.4f} [{c['ci_low']:.4f}, {c['ci_high']:.4f}]（{c['n_users']} 个用户）")
    A("")

    llm_comb_path = OUT_RES / "llm_benchmark_combined.json"
    if llm_comb_path.exists():
        lc = json.loads(llm_comb_path.read_text(encoding="utf-8"))
        bs, um, nt = lc["benchmark_slice"], lc["unified_models"], lc.get("notes", {})
        A("---")
        A("")
        A("## 八、大模型零样本对照（Qwen2.5-7B 端侧 / DeepSeek-Flash 云端）")
        A("")
        A(f"> 600 条切片：{bs['n_users']} 名用户 × 30 条（真实互动率 {bs['true_engage_rate']*100:.2f}%，深看率 {bs['true_deep10_rate']*100:.2f}%）；"
          f"其中只有 {bs.get('n_users_with_within_user_auc', '?')} 个用户能计算用户内 AUC。")
        for k in ("recomputed", "prompt_counters", "within_user_auc", "latency", "not_reported"):
            if k in nt:
                A(f"> - {nt[k]}")
        A("")
        A("| 模型 | 互动 Global AUC | 互动 WU [95% CI] | 互动 PR-AUC | Precision@K（K=真实正例数） | 深看 Global AUC | NMAE (↓) | 时长预测 std | 有效 JSON 率 |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for key in ("local_short", "local_full", "cloud_deepseek_short", "cloud_deepseek_full", "heuristic_rt", "mmoe_gru", "lgbm_tuned", "hybrid_50_50"):
            it = um[key]
            m = it["metrics"]
            jv = it.get("json_valid_rate")
            A(f"| {it['table_name']} | {m['eng_global_auc']:.4f} | {m['eng_within_user_auc']:.4f} [{it['eng_within_user_auc_ci'][0]:.3f}, {it['eng_within_user_auc_ci'][1]:.3f}] | "
              f"{m['eng_pr_auc']:.4f} | {it['precision_at_k_true']*100:.1f}% | {m['deep_global_auc']:.4f} | {m['rel_nmae']:.4f} | {it['rel_std']:.3f} | "
              f"{'—' if jv is None else f'{jv*100:.1f}%'} |")
        A("")
        A("| 融合 − 对照 | 互动 WU 差值 [95% CI] | 互动 Global AUC 差值 [95% CI] | 互动 PR-AUC 差值 [95% CI] |")
        A("|---|---:|---:|---:|")
        for k, r in lc["significance"].items():
            e, g, pr_ = r["eng_within_user_auc"], r["eng_global_auc"], r["eng_pr_auc"]
            A(f"| {um[k.replace('hybrid_minus_', '')]['table_name']} | {_ci(e)} {_sig(e)} | {_ci(g)} {_sig(g)} | {_ci(pr_)} {_sig(pr_)} |")
        A("")
        vo = lc.get("valid_only", {}).get("cloud_deepseek_full")
        mc = lc["mean_collapse"]
        if vo:
            A(f"- **只看 DeepSeek(全量) 返回有效 JSON 的 {vo['n_valid']} 行**：DeepSeek 互动 Global AUC {vo['cloud_deepseek_full']['eng_global_auc']:.4f}、"
              f"NMAE {vo['cloud_deepseek_full']['rel_nmae']:.4f}、时长预测 std {vo['cloud_deepseek_full']['rel_std']:.3f}；"
              f"同一批行上融合模型 Global AUC {vo['hybrid_50_50']['eng_global_auc']:.4f}、NMAE {vo['hybrid_50_50']['rel_nmae']:.4f}。"
              f"全部 600 行上 DeepSeek 的 std 为 {mc['cloud_deepseek_full_rel_std']:.3f}，其中一部分来自无效行的固定兜底值。")
        q_std, h_std = um["local_full"]["rel_std"], um["hybrid_50_50"]["rel_std"]
        disp = ("与融合模型相当，不应称为“均值坍缩”；LLM 的主要差距在排序（AUC）与 NMAE 上" if q_std >= 0.8 * h_std
                else "明显低于融合模型，存在向均值收缩的倾向")
        A(f"- **时长分布**：真实 std {mc['true_rel_std']:.3f}；Qwen2.5-7B(全量) {q_std:.3f}，DeepSeek(全量) {um['cloud_deepseek_full']['rel_std']:.3f}，融合 {h_std:.3f}。"
          f"Qwen 全量版的预测离散度{disp}。")
        A("- **硬判校准**：" + "；".join(
            f"{um[k]['table_name']} 硬判正例占比 {um[k]['hard_pos_rate']*100:.1f}%、精确率 {um[k]['prec']*100:.1f}%"
            + (f"（融合模型取同样多条时精确率 {um[k]['hybrid_prec_at_same_k']*100:.1f}%）" if um[k].get("hybrid_prec_at_same_k") is not None else "")
            for k in ("local_short", "local_full", "cloud_deepseek_short", "cloud_deepseek_full")) + "。")
        A("")
        A("关联图：`fig10_llm_vs_specialized_benchmark.png`。")
        A("")

    A("---")
    A("")
    A("## 九、局限与未覆盖")
    A("")
    A("- 原始日志不在本机，数据构建（01/02/02b/03）未重跑；计数修正在加载时完成。`report_cnt` 无对应标签、无法核验；`reduce_similar` 扣除后仍偏高，列为残余风险。")
    A("- LLM 推理未重跑：提示词中的“点赞率 / 完播率 / 负反馈率”来自修正前计数，LLM 一侧反而拿到了泄露信号，因此本对比对专用模型偏保守；600 条切片只有约 10 个用户可算用户内 AUC，相关置信区间很宽。")
    A("- 除未见用户实验外，测试用户与训练用户相同，且都是成熟账号；11 月起日志口径变化（重复曝光）可能影响跨月可比性。")
    A("- 软门控相对固定权重 / 单塔 MLP、融合相对单独 GBDT 的差异，以第二节显著性表为准；门控权重需结合专家屏蔽实验解读。")
    A("")

    rep_path = BASE_DIR / "experiment_report.md"
    rep_path.write_text("\n".join(L), encoding="utf-8")
    print(f"[07] Generated {rep_path}")


def main():
    audit = load_json("audit_summary.json")
    ts_audit = load_json("timestamp_leakage_audit.json")
    dyn = load_json("cross_scene_dynamics.json")
    sem_gap = load_json("semantic_gap_audit.json")
    base_abl = load_json("baselines_and_ablation.json")
    mmoe_res = load_json("mmoe_results.json")
    gate_res = load_json("mmoe_gate_analysis.json")
    cs_res = load_json("cold_start_transfer.json")
    rob = load_json("robustness_audit.json")
    cases = load_json("case_studies.json") if (OUT_RES / "case_studies.json").exists() else []

    make_fig00_architecture(base_abl, mmoe_res)
    make_fig04_semantic_and_ablation(sem_gap, base_abl, rob)
    make_fig05_model_comparison(base_abl, mmoe_res)
    make_fig06_gate_interpretability(gate_res)
    make_fig07_cold_start(cs_res, base_abl)
    make_fig08_business_lift(mmoe_res, rob)
    make_fig09_cross_scene_dynamics(dyn, base_abl, rob)
    write_markdown_report(audit, ts_audit, dyn, sem_gap, base_abl, mmoe_res, gate_res, cs_res, cases, rob)
    print(f"[07] Saved fig00, fig04–fig09 to {OUT_FIG} and experiment_report.md")


if __name__ == "__main__":
    main()
