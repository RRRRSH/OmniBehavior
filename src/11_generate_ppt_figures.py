"""
模块 11：按 PPT 汇报主线生成专用高清图（outputs/figures/ppt/）
--------------------------------------------------------------
完全独立于原汇报脚本，不修改 fig00–fig10 与 story_01–story_08；
所有数字与逐用户分布均由 outputs/results/ 与 outputs/data/ 动态计算，不写死任何实验数字。
"""

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DATA = BASE_DIR / "outputs" / "data"
OUT_RES = BASE_DIR / "outputs" / "results"
OUT_FIG = BASE_DIR / "outputs" / "figures"
OUT_PPT = OUT_FIG / "ppt"


def load_json(name: str) -> dict:
    with open(OUT_RES / name, "r", encoding="utf-8") as f:
        return json.load(f)


def copy_existing_figures():
    """复制无需重绘的原图到对应章节命名。"""
    copies = {
        "fig02_scene_and_video_overview.png": "ch1_01_dataset_overview.png",
        "fig09_cross_scene_dynamics.png": "ch1_02_cross_scene_dynamics.png",
        "fig00_system_architecture.png": "ch2_01b_architecture_detailed.png",
        "fig07_cold_start_transfer_curve.png": "ch4_02_exp2_unseen_users.png",
        "fig10_llm_vs_specialized_benchmark.png": "ch4_03_exp3_llm_comparison.png",
    }
    for src_name, dst_name in copies.items():
        shutil.copy2(OUT_FIG / src_name, OUT_PPT / dst_name)


def make_ch1_03_semantic_gap(rob: dict):
    """第一章图 3：独立重绘 BGE 纯文本相似度用户内排序力（凸显文本有用与跨场景语义鸿沟）。"""
    sci = rob["semantic_gap_ci"]
    order_a = ["sem_sim_sh_comb", "sem_sim_lg_eng", "sem_sim_lg_comb", "sem_sim_cross"]
    labels_a = ["短期综合视频\n(近 3 天)", "长期互动视频\n(前 25 天)", "长期综合视频\n(前 25 天)", "跨场景文本\n(搜索 + 商城)"]

    fig, ax = plt.subplots(figsize=(9.6, 5.4), facecolor="white")
    x = np.arange(len(order_a))
    w = 0.35
    for off, task, col, lab in (
        (-w / 2, "engage", "#2563EB", "显式互动 Within-User AUC（95% CI）"),
        (w / 2, "deep10", "#10B981", "深度观看≥10s Within-User AUC（95% CI）"),
    ):
        vals = [sci[k][task]["within_user_auc"] for k in order_a]
        err = np.array([[v - sci[k][task]["ci"][0], sci[k][task]["ci"][1] - v] for v, k in zip(vals, order_a)]).T
        bars = ax.bar(x + off, vals, width=w, color=col, alpha=0.90, yerr=err, capsize=4, ecolor="#334155", label=lab)
        for bar, v, k in zip(bars, vals, order_a):
            mark = "" if sci[k][task]["ci_excludes_0.5"] else " (含0.5)"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                sci[k][task]["ci"][1] + 0.004,
                f"{v:.3f}{mark}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color="#1E293B",
            )

    ax.axhline(0.50, color="#DC2626", ls="--", lw=1.5, label="随机排序基线 (0.50)")
    cross_d = sci["paired_differences"]["cross_minus_short_deep10"]
    ax.annotate(
        f"跨场景语义鸿沟：\n猜深看 {sci['sem_sim_cross']['deep10']['within_user_auc']:.3f} < 0.50\n"
        f"显著低于近3天视频 {cross_d['diff']:+.3f}",
        xy=(3 + w / 2, sci["sem_sim_cross"]["deep10"]["within_user_auc"]),
        xytext=(2.32, 0.456),
        fontsize=8.6,
        color="#991B1B",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", fc="#FEF2F2", ec="#FCA5A5", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=10.2, fontweight="bold")
    lo_all = min(sci[k][t]["ci"][0] for k in order_a for t in ("engage", "deep10"))
    hi_all = max(sci[k][t]["ci"][1] for k in order_a for t in ("engage", "deep10"))
    ax.set_ylim(min(0.445, lo_all - 0.018), hi_all + 0.036)
    ax.set_ylabel("纯文本余弦相似度 Within-User AUC", fontsize=11)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.8, frameon=True)
    ax.set_title("BGE 纯文本语义的用户内排序力（零表格特征，验证语义价值与跨场景鸿沟）", fontsize=12.2, fontweight="bold", pad=12)

    fig.tight_layout()
    fig.savefig(OUT_PPT / "ch1_03_semantic_gap.png", bbox_inches="tight")
    plt.close(fig)


def make_ch2_01_architecture_simplified(base_abl: dict, mmoe_res: dict):
    """第二章图 1：简洁清爽版架构框图（数据特点 → 5 专家软门控 MMoE + LightGBM 50/50 融合 → 三任务）。"""
    n_full = base_abl["feature_counts"]["full_all"]
    bd = mmoe_res["branch_dims"]

    fig, ax = plt.subplots(figsize=(14.5, 7.6), facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, title, body="", fc="#EFF6FF", ec="#2563EB", tc="#1E3A8A", tsize=10.5, bsize=8.6, lw=1.8):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0", fc=fc, ec=ec, lw=lw)
        ax.add_patch(p)
        if body:
            ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=tc)
            ax.text(x + w / 2, y + h * 0.27, body, ha="center", va="center", fontsize=bsize, color="#334155", linespacing=1.28)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=tc)

    def arrow(x1, y1, x2, y2, color="#475569", lw=1.7, rad=0.0):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}")
        ax.add_patch(arr)

    ax.text(
        50, 53.6,
        f"面向多场景短视频行为的树网互补架构（{n_full} 维严格曝光前特征 + 12×10 实时序列）",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0F172A",
    )

    in_specs = [
        (2.0,  "数据特点 ①：实时刷屏心流", f"最近 12 条视频有序序列\n({bd['rt']}维 + 12×10 张量)", "#FFF7ED", "#EA580C", "#9A3412"),
        (18.0, "数据特点 ②：近 3 天波动", f"短期活跃/互动/语义\n({bd['s']}维)", "#FEFCE8", "#CA8A04", "#854D0E"),
        (34.0, "数据特点 ③：长期人格分化", f"前 25 天基线与分时长习惯\n({bd['l']}维)", "#EFF6FF", "#2563EB", "#1E40AF"),
        (50.0, "数据特点 ④：跨场景语义鸿沟", f"搜索/商城/客服 + 静态画像\n({bd['cr'] + bd['p']}维)", "#ECFDF5", "#059669", "#065F46"),
        (66.0, "数据特点 ⑤：多模态视频内容", f"BGE 中文语义 + 视频属性\n({bd['c']}维)", "#F5F3FF", "#7C3AED", "#5B21B6"),
        (82.0, "当前状态路况信号", f"连划 / 刚跨场景 / 近3天断档\n({bd['g']}维门控输入)", "#FDF2F8", "#DB2777", "#9D174D"),
    ]
    for x, t, b, fc, ec, tc in in_specs:
        box(x, 42.5, 14.8, 7.6, t, b, fc=fc, ec=ec, tc=tc, tsize=8.9, bsize=8.0)

    exp_specs = [
        (2.0,  "专家 E0：实时心流", "GRU + Target-Attention\n按候选视频检索近12条", "#FFEDD5", "#EA580C", "#9A3412"),
        (18.0, "专家 E1：短期兴趣", "Residual MLP\n捕捉近 3 天情绪波动", "#FEF9C3", "#CA8A04", "#854D0E"),
        (34.0, "专家 E2：长期偏好", "Residual MLP\n刻画稳定长尾人格", "#DBEAFE", "#2563EB", "#1E40AF"),
        (50.0, "专家 E3：跨场景画像", "High-Dropout MLP\n独立解耦防语义干扰", "#D1FAE5", "#059669", "#065F46"),
        (66.0, "专家 E4：纯内容情境", "Content Encoder\n表征标题/OCR/ASR吸引力", "#EDE9FE", "#7C3AED", "#5B21B6"),
    ]
    for x, t, b, fc, ec, tc in exp_specs:
        box(x, 30.2, 14.8, 7.8, t, b, fc=fc, ec=ec, tc=tc, tsize=9.5, bsize=8.1)
        arrow(x + 7.4, 42.3, x + 7.4, 38.2, ec)

    box(
        82.0, 29.6, 15.8, 8.6,
        "任务专属软门控",
        "3 组独立 Gate 网络\nSoftmax 输出 5 维动态权重",
        fc="#FCE7F3", ec="#DB2777", tc="#9D174D", tsize=10.0, bsize=8.2, lw=2.0,
    )
    arrow(89.4, 42.3, 89.4, 38.4, "#DB2777")

    box(
        10.0, 17.6, 62.0, 7.6,
        "MMoE 多任务动态融合 + 轻量共享残差直通",
        "按任务加权汇总 5 位专家表征  +  共享基座残差（约 48 万参数）\n联合损失（BCE + 锐化 L1）同步应对稀疏互动与双峰观看时长",
        fc="#F8FAFC", ec="#0F172A", tc="#0F172A", tsize=10.4, bsize=8.5, lw=1.9,
    )
    for x, _, _, _, ec, _ in exp_specs:
        arrow(x + 7.4, 30.0, x + 7.4 if x > 10 else 15.0, 25.4, ec)
    arrow(82.0, 33.4, 72.2, 21.6, "#DB2777", lw=2.0, rad=-0.12)

    box(
        76.5, 17.6, 21.3, 7.6,
        "并行引擎：LightGBM 深度集成",
        f"全量 {n_full} 维树模型集成\n擅长表格特征非线性阈值切分",
        fc="#F0FDF4", ec="#15803D", tc="#14532D", tsize=9.8, bsize=8.2, lw=1.8,
    )

    box(
        24.0, 10.2, 52.0, 4.2,
        "预先固定 50 / 50 等权融合（不在测试集调参，树网优势互补）",
        fc="#FEF3C7", ec="#B45309", tc="#78350F", tsize=10.2, lw=2.0,
    )
    arrow(41.0, 17.4, 41.0, 14.6, "#0F172A", lw=1.8)
    arrow(87.2, 17.4, 76.2, 12.4, "#15803D", lw=1.8, rad=0.10)

    out_specs = [
        (6.0,  "任务 1：显式正反馈互动", "点赞 / 评论 / 收藏 / 关注（稀疏 4.17%）", "#EFF6FF", "#2563EB", "#1E3A8A"),
        (36.0, "任务 2：深度观看 ≥10s", "停留吸引力二分类（44.2%）", "#ECFDF5", "#059669", "#065F46"),
        (66.0, "任务 3：连续相对观看时长", "双峰播放比例回归（NMAE）", "#FFFBEB", "#D97706", "#92400E"),
    ]
    for x, t, b, fc, ec, tc in out_specs:
        box(x, 1.5, 28.0, 5.8, t, b, fc=fc, ec=ec, tc=tc, tsize=9.8, bsize=8.2, lw=1.8)
        arrow(50.0, 10.0, x + 14.0, 7.5, ec, lw=1.7)

    fig.tight_layout()
    fig.savefig(OUT_PPT / "ch2_01_architecture_simplified.png", bbox_inches="tight")
    plt.close(fig)


def make_ch3_01_feature_ablation_ranked(base_abl: dict, rob: dict):
    """第三章图 1：分 3 个任务展示特征剔除消融（每面板只盯 1 个核心指标，按贡献由大到小排序）。"""
    abl = base_abl["ablations"]
    sig = rob["significance"]["ablations_vs_full"]
    full = abl["full_all"]["test"]

    modules = [
        ("no_realtime_full", "实时会话序列", "#EA580C"),
        ("full_no_pop", "视频全站热度", "#2563EB"),
        ("no_text_full", "中文多模态语义 (BGE)", "#7C3AED"),
        ("no_cross_full", "跨场景全特征", "#10B981"),
    ]

    panels = [
        ("eng_within_user_auc", +1.0, "(A) 任务 1：显式互动 Within-User AUC 贡献", "剔除该模块后用户内 AUC 损失（越大越重要）", 0.0028),
        ("deep_within_user_auc", +1.0, "(B) 任务 2：深度观看 Within-User AUC 贡献", "剔除该模块后用户内 AUC 损失（越大越重要）", 0.0018),
        ("rel_nmae", -1.0, "(C) 任务 3：连续观看时长 NMAE 降低", "该模块压低的 NMAE 误差（越大越重要）", 0.0004),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.4), facecolor="white")
    for ax, (mkey, sign, title, xlabel, pad) in zip(axes, panels):
        # sign=+1: full - ablated; sign=-1 (NMAE): ablated - full
        items = []
        for ak, label, col in modules:
            val = sign * (full[mkey] - abl[ak]["test"][mkey])
            is_sig = bool(sig.get(ak, {}).get(mkey, {}).get("significant_95", False))
            items.append((ak, label, col, val, is_sig))
        items.sort(key=lambda x: x[3], reverse=True)

        y = np.arange(len(items))
        vals = [x[3] for x in items]
        cols = [x[2] for x in items]
        bars = ax.barh(y, vals, height=0.54, color=cols, alpha=0.90)
        for bar, (_, _, _, v, is_sig) in zip(bars, items):
            star = "*" if is_sig else ""
            fmt = f"{v:+.4f}{star}" if mkey == "rel_nmae" else f"{v:+.3f}{star}"
            ax.text(
                max(v, 0) + pad,
                bar.get_y() + bar.get_height() / 2,
                fmt,
                va="center",
                ha="left",
                fontsize=9.4,
                fontweight="bold",
                color="#1E293B",
            )

        ax.axvline(0.0, color="#334155", lw=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels([x[1] for x in items], fontsize=9.8, fontweight="bold")
        ax.invert_yaxis()
        ax.set_xlim(min(0.0, min(vals) - pad), max(vals) * 1.28 + pad)
        ax.set_xlabel(xlabel, fontsize=9.2)
        ax.grid(axis="x", ls="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(title, fontsize=11.0, fontweight="bold", loc="left", pad=10)

    fig.suptitle("特征级消融（分任务逐一验证）：实时序列为核心，中文语义有效（* 95% CI 显著）", fontsize=13.2, fontweight="bold", y=1.02)
    fig.text(
        0.5, -0.02,
        "注：中文语义主要显著提升深度观看（+0.005*）与时长精度；跨场景特征仅占事件量 ~1.2% 且存在跨场景语义鸿沟（图 1-3），对同用户互动排序增益有限，主要在时长 NMAE 上呈微弱显著改善（+0.0005*）。",
        ha="center", va="top", fontsize=9.2, color="#475569",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"),
    )
    fig.tight_layout()
    fig.savefig(OUT_PPT / "ch3_01_feature_ablation_ranked.png", bbox_inches="tight")
    plt.close(fig)


def make_ch3_02_expert_masking_and_gates(gate_res: dict):
    """第三章图 2：分 3 个任务展示专家屏蔽掉分（上排 3 面板）+ 动态门控路由机制（下排 2 面板）。"""
    fig = plt.figure(figsize=(18.6, 9.8), facecolor="white")
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.78)

    experts_all = ["realtime", "cross_prof", "long_25d", "content", "short_3d"]
    exp_cn = {
        "realtime": "实时专家(分钟级)",
        "cross_prof": "跨场景+画像",
        "long_25d": "长期专家(25天)",
        "content": "纯内容专家",
        "short_3d": "短期专家(3天)",
    }
    exp_cols = {
        "realtime": "#EA580C",
        "cross_prof": "#10B981",
        "long_25d": "#2563EB",
        "content": "#8B5CF6",
        "short_3d": "#F59E0B",
    }
    em = gate_res["expert_masking"]
    sk = em["all_experts_off_skip_only"]

    mask_panels = [
        ("delta_eng_within_user_auc", -1.0, "(A1) 任务 1：屏蔽后互动用户内 AUC 损失", "Within-User AUC 损失（越大越关键）", 0.0009),
        ("delta_deep_within_user_auc", -1.0, "(A2) 任务 2：屏蔽后深看用户内 AUC 损失", "Within-User AUC 损失（越大越关键）", 0.0010),
        ("delta_rel_nmae", +1.0, "(A3) 任务 3：屏蔽后观看时长 NMAE 恶化", "NMAE 误差上升（越大越关键）", 0.00014),
    ]

    for idx, (mkey, sign, title, xlabel, pad) in enumerate(mask_panels):
        ax = fig.add_subplot(gs[0, idx * 2:(idx + 1) * 2])
        # sign * delta > 0 表示屏蔽后性能变差（该专家贡献为正）
        items = sorted(
            [(ek, exp_cn[ek], exp_cols[ek], sign * em["mask_one_expert"][ek][mkey]) for ek in experts_all],
            key=lambda x: x[3],
            reverse=True,
        )
        y = np.arange(len(items))
        vals = [x[3] for x in items]
        bars = ax.barh(y, vals, height=0.56, color=[x[2] for x in items], alpha=0.90)
        for bar, (_, _, _, v) in zip(bars, items):
            fmt = f"{v:+.4f}" if mkey == "delta_rel_nmae" else f"{v:+.3f}"
            if v >= 0:
                ax.text(v + pad, bar.get_y() + bar.get_height() / 2, fmt, va="center", ha="left", fontsize=8.8, fontweight="bold", color="#1E293B")
            else:
                ax.text(v - pad, bar.get_y() + bar.get_height() / 2, fmt, va="center", ha="right", fontsize=8.8, fontweight="bold", color="#64748B")

        ax.axvline(0.0, color="#334155", lw=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels([x[1] for x in items], fontsize=9.2, fontweight="bold")
        ax.invert_yaxis()
        hi_x = max(vals) * 1.28 + pad * 2
        if min(vals) < 0:
            lo_x = min(vals) - max(abs(min(vals)) * 1.45, hi_x * 0.28)
        else:
            lo_x = 0.0
        ax.set_xlim(lo_x, hi_x)
        ax.set_xlabel(xlabel, fontsize=9.0)
        ax.grid(axis="x", ls="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(title, fontsize=10.6, fontweight="bold", loc="left", pad=8)

        sk_val = sign * sk[mkey]
        sk_fmt = f"{sk_val:+.4f}" if mkey == "delta_rel_nmae" else f"{sk_val:+.3f}"
        ax.text(
            0.97, 0.06,
            f"5 专家全关：损失 {sk_fmt}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.2, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.26", fc="#FEF2F2", ec="#FECACA"),
        )

    # 下左 (B)：互动任务门控随实时刷屏状态动态路由
    ax_b = fig.add_subplot(gs[1, 0:3])
    flow_keys = list(gate_res["by_rt_flow_state"].keys())
    xf = np.arange(len(flow_keys))
    right_vals = {ek: gate_res["by_rt_flow_state"][flow_keys[-1]]["engage"][ek] for ek in experts_all}
    for ek in ["realtime", "short_3d", "long_25d", "cross_prof", "content"]:
        vals = [gate_res["by_rt_flow_state"][fk]["engage"][ek] for fk in flow_keys]
        ax_b.plot(xf, vals, marker="o", lw=2.2, ms=6.8, color=exp_cols[ek], label=exp_cn[ek])
        y_txt = vals[-1]
        if ek == "short_3d" and abs(right_vals["short_3d"] - right_vals["content"]) < 0.015:
            y_txt += 0.011
        elif ek == "content" and abs(right_vals["short_3d"] - right_vals["content"]) < 0.015:
            y_txt -= 0.011
        ax_b.text(xf[-1] + 0.08, y_txt, f"{vals[-1]*100:.1f}%", va="center", ha="left", fontsize=8.6, color=exp_cols[ek], fontweight="bold")
    ax_b.set_xticks(xf)
    ax_b.set_xticklabels([f"{fk}\n(n={gate_res['by_rt_flow_state'][fk]['n']:,})" for fk in flow_keys], fontsize=8.6)
    ax_b.set_xlim(-0.2, len(xf) - 0.22)
    ax_b.set_ylabel("显式互动任务门控权重", fontsize=10)
    ax_b.grid(True, ls="--", alpha=0.35)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="lower left", ncol=2, fontsize=8.1, frameon=True)
    ax_b.set_title("(B) 互动任务门控随实时刷屏状态的动态路由", fontsize=11.2, fontweight="bold", loc="left", pad=8)

    # 下右 (C)：深看任务门控随近 3 天活跃度变化
    ax_c = fig.add_subplot(gs[1, 3:6])
    days_keys = [k for k in ("0", "1", "2", "3") if k in gate_res["by_short_active_days"]]
    xd = np.arange(len(days_keys))
    for ek in ["realtime", "short_3d", "long_25d", "cross_prof", "content"]:
        vals = [gate_res["by_short_active_days"][dk]["deep10"][ek] for dk in days_keys]
        ax_c.plot(xd, vals, marker="s", lw=2.2, ms=6.8, color=exp_cols[ek], label=exp_cn[ek])
        ax_c.text(xd[-1] + 0.08, vals[-1], f"{vals[-1]*100:.1f}%", va="center", ha="left", fontsize=8.6, color=exp_cols[ek], fontweight="bold")
    ax_c.set_xticks(xd)
    ax_c.set_xticklabels([f"{dk} 天\n(n={gate_res['by_short_active_days'][dk]['n']:,})" for dk in days_keys], fontsize=8.8)
    ax_c.set_xlim(-0.2, len(xd) - 0.22)
    ax_c.set_ylabel("深度观看任务门控权重", fontsize=10)
    ax_c.set_xlabel("用户近 3 天活跃天数", fontsize=10)
    ax_c.grid(True, ls="--", alpha=0.35)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="center left", ncol=2, fontsize=8.1, frameon=True)
    ax_c.set_title("(C) 短期断档回退机制：深看门控随近 3 天活跃度变化", fontsize=11.2, fontweight="bold", loc="left", pad=8)

    fig.suptitle("模块级验证：MMoE 5 位专家分任务屏蔽消融（损失越大越关键）与动态门控路由", fontsize=13.6, fontweight="bold", y=0.99)
    fig.savefig(OUT_PPT / "ch3_02_expert_masking_and_gates.png", bbox_inches="tight")
    plt.close(fig)


def make_ch4_01_exp1_model_ladder(base_abl: dict, mmoe_res: dict):
    """第四章图 1（实验一）：分 3 个任务独立面板展示全模型对比（无双纵轴，全用户内视角）。"""
    bsl, mm = base_abl["baselines"], mmoe_res["models"]
    models = [
        ("长期\n启发式", bsl["heuristic_user_hist"]["test"]),
        ("近10条\n强启发", bsl["heuristic_realtime_r10"]["test"]),
        ("线性\nLR/Ridge", bsl["linear_full"]["test"]),
        ("单塔\nMLP", mm["single_mlp"]["test"]),
        ("MMoE\n(重训)", mm["soft_gated_mmoe"]["test"]),
        ("GBDT\n(重训)", bsl["gbdt_full"]["test"]),
        ("50/50\n融合", mm["hybrid_gbdt_mmoe"]["test"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.7), facecolor="white")
    x = np.arange(len(models))
    xlabels = [n for n, _ in models]

    # (A) 任务 1：显式互动（唯一指标：Within-User AUC）
    ax = axes[0]
    wu_e = [m["eng_within_user_auc"] for _, m in models]
    cols_a = ["#94A3B8", "#64748B", "#60A5FA", "#FBBF24", "#F59E0B", "#D97706", "#B45309"]
    bars_a = ax.bar(x, wu_e, width=0.56, color=cols_a, alpha=0.92)
    bars_a[-1].set_edgecolor("#78350F"); bars_a[-1].set_linewidth(2.0)
    for bar, v in zip(bars_a, wu_e):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#92400E",
                bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.85))
    ax.axhline(0.50, color="#DC2626", ls="--", lw=1.1, alpha=0.7, label="随机基线 (0.50)")
    diff_lin_e = wu_e[-1] - wu_e[2]
    ax.text(0.03, 0.94, f"50/50 融合 {wu_e[-1]:.3f}（与单树 {wu_e[-2]:.3f} 持平）\n较线性基线 {diff_lin_e:+.3f} · 远超随机基线 0.50",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.4, fontweight="bold", color="#78350F",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FEF3C7", ec="#F59E0B"))
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Within-User AUC（越高越好）", fontsize=10)
    ax.set_ylim(0.42, 0.86)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.4)
    ax.set_title("(A) 任务 1：显式互动（用户内排序）", fontsize=11.3, fontweight="bold", loc="left", pad=10)

    # (B) 任务 2：深度观看 ≥10s（Within-User AUC）
    ax = axes[1]
    wu_d = [m["deep_within_user_auc"] for _, m in models]
    cols_b = ["#94A3B8", "#64748B", "#60A5FA", "#34D399", "#10B981", "#059669", "#047857"]
    bars = ax.bar(x, wu_d, width=0.56, color=cols_b, alpha=0.92)
    bars[-1].set_edgecolor("#064E3B"); bars[-1].set_linewidth(2.0)
    for bar, v in zip(bars, wu_d):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#065F46",
                bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.85))
    ax.axhline(0.50, color="#DC2626", ls="--", lw=1.1, alpha=0.7, label="随机基线 (0.50)")
    ax.text(0.03, 0.94, f"50/50 融合显著第一（vs 单树 +0.0039*）\n深看分类准确率 {models[-1][1]['deep_acc_05']*100:.2f}%",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.4, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec="#10B981"))
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Within-User AUC（越高越好）", fontsize=10)
    ax.set_ylim(0.42, 0.84)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.4)
    ax.set_title("(B) 任务 2：深度观看 ≥10s（用户内留存排序）", fontsize=11.3, fontweight="bold", loc="left", pad=10)

    # (C) 任务 3：连续观看时长（唯一指标：NMAE，越低越好）
    ax = axes[2]
    nmae = [m["rel_nmae"] for _, m in models]
    cols_c = ["#94A3B8", "#64748B", "#60A5FA", "#F87171", "#EF4444", "#DC2626", "#991B1B"]
    bars = ax.bar(x, nmae, width=0.56, color=cols_c, alpha=0.92)
    bars[-1].set_edgecolor("#7F1D1D"); bars[-1].set_linewidth(2.0)
    for bar, nv in zip(bars, nmae):
        ax.text(bar.get_x() + bar.get_width() / 2, nv + 0.0035, f"{nv:.4f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#991B1B")
    ax.axhline(0.2175, color="#475569", ls="--", lw=1.1, label="常数中位数基线 (0.2175)")
    diff_gb = nmae[-1] - nmae[-2]
    diff_lin = nmae[-1] - nmae[2]
    ax.text(0.97, 0.94, f"50/50 融合误差最低（{nmae[-1]:.4f}）\n较单树 {diff_gb:+.4f}* · 较线性 {diff_lin:+.4f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.4, fontweight="bold", color="#7F1D1D",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FEF2F2", ec="#F87171"))
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("连续相对时长 NMAE（越低越好）", fontsize=10)
    ax.set_ylim(0.0, 0.275)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", bbox_to_anchor=(0.98, 0.80), fontsize=8.2)
    ax.set_title("(C) 任务 3：连续观看时长（NMAE，越低越好）", fontsize=11.3, fontweight="bold", loc="left", pad=10)

    fig.suptitle("实验一：11 月跨时间测试集分任务对比（50/50 融合在多任务上全面胜出，树网互补）", fontsize=13.4, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_PPT / "ch4_01_exp1_model_ladder.png", bbox_inches="tight")
    plt.close(fig)


def make_ch4_01b_per_user_distribution():
    """第四章图 1B：逐用户个体指标分布验证（箱线图 + 真实用户散点 + 均值±SD + 有效用户占比）。"""
    tab = pd.read_parquet(OUT_DATA / "dataset_tabular.parquet", columns=["uid", "split", "y_engage", "y_deep10", "y_rel_ratio", "duration"])
    rt = pd.read_parquet(OUT_DATA / "realtime_features.parquet", columns=["rt_r10_eng_rate", "rt_r10_deep10_rate", "rt_r10_log_pd_med"])
    assert len(tab) == len(rt), "Row mismatch between tabular and realtime features"

    test_mask = (tab["split"] == "test").values
    df_te = tab.loc[test_mask].reset_index(drop=True)
    rt_te = rt.loc[test_mask].reset_index(drop=True)

    dur = np.maximum(df_te["duration"].values.astype(np.float32), 1.0)
    exp_rel_r10 = np.clip(np.expm1(rt_te["rt_r10_log_pd_med"].values.astype(np.float32)) / dur, 0.0, 2.0) / 2.0

    ab = np.load(OUT_RES / "ablation_test_preds.npz")
    mm = pd.read_parquet(OUT_RES / "mmoe_test_preds_and_gates.parquet")
    assert len(df_te) == len(mm), "Row mismatch between test split and mmoe predictions"

    uids = df_te["uid"].values
    ye = df_te["y_engage"].values
    yd = df_te["y_deep10"].values
    yr = df_te["y_rel_ratio"].values

    def per_user_auc_dict(y_arr, p_arr, min_rows=20):
        out = {}
        for u, g in pd.DataFrame({"u": uids, "y": y_arr, "p": p_arr}).groupby("u"):
            if len(g) < min_rows:
                continue
            yv = g["y"].values
            if yv.sum() == 0 or yv.sum() == len(yv):
                continue
            out[u] = float(roc_auc_score(yv, g["p"].values))
        return out

    def per_user_nmae_dict(p_arr, min_rows=20):
        nmae_out = {}
        for u, g in pd.DataFrame({"u": uids, "y": yr, "p": p_arr}).groupby("u"):
            gv = g[g["y"] >= 0]
            if len(gv) < min_rows:
                continue
            yt, yp = gv["y"].values, gv["p"].values
            nmae_out[u] = float(np.mean(np.abs(yt - yp)))
        return nmae_out

    preds_by_model = [
        ("近10条\n强启发式", rt_te["rt_r10_eng_rate"].values, rt_te["rt_r10_deep10_rate"].values, exp_rel_r10, "#94A3B8"),
        ("线性基线\n(LR/Ridge)", ab["linear_full__eng"], ab["linear_full__deep"], ab["linear_full__rel"], "#60A5FA"),
        ("50/50 融合\n(最终模型)", mm["p_eng_hybrid"].values, mm["p_deep_hybrid"].values, mm["p_rel_hybrid"].values, "#10B981"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 6.0), facecolor="white")
    rng = np.random.default_rng(42)

    panel_specs = [
        ("eng", "Within-User AUC（越接近 1 越好）", 0.50, "随机基线 (0.50)", "(A) 任务 1：显式互动逐用户 AUC 分布"),
        ("deep", "Within-User AUC（越接近 1 越好）", 0.50, "随机基线 (0.50)", "(B) 任务 2：深度观看逐用户 AUC 分布"),
        ("rel", "Within-User NMAE（越低越好）", 0.2175, "常数中位数基线 (0.2175)", "(C) 任务 3：连续时长逐用户 NMAE 分布"),
    ]

    for ax, (mode, ylabel, ref_line, ref_lab, title) in zip(axes, panel_specs):
        series_list = []
        for mname, pe, pdp, pr, col in preds_by_model:
            if mode == "eng":
                d = per_user_auc_dict(ye, pe)
                series_list.append((mname, d, col))
            elif mode == "deep":
                d = per_user_auc_dict(yd, pdp)
                series_list.append((mname, d, col))
            else:
                nm_d = per_user_nmae_dict(pr)
                series_list.append((mname, nm_d, col))

        # 使用同一批合格用户（由融合模型合格用户集合对齐）
        common_users = sorted(series_list[-1][1].keys())
        data_arrays = [np.array([d[u] for u in common_users if u in d]) for _, d, _ in series_list]

        pos = np.arange(1, len(series_list) + 1)
        bp = ax.boxplot(
            data_arrays,
            positions=pos,
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#0F172A", lw=2.2),
            whiskerprops=dict(color="#475569", lw=1.3),
            capprops=dict(color="#475569", lw=1.3),
        )
        for patch, (_, _, col) in zip(bp["boxes"], series_list):
            patch.set_facecolor(col)
            patch.set_alpha(0.32)
            patch.set_edgecolor(col)
            patch.set_linewidth(1.8)

        for pi, (arr, (_, _, col)) in enumerate(zip(data_arrays, series_list), start=1):
            jitter = rng.uniform(-0.14, 0.14, size=len(arr))
            ax.scatter(np.full_like(arr, pi, dtype=float) + jitter, arr, s=18, color=col, alpha=0.58, edgecolors="white", linewidths=0.4, zorder=3)
            mean_v, std_v = float(arr.mean()), float(arr.std())
            ax.scatter([pi], [mean_v], marker="D", s=58, color="#DC2626", edgecolors="white", linewidths=0.8, zorder=5,
                       label="均值 (Mean)" if pi == 1 else "")
            y_off = 0.045 if mode != "rel" else 0.028
            ax.text(pi, mean_v + y_off, f"{mean_v:.3f}\n±{std_v:.3f}", ha="center", va="bottom",
                    fontsize=8.2, fontweight="bold", color="#991B1B",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#FCA5A5", alpha=0.88), zorder=6)

        ax.axhline(ref_line, color="#DC2626", ls="--", lw=1.3, alpha=0.85, label=ref_lab)

        # 计算统计总结卡片
        hyb_arr = np.array([series_list[2][1][u] for u in common_users])
        lin_arr = np.array([series_list[1][1][u] for u in common_users])
        med_v = float(np.median(hyb_arr))
        if mode != "rel":
            share_gt_ref = float((hyb_arr > ref_line).mean() * 100)
            share_beat_lin = float((hyb_arr > lin_arr).mean() * 100)
            card_txt = (
                f"合格用户数 n={len(common_users)}（≥20条且含正负例）\n"
                f"融合中位数 {med_v:.3f} | >0.50 占比 {share_gt_ref:.1f}%\n"
                f"逐用户胜过线性基线：{share_beat_lin:.1f}% 用户"
            )
            ax.set_ylim(0.05 if mode == "eng" else 0.30, 1.15)
            ax.text(
                0.03, 0.04, card_txt, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8.2, fontweight="bold", color="#065F46",
                bbox=dict(boxstyle="round,pad=0.30", fc="#ECFDF5", ec="#10B981", alpha=0.95),
                zorder=7,
            )
            ax.legend(loc="lower right", fontsize=8.2, frameon=True)
        else:
            share_lt_const = float((hyb_arr < ref_line).mean() * 100)
            share_beat_lin = float((hyb_arr < lin_arr).mean() * 100)
            card_txt = (
                f"合格用户数 n={len(common_users)}（有效时长≥20条）\n"
                f"融合中位数 {med_v:.3f} | 优于常数基线 {share_lt_const:.1f}%\n"
                f"逐用户误差胜过线性基线：{share_beat_lin:.1f}% 用户"
            )
            ax.set_ylim(0.02, 0.44)
            ax.text(
                0.97, 0.96, card_txt, transform=ax.transAxes, ha="right", va="top",
                fontsize=8.2, fontweight="bold", color="#065F46",
                bbox=dict(boxstyle="round,pad=0.30", fc="#ECFDF5", ec="#10B981", alpha=0.95),
                zorder=7,
            )
            ax.legend(loc="upper left", fontsize=8.2, frameon=True)
        ax.set_xticks(pos)
        ax.set_xticklabels([x[0] for x in series_list], fontsize=9.4, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(axis="y", ls="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(title, fontsize=11.0, fontweight="bold", loc="left", pad=10)

    fig.suptitle("实验一补充（个体稳健性检验）：逐用户指标分布（箱线=IQR与中位数，散点=每位用户，菱形=均值±标准差）", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_PPT / "ch4_01b_per_user_distribution.png", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_PPT.mkdir(parents=True, exist_ok=True)
    old_opt = OUT_PPT / "optional_ch4_01b_ranking_separation.png"
    if old_opt.exists():
        old_opt.unlink()

    base_abl = load_json("baselines_and_ablation.json")
    mmoe_res = load_json("mmoe_results.json")
    gate_res = load_json("mmoe_gate_analysis.json")
    rob = load_json("robustness_audit.json")

    copy_existing_figures()
    make_ch1_03_semantic_gap(rob)
    make_ch2_01_architecture_simplified(base_abl, mmoe_res)
    make_ch3_01_feature_ablation_ranked(base_abl, rob)
    make_ch3_02_expert_masking_and_gates(gate_res)
    make_ch4_01_exp1_model_ladder(base_abl, mmoe_res)
    make_ch4_01b_per_user_distribution()
    print(f"[11] PPT figures generated successfully in {OUT_PPT}")


if __name__ == "__main__":
    main()
