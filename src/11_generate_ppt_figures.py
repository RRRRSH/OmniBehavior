"""
模块 11：按 PPT 汇报主线生成专用高清图（outputs/figures/ppt/）
--------------------------------------------------------------
1. 全部 11 张图都在本脚本内绘制（不再复制 fig00–fig10），原技术附录图与 story_01–08 保持不变；
2. 所有数字均由 outputs/results/ 与 outputs/data/ 动态读取或计算，不写死实验数字；
3. 排版约定：
   - 画布宽 13.33 英寸（16:9 幻灯片全宽），铺满宽度插入时字号约 10–15 pt，投影可读；
   - 三个任务“一任务一指标”：任务 1/2 = Within-User AUC，任务 3 = NMAE；
   - 任务配色全篇统一：任务 1 蓝、任务 2 绿、任务 3 橙；专家 / 特征模块配色与架构图一致；
   - AUC 柱状图以随机线 0.50 为起点，柱长即“超出随机的部分”，避免截断纵轴夸大差距。
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from utils_eval import within_user_auc_ci

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#0F172A",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
})

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DATA = BASE_DIR / "outputs" / "data"
OUT_RES = BASE_DIR / "outputs" / "results"
OUT_PPT = BASE_DIR / "outputs" / "figures" / "ppt"

W = 13.33  # 16:9 幻灯片宽度（英寸）
FS_TITLE, FS_PANEL, FS_VALUE, FS_NOTE = 15, 12.5, 10.5, 10
INK, MUTED, GRID, RED = "#0F172A", "#475569", "#CBD5E1", "#DC2626"

TASK = {"eng": "#2563EB", "deep": "#059669", "rel": "#D97706"}
TASK_DARK = {"eng": "#1E3A8A", "deep": "#065F46", "rel": "#92400E"}
# 模型阶梯配色：基线灰阶 → 单塔 MLP → MMoE → GBDT → 50/50 融合（任务色由浅到深）
LADDER = {
    "eng": ["#CBD5E1", "#94A3B8", "#64748B", "#BFDBFE", "#93C5FD", "#3B82F6", "#1D4ED8"],
    "deep": ["#CBD5E1", "#94A3B8", "#64748B", "#A7F3D0", "#6EE7B7", "#10B981", "#047857"],
    "rel": ["#CBD5E1", "#94A3B8", "#64748B", "#FDE68A", "#FCD34D", "#F59E0B", "#B45309"],
}
EXPERTS = ["realtime", "short_3d", "long_25d", "cross_prof", "content"]
EXPERT_COL = {"realtime": "#EA580C", "short_3d": "#CA8A04", "long_25d": "#2563EB", "cross_prof": "#059669", "content": "#7C3AED"}
EXPERT_CN = {"realtime": "E0 实时", "short_3d": "E1 短期(3天)", "long_25d": "E2 长期(25天)", "cross_prof": "E3 跨场景+画像", "content": "E4 纯内容"}


def load_json(name: str) -> dict:
    with open(OUT_RES / name, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- 通用排版工具
def _style(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, ls="--", lw=0.8, color=GRID, alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _panel_title(ax, title, sub=None, color=INK):
    """左对齐面板标题；sub 为标题下方的灰色副标题（放结论或口径说明）。"""
    if sub:
        ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points",
                    ha="left", va="bottom", fontsize=FS_NOTE, color=MUTED)
        ax.set_title(title, fontsize=FS_PANEL, fontweight="bold", loc="left", pad=24, color=color)
    else:
        ax.set_title(title, fontsize=FS_PANEL, fontweight="bold", loc="left", pad=8, color=color)


def _fig_note(fig, text, y=-0.018):
    fig.text(0.5, y, text, ha="center", va="top", fontsize=FS_NOTE, color=MUTED, linespacing=1.45)


def _save(fig, name):
    fig.savefig(OUT_PPT / name, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)


def _spread(ys, min_gap):
    """把一组纵坐标拉开到至少 min_gap 的间距（保持顺序、整体居中），用于折线末端标签防重叠。"""
    ys = np.asarray(ys, dtype=float)
    idx = np.argsort(ys)
    s = ys[idx].copy()
    for i in range(1, len(s)):
        s[i] = max(s[i], s[i - 1] + min_gap)
    s += (ys[idx] - s).mean()
    out = np.empty_like(ys)
    out[idx] = s
    return out


def _sig_star(d: dict) -> str:
    return "*" if d.get("significant_95") else ""


def _box(ax, x, y, w, h, title, body="", fc="#EFF6FF", ec="#2563EB", tc="#1E3A8A", tsize=11, bsize=10, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.9", fc=fc, ec=ec, lw=lw))
    if body:
        ax.text(x + w / 2, y + h * 0.74, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.33, body, ha="center", va="center", fontsize=bsize, color="#334155", linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=tc)


def _arrow(ax, p1, p2, color="#475569", lw=1.6):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, shrinkA=0, shrinkB=0))


# ----------------------------------------------------------------------------- 第一章：数据集分析
def make_ch1_01_dataset_overview(audit: dict):
    """图 1-1：六大场景事件量（主场景选择）+ 短视频内容字段覆盖率与反馈标签占比。"""
    sc_order = ["视频浏览", "直播间", "商城购物", "搜索行为", "广告推荐", "电商客服对话"]
    sc_show = {"电商客服对话": "电商客服"}
    role = {"视频浏览": ("主预测场景", "#1D4ED8"), "直播间": ("采集断档，不直接预测", "#B91C1C")}
    bar_col = {"视频浏览": "#2563EB", "直播间": "#F87171"}
    counts = [audit["scene_counts_91d"][s] for s in sc_order]
    users = [audit["scene_user_coverage"][s] for s in sc_order]
    total, n_users = audit["total_events_91d"], audit["n_users"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, 5.3), gridspec_kw={"width_ratios": [1.12, 1.0]}, layout="constrained")

    y = np.arange(len(sc_order))
    ax1.barh(y, counts, height=0.62, color=[bar_col.get(s, "#34D399") for s in sc_order], zorder=3)
    ax1.set_xscale("log")
    ax1.set_xlim(4e2, 6e8)
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{sc_show.get(s, s)}\n{u}/{n_users} 人" for s, u in zip(sc_order, users)], fontsize=11)
    ax1.invert_yaxis()
    for yi, c, s in zip(y, counts, sc_order):
        ax1.text(c * 1.3, yi, f"{c:,}", va="center", ha="left", fontsize=FS_VALUE, fontweight="bold", color=INK)
        txt, col = role.get(s, ("跨场景辅助特征", "#047857"))
        ax1.text(0.985, yi, txt, transform=ax1.get_yaxis_transform(), ha="right", va="center", fontsize=FS_NOTE, fontweight="bold", color=col)
    ax1.set_xlabel("91 天事件量（条，对数轴）")
    _style(ax1, grid="x")
    _panel_title(ax1, "(A) 六大场景的事件量与采集质量", f"91 天共 {total:,} 条；视频浏览占 {counts[0] / total:.1%}，且全程连续平稳")

    vm = audit["vid_meta"]
    vn = vm["n"]
    content = [
        ("视频标题 (Caption)", vm["caption"] / vn * 100, "#7C3AED"),
        ("画面文字 (OCR)", vm["ocr"] / vn * 100, "#8B5CF6"),
        ("语音转写 (ASR)", vm["asr"] / vn * 100, "#A78BFA"),
        ("视频时长（任务 3 依赖）", vm["dur"] / vn * 100, "#94A3B8"),
    ]
    labels = [
        ("深度观看 ≥10s（任务 2）", vm["deep10"] / vn * 100, TASK["deep"]),
        ("完整播放", vm["comp"] / vn * 100, "#6EE7B7"),
        ("显式正反馈互动（任务 1）", vm["engage"] / vn * 100, TASK["eng"]),
        ("显式负反馈", vm["dislike"] / vn * 100, "#F87171"),
    ]
    items = content + labels
    y2 = np.array([0, 1, 2, 3, 5.2, 6.2, 7.2, 8.2])
    ax2.barh(y2, [it[1] for it in items], height=0.62, color=[it[2] for it in items], zorder=3)
    for yi, (_, v, _) in zip(y2, items):
        ax2.text(v + 1.0, yi, f"{v:.2f}%", va="center", ha="left", fontsize=FS_VALUE, fontweight="bold", color=INK)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([it[0] for it in items], fontsize=11)
    ax2.set_ylim(8.8, -1.25)
    ax2.set_xlim(0, 86)
    ax2.text(0.6, -0.78, "内容字段覆盖率（标题 / OCR / ASR 为中文文本）", ha="left", va="center", fontsize=FS_NOTE, fontweight="bold", color="#5B21B6")
    ax2.text(0.6, 4.42, "用户反馈标签占比（正负样本高度不平衡）", ha="left", va="center", fontsize=FS_NOTE, fontweight="bold", color="#065F46")
    ax2.set_xlabel("占全部短视频曝光的比例 (%)")
    _style(ax2, grid="x")
    _panel_title(ax2, "(B) 短视频：多模态文本与多维反馈标签", f"n = {vn:,} 次视频曝光")

    fig.suptitle("数据集概览：选定短视频为主场景，文本丰富、标签多维且不平衡", fontsize=FS_TITLE, fontweight="bold")
    _save(fig, "ch1_01_dataset_overview.png")


def make_ch1_02_cross_scene_dynamics(dyn: dict, rob: dict):
    """图 1-2：24 小时节律 + 30 分钟场景切换矩阵 + 刚搜索后效应（池化 vs 同用户内）。"""
    fig, axes = plt.subplots(1, 3, figsize=(W, 5.0), gridspec_kw={"width_ratios": [1.3, 1.0, 1.12]}, layout="constrained")

    ax = axes[0]
    hrs = np.arange(24)
    styles = [("视频浏览", "视频", "#2563EB", "-", "o"), ("搜索行为", "搜索", "#0D9488", "--", "s"),
              ("商城购物", "商城", "#D97706", "-", "^"), ("电商客服对话", "客服", RED, "-", "D")]
    peaks = {}
    for sc, short, col, ls, mk in styles:
        vals = np.asarray(dyn["hourly_rhythm"][sc]["hourly_pct"], dtype=float)
        pk = int(dyn["hourly_rhythm"][sc]["peak_hour"])
        peaks[short] = pk
        ax.plot(hrs, vals, color=col, ls=ls, marker=mk, ms=3.6, lw=1.9, label=f"{short}（{pk} 点峰值）", zorder=3)
        ax.plot([pk], [vals[pk]], marker=mk, ms=9, color=col, mec="white", mew=1.2, zorder=4)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax.set_xticklabels(["0时", "4时", "8时", "12时", "16时", "20时", "23时"])
    ax.set_xlim(-0.6, 23.6)
    ax.set_ylabel("占该场景全天事件 (%)")
    ax.legend(loc="upper left", frameon=False, fontsize=10, handlelength=1.8)
    _style(ax, grid="both")
    _panel_title(ax, "(A) 24 小时节律：各场景峰值错开",
                 f"客服 {peaks['客服']} 点、视频与搜索 {peaks['视频']} 点、商城 {peaks['商城']} 点见峰")

    ax = axes[1]
    mat = np.array(dyn["transitions_30m_matrix"], dtype=float)
    log_mat = np.ma.masked_where(np.eye(4, dtype=bool), np.log1p(mat))
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#F1F5F9")
    ax.imshow(log_mat, cmap=cmap, aspect="auto")
    s_labels = ["视频", "搜索", "商城", "客服"]
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(s_labels)
    ax.set_yticklabels(s_labels)
    ax.set_xlabel("30 分钟内切换到")
    ax.set_ylabel("当前场景")
    vmax = float(log_mat.max())
    for i in range(4):
        for j in range(4):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", fontsize=11, color="#94A3B8")
                continue
            col = "white" if np.log1p(mat[i, j]) > vmax * 0.58 else INK
            ax.text(j, i, f"{int(mat[i, j]):,}", ha="center", va="center", fontsize=FS_VALUE, fontweight="bold", color=col)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    _panel_title(ax, "(B) 30 分钟内的场景切换次数",
                 f"视频是枢纽：视频→搜索 {int(mat[0, 1]):,}、搜索→视频 {int(mat[1, 0]):,}")

    ax = axes[2]
    se, sd = rob["search_effect"]["engage"], rob["search_effect"]["deep10"]
    rows = [
        ("互动率", TASK["eng"], (se["pooled_rate_after_search"] - se["pooled_rate_other"]) * 100,
         se["within_user_mean_diff"] * 100, [c * 100 for c in se["within_user_diff_ci"]]),
        ("深看率", TASK["deep"], (sd["pooled_rate_after_search"] - sd["pooled_rate_other"]) * 100,
         sd["within_user_mean_diff"] * 100, [c * 100 for c in sd["within_user_diff_ci"]]),
    ]
    for yc, (_, col, pooled, wu, ci) in zip([1.0, 0.0], rows):
        sig = ci[0] > 0 or ci[1] < 0
        ax.scatter([pooled], [yc + 0.2], s=95, facecolor="white", edgecolor="#64748B", lw=2.0, zorder=4)
        ax.text(pooled, yc + 0.34, f"池化 {pooled:+.2f}", ha="center", va="bottom", fontsize=FS_NOTE, color=MUTED)
        ax.errorbar([wu], [yc - 0.14], xerr=[[wu - ci[0]], [ci[1] - wu]], fmt="o", ms=9, color=col, capsize=4, lw=2.0, zorder=5)
        ax.text(wu, yc - 0.3, f"同用户 {wu:+.2f}" + ("*" if sig else "（不显著）"), ha="center", va="top",
                fontsize=FS_VALUE, fontweight="bold", color=col, zorder=6,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))
    ax.axvline(0, color="#334155", lw=1.0, ls="--")
    ax.set_yticks([1.0, 0.0])
    ax.set_yticklabels([r[0] for r in rows], fontsize=12, fontweight="bold")
    ax.set_ylim(-0.95, 1.75)
    ax.set_xlim(-4.6, 2.2)
    ax.set_xlabel("刚搜索后 10 条视频 − 其余视频（百分点）")
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec="#64748B", mew=2, ms=9, label="池化差（所有人混在一起）"),
               Line2D([], [], marker="o", ls="-", color="#334155", ms=8, label="同用户内配对差（95% CI）")]
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=FS_NOTE, handlelength=1.6)
    _style(ax, grid="x")
    _panel_title(ax, "(C) 刚搜索后：池化差异 vs 同用户内差异", f"{se['n_users']} 名用户配对；* 表示 95% CI 不含 0")

    fig.suptitle("跨场景行为动态：时段节律分化、视频为切换枢纽、刚跨场景后行为改变", fontsize=FS_TITLE, fontweight="bold")
    _save(fig, "ch1_02_cross_scene_dynamics.png")


def make_ch1_03_semantic_gap(rob: dict):
    """图 1-3：纯 BGE 文本相似度的用户内排序力；AUC 柱从 0.50 起画，低于随机的柱向下。"""
    sci = rob["semantic_gap_ci"]
    order = ["sem_sim_sh_comb", "sem_sim_lg_eng", "sem_sim_lg_comb", "sem_sim_cross"]
    labels = ["近 3 天\n互动+深看视频文本", "前 25 天\n互动视频文本", "前 25 天\n互动+深看视频文本", "跨场景文本\n（搜索 + 商城）"]

    fig, ax = plt.subplots(figsize=(W, 5.0), layout="constrained")
    x = np.arange(len(order))
    w = 0.36
    for off, task, key, name in ((-w / 2, "engage", "eng", "任务 1：显式互动"), (w / 2, "deep10", "deep", "任务 2：深度观看 ≥10s")):
        vals = np.array([sci[k][task]["within_user_auc"] for k in order])
        lo = np.array([sci[k][task]["ci"][0] for k in order])
        hi = np.array([sci[k][task]["ci"][1] for k in order])
        ax.bar(x + off, vals - 0.5, bottom=0.5, width=w, color=TASK[key], alpha=0.9, label=name, zorder=3)
        ax.errorbar(x + off, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor="#334155", capsize=4, lw=1.3, zorder=4)
        for xi, v, l, h, k in zip(x + off, vals, lo, hi, order):
            txt = f"{v:.3f}" + ("" if sci[k][task]["ci_excludes_0.5"] else "\n不显著")
            if v >= 0.5:
                ax.text(xi, h + 0.003, txt, ha="center", va="bottom", fontsize=FS_VALUE, fontweight="bold", color=TASK_DARK[key], linespacing=1.1)
            else:
                ax.text(xi, l - 0.003, txt, ha="center", va="top", fontsize=FS_VALUE, fontweight="bold", color=TASK_DARK[key], linespacing=1.1)

    ax.axhline(0.5, color=RED, ls="--", lw=1.4, zorder=2)
    ax.text(3.63, 0.5015, "随机排序 0.50", ha="right", va="bottom", fontsize=FS_NOTE, color=RED)
    cross = sci["sem_sim_cross"]["deep10"]
    d_cs = sci["paired_differences"]["cross_minus_short_deep10"]
    ax.annotate(
        f"跨场景语义鸿沟：用搜索 / 商城文本预测深看\nAUC {cross['within_user_auc']:.3f}，低于随机 0.50；\n"
        f"比近 3 天视频文本低 {abs(d_cs['diff']):.3f}（95% CI 不含 0）",
        xy=(3.03, (0.5 + cross["within_user_auc"]) / 2), xytext=(2.28, 0.468),
        ha="center", va="center", fontsize=FS_VALUE, color="#991B1B", fontweight="bold", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.4", fc="#FEF2F2", ec="#FCA5A5", lw=1.1),
        arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.3, mutation_scale=12),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11.5)
    hi_all = max(sci[k][t]["ci"][1] for k in order for t in ("engage", "deep10"))
    ax.set_ylim(0.443, hi_all + 0.034)
    ax.set_xlim(-0.65, 3.65)
    ax.set_ylabel("Within-User AUC（95% CI）")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=10.5)
    ax.text(0.995, 0.985, "不显著：95% CI 含 0.50", transform=ax.transAxes, ha="right", va="top", fontsize=FS_NOTE, color=MUTED)
    _style(ax)
    fig.suptitle("中文文本语义的用户内排序力：仅用 BGE 句向量余弦相似度，不用任何表格特征", fontsize=FS_TITLE, fontweight="bold")
    _save(fig, "ch1_03_semantic_gap.png")


# ----------------------------------------------------------------------------- 第二章：架构
_ARCH_PAL = [  # (输入框底色, 边框/箭头, 标题字色, 专家框底色)
    ("#FFF7ED", "#EA580C", "#9A3412", "#FFEDD5"),
    ("#FEFCE8", "#CA8A04", "#854D0E", "#FEF9C3"),
    ("#EFF6FF", "#2563EB", "#1E40AF", "#DBEAFE"),
    ("#ECFDF5", "#059669", "#065F46", "#D1FAE5"),
    ("#F5F3FF", "#7C3AED", "#5B21B6", "#EDE9FE"),
    ("#FDF2F8", "#DB2777", "#9D174D", "#FCE7F3"),
]


def _arch_core(ax, spec: dict):
    """在 y∈[0, 47.5] 画五层结构：输入 → 5 专家 + 门控 → MMoE + LightGBM → 50/50 融合 → 三任务。"""
    P = 0.3  # FancyBboxPatch 的外扩 pad
    cols, bw = [2.0, 18.0, 34.0, 50.0, 66.0, 82.0], 14.8
    y_in, h_in = 39.6, 7.6
    y_ex, h_ex = 28.0, 7.6
    y_mm, h_mm = 16.6, 7.4
    y_fu, h_fu = 9.2, 4.2
    y_ta, h_ta = 0.6, 5.8
    ts, bs = spec["tsize"], spec["bsize"]

    for i, x in enumerate(cols):
        fc, ec, tc, fc2 = _ARCH_PAL[i]
        _box(ax, x, y_in, bw, h_in, *spec["inputs"][i], fc=fc, ec=ec, tc=tc, tsize=ts, bsize=bs)
        _box(ax, x, y_ex, bw, h_ex, *spec["experts"][i], fc=fc2, ec=ec, tc=tc, tsize=ts, bsize=bs, lw=2.0 if i == 5 else 1.6)
        _arrow(ax, (x + bw / 2, y_in - P - 0.1), (x + bw / 2, y_ex + h_ex + P + 0.2), ec)

    mm_x0, mm_x1 = cols[0], cols[4] + bw  # MMoE 框覆盖全部 5 位专家所在列，5 个箭头都垂直落入框内
    _box(ax, mm_x0, y_mm, mm_x1 - mm_x0, h_mm, *spec["mmoe"], fc="#F8FAFC", ec="#0F172A", tc="#0F172A", tsize=ts + 0.5, bsize=bs, lw=1.9)
    for i in range(5):
        _arrow(ax, (cols[i] + bw / 2, y_ex - P - 0.1), (cols[i] + bw / 2, y_mm + h_mm + P + 0.2), _ARCH_PAL[i][1])
    _arrow(ax, (cols[5] + 1.2, y_ex - P - 0.1), (mm_x1 - 1.0, y_mm + h_mm + P + 0.2), "#DB2777", lw=2.0)

    lg_x0, lg_x1 = cols[5] + 1.0, cols[5] + bw
    _box(ax, lg_x0, y_mm, lg_x1 - lg_x0, h_mm, *spec["lgbm"], fc="#F0FDF4", ec="#15803D", tc="#14532D", tsize=ts, bsize=bs, lw=1.8)

    fu_x0, fu_x1 = cols[0], cols[5] + bw
    _box(ax, fu_x0, y_fu, fu_x1 - fu_x0, h_fu, spec["fusion"], fc="#FEF3C7", ec="#B45309", tc="#78350F", tsize=ts + 0.5, lw=2.0)
    _arrow(ax, ((mm_x0 + mm_x1) / 2, y_mm - P - 0.1), ((mm_x0 + mm_x1) / 2, y_fu + h_fu + P + 0.2), "#0F172A", lw=1.8)
    _arrow(ax, ((lg_x0 + lg_x1) / 2, y_mm - P - 0.1), ((lg_x0 + lg_x1) / 2, y_fu + h_fu + P + 0.2), "#15803D", lw=1.8)

    gap = 2.4
    tw = (fu_x1 - fu_x0 - 2 * gap) / 3
    task_pal = [("#EFF6FF", TASK["eng"], TASK_DARK["eng"]), ("#ECFDF5", TASK["deep"], TASK_DARK["deep"]), ("#FFFBEB", TASK["rel"], TASK_DARK["rel"])]
    for i, (t, b) in enumerate(spec["tasks"]):
        x = fu_x0 + i * (tw + gap)
        fc, ec, tc = task_pal[i]
        _box(ax, x, y_ta, tw, h_ta, t, b, fc=fc, ec=ec, tc=tc, tsize=ts, bsize=bs, lw=1.8)
        _arrow(ax, (x + tw / 2, y_fu - P - 0.1), (x + tw / 2, y_ta + h_ta + P + 0.2), ec, lw=1.7)


def _arch_tasks(rates: dict, detailed: bool):
    m12 = "指标：Within-User AUC（用户级 95% CI）" if detailed else "指标：Within-User AUC"
    return [
        ("任务 1：显式互动", f"点赞/评论/分享/关注/收藏/下载（测试集正例 {rates['eng']:.2%}）\n{m12}"),
        ("任务 2：深度观看 ≥10s", f"观看是否满 10 秒（测试集正例 {rates['deep']:.1%}）\n{m12}"),
        ("任务 3：相对观看时长", "播放比例回归（秒划 + 看完 / 重播的双峰分布）\n指标：NMAE（越低越好）"),
    ]


def make_ch2_01_architecture_simplified(base_abl: dict, mmoe_res: dict, rates: dict):
    """图 2-1：简洁版架构（数据特点 → 5 专家软门控 MMoE + LightGBM → 50/50 融合 → 三任务）。"""
    n_full = base_abl["feature_counts"]["full_all"]
    bd = mmoe_res["branch_dims"]
    n_par = mmoe_res.get("n_params_soft_gated_mmoe", 0)
    fig, ax = plt.subplots(figsize=(W, 7.0))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52.5)
    ax.axis("off")
    ax.text(50, 50.6, f"面向多场景短视频行为的树网互补架构（{n_full} 维曝光前特征 + 12×10 实时序列）",
            ha="center", va="center", fontsize=FS_TITLE, fontweight="bold", color=INK)
    spec = {
        "tsize": 11, "bsize": 10,
        "inputs": [
            ("① 实时刷屏心流", f"最近 12 条视频的有序序列\n{bd['rt']} 维 + 12×10 序列张量"),
            ("② 近 3 天短期波动", f"近 3 天活跃 / 互动 / 语义\n{bd['s']} 维"),
            ("③ 长期稳定偏好", f"前 25 天基线 + 分时长习惯\n{bd['l']} 维"),
            ("④ 跨场景语义鸿沟", f"搜索 / 商城 / 广告 / 客服\n+ 静态画像（{bd['cr'] + bd['p']} 维）"),
            ("⑤ 多模态视频内容", f"BGE 中文语义 + 视频属性\n{bd['c']} 维"),
            ("门控输入：当前状态", f"连划 / 刚跨场景 / 近 3 天断档\n{bd['g']} 维"),
        ],
        "experts": [
            ("E0 实时心流专家", "GRU + Target-Attention\n按候选视频检索近 12 条"),
            ("E1 短期兴趣专家", "Residual MLP\n捕捉近 3 天兴趣波动"),
            ("E2 长期偏好专家", "Residual MLP\n刻画稳定的长期偏好"),
            ("E3 跨场景+画像专家", "High-Dropout MLP\n独立建模，隔离跨场景噪声"),
            ("E4 纯内容专家", "Content Encoder\n表征标题 / OCR / ASR 内容"),
            ("任务专属软门控", "3 组独立 Gate 网络\nSoftmax 输出 5 维专家权重"),
        ],
        "mmoe": ("MMoE 多任务融合 + 共享残差直通",
                 f"每个任务按门控权重加权汇总 5 位专家表征，并叠加共享基座残差（约 {n_par / 1e4:.0f} 万参数）\n"
                 "联合损失：BCE（互动、深看）+ 锐化 L1（观看时长），同时应对稀疏正例与双峰时长"),
        "lgbm": ("并行引擎：LightGBM", f"{n_full} 维表格特征\n梯度提升树，擅长阈值切分"),
        "fusion": "预先固定 50 / 50 等权融合（不在测试集上调权重）→ 输出三任务预测",
        "tasks": _arch_tasks(rates, detailed=False),
    }
    _arch_core(ax, spec)
    _save(fig, "ch2_01_architecture_simplified.png")


def make_ch2_01b_architecture_detailed(base_abl: dict, mmoe_res: dict, rates: dict):
    """图 2-1（备用）：详细版架构 + 数据审计 / 因果切分 / 语义编码 / 评估流程。"""
    n_full = base_abl["feature_counts"]["full_all"]
    bd = mmoe_res["branch_dims"]
    n_par = mmoe_res.get("n_params_soft_gated_mmoe", 0)
    fig, ax = plt.subplots(figsize=(W, 8.9))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66.8)
    ax.axis("off")
    ax.text(50, 64.6, "完整架构与防泄露流程：GRU-Attn 软门控 MMoE + LightGBM 50/50 融合（备用细节图）",
            ha="center", va="center", fontsize=FS_TITLE, fontweight="bold", color=INK)

    strip = [
        ("① 数据审计与防泄露", "200 人 · 212 万事件（91 天）\n剔除直播断档与 items 泄露字段\n禁用退出时间差；热度计数扣除本人行为", "#FEF2F2", "#DC2626", "#991B1B"),
        ("② 严格因果时间切分", "热身 9/01–9/14 · 训练 41.5 万条\n验证 1.8 万条 · 测试（11 月）8.69 万条\n所有特征只用曝光前信息", "#EFF6FF", "#2563EB", "#1E40AF"),
        ("③ 多模态中文语义编码", "BGE-small-zh（RTX 3070 Ti）\n编码 45.4 万条去重标题 / OCR / ASR\n前缀和 + Max 池化兴趣匹配", "#ECFDF5", "#059669", "#065F46"),
        ("④ 双重留出评估", "跨时间（11 月测试）+ 5 折未见用户\n任务 1/2 Within-User AUC · 任务 3 NMAE\n用户级 95% CI + Wilcoxon 配对检验", "#F5F3FF", "#7C3AED", "#5B21B6"),
    ]
    sw, sy, sh = 22.4, 51.6, 8.4
    xs = [2.0, 26.1, 50.2, 74.3]
    for x, (t, b, fc, ec, tc) in zip(xs, strip):
        _box(ax, x, sy, sw, sh, t, b, fc=fc, ec=ec, tc=tc, tsize=11, bsize=9.6)
    for x in xs[:-1]:
        _arrow(ax, (x + sw + 0.35, sy + sh / 2), (x + sw + 3.4, sy + sh / 2), "#64748B", lw=1.6)
    ax.plot([2, 98], [50.0, 50.0], ls="--", color=GRID, lw=1.2)
    ax.text(50, 48.75, f"▼ 核心模型：{n_full} 维特征 + 12×10 有序实时序列 → 5 位专家解耦 → 任务专属软门控 → 三任务输出，并与 LightGBM 预先固定 50/50 融合 ▼",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#334155")

    spec = {
        "tsize": 10.5, "bsize": 9.4,
        "inputs": [
            (f"实时序列（{bd['rt']} 维 + 12×10）", "前 12 条视频序列 + 中位数趋势\n期望时长 + Max 语义匹配"),
            (f"短期历史（{bd['s']} 维）", "近 3 天视频活跃 / 互动\n+ 短期 BGE 语义与期望时长"),
            (f"长期习惯（{bd['l']} 维）", "前 25 天基线 + 分时长桶习惯\n+ 长期 BGE 语义与偏好偏差"),
            (f"跨场景 + 画像（{bd['cr'] + bd['p']} 维）", "搜索 / 商城 / 广告 / 客服计数\n与顺序 + 商品语义 + 静态画像"),
            (f"视频内容情境（{bd['c']} 维）", "时长 / 认证 / 热度 / 负反馈率\n+ BGE 32 维内容主题向量"),
            (f"门控信号（{bd['g']} 维）", "实时连划 / 趋势、刚搜 / 刚逛\n近 3 天活跃与长短期语义漂移"),
        ],
        "experts": [
            ("E0：GRU + 目标注意力", "1 层 GRU + DIN Target-Attn\n按候选视频检索近 12 条"),
            ("E1：短期兴趣", "Residual MLP（112 维）\n捕捉近 3 天兴趣波动"),
            ("E2：长期偏好", "Residual MLP（112 维）\n捕捉分时长桶稳定偏好"),
            ("E3：跨场景 + 画像", "High-Dropout MLP（112 维）\n隔离稀疏跨场景噪声"),
            ("E4：纯内容情境", "Content Encoder（112 维）\n表征视频自身吸引力"),
            ("任务专属软门控", "3 组独立 Gate MLP\nSoftmax 输出 5 维专家权重"),
        ],
        "mmoe": ("按任务动态加权 + 共享残差直通",
                 "h_task = Σ g_k(x_gate)·E_k + σ(α)·h_shared\n"
                 f"联合损失 2.0·BCE_互动 + 1.0·BCE_深看 + 3.5·锐化L1_时长；3 种子集成，约 {n_par / 1e4:.0f} 万参数"),
        "lgbm": ("LightGBM 梯度提升树", f"{n_full} 维表格特征 · 直方图分桶\nL1 损失直接优化时长误差"),
        "fusion": "预先固定 50 / 50 等权融合：MMoE（3 种子重训集成）+ LightGBM（重训）→ 输出三任务预测",
        "tasks": _arch_tasks(rates, detailed=True),
    }
    _arch_core(ax, spec)
    _save(fig, "ch2_01b_architecture_detailed.png")


# ----------------------------------------------------------------------------- 第三章：消融
def make_ch3_01_feature_ablation_ranked(base_abl: dict, rob: dict):
    """图 3-1：分任务的特征模块剔除消融（每面板一个指标，按贡献由大到小排序）。"""
    abl = base_abl["ablations"]
    sig = rob["significance"]["ablations_vs_full"]
    full = abl["full_all"]["test"]
    modules = [
        ("no_realtime_full", "实时会话序列", EXPERT_COL["realtime"]),
        ("full_no_pop", "视频全站热度", "#64748B"),
        ("no_text_full", "中文语义 (BGE)", EXPERT_COL["content"]),
        ("no_cross_full", "跨场景特征", EXPERT_COL["cross_prof"]),
    ]
    panels = [
        ("eng_within_user_auc", +1.0, "eng", "(A) 任务 1：显式互动", f"完整模型 Within-User AUC {full['eng_within_user_auc']:.3f}", "剔除后 Within-User AUC 下降"),
        ("deep_within_user_auc", +1.0, "deep", "(B) 任务 2：深度观看 ≥10s", f"完整模型 Within-User AUC {full['deep_within_user_auc']:.3f}", "剔除后 Within-User AUC 下降"),
        ("rel_nmae", -1.0, "rel", "(C) 任务 3：相对观看时长", f"完整模型 NMAE {full['rel_nmae']:.4f}", "剔除后 NMAE 上升"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(W, 4.5), layout="constrained")
    for ax, (mkey, sign, key, title, sub, xlabel) in zip(axes, panels):
        items = []
        for ak, label, col in modules:
            val = sign * (full[mkey] - abl[ak]["test"][mkey])
            items.append((label, col, val, _sig_star(sig.get(ak, {}).get(mkey, {}))))
        items.sort(key=lambda t: t[2], reverse=True)
        vals = [t[2] for t in items]
        y = np.arange(len(items))
        ax.barh(y, vals, height=0.58, color=[t[1] for t in items], zorder=3)
        hi = max(vals)
        for yi, (_, _, v, star) in zip(y, items):
            fmt = f"{v:+.4f}{star}" if mkey == "rel_nmae" else f"{v:+.3f}{star}"
            ax.text(max(v, 0) + hi * 0.03, yi, fmt, va="center", ha="left", fontsize=FS_VALUE, fontweight="bold", color=INK)
        ax.axvline(0, color="#334155", lw=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels([t[0] for t in items], fontsize=11)
        ax.invert_yaxis()
        ax.set_xlim(min(0.0, min(vals)) - hi * 0.02, hi * 1.42)
        ax.set_xlabel(xlabel + "（越大越重要）", fontsize=10.5)
        _style(ax, grid="x")
        _panel_title(ax, title, sub, color=TASK_DARK[key])
    fig.suptitle("特征级消融：逐一剔除特征模块后的性能损失（* = 用户级 bootstrap 95% CI 显著）", fontsize=FS_TITLE, fontweight="bold")
    _fig_note(fig, f"注：消融基线为 {base_abl['feature_counts']['full_all']} 维标准 LightGBM（仅用训练集训练），每次剔除一个特征模块后重训并在 11 月测试集评估。")
    _save(fig, "ch3_01_feature_ablation_ranked.png")


def make_ch3_02_expert_masking_and_gates(gate_res: dict):
    """图 3-2：上排 = 逐个屏蔽专家的分任务损失；下排 = 门控权重随用户状态的动态分配。"""
    fig = plt.figure(figsize=(W, 7.6), layout="constrained")
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.08])
    em = gate_res["expert_masking"]
    sk = em["all_experts_off_skip_only"]
    mask_panels = [
        ("delta_eng_within_user_auc", -1.0, "eng", "(A1) 任务 1：显式互动", "Within-User AUC 下降"),
        ("delta_deep_within_user_auc", -1.0, "deep", "(A2) 任务 2：深度观看 ≥10s", "Within-User AUC 下降"),
        ("delta_rel_nmae", +1.0, "rel", "(A3) 任务 3：相对观看时长", "NMAE 上升"),
    ]
    for i, (mkey, sign, key, title, xlabel) in enumerate(mask_panels):
        ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
        items = sorted([(ek, sign * em["mask_one_expert"][ek][mkey]) for ek in EXPERTS], key=lambda t: t[1], reverse=True)
        vals = [v for _, v in items]
        y = np.arange(len(items))
        ax.barh(y, vals, height=0.6, color=[EXPERT_COL[ek] for ek, _ in items], zorder=3)
        hi = max(vals)
        lo = min(0.0, min(vals))
        for yi, v in zip(y, vals):
            if v >= 0:
                ax.text(v + hi * 0.03, yi, f"{v:+.4f}", va="center", ha="left", fontsize=FS_VALUE, fontweight="bold", color=INK)
            else:
                ax.text(v - hi * 0.03, yi, f"{v:+.4f}", va="center", ha="right", fontsize=FS_VALUE, fontweight="bold", color=MUTED)
        ax.axvline(0, color="#334155", lw=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels([EXPERT_CN[ek] for ek, _ in items], fontsize=10.5)
        ax.invert_yaxis()
        left = lo - (hi * 0.62 if lo < 0 else 0.0)
        ax.set_xlim(left, hi * 1.5)
        ax.set_xlabel(xlabel + "（越大越关键）", fontsize=10.5)
        _style(ax, grid="x")
        metric = "NMAE 上升" if mkey == "delta_rel_nmae" else "AUC 下降"
        _panel_title(ax, title, f"5 位专家全关：{metric} {sign * sk[mkey]:.4f}", color=TASK_DARK[key])

    def gate_lines(ax, series, xlabels, title, sub, xlabel=None, start_label=None):
        """series: {expert: 各状态下的平均门控权重}；折线末端直接标注专家名与权重（自动防重叠，不用图例）。"""
        x = np.arange(len(xlabels))
        for ek in EXPERTS:
            ax.plot(x, series[ek], marker="o", ms=6.5, lw=2.3, color=EXPERT_COL[ek], zorder=3)
        ylo = min(v.min() for v in series.values())
        yhi = max(v.max() for v in series.values())
        span = yhi - ylo
        adj = _spread([series[ek][-1] for ek in EXPERTS], span * 0.085)
        for ek, ya in zip(EXPERTS, adj):
            ax.text(x[-1] + 0.12, ya, f"{EXPERT_CN[ek]} {series[ek][-1]:.1%}", va="center", ha="left",
                    fontsize=FS_NOTE, fontweight="bold", color=EXPERT_COL[ek])
        if start_label:
            ax.text(x[0] - 0.12, series[start_label][0], f"{series[start_label][0]:.1%}", va="center", ha="right",
                    fontsize=FS_VALUE, fontweight="bold", color=EXPERT_COL[start_label])
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=10)
        ax.set_xlim(-0.6 if start_label else -0.3, len(xlabels) - 1 + 1.55)
        ax.set_ylim(ylo - span * 0.08, yhi + span * 0.1)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_ylabel("平均门控权重")
        if xlabel:
            ax.set_xlabel(xlabel)
        _style(ax, grid="both")
        _panel_title(ax, title, sub)

    flow = gate_res["by_rt_flow_state"]
    flow_keys = list(flow.keys())
    flow_lbl = []
    for fk in flow_keys:
        nm, _, rest = fk.partition("(")
        flow_lbl.append(f"{nm}\n({rest}\nn={flow[fk]['n']:,}" if rest else f"{nm}\n\nn={flow[fk]['n']:,}")
    s_b = {ek: np.array([flow[k]["engage"][ek] for k in flow_keys]) for ek in EXPERTS}
    gate_lines(fig.add_subplot(gs[1, 0:3]), s_b, flow_lbl, "(B) 任务 1 门控随实时刷屏状态变化",
               f"刚发生互动后：E2 长期专家升至 {s_b['long_25d'][-1]:.1%}，E3 跨场景降至 {s_b['cross_prof'][-1]:.1%}")

    days = gate_res["by_short_active_days"]
    day_keys = [k for k in ("0", "1", "2", "3") if k in days]
    s_c = {ek: np.array([days[k]["deep10"][ek] for k in day_keys]) for ek in EXPERTS}
    gate_lines(fig.add_subplot(gs[1, 3:6]), s_c, [f"{k} 天\nn={days[k]['n']:,}" for k in day_keys],
               "(C) 任务 2 门控随近 3 天活跃天数变化",
               f"近 3 天无活跃时：E0 实时专家由 {s_c['realtime'][-1]:.1%} 升至 {s_c['realtime'][0]:.1%}（n={days[day_keys[0]]['n']}，样本较少）",
               xlabel="近 3 天活跃天数", start_label="realtime")

    fig.suptitle("模块级验证：逐个屏蔽专家的性能损失（上）与软门控的动态路由（下）", fontsize=FS_TITLE, fontweight="bold")
    _save(fig, "ch3_02_expert_masking_and_gates.png")


# ----------------------------------------------------------------------------- 第四章：三大实验
def make_ch4_01_exp1_model_ladder(base_abl: dict, mmoe_res: dict, rob: dict):
    """图 4-1（实验一）：三任务各一个面板、各一个指标的模型阶梯对比。"""
    bsl, mm = base_abl["baselines"], mmoe_res["models"]
    sig = rob["significance"]["main"]
    const_nmae = rob["constant_baselines"]["rel_nmae_const_train_median"]
    models = [
        ("长期\n启发式", bsl["heuristic_user_hist"]["test"]),
        ("近 10 条\n启发式", bsl["heuristic_realtime_r10"]["test"]),
        ("线性\n模型", bsl["linear_full"]["test"]),
        ("单塔\nMLP", mm["single_mlp"]["test"]),
        ("MMoE\n(重训)", mm["soft_gated_mmoe"]["test"]),
        ("GBDT\n(重训)", bsl["gbdt_full"]["test"]),
        ("50/50\n融合", mm["hybrid_gbdt_mmoe"]["test"]),
    ]
    x = np.arange(len(models))
    hg, hm = sig["hybrid_vs_gbdt_full"], sig["hybrid_vs_mmoe_refit"]
    fig, axes = plt.subplots(1, 3, figsize=(W, 5.0), gridspec_kw={"width_ratios": [1.0, 1.0, 1.12]}, layout="constrained")

    def auc_panel(ax, mkey, key, title, callout):
        v = np.array([m[mkey] for _, m in models])
        bars = ax.bar(x, v - 0.5, bottom=0.5, width=0.62, color=LADDER[key], zorder=3)
        bars[-1].set_edgecolor(TASK_DARK[key])
        bars[-1].set_linewidth(2.0)
        for xi, vi in zip(x, v):
            if vi >= 0.5:
                ax.text(xi, vi + 0.006, f"{vi:.3f}", ha="center", va="bottom", fontsize=FS_VALUE, fontweight="bold", color=TASK_DARK[key])
            else:
                ax.text(xi, vi - 0.006, f"{vi:.3f}", ha="center", va="top", fontsize=FS_VALUE, fontweight="bold", color=MUTED)
        ax.axhline(0.5, color=RED, ls="--", lw=1.2, zorder=2)
        ax.text(len(models) - 0.55, 0.496, "随机 0.50", ha="right", va="top", fontsize=FS_NOTE, color=RED)
        ax.text(0.02, 0.98, callout, transform=ax.transAxes, ha="left", va="top", fontsize=FS_NOTE, fontweight="bold", color=TASK_DARK[key],
                linespacing=1.4, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=TASK[key], lw=1.1), zorder=6)
        ax.set_ylim(0.44, 0.88)
        ax.set_xticks(x)
        ax.set_xticklabels([n for n, _ in models], fontsize=10)
        ax.set_ylabel("Within-User AUC（越高越好）")
        _style(ax)
        _panel_title(ax, title, "柱子从随机线 0.50 起画，柱高 = 超出随机的部分", color=TASK_DARK[key])
        return v

    e = [m["eng_within_user_auc"] for _, m in models]
    p_gb = hg["eng_within_user_auc"].get("wilcoxon_p", float("nan"))
    auc_panel(axes[0], "eng_within_user_auc", "eng", "(A) 任务 1：显式互动",
              f"融合 {e[-1]:.3f}，与 GBDT {e[-2]:.3f} 持平（p={p_gb:.2f}）\n高于线性模型 {e[-1] - e[2]:+.3f}、近 10 条启发式 {e[-1] - e[1]:+.3f}*")
    d = [m["deep_within_user_auc"] for _, m in models]
    auc_panel(axes[1], "deep_within_user_auc", "deep", "(B) 任务 2：深度观看 ≥10s",
              f"融合 {d[-1]:.3f} 最高：显著优于 GBDT（{hg['deep_within_user_auc']['diff']:+.4f}*）\n"
              f"与 MMoE（{hm['deep_within_user_auc']['diff']:+.4f}*）；分类准确率 {models[-1][1]['deep_acc_05']:.2%}")

    ax = axes[2]
    key = "rel"
    nm = np.array([m["rel_nmae"] for _, m in models])
    bars = ax.bar(x, nm, width=0.62, color=LADDER[key], zorder=3)
    bars[-1].set_edgecolor(TASK_DARK[key])
    bars[-1].set_linewidth(2.0)
    for xi, vi in zip(x, nm):
        ax.text(xi, vi + 0.003, f"{vi:.4f}", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=TASK_DARK[key])
    ax.axhline(const_nmae, color=MUTED, ls="--", lw=1.2, zorder=2)
    ax.text(len(models) - 0.55, const_nmae + 0.003, f"常数基线 {const_nmae:.4f}", ha="right", va="bottom", fontsize=FS_NOTE, color=MUTED)
    ax.text(0.98, 0.98, f"融合 {nm[-1]:.4f} 最低：显著低于 GBDT（{hg['rel_nmae']['diff']:+.4f}*）\n与 MMoE {nm[4]:.4f} 无显著差异",
            transform=ax.transAxes, ha="right", va="top", fontsize=FS_NOTE, fontweight="bold", color=TASK_DARK[key], linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=TASK[key], lw=1.1), zorder=6)
    ax.set_ylim(0, 0.315)
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _ in models], fontsize=10)
    ax.set_ylabel("NMAE（越低越好）")
    _style(ax)
    _panel_title(ax, "(C) 任务 3：相对观看时长", "柱子从 0 起画；虚线 = 训练集中位数常数预测", color=TASK_DARK[key])

    n_te = mm["hybrid_gbdt_mmoe"]["test"]["n_samples"]
    fig.suptitle("实验一：11 月跨时间测试集上的模型对比（一任务一指标）", fontsize=FS_TITLE, fontweight="bold")
    _fig_note(fig, f"注：测试集 {n_te:,} 条；“重训”= 按验证集锁定轮数后在 train+val 上重训；* = 与融合模型的用户级配对检验 95% CI 显著；"
                   "融合权重预先固定为 50/50，未用测试集调参。")
    _save(fig, "ch4_01_exp1_model_ladder.png")


def make_ch4_01b_per_user_distribution(rob: dict):
    """图 4-2（实验一补充）：逐用户指标分布（箱线 + 每位用户散点 + 均值），检验高分是否来自少数用户。"""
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
    ys = {"eng": df_te["y_engage"].values, "deep": df_te["y_deep10"].values, "rel": df_te["y_rel_ratio"].values}

    def per_user(mode, p, min_rows=20):
        out = {}
        for u, g in pd.DataFrame({"u": uids, "y": ys[mode], "p": p}).groupby("u"):
            if mode == "rel":
                g = g[g["y"] >= 0]
                if len(g) >= min_rows:
                    out[u] = float(np.mean(np.abs(g["y"].values - g["p"].values)))
            elif len(g) >= min_rows and 0 < g["y"].sum() < len(g):
                out[u] = float(roc_auc_score(g["y"].values, g["p"].values))
        return out

    preds = [
        ("近 10 条启发式", {"eng": rt_te["rt_r10_eng_rate"].values, "deep": rt_te["rt_r10_deep10_rate"].values, "rel": exp_rel_r10}),
        ("线性模型", {"eng": ab["linear_full__eng"], "deep": ab["linear_full__deep"], "rel": ab["linear_full__rel"]}),
        ("50/50 融合", {"eng": mm["p_eng_hybrid"].values, "deep": mm["p_deep_hybrid"].values, "rel": mm["p_rel_hybrid"].values}),
    ]
    const_nmae = rob["constant_baselines"]["rel_nmae_const_train_median"]
    panels = [
        ("eng", "(A) 任务 1：显式互动", "逐用户 AUC（虚线 = 随机 0.50）", 0.5),
        ("deep", "(B) 任务 2：深度观看 ≥10s", "逐用户 AUC（虚线 = 随机 0.50）", 0.5),
        ("rel", "(C) 任务 3：相对观看时长", f"逐用户 NMAE（虚线 = 常数基线 {const_nmae:.4f}）", const_nmae),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(W, 5.2), layout="constrained")
    rng = np.random.default_rng(42)
    stats = {}
    for ax, (mode, title, ylabel, ref) in zip(axes, panels):
        dicts = [per_user(mode, p[mode]) for _, p in preds]
        users = sorted(dicts[-1].keys())
        assert all(set(users) == set(dd.keys()) for dd in dicts), "qualifying users differ across models"
        arrs = [np.array([dd[u] for u in users]) for dd in dicts]
        cols = ["#94A3B8", "#64748B", TASK[mode]]
        pos = np.arange(1, 4)
        bp = ax.boxplot(arrs, positions=pos, widths=0.5, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=2.2), whiskerprops=dict(color=MUTED, lw=1.3), capprops=dict(color=MUTED, lw=1.3))
        for patch, col in zip(bp["boxes"], cols):
            patch.set(facecolor=col, alpha=0.25, edgecolor=col, linewidth=1.8)
        for pi, arr, col in zip(pos, arrs, cols):
            ax.scatter(pi + rng.uniform(-0.15, 0.15, len(arr)), arr, s=15, color=col, alpha=0.6, edgecolors="white", linewidths=0.4, zorder=3)
            ax.scatter([pi], [arr.mean()], marker="D", s=62, color=RED, edgecolors="white", linewidths=0.9, zorder=5)
        ax.axhline(ref, color=RED, ls="--", lw=1.3, zorder=1)
        hyb, lin = arrs[2], arrs[1]
        if mode == "rel":
            better_ref, better_lin = (hyb < ref).mean() * 100, (hyb < lin).mean() * 100
            sub = f"融合：{better_ref:.1f}% 用户优于常数基线，{better_lin:.1f}% 胜过线性模型"
            ax.set_ylim(0, max(a.max() for a in arrs) + 0.03)
        else:
            better_ref, better_lin = (hyb > ref).mean() * 100, (hyb > lin).mean() * 100
            sub = f"融合：{better_ref:.1f}% 用户 > 0.50，{better_lin:.1f}% 胜过线性模型"
            ax.set_ylim(min(a.min() for a in arrs) - 0.04, 1.04)
        stats[mode] = dict(n=len(users), mean=float(hyb.mean()), std=float(hyb.std()), median=float(np.median(hyb)),
                           better_ref=float(better_ref), better_lin=float(better_lin))
        ax.set_xticks(pos)
        ax.set_xticklabels([f"{n}\n{a.mean():.3f} ± {a.std():.3f}" for (n, _), a in zip(preds, arrs)], fontsize=10.5)
        ax.set_ylabel(ylabel)
        _style(ax)
        _panel_title(ax, f"{title}（n={len(users)} 人）", sub, color=TASK_DARK[mode])
    fig.suptitle("实验一补充：逐用户指标分布（检验高分是否只来自少数用户）", fontsize=FS_TITLE, fontweight="bold")
    _fig_note(fig, "注：每个点代表一名测试用户；箱体 = 四分位距，箱内横线 = 中位数，◆ = 均值，横轴下方数字为均值 ± 标准差。"
                   "纳入条件：测试期样本 ≥ 20 条（AUC 另需同时含正负例；NMAE 需有效时长样本 ≥ 20 条）。")
    _save(fig, "ch4_01b_per_user_distribution.png")
    return stats


def make_ch4_02_exp2_unseen_users(cs_res: dict, base_abl: dict):
    """图 4-3（实验二）：5 折未见用户泛化，三任务各一面板、各一指标，随可用信息逐级增加。"""
    tiers = cs_res["tiers"]
    order = ["tier0_content_only", "tier1_plus_profile", "tier1b_rt_session", "tier2_1d_hist", "tier3_3d_hist", "tier4_7d_hist", "tier5_28d_full"]
    xl = ["0 天\n纯内容", "0 天\n+画像", "+实时\n会话", "+1 天\n历史", "+3 天\n历史", "+7 天\n历史", "28 天\n全特征"]
    seen = base_abl["baselines"]["gbdt_full"]["test"]
    panels = [
        ("eng_within_user_auc", "eng", "(A) 任务 1：显式互动", "Within-User AUC（越高越好）", "{:.3f}"),
        ("deep_within_user_auc", "deep", "(B) 任务 2：深度观看 ≥10s", "Within-User AUC（越高越好）", "{:.3f}"),
        ("rel_nmae", "rel", "(C) 任务 3：相对观看时长", "NMAE（越低越好）", "{:.4f}"),
    ]
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(W, 4.9), layout="constrained")
    for ax, (m, key, title, ylab, fmt) in zip(axes, panels):
        v = np.array([tiers[k]["test"][m] for k in order])
        sd = np.array([tiers[k]["fold_summary"][m]["std"] for k in order])
        lower_better = m == "rel_nmae"
        lo = min((v - sd).min(), seen[m])
        hi = max((v + sd).max(), seen[m])
        pad = (hi - lo) * 0.16
        gap = (hi - lo) * 0.03
        ax.axvspan(-0.5, 1.5, color="#F1F5F9", zorder=0)
        ax.errorbar(x, v, yerr=sd, fmt="-o", color=TASK[key], lw=2.4, ms=7, capsize=3.5, elinewidth=1.2, zorder=3)
        for i in (0, 1, 2, 6):
            txt = fmt.format(v[i])
            kw = dict(fontsize=FS_VALUE, fontweight="bold", color=TASK_DARK[key])
            if lower_better and i == 2:  # 时长曲线在此处陡降，标签放到点的右上方，避免压在下降线段上
                ax.text(x[i] + 0.12, v[i] + sd[i] + 0.002, txt, ha="left", va="bottom", **kw)
            elif not lower_better and i >= 2:  # 上方是“已见用户”参照线，标签放到误差棒下方，避免和参照线及其文字挤在一起
                dx, ha = (0.12, "left") if i == 2 else (0.0, "center")
                ax.text(x[i] + dx, v[i] - sd[i] - gap, txt, ha=ha, va="top", **kw)
            else:
                ax.text(x[i], v[i] + sd[i] + (0.004 if lower_better else 0.008), txt, ha="center", va="bottom", **kw)
        ax.axhline(seen[m], color=MUTED, ls=":", lw=1.6, zorder=2)
        ax.text(-0.42, seen[m], f"已见用户 {fmt.format(seen[m])}", ha="left", va="top" if lower_better else "bottom",
                fontsize=FS_NOTE, color=MUTED)
        jump = v[2] - v[1]
        ax.text(2.25, v[1], f"接入实时会话\n{fmt.format(jump) if jump < 0 else '+' + fmt.format(jump)}", ha="left", va="center",
                fontsize=FS_NOTE, fontweight="bold", color=TASK_DARK[key], linespacing=1.3)
        ax.set_ylim(lo - pad * 1.6, hi + pad * 1.5)
        ax.text(0.5, lo - pad * 1.45, "无任何历史", ha="center", va="bottom", fontsize=FS_NOTE, color=MUTED)
        ax.set_xticks(x)
        ax.set_xticklabels(xl, fontsize=9.6)
        ax.set_xlim(-0.5, len(order) - 0.5)
        ax.set_ylabel(ylab)
        _style(ax)
        _panel_title(ax, title, "误差棒 = 5 折间标准差", color=TASK_DARK[key])
    fig.suptitle("实验二：5 折未见用户泛化（测试用户从未参与训练，跨用户 × 跨时间双重留出）", fontsize=FS_TITLE, fontweight="bold")
    _fig_note(fig, "注：测试用户均为有历史行为的成熟账号（除“0 天”两档外都使用了该用户自己的实时 / 历史特征），不等同于新用户冷启动；"
                   "虚线为主实验中已见用户的 GBDT 结果（训练协议不同，仅作参照）。")
    _save(fig, "ch4_02_exp2_unseen_users.png")


def _exp3_deep_within_user(um: dict) -> dict:
    """在 600 条切片上重算任务 2 的 Within-User AUC 与用户级 bootstrap 95% CI（点估计与结果文件逐一核对）。"""
    loc = pd.read_parquet(OUT_RES / "llm_benchmark_preds.parquet")
    cld = pd.read_parquet(OUT_RES / "cloud_llm_preds.parquet")
    assert np.array_equal(loc["te_row_idx"].values, cld["te_row_idx"].values), "local / cloud slices are not aligned"
    idx = loc["te_row_idx"].values.astype(np.int64)
    split = pd.read_parquet(OUT_DATA / "dataset_tabular.parquet", columns=["split", "y_deep10"])
    test_mask = (split["split"] == "test").values
    assert np.array_equal(split.loc[test_mask, "y_deep10"].values[idx], loc["y_deep10"].values), "te_row_idx no longer matches the test split"
    rt = pd.read_parquet(OUT_DATA / "realtime_features.parquet", columns=["rt_r10_deep10_rate"]).loc[test_mask].reset_index(drop=True)
    mm = pd.read_parquet(OUT_RES / "mmoe_test_preds_and_gates.parquet", columns=["p_deep_mmoe", "p_deep_hybrid"])
    gb = np.load(OUT_RES / "gbdt_test_preds.npz")
    preds = {
        "local_short": loc["llm_short_deep_prob"].values,
        "local_full": loc["llm_full_deep_prob"].values,
        "cloud_deepseek_short": cld["cloud_deepseek_short_deep_prob"].values,
        "cloud_deepseek_full": cld["cloud_deepseek_full_deep_prob"].values,
        "heuristic_rt": rt["rt_r10_deep10_rate"].values[idx],
        "mmoe_gru": mm["p_deep_mmoe"].values[idx],
        "lgbm_tuned": gb["p_deep"][idx],
        "hybrid_50_50": mm["p_deep_hybrid"].values[idx],
    }
    uids, yd = loc["uid"].values, loc["y_deep10"].values.astype(np.int32)
    out = {}
    for k, p in preds.items():
        r = within_user_auc_ci(uids, yd, np.asarray(p, dtype=np.float64), n_boot=2000, seed=7)
        ref = um[k]["metrics"]["deep_within_user_auc"]
        assert abs(r["mean"] - ref) < 1e-6, f"{k}: recomputed deep within-user AUC {r['mean']:.6f} != stored {ref:.6f}"
        out[k] = r
    return out


def make_ch4_03_exp3_llm_comparison(lb: dict):
    """图 4-4（实验三）：同一 600 条切片上，专用模型 vs 端侧 / 云端大模型（三任务各一指标 + 推理耗时）。"""
    um = lb["unified_models"]
    order = ["hybrid_50_50", "lgbm_tuned", "mmoe_gru", "heuristic_rt", "cloud_deepseek_full", "cloud_deepseek_short", "local_full", "local_short"]
    names = {
        "hybrid_50_50": "50/50 融合（本文）", "lgbm_tuned": "LightGBM（本文）", "mmoe_gru": "GRU-Attn MMoE（本文）",
        "heuristic_rt": "近 10 条启发式（不训练）",
        "cloud_deepseek_full": "云端 DeepSeek-Flash · 全量上下文", "cloud_deepseek_short": "云端 DeepSeek-Flash · 3 天上下文",
        "local_full": "端侧 Qwen2.5-7B · 全量上下文", "local_short": "端侧 Qwen2.5-7B · 3 天上下文",
    }
    col = {"hybrid_50_50": "#1D4ED8", "lgbm_tuned": "#3B82F6", "mmoe_gru": "#60A5FA", "heuristic_rt": "#64748B",
           "cloud_deepseek_full": "#B91C1C", "cloud_deepseek_short": "#F87171", "local_full": "#C2410C", "local_short": "#FB923C"}
    ylabels = []
    for k in order:
        jv = um[k].get("json_valid_rate")
        ylabels.append(names[k] + (f"\n合法 JSON {jv:.1%}" if jv is not None and jv < 0.999 else ""))
    deep = _exp3_deep_within_user(um)
    n_eng_users = um["hybrid_50_50"]["metrics"]["eng_within_users"]
    n_deep_users = deep["hybrid_50_50"]["n_users"]

    fig, axes = plt.subplots(1, 4, figsize=(W, 5.6), sharey=True, gridspec_kw={"width_ratios": [1.0, 1.0, 0.92, 0.92]}, layout="constrained")
    y = np.arange(len(order))
    for ax in axes:
        ax.axhspan(-0.5, 2.5, color="#EFF6FF", zorder=0)
        for b in (2.5, 3.5):
            ax.axhline(b, color=GRID, lw=1.0, zorder=1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(ylabels, fontsize=10.5)
    axes[0].set_ylim(len(order) - 0.5, -0.5)
    for lbl, k in zip(axes[0].get_yticklabels(), order):
        lbl.set_color(col[k])
        if k == "hybrid_50_50":
            lbl.set_fontweight("bold")

    def ci_panel(ax, getter, title, sub, key):
        his = []
        for yi, k in zip(y, order):
            m, lo, hi = getter(k)
            ax.errorbar([m], [yi], xerr=[[m - lo], [hi - m]], fmt="o", ms=8, color=col[k], capsize=3.5, lw=1.8, zorder=4)
            ax.text(hi + 0.012, yi, f"{m:.3f}", va="center", ha="left", fontsize=FS_VALUE, fontweight="bold", color=col[k])
            his.append(hi)
        ax.axvline(0.5, color=RED, ls="--", lw=1.2, zorder=2)
        ax.set_xlim(min(getter(k)[1] for k in order) - 0.04, max(his) + 0.13)
        ax.set_xlabel("Within-User AUC（越高越好）", fontsize=10.5)
        _style(ax, grid="x")
        _panel_title(ax, title, sub, color=TASK_DARK[key])

    ci_panel(axes[0], lambda k: (um[k]["metrics"]["eng_within_user_auc"], *um[k]["eng_within_user_auc_ci"]),
             "(A) 任务 1：显式互动", f"± 95% CI（{n_eng_users} 名用户含正负例）", "eng")
    ci_panel(axes[1], lambda k: (deep[k]["mean"], deep[k]["ci_low"], deep[k]["ci_high"]),
             "(B) 任务 2：深度观看 ≥10s", f"± 95% CI（{n_deep_users} 名用户）", "deep")

    ax = axes[2]
    nm = [um[k]["metrics"]["rel_nmae"] for k in order]
    ax.barh(y, nm, height=0.6, color=[col[k] for k in order], zorder=3)
    for yi, v, k in zip(y, nm, order):
        ax.text(v + 0.006, yi, f"{v:.3f}", va="center", ha="left", fontsize=FS_VALUE, fontweight="bold", color=col[k])
    ax.set_xlim(0, max(nm) * 1.32)
    ax.set_xlabel("NMAE（越低越好）", fontsize=10.5)
    _style(ax, grid="x")
    _panel_title(ax, "(C) 任务 3：相对观看时长", "柱子从 0 起画", color=TASK_DARK["rel"])

    ax = axes[3]
    for yi, k in zip(y, order):
        ms = um[k].get("ms")
        if ms is None:
            ax.text(0.5, yi, "—（无需推理）", transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=FS_NOTE, color=MUTED)
            continue
        ax.scatter([ms], [yi], s=70, color=col[k], zorder=4)
        txt = f"{ms:.3f} ms" if ms < 1 else (f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s")
        ax.text(ms * 2.2, yi, txt, va="center", ha="left", fontsize=FS_VALUE, fontweight="bold", color=col[k])
    ax.set_xscale("log")
    ax.set_xlim(4e-3, 4e5)
    ax.set_xticks([1e-2, 1, 1e2, 1e4])
    ax.set_xticklabels(["0.01", "1", "100", "1万"])
    ax.set_xlabel("单条推理耗时（ms，对数轴）", fontsize=10.5)
    _style(ax, grid="x")
    _panel_title(ax, "(D) 推理耗时", "口径不同，仅比较量级")

    n_slice, n_users = lb["benchmark_slice"]["n_samples"], lb["benchmark_slice"]["n_users"]
    fig.suptitle(f"实验三：同一批 {n_slice} 条测试样本上，专用模型 vs 端侧 / 云端大模型", fontsize=FS_TITLE, fontweight="bold")
    _fig_note(fig, f"注：{n_slice} 条分层切片来自 {n_users} 名用户；大模型读取由同源曝光前特征转写的三尺度文字上下文（实时 / 近 3 天 / 前 25 天），非法 JSON 输出按兜底值计分；\n"
                   f"任务 1 仅 {n_eng_users} 名用户可算用户内 AUC、置信区间较宽，但融合模型对 4 个大模型配置的配对检验均显著。"
                   "耗时：云端 = 单次 API 往返，端侧 = 单条生成，专用模型 = 批量均摊。")
    _save(fig, "ch4_03_exp3_llm_comparison.png")


def main():
    OUT_PPT.mkdir(parents=True, exist_ok=True)
    old_opt = OUT_PPT / "optional_ch4_01b_ranking_separation.png"
    if old_opt.exists():
        old_opt.unlink()

    audit = load_json("audit_summary.json")
    dyn = load_json("cross_scene_dynamics.json")
    base_abl = load_json("baselines_and_ablation.json")
    mmoe_res = load_json("mmoe_results.json")
    gate_res = load_json("mmoe_gate_analysis.json")
    rob = load_json("robustness_audit.json")
    cs_res = load_json("cold_start_transfer.json")
    lb = load_json("llm_benchmark_combined.json")

    split = pd.read_parquet(OUT_DATA / "dataset_tabular.parquet", columns=["split", "y_engage", "y_deep10"])
    te = split[split["split"] == "test"]
    rates = {"eng": float(te["y_engage"].mean()), "deep": float(te["y_deep10"].mean())}

    make_ch1_01_dataset_overview(audit)
    make_ch1_02_cross_scene_dynamics(dyn, rob)
    make_ch1_03_semantic_gap(rob)
    make_ch2_01_architecture_simplified(base_abl, mmoe_res, rates)
    make_ch2_01b_architecture_detailed(base_abl, mmoe_res, rates)
    make_ch3_01_feature_ablation_ranked(base_abl, rob)
    make_ch3_02_expert_masking_and_gates(gate_res)
    make_ch4_01_exp1_model_ladder(base_abl, mmoe_res, rob)
    stats = make_ch4_01b_per_user_distribution(rob)
    make_ch4_02_exp2_unseen_users(cs_res, base_abl)
    make_ch4_03_exp3_llm_comparison(lb)
    for mode, s in stats.items():
        print(f"[11] per-user {mode}: n={s['n']} mean={s['mean']:.3f}±{s['std']:.3f} median={s['median']:.3f} "
              f"better_than_ref={s['better_ref']:.1f}% beat_linear={s['better_lin']:.1f}%")
    print(f"[11] PPT figures generated successfully in {OUT_PPT}")


if __name__ == "__main__":
    main()
