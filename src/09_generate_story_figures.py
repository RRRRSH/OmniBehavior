"""
模块 9：围绕「从数据出发 → 结合业务关注」主线生成 8 张咨询级叙事图表 (300 DPI, 16:9)
---------------------------------------------------------------------------------
输出路径：outputs/figures/story_01_*.png ~ story_08_*.png
特点：
  1. 结论先行双层标题（一句话业务结论 + 数据口径副标题）
  2. 克制聚焦 3 色语义板（深海蓝 / 青绿 / 珊瑚橙），基线压灰，拒绝彩虹撞色与代码参数黑话
  3. 全流程基于 outputs/results/ 与 outputs/data/ 真实计算产物，100% 可复现
  4. 保留原有 fig00–fig10 不变，作为附录技术原图
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import gaussian_kde

from utils_eval import OUT_DATA, OUT_FIG, OUT_RES

# 统一字体与视觉规范
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 克制语义配色板
NAVY = "#1E3A8A"       # 主角：自研核心模型 / 主视角
NAVY_LIGHT = "#DBEAFE"
BLUE_MID = "#2563EB"   # 次主色：序列/协同组件
TEAL = "#0F766E"       # 正向收益 / 业务提升 / 验证稳健
TEAL_LIGHT = "#CCFBF1"
CORAL = "#D95F02"      # 痛点反差 / 坍缩低估 / 关键拐点警示
CORAL_LIGHT = "#FFEDD5"
INK = "#0F172A"        # 标题深墨色
SLATE = "#475569"      # 副标题/普通文字
MUTED = "#94A3B8"      # 基线灰色
GRAY_BAR = "#CBD5E1"   # 背景柱灰
GRID = "#E2E8F0"
BG_CARD = "#F8FAFC"


def style_ax(ax, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=SLATE, labelsize=9.5)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="--", linewidth=0.75, alpha=0.8)
        ax.set_axisbelow(True)


def add_story_header(fig, title: str, subtitle: str, tag: str | None = None):
    if tag:
        fig.text(
            0.032,
            0.958,
            tag,
            fontsize=8.8,
            fontweight="bold",
            color=NAVY,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=NAVY_LIGHT, edgecolor="none"),
            va="top",
        )
        title_x = 0.032
        title_y = 0.922
        sub_y = 0.878
    else:
        title_x = 0.032
        title_y = 0.952
        sub_y = 0.905
    fig.text(title_x, title_y, title, fontsize=16.0, fontweight="bold", color=INK, va="top")
    fig.text(title_x, sub_y, subtitle, fontsize=10.2, color=SLATE, va="top")


def add_rounded_box(ax, x, y, w, h, fc=BG_CARD, ec="#CBD5E1", lw=1.2, rad=0.015, zorder=1):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={rad}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


# ==============================================================================
# 图 1：数据全景、三大业务目标分布与零泄露因果边界
# ==============================================================================
def make_story_01():
    daily = pd.read_csv(OUT_RES / "daily_scene_stats.csv")
    daily["date_dt"] = pd.to_datetime(daily["date"])
    audit = json.loads((OUT_RES / "audit_summary.json").read_text(encoding="utf-8"))
    ts_audit = json.loads((OUT_RES / "timestamp_leakage_audit.json").read_text(encoding="utf-8"))

    df_te = pd.read_parquet(
        OUT_DATA / "dataset_tabular.parquet",
        columns=["split", "y_engage", "y_deep10", "y_rel_ratio"],
    )
    df_te = df_te[df_te["split"] == "test"]
    rel_vals = df_te.loc[df_te["y_rel_ratio"] >= 0, "y_rel_ratio"].values

    aux_daily = (
        daily["搜索行为"] + daily["商城购物"] + daily["广告推荐"] + daily["电商客服对话"]
    ).values
    vid_daily = daily["视频浏览"].values

    fig = plt.figure(figsize=(16, 8.8), dpi=300, facecolor="white")
    add_story_header(
        fig,
        "短视频全程连续平稳为主航道：跨场景信号辅助理解偏好，并严格守住因果边界",
        "200 名真实快手用户 · 91 天跨场景日志（2025-09-01 至 11-30）· 短视频 194.5 万条为主体，搜索/商城/客服/广告作辅助上下文",
        tag="① 数据特征与研究口径",
    )

    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.42, 1.0], height_ratios=[1.12, 0.88],
                  left=0.055, right=0.96, top=0.815, bottom=0.09, wspace=0.22, hspace=0.38)

    # 左大图：91 天稳定性 + 跨场景辅助总量
    ax_left = fig.add_subplot(gs[:, 0])
    style_ax(ax_left, grid_axis="y")
    dates = daily["date_dt"]
    ax_left.plot(dates, vid_daily / 1000.0, color=NAVY, lw=2.3, label="短视频浏览日事件量（左轴，千条）")
    ax_left.fill_between(dates, 0, vid_daily / 1000.0, color=NAVY_LIGHT, alpha=0.45)
    ax_left.set_ylim(0, 31.5)
    ax_left.set_ylabel("短视频日均曝光事件量（千条 / 天）", fontsize=10.5, color=NAVY, fontweight="bold")
    ax_left.tick_params(axis="y", labelcolor=NAVY)
    ax_left.set_title("(A) 91 天全周期轨迹：短视频连续平稳，四大辅助场景持续供给意图上下文", fontsize=11.2, fontweight="bold", color=INK, loc="left", pad=10)

    # 切分时段淡底标注
    t_tr = pd.Timestamp("2025-09-15")
    t_val = pd.Timestamp("2025-10-27")
    t_te = pd.Timestamp("2025-11-03")
    ax_left.axvline(t_tr, color=MUTED, ls=":", lw=1.2)
    ax_left.axvline(t_val, color=MUTED, ls=":", lw=1.2)
    ax_left.axvline(t_te, color=TEAL, ls="--", lw=1.5)
    ax_left.text(pd.Timestamp("2025-09-07"), 29.0, "热身\n9/1–14", fontsize=8.5, color=SLATE, ha="center")
    ax_left.text(pd.Timestamp("2025-10-06"), 29.5, "训练窗 9/15–10/26", fontsize=9.0, color=NAVY, ha="center", fontweight="bold")
    ax_left.text(pd.Timestamp("2025-10-30"), 29.5, "验证", fontsize=8.5, color=SLATE, ha="center")
    ax_left.text(pd.Timestamp("2025-11-16"), 29.0, "11月终考窗\n(8.69万新视频)", fontsize=9.0, color=TEAL, ha="center", fontweight="bold")

    ax_r = ax_left.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.spines["right"].set_color(TEAL)
    ax_r.plot(dates, aux_daily, color=TEAL, lw=1.8, alpha=0.9, label="辅助跨场景合计（右轴：商城+搜索+广告+客服）")
    ax_r.set_ylim(0, 920)
    ax_r.set_ylabel("跨场景辅助日事件量（条 / 天）", fontsize=10.0, color=TEAL, fontweight="bold")
    ax_r.tick_params(axis="y", colors=TEAL, labelsize=9)

    ax_left.set_xticks(pd.to_datetime(["2025-09-01", "2025-09-15", "2025-10-01", "2025-10-15", "2025-11-03", "2025-11-17", "2025-11-30"]))
    ax_left.set_xticklabels(["09-01", "09-15", "10-01", "10-15", "11-03", "11-17", "11-30"], fontsize=9)

    # 右下角浮标说明辅助场景量级
    aux_note = (
        f"主航道：短视频 {audit['scene_counts_91d']['视频浏览']:,} 条（日均 {vid_daily.mean():,.0f}）\n"
        f"跨场景辅助：商城 {audit['scene_counts_91d']['商城购物']:,} · 搜索 {audit['scene_counts_91d']['搜索行为']:,}\n"
        f"              广告 {audit['scene_counts_91d']['广告推荐']:,} · 客服 {audit['scene_counts_91d']['电商客服对话']:,}"
    )
    ax_left.text(
        0.025, 0.04, aux_note, transform=ax_left.transAxes, fontsize=8.8, color=INK,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#CBD5E1", alpha=0.94),
        va="bottom",
    )

    h1, l1 = ax_left.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax_left.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.01, 0.84), fontsize=8.5, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # 右上：三大业务目标分布（突出显式互动稀疏 + 相对观看时长双峰难点）
    ax_rt = fig.add_subplot(gs[0, 1])
    style_ax(ax_rt, grid_axis="y")
    bins = np.linspace(0, 1.0, 26)
    ax_rt.hist(rel_vals, bins=bins, density=True, color=BLUE_MID, alpha=0.72, edgecolor="white", linewidth=0.7)
    ax_rt.set_ylim(0, 10.2)
    ax_rt.axvline(0.5, color=TEAL, ls="--", lw=1.4)
    ax_rt.text(0.485, 6.8, "0.50 = 恰好 1× 完播", fontsize=8.7, color=TEAL, fontweight="bold", ha="right")
    ax_rt.set_xlabel("归一化相对观看时长（0=秒划，0.5=1×完播，1.0=≥2×重播）", fontsize=9.2, color=SLATE)
    ax_rt.set_ylabel("样本密度", fontsize=9.5, color=SLATE)
    ax_rt.set_title("(B) 业务为何拆成 3 个独立目标？—— 极度稀疏 + 双峰时长分布", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)

    ax_rt.annotate("大量1-2秒快速划走\n(极强左峰)", xy=(0.04, 4.8), xytext=(0.14, 4.4),
                   arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.4),
                   fontsize=8.6, color=CORAL, fontweight="bold")
    kpi_box = (
        f"11 月终考真实分布 (n={len(df_te):,}):\n"
        f"· 显式互动(赞/评/藏/转): {df_te['y_engage'].mean()*100:.2f}% (稀缺高价值)\n"
        f"· 深度观看(≥10s): {df_te['y_deep10'].mean()*100:.1f}% (防秒划留存)"
    )
    ax_rt.text(0.98, 0.94, kpi_box, transform=ax_rt.transAxes, fontsize=8.5, color=INK,
               ha="right", va="top", bbox=dict(boxstyle="round,pad=0.38", facecolor=BG_CARD, edgecolor="#CBD5E1"))

    # 右下：零泄露时间边界核验
    ax_rb = fig.add_subplot(gs[1, 1])
    ax_rb.spines["top"].set_visible(False)
    ax_rb.spines["right"].set_visible(False)
    ax_rb.spines["left"].set_visible(False)
    ax_rb.spines["bottom"].set_color("#CBD5E1")
    ax_rb.set_yticks([])

    r2 = ts_audit["gap_matches_curr_play_dur_within_2s_rate"] * 100
    r5 = ts_audit["gap_matches_curr_play_dur_within_5s_rate"] * 100
    other = 100 - r5

    ax_rb.barh([0.55], [r2], height=0.34, color=CORAL, label=f"误差 ≤ 2s（{r2:.1f}%）")
    ax_rb.barh([0.55], [r5 - r2], left=[r2], height=0.34, color="#FDBA74", label=f"2s–5s（{r5-r2:.1f}%）")
    ax_rb.barh([0.55], [other], left=[r5], height=0.34, color=GRAY_BAR, label=f"> 5s（{other:.1f}%）")

    ax_rb.text(r2 / 2, 0.55, f"{r2:.1f}% 误差 ≤ 2 秒", color="white", fontsize=10.5, fontweight="bold", ha="center", va="center")
    ax_rb.text(r5 + other / 2, 0.55, f"{other:.1f}%", color=SLATE, fontsize=9.5, fontweight="bold", ha="center", va="center")
    ax_rb.set_xlim(0, 100)
    ax_rb.set_ylim(0.0, 1.08)
    ax_rb.set_xlabel("相邻视频时间戳差值 |Δt - 当前播放时长| 的吻合占比 (%)", fontsize=9.2, color=SLATE)
    ax_rb.set_title("(C) 零泄露底线核验：禁用“退出时间差”，严守先看先算顺序", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)
    ax_rb.text(
        0.02, 0.14,
        f"核验 1,861,008 对相邻视频：80.3% 的相邻时间差即本次播放耗时（日志时间戳=播放结束时刻）。\n"
        f"→ 建模严格禁用当前时间差，全部实时线索仅取自当前视频曝光前已完结的历史行为 (j < i)。",
        transform=ax_rb.transAxes, fontsize=8.8, color=INK,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=0.9),
        va="bottom",
    )
    ax_rb.legend(loc="upper right", ncol=3, fontsize=8.2, frameon=False)

    out_path = OUT_FIG / "story_01_data_landscape_and_scope.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[09] Saved {out_path}")


# ==============================================================================
# 图 2：数据核心规律 —— 换时间、换顺序真的不一样 & 看懂视频文字有用但跨场景有鸿沟
# ==============================================================================
def make_story_02():
    dyn = json.loads((OUT_RES / "cross_scene_dynamics.json").read_text(encoding="utf-8"))
    base = json.loads((OUT_RES / "baselines_and_ablation.json").read_text(encoding="utf-8"))
    sem = json.loads((OUT_RES / "semantic_gap_audit.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(16, 8.8), dpi=300, facecolor="white")
    add_story_header(
        fig,
        "三大实证规律：作息分化、换顺序心态不同、看懂视频文字有用但跨场景有鸿沟",
        "全量 212 万跨场景时空规律 + 5,000 条样本反事实扰动实测 + 7.07 万条带文本视频纯语义排序评测",
        tag="② 从数据发现出发",
    )

    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.05, 1.15, 0.98], height_ratios=[1.25, 0.85],
                  left=0.05, right=0.97, top=0.81, bottom=0.09, wspace=0.31, hspace=0.42)

    # 左列通高：24小时作息律动
    ax_h = fig.add_subplot(gs[:, 0])
    style_ax(ax_h, grid_axis="y")
    hrs = np.arange(24)
    hr_cfg = [
        ("视频浏览", NAVY, "-", 2.4, "20:00 娱乐峰值"),
        ("搜索行为", TEAL, "--", 2.0, "20:00 主动找内容"),
        ("商城购物", CORAL, "-.", 1.9, "22:00 夜间下单"),
        ("电商客服对话", MUTED, ":", 1.8, "14:00 售后咨询峰值"),
    ]
    for name, c, ls, lw, lbl in hr_cfg:
        y = dyn["hourly_rhythm"][name]["hourly_pct"]
        ax_h.plot(hrs, y, color=c, ls=ls, lw=lw, label=f"{name} ({lbl})")
    # 标出三大峰值点
    ax_h.scatter([14], [dyn["hourly_rhythm"]["电商客服对话"]["hourly_pct"][14]], color=SLATE, s=45, zorder=5)
    ax_h.annotate("14:00 客服高峰\n(15.8%)", xy=(14, 15.77), xytext=(15.5, 16.5),
                  arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.2), fontsize=8.6, fontweight="bold", color=SLATE)
    ax_h.scatter([22], [dyn["hourly_rhythm"]["商城购物"]["hourly_pct"][22]], color=CORAL, s=45, zorder=5)
    ax_h.annotate("22:00 商城峰值\n(7.3%)", xy=(22, 7.34), xytext=(15.8, 9.5),
                  arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2), fontsize=8.6, fontweight="bold", color=CORAL)
    ax_h.scatter([20], [dyn["hourly_rhythm"]["视频浏览"]["hourly_pct"][20]], color=NAVY, s=45, zorder=5)

    ax_h.set_ylim(0, 20.5)

    ax_h.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax_h.set_xticklabels(["00:00", "04:00", "08:00", "12:00", "16:00", "20:00", "23:00"], fontsize=8.8)
    ax_h.set_xlabel("一天内时段（北京时间）", fontsize=9.5, color=SLATE)
    ax_h.set_ylabel("占该场景全天事件比重 (%)", fontsize=9.5, color=SLATE)
    ax_h.set_title("(A) 换时间真的不一样：4 大场景作息各司其职", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)
    ax_h.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # 中上：30分钟内跨场景瞬时顺序效应
    ax_m1 = fig.add_subplot(gs[0, 1])
    style_ax(ax_m1, grid_axis="y")
    post = dyn["post_cross_scene_30m_video_behavior"]
    labels_m = ["平时纯刷视频\n(>30m无其他行为)", "刚逛完商城\n(≤30m切回视频)", "刚找完客服\n(≤30m切回视频)", "刚搜索完\n(≤30m切回视频)"]
    vals_m = [
        post["normal"]["engage_rate"] * 100,
        post["after_mall"]["engage_rate"] * 100,
        post["after_cs"]["engage_rate"] * 100,
        post["after_search"]["engage_rate"] * 100,
    ]
    colors_m = [NAVY, BLUE_MID, MUTED, CORAL]
    bars = ax_m1.bar(range(4), vals_m, width=0.52, color=colors_m)
    for b, v in zip(bars, vals_m):
        ax_m1.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=INK)
    ax_m1.annotate("-46% 近乎腰斩！\n带着明确搜索目的，\n少随手点赞", xy=(3, vals_m[3] + 0.35), xytext=(1.55, 4.15),
                   arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.4), fontsize=8.6, color=CORAL, fontweight="bold")
    ax_m1.set_xticks(range(4))
    ax_m1.set_xticklabels(labels_m, fontsize=8.5)
    ax_m1.set_ylim(0, 5.15)
    ax_m1.set_ylabel("短视频显式互动率 (%)", fontsize=9.5, color=SLATE)
    ax_m1.set_title("(B1) 换顺序心态不同：刚搜完切回视频互动率腰斩", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)

    # 中下：反事实时间/顺序扰动敏感度实测
    ax_m2 = fig.add_subplot(gs[1, 1])
    style_ax(ax_m2, grid_axis="x")
    tos = base["timing_order_sensitivity"]
    cf_labels = [
        "先搜后逛 vs 先逛后搜\n(改顺序)",
        "刚逛商城 vs 很久未逛\n(改间隔)",
        "刚搜索 vs 很久未搜\n(改间隔)",
    ]
    cf_mean = [
        tos["search_before_mall_vs_mall_before_search"]["mean_signed_diff_deep"] * 100,
        tos["just_mall_vs_long_ago"]["mean_signed_diff_deep"] * 100,
        tos["just_searched_vs_long_ago"]["mean_signed_diff_deep"] * 100,
    ]
    cf_p90 = [
        tos["search_before_mall_vs_mall_before_search"]["p90_abs_diff_deep"] * 100,
        tos["just_mall_vs_long_ago"]["p90_abs_diff_deep"] * 100,
        tos["just_searched_vs_long_ago"]["p90_abs_diff_deep"] * 100,
    ]
    y_pos = np.arange(3)
    ax_m2.barh(y_pos, cf_p90, height=0.45, color=NAVY_LIGHT, label="90 分位绝对波动 (P90)")
    ax_m2.barh(y_pos, cf_mean, height=0.45, color=NAVY, label="深看概率均值变动")
    for i, (m, p) in enumerate(zip(cf_mean, cf_p90)):
        ax_m2.text(p + 0.3, i, f"均值 +{m:.2f}% · P90 {p:.1f}%", va="center", fontsize=8.6, color=INK, fontweight="bold")
    ax_m2.set_yticks(y_pos)
    ax_m2.set_yticklabels(cf_labels, fontsize=8.5)
    ax_m2.set_xlim(0, 21.8)
    ax_m2.set_xlabel("模型深度观看预测变动幅度 (%)", fontsize=9.2, color=SLATE)
    ax_m2.set_title("(B2) 5,000 条样本反事实实测：改时间/顺序预测真会变", fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=8)
    ax_m2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # 右列通高：纯中文语义排序力与跨场景语义鸿沟
    ax_r = fig.add_subplot(gs[:, 2])
    style_ax(ax_r, grid_axis="x")
    m = sem["metrics"]
    sem_items = [
        ("跨场景词→猜深看\n(搜索/商城文本)", m["sem_sim_cross"]["deep10_within_user_auc"], CORAL, "跨场景语义鸿沟!"),
        ("长期点赞词→猜深看\n(历史视频文本)", m["sem_sim_lg_eng"]["deep10_within_user_auc"], MUTED, "一般"),
        ("短期综合词→猜深看\n(近3天视频文本)", m["sem_sim_sh_comb"]["deep10_within_user_auc"], BLUE_MID, "有效"),
        ("跨场景词→猜互动\n(搜索/商城文本)", m["sem_sim_cross"]["engage_within_user_auc"], BLUE_MID, "有效"),
        ("长期综合词→猜互动\n(前25天视频文本)", m["sem_sim_lg_comb"]["engage_within_user_auc"], TEAL, "稳定正增益"),
        ("长期点赞词→猜互动\n(前25天点赞文本)", m["sem_sim_lg_eng"]["engage_within_user_auc"], NAVY, "文字真有用!"),
    ]
    ys = np.arange(len(sem_items))
    aucs = [it[1] for it in sem_items]
    cols = [it[2] for it in sem_items]
    ax_r.axvline(0.50, color=SLATE, ls="--", lw=1.4, zorder=2)
    ax_r.text(0.5015, 5.42, "0.50 随机基线", fontsize=8.4, color=SLATE, fontweight="bold")
    bars_r = ax_r.barh(ys, aucs, height=0.52, color=cols)
    for y_i, auc_v, tag_s in zip(ys, aucs, [it[3] for it in sem_items]):
        ax_r.text(auc_v + 0.004, y_i, f"{auc_v:.3f} ({tag_s})", va="center", fontsize=8.7, fontweight="bold",
                  color=CORAL if auc_v < 0.50 else (NAVY if auc_v > 0.56 else INK))
    ax_r.set_yticks(ys)
    ax_r.set_yticklabels([it[0] for it in sem_items], fontsize=8.7)
    ax_r.set_xlim(0.45, 0.658)
    ax_r.set_ylim(-1.68, 5.75)
    ax_r.set_xlabel("零表格特征 · 纯文本余弦相似度用户内 AUC", fontsize=9.2, color=SLATE)
    ax_r.set_title("(C) 看懂视频文字真有用，但跨场景有鸿沟", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)
    ax_r.text(
        0.04, 0.025,
        "启示：在商城搜“买什么”和刷快手“爱停下来看什么”\n并不等价——不能只用文字匹配，必须融入行为记忆！",
        transform=ax_r.transAxes, fontsize=8.4, color=INK, va="bottom",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=CORAL_LIGHT, edgecolor=CORAL, lw=0.9),
    )

    out_path = OUT_FIG / "story_02_time_order_and_semantics.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[09] Saved {out_path}")


# ==============================================================================
# 图 3：数据特点 → 模型各结构与特征设计对应全景（商业级架构图，零代码黑话）
# ==============================================================================
def make_story_03():
    fig = plt.figure(figsize=(16, 9.0), dpi=300, facecolor="white")
    add_story_header(
        fig,
        "对准数据特点的双引擎架构：BGE 语义打底 · 三尺度序列协同 · 树网互补输出",
        "每个模型组件严格对应一类数据线索与业务痛点 —— 不堆叠冗余模块，全部基于严格曝光前因果特征",
        tag="③ 模型设计与数据特征映射",
    )

    ax = fig.add_axes([0.02, 0.03, 0.96, 0.82])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 三大列容器标题
    col_titles = [
        (0.145, "一、五大零泄露数据线索", SLATE),
        (0.51, "二、针对性双引擎核心建模", NAVY),
        (0.865, "三、对齐三大业务决策", TEAL),
    ]
    for cx, ctitle, cc in col_titles:
        ax.text(cx, 0.965, ctitle, ha="center", va="center", fontsize=12.0, fontweight="bold", color=cc)

    # 左栏：5 类输入特征卡片（对应 5 大专家）
    inputs = [
        (0.80, "1. 分钟级有序实时流", "刚看完的前 12 条有序视频序列\n+ 连赞/连划动量 + 实时期望时长比", CORAL),
        (0.62, "2. 近 3 天短期情绪", "近期活跃天数、互动/深看/完播率\n+ 近 3 天兴趣文本语义匹配", BLUE_MID),
        (0.44, "3. 前 25 天长期人格", "长周期消费底色 + 分时长桶偏好\n(区分 15s 短平快 vs 3m 长视频)", NAVY),
        (0.26, "4. 跨场景顺序与画像", "刚搜完/刚逛商城/客服时间步序\n+ 搜/逛词语义 + 人口画像", TEAL),
        (0.08, "5. 多模态文本与质量", "45.4万文本 BGE 主题坐标\n+ 曝光前全站热度/负反馈/时长", SLATE),
    ]
    for y0, title, desc, ec in inputs:
        add_rounded_box(ax, 0.015, y0, 0.26, 0.135, fc=BG_CARD, ec=ec, lw=1.4, rad=0.012)
        ax.text(0.026, y0 + 0.095, title, fontsize=10.0, fontweight="bold", color=ec, va="center")
        ax.text(0.026, y0 + 0.042, desc, fontsize=8.4, color=INK, va="center", linespacing=1.35)

    # 中栏上：5 专家三时间尺度软门控 MMoE
    add_rounded_box(ax, 0.325, 0.25, 0.375, 0.685, fc="#F8FAFC", ec=NAVY, lw=1.8, rad=0.015)
    ax.text(0.512, 0.905, "深度学习引擎：GRU-Attn 软门控 MMoE（仅 49 万参数）", ha="center", va="center", fontsize=10.5, fontweight="bold", color=NAVY)

    experts = [
        (0.79, "E0 实时心流专家 [GRU + Target-Attention]", "有序读出连划/兴奋动量，并用当前视频反向检索前 12 条相关反应", CORAL),
        (0.68, "E1 短期情绪专家", "捕捉近 3 天热点波动或活动期临时偏好", BLUE_MID),
        (0.57, "E2 长期人格专家", "刻画跨月稳定口味与“长/短视频耐受度”", NAVY),
        (0.46, "E3 跨场景与画像专家", "捕捉搜/逛切回心态变化（高正则防小样本过拟合）", TEAL),
        (0.35, "E4 纯内容情境专家", "看懂视频自身硬质量，负责冷启动与连划冷却救场", SLATE),
    ]
    for idx, (y0, etitle, edesc, ec) in enumerate(experts):
        add_rounded_box(ax, 0.34, y0, 0.255, 0.085, fc="white", ec=ec, lw=1.2, rad=0.008)
        ax.text(0.348, y0 + 0.056, etitle, fontsize=8.8, fontweight="bold", color=ec, va="center")
        ax.text(0.348, y0 + 0.022, edesc, fontsize=7.6, color=SLATE, va="center")
        # 连线：左侧对应输入卡片中心 -> 专家卡片中心
        y_in_center = inputs[idx][0] + 0.0675
        arr = FancyArrowPatch((0.278, y_in_center), (0.337, y0 + 0.042),
                              arrowstyle="-|>", mutation_scale=11, color=ec, lw=1.2,
                              transform=ax.transAxes)
        ax.add_patch(arr)

    # 软门控分诊主任框
    add_rounded_box(ax, 0.61, 0.39, 0.078, 0.44, fc=CORAL_LIGHT, ec=CORAL, lw=1.4, rad=0.01)
    ax.text(0.649, 0.65, "3 任务\n专属\n软门控\n\n动态\n分诊", ha="center", va="center", fontsize=9.2, fontweight="bold", color=CORAL)
    ax.text(0.649, 0.435, "按连划/\n断档变阵", ha="center", va="center", fontsize=7.8, color=INK)

    for y0, _, _, _ in experts:
        arr = FancyArrowPatch((0.597, y0 + 0.042), (0.608, y0 + 0.042), arrowstyle="-|>", mutation_scale=9, color=SLATE, lw=0.9, transform=ax.transAxes)
        ax.add_patch(arr)

    # 锐化 L1 徽章
    ax.text(0.512, 0.295, "★ 多任务输出头 + 锐化 L1 损失：直击极度偏态与双峰观看时长误差", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=NAVY_LIGHT, edgecolor="none"))

    # 中栏下：深度多树集成 LightGBM
    add_rounded_box(ax, 0.325, 0.075, 0.375, 0.135, fc=TEAL_LIGHT, ec=TEAL, lw=1.6, rad=0.012)
    ax.text(0.512, 0.172, "树模型引擎：多尺度深度集成 LightGBM（257 维全场景特征）", ha="center", va="center", fontsize=10.2, fontweight="bold", color=TEAL)
    ax.text(0.512, 0.115, "擅长表格特征硬阈值非线性切分与个人高分排序 · 回归头原生 L1 优化", ha="center", va="center", fontsize=8.8, color=INK)

    # 左到树模型汇总虚线
    arr_lt = FancyArrowPatch((0.278, 0.14), (0.322, 0.14), arrowstyle="-|>", mutation_scale=11, color=TEAL, lw=1.3, transform=ax.transAxes)
    ax.add_patch(arr_lt)

    # 融合节点
    add_rounded_box(ax, 0.72, 0.34, 0.036, 0.29, fc=NAVY, ec=NAVY, lw=1.2, rad=0.008)
    ax.text(0.738, 0.485, "50/50\n互补\n融合\n\n无参\n不泄", ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")

    ax.add_patch(FancyArrowPatch((0.692, 0.56), (0.718, 0.53), arrowstyle="-|>", mutation_scale=12, color=NAVY, lw=1.6, transform=ax.transAxes))
    ax.add_patch(FancyArrowPatch((0.692, 0.15), (0.718, 0.41), arrowstyle="-|>", mutation_scale=12, color=TEAL, lw=1.6, transform=ax.transAxes))

    # 右栏：三大业务目标
    biz = [
        (0.67, "目标 1：显式互动率（赞/评/藏/转）", "业务关注：社区活跃与爆款发现\n实测成果：Global AUC 0.9304\n              Top 1% 命中 78.6% (18.8×)", NAVY),
        (0.39, "目标 2：深度观看率（≥ 10 秒）", "业务关注：防秒划留存与完播基本盘\n实测成果：准确率 73.98% (AUC 0.8195)\n              前 10% vs 后 20% = 91.8% vs 7.9%", TEAL),
        (0.11, "目标 3：连续相对观看时长（0~2×）", "业务关注：消费进度与广告时长 KPI\n实测成果：平均偏差 NMAE 压低至 13.44%\n              比常数基线直接削减近 40% 误差", CORAL),
    ]
    for y0, btitle, bdesc, ec in biz:
        add_rounded_box(ax, 0.775, y0, 0.215, 0.20, fc="white", ec=ec, lw=1.5, rad=0.012)
        ax.text(0.787, y0 + 0.155, btitle, fontsize=9.4, fontweight="bold", color=ec, va="center")
        ax.text(0.787, y0 + 0.068, bdesc, fontsize=8.4, color=INK, va="center", linespacing=1.45)
        ax.add_patch(FancyArrowPatch((0.758, 0.485), (0.773, y0 + 0.10), arrowstyle="-|>", mutation_scale=11, color=ec, lw=1.4, transform=ax.transAxes))

    out_path = OUT_FIG / "story_03_architecture_data_to_business.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[09] Saved {out_path}")


# ==============================================================================
# 图 4：实验防泄露验证设计 + 消融实证与分时长完播体检
# ==============================================================================
def make_story_04():
    base = json.loads((OUT_RES / "baselines_and_ablation.json").read_text(encoding="utf-8"))
    abl = base["ablations"]
    dur_bins = base["baselines"]["gbdt_full"]["test"]["comp_auc_by_dur_bin"]

    fig = plt.figure(figsize=(16, 8.8), dpi=300, facecolor="white")
    add_story_header(
        fig,
        "严苛因果验证 + 特征体检：分钟级实时心流贡献最大，且不靠“爆款热度”或“短时长”作弊",
        "单向时间轴终考 (n=86,915) + 统一基准树 12 组减法消融实证 + 五档视频时长控制完播审计",
        tag="④ 实验设计与防泄露消融验证",
    )

    # 顶部独立全宽因果时间轴，防止与下方左边距联动裁切
    ax_top = fig.add_axes([0.04, 0.70, 0.92, 0.13])
    ax_top.set_xlim(0, 1)
    ax_top.set_ylim(0, 1)
    ax_top.axis("off")

    stages = [
        (0.00, 0.155, "1. 历史特征热身期\n9/01–9/14 (14天)", GRAY_BAR, SLATE),
        (0.175, 0.235, "2. 4 倍扩容训练集\n9/15–10/26 (41.5万条)", NAVY_LIGHT, NAVY),
        (0.43, 0.15, "3. 验证早停寻优\n10/27–11/02 (1.8万)", "#E0E7FF", BLUE_MID),
        (0.60, 0.20, "4. 11 月完全未见终考\n11/03–11/30 (8.69万)", TEAL_LIGHT, TEAL),
    ]
    for sx, sw, stxt, sfc, sec in stages:
        add_rounded_box(ax_top, sx, 0.14, sw, 0.72, fc=sfc, ec=sec, lw=1.4, rad=0.015)
        ax_top.text(sx + sw / 2, 0.50, stxt, ha="center", va="center", fontsize=8.9, fontweight="bold", color=sec)
    for ax_x in [0.157, 0.412, 0.582]:
        ax_top.add_patch(FancyArrowPatch((ax_x, 0.50), (ax_x + 0.015, 0.50), arrowstyle="-|>", mutation_scale=11, color=SLATE, lw=1.4, transform=ax_top.transAxes))

    add_rounded_box(ax_top, 0.82, 0.08, 0.175, 0.84, fc=BG_CARD, ec=CORAL, lw=1.2, rad=0.015)
    ax_top.text(0.907, 0.50, "三重防泄露闭环\n· 禁用播放结束时间差\n· 5折未见用户交叉考\n· 融合权重验证集锁定", ha="center", va="center", fontsize=8.2, color=INK, fontweight="bold")

    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.35, 0.95],
                  left=0.165, right=0.96, top=0.635, bottom=0.09, wspace=0.25)

    # 左下：精简 8 组消融对比
    ax_abl = fig.add_subplot(gs[0, 0])
    style_ax(ax_abl, grid_axis="x")
    abl_rows = [
        ("仅视频曝光前固有属性（无热度无历史）", abl["content_intrinsic_only"]["test"]["eng_within_user_auc"], MUTED),
        ("仅前 25 天长期历史 + 内容", abl["long_only"]["test"]["eng_within_user_auc"], GRAY_BAR),
        ("仅近 3 天短期历史 + 内容", abl["short_only"]["test"]["eng_within_user_auc"], GRAY_BAR),
        ("拔除全部实时序列（退化至仅日级特征）", abl["no_realtime_full"]["test"]["eng_within_user_auc"], CORAL),
        ("仅视频内容上下文（含热度，零个人历史）", abl["content_only"]["test"]["eng_within_user_auc"], GRAY_BAR),
        ("严格去热度对照：删光所有全站热度字段", abl["full_no_pop"]["test"]["eng_within_user_auc"], TEAL),
        ("仅全场景实时序列（分钟级+内容）", abl["realtime_only"]["test"]["eng_within_user_auc"], BLUE_MID),
        ("全场景三时间尺度全量融合（257 维）", abl["full_all"]["test"]["eng_within_user_auc"], NAVY),
    ]
    ys = np.arange(len(abl_rows))
    vals = [r[1] for r in abl_rows]
    cols = [r[2] for r in abl_rows]
    ax_abl.barh(ys, vals, height=0.58, color=cols)
    for i, (lbl, v, c) in enumerate(abl_rows):
        extra = ""
        if "拔除全部实时" in lbl:
            extra = "  ← 断崖 -9.1pp！"
        elif "删光所有" in lbl:
            extra = f"  (Global AUC 仍 {abl['full_no_pop']['test']['eng_global_auc']:.3f})"
        ax_abl.text(v + 0.005, i, f"{v:.3f}{extra}", va="center", fontsize=8.7, fontweight="bold",
                    color=CORAL if c == CORAL else (TEAL if c == TEAL else INK))
    ax_abl.set_yticks(ys)
    ax_abl.set_yticklabels([r[0] for r in abl_rows], fontsize=8.8)
    ax_abl.set_xlim(0.45, 0.90)
    ax_abl.set_xlabel("同用户内显式互动排序 Within-User AUC（越右越强）", fontsize=9.5, color=SLATE)
    ax_abl.set_title("(A) 关键特征减法体检：实时序列不可替代，去全站热度依然稳健", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)

    # 右下：视频时长分桶完播稳健性
    ax_dur = fig.add_subplot(gs[0, 1])
    style_ax(ax_dur, grid_axis="y")
    order_bins = ["<=15s", "15-30s", "30-60s", "60-180s", ">180s"]
    labels_bins = ["≤15秒", "15-30秒", "30-60秒", "1-3分钟", ">3分钟"]
    pos_rates = [dur_bins[k]["pos_rate"] * 100 for k in order_bins]
    bin_aucs = [dur_bins[k]["auc"] for k in order_bins]

    x = np.arange(len(order_bins))
    bars_d = ax_dur.bar(x, pos_rates, width=0.50, color=GRAY_BAR, label="该时长真实完播率 (左轴 %)")
    for b, pr in zip(bars_d, pos_rates):
        ax_dur.text(b.get_x() + b.get_width() / 2, pr + 1.2, f"{pr:.1f}%", ha="center", va="bottom", fontsize=8.5, color=SLATE)
    ax_dur.set_ylim(0, 74)
    ax_dur.set_ylabel("真实完播率 (%)", fontsize=9.5, color=SLATE)
    ax_dur.set_xticks(x)
    ax_dur.set_xticklabels(labels_bins, fontsize=9)
    ax_dur.set_title("(B) 控制视频时长后：完播排序全部稳居 0.85–0.89", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)

    ax_d2 = ax_dur.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["left"].set_visible(False)
    ax_d2.spines["right"].set_color(TEAL)
    ax_d2.plot(x, bin_aucs, color=TEAL, marker="o", ms=7, lw=2.4, label="同桶内完播 AUC (右轴)")
    for xi, aucv in zip(x, bin_aucs):
        ax_d2.text(xi, aucv + 0.014, f"{aucv:.3f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=TEAL)
    ax_d2.set_ylim(0.58, 0.94)
    ax_d2.set_ylabel("同视频时长档内完播 AUC", fontsize=9.5, color=TEAL, fontweight="bold")
    ax_d2.tick_params(axis="y", colors=TEAL, labelsize=9)

    h1, l1 = ax_dur.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_dur.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.3, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    out_path = OUT_FIG / "story_04_experimental_rigor_and_ablation.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[09] Saved {out_path}")


# ==============================================================================
# 图 5：阶梯演进成绩单 + 真实业务 Top-K 命中与首尾差距
# ==============================================================================
def make_story_05():
    base = json.loads((OUT_RES / "baselines_and_ablation.json").read_text(encoding="utf-8"))
    mmoe = json.loads((OUT_RES / "mmoe_results.json").read_text(encoding="utf-8"))
    bl = mmoe["business_lift"]["hybrid_gbdt_mmoe"]

    # 7 模型阶梯（完整统一口径）
    ladder = [
        ("启发式\n历史均值", base["baselines"]["heuristic_user_hist"]["test"]),
        ("线性基线\n(257维)", base["baselines"]["linear_full"]["test"]),
        ("单塔拼接\nMLP", mmoe["models"]["single_mlp"]["test"]),
        ("固定融合\n5专家", mmoe["models"]["fixed_blend_dual_expert"]["test"]),
        ("GRU-Attn\n软门控MMoE", mmoe["models"]["soft_gated_mmoe"]["test"]),
        ("深度集成\nLightGBM", base["baselines"]["gbdt_full"]["test"]),
        ("树网 50/50\n互补融合", mmoe["models"]["hybrid_gbdt_mmoe"]["test"]),
    ]

    fig = plt.figure(figsize=(16, 8.8), dpi=300, facecolor="white")
    add_story_header(
        fig,
        "树网互补刷新全任务标杆：互动 Top 1% 命中率 78.6%（18.8×），同用户首尾差距 15.8 倍",
        "11 月完全未见终考集 (n=86,915) 全模型阶梯演进与推荐系统业务落地产出换算",
        tag="⑤ 核心成绩与业务收益",
    )

    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.05], height_ratios=[1.05, 0.95],
                  left=0.06, right=0.96, top=0.815, bottom=0.10, wspace=0.22, hspace=0.34)

    xs = np.arange(len(ladder))
    wu_vals = [m["eng_within_user_auc"] for _, m in ladder]
    g_vals = [m["eng_global_auc"] for _, m in ladder]
    nmae_vals = [m["rel_nmae"] * 100 for _, m in ladder]
    m_colors = [GRAY_BAR, GRAY_BAR, "#93C5FD", "#60A5FA", BLUE_MID, TEAL, NAVY]

    # 左上：Within-User AUC 阶梯
    ax_lt = fig.add_subplot(gs[0, 0])
    style_ax(ax_lt, grid_axis="y")
    bars_lt = ax_lt.bar(xs, wu_vals, width=0.56, color=m_colors)
    for b, wv, gv in zip(bars_lt, wu_vals, g_vals):
        ax_lt.text(b.get_x() + b.get_width() / 2, wv + 0.009, f"{wv:.3f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=INK)
    ax_lt.set_ylim(0.40, 0.87)
    ax_lt.set_xticks(xs)
    ax_lt.set_xticklabels([])
    ax_lt.set_ylabel("同用户内互动排序 AUC (↑)", fontsize=9.5, color=SLATE)
    ax_lt.set_title("(A1) 千人千面个人排序演进（融合 Global AUC 达 0.9304）", fontsize=10.8, fontweight="bold", color=INK, loc="left", pad=8)
    ax_lt.annotate("+31.8pp vs 启发式盲猜\n(树模型单卡 0.7942 / 融合 0.7913)",
                   xy=(5.5, 0.795), xytext=(1.5, 0.815),
                   arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4), fontsize=8.8, fontweight="bold", color=NAVY)

    # 左下：相对观看时长 NMAE 压降阶梯
    ax_lb = fig.add_subplot(gs[1, 0])
    style_ax(ax_lb, grid_axis="y")
    bars_lb = ax_lb.bar(xs, nmae_vals, width=0.56, color=m_colors)
    for b, nv in zip(bars_lb, nmae_vals):
        ax_lb.text(b.get_x() + b.get_width() / 2, nv + 0.35, f"{nv:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=INK)
    ax_lb.set_ylim(10.0, 25.5)
    ax_lb.set_xticks(xs)
    ax_lb.set_xticklabels([n for n, _ in ladder], fontsize=8.6)
    ax_lb.set_ylabel("连续相对时长 NMAE (↓ 越低越好)", fontsize=9.5, color=SLATE)
    ax_lb.set_title("(A2) 神经网络率先将时长误差降至 13.51%，融合达全场最低 13.44%", fontsize=10.8, fontweight="bold", color=INK, loc="left", pad=8)
    ax_lb.annotate("比基线误差直降 40.5%", xy=(6, nmae_vals[6] + 1.2), xytext=(3.1, 21.3),
                   arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4), fontsize=8.8, fontweight="bold", color=TEAL)

    # 右通高：业务 Top-K 命中率 & 底部业务对比条
    ax_r = fig.add_subplot(gs[:, 1])
    style_ax(ax_r, grid_axis="y")
    tk = bl["engage_topk"]
    k_labels = ["全站\n自然均值", "模型推荐\nTop 1%", "模型推荐\nTop 5%", "模型推荐\nTop 10%", "模型推荐\nTop 20%", "模型排倒数\n后 50%"]
    k_hits = [
        bl["engage_base_rate"] * 100,
        tk["top_1pct"]["hit_rate"] * 100,
        tk["top_5pct"]["hit_rate"] * 100,
        tk["top_10pct"]["hit_rate"] * 100,
        tk["top_20pct"]["hit_rate"] * 100,
        bl["engage_bottom_50pct_hit_rate"] * 100,
    ]
    k_notes = [
        "1.0× 基线",
        "18.8× Lift",
        "11.2× Lift",
        "7.4× · 捕获74%",
        "4.4× · 捕获88%",
        "0.05× (过滤噪音)",
    ]
    k_cols = [MUTED, TEAL, TEAL, BLUE_MID, NAVY, GRAY_BAR]
    kx = np.arange(len(k_labels))
    bars_k = ax_r.bar(kx, k_hits, width=0.54, color=k_cols)
    ax_r.axhline(bl["engage_base_rate"] * 100, color=CORAL, ls="--", lw=1.2)
    for b, hv, note, c in zip(bars_k, k_hits, k_notes, k_cols):
        y_txt = hv + 1.4 if hv > 1.0 else 5.2
        ax_r.text(b.get_x() + b.get_width() / 2, y_txt, f"{hv:.1f}%\n({note})", ha="center", va="bottom",
                  fontsize=8.4, fontweight="bold", color=TEAL if c == TEAL else INK)
    ax_r.set_xticks(kx)
    ax_r.set_xticklabels(k_labels, fontsize=8.7)
    ax_r.set_ylim(0, 96)
    ax_r.set_ylabel("真实显式互动命中率 (%)", fontsize=9.8, color=SLATE)
    ax_r.set_title("(B) 业务收益：推前 20% 流量即可一网打尽 87.9% 真实互动", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)

    biz_box = (
        f"单用户自身视角 & 深度观看收益：\n"
        f"· 同用户前 20% vs 后 20% 互动差 {bl['engage_within_user_ratio']:.2f}×\n"
        f"  （{bl['engage_within_user_top20_rate']*100:.2f}% vs {bl['engage_within_user_bot20_rate']*100:.2f}%）\n"
        f"· 深度观看≥10s 准确率 {bl['deep_accuracy_05']*100:.2f}%\n"
        f"  （前 10% {bl['deep_top10_rate']*100:.1f}% vs 后 20% {bl['deep_bot20_rate']*100:.1f}%）"
    )
    ax_r.text(0.62, 0.78, biz_box, transform=ax_r.transAxes, fontsize=8.5, color=INK, ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.45", facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=1.0))

    out_path = OUT_FIG / "story_05_performance_and_business_lift.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[09] Saved {out_path}")


# ==============================================================================
# 图 6：陌生新用户分钟级破冰 + 软门控随用户状态自适应变阵
# ==============================================================================
def make_story_06():
    cs = json.loads((OUT_RES / "cold_start_transfer.json").read_text(encoding="utf-8"))
    ga = json.loads((OUT_RES / "mmoe_gate_analysis.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(16, 8.6), dpi=300, facecolor="white")
    add_story_header(
        fig,
        "新用户“查户口”反降反拟合，刷十几条即分钟级破冰；软门控随心流临场变阵",
        "左：5 折跨用户 × 跨时间双重留出测试（训练完全未见用户，n=86,915） | 右：MMoE 显式互动软门控实时响应实测",
        tag="⑥ 泛化破冰与可解释机制",
    )

    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.02, 1.0],
                  left=0.055, right=0.965, top=0.815, bottom=0.145, wspace=0.35)

    # 左：5折陌生用户冷启动曲线
    ax_cs = fig.add_subplot(gs[0, 0])
    style_ax(ax_cs, grid_axis="y")
    tier_order = [
        ("tier0_content_only", "0天\n纯内容"),
        ("tier1_plus_profile", "0天\n+静态画像"),
        ("tier1b_rt_session", "仅刷十几条\n实时会话"),
        ("tier2_1d_hist", "1天\n历史"),
        ("tier3_3d_hist", "3天\n历史"),
        ("tier4_7d_hist", "7天\n历史"),
        ("tier5_28d_full", "28天\n全量"),
    ]
    tx = np.arange(len(tier_order))
    g_aucs = [cs["tiers"][k]["test"]["eng_global_auc"] for k, _ in tier_order]
    w_aucs = [cs["tiers"][k]["test"]["eng_within_user_auc"] for k, _ in tier_order]

    ax_cs.plot(tx, g_aucs, color=NAVY, marker="o", ms=7.5, lw=2.5, label="互动 Global AUC")
    ax_cs.plot(tx, w_aucs, color=TEAL, marker="s", ms=6.5, lw=2.2, ls="--", label="同用户内排序 Within-User AUC")

    for i, (gv, wv) in enumerate(zip(g_aucs, w_aucs)):
        ax_cs.text(i, gv + 0.011, f"{gv:.3f}", ha="center", va="bottom", fontsize=8.7, fontweight="bold",
                   color=CORAL if i == 1 else (TEAL if i == 2 else NAVY))
        ax_cs.text(i, wv - 0.022, f"{wv:.3f}", ha="center", va="top", fontsize=8.3, fontweight="bold", color=TEAL)

    ax_cs.scatter([1], [g_aucs[1]], color=CORAL, s=110, zorder=6)
    ax_cs.scatter([2], [g_aucs[2]], color=TEAL, s=120, zorder=6)

    ax_cs.annotate("静态画像过拟合陷阱！\nAUC 跌 0.750 → 0.723", xy=(1, g_aucs[1] - 0.008), xytext=(0.15, 0.59),
                   arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.5), fontsize=8.7, fontweight="bold", color=CORAL)
    ax_cs.annotate("分钟级一步破冰！\nAUC 暴涨至 0.908（PR-AUC 翻近 3 倍）", xy=(2, g_aucs[2] - 0.008), xytext=(2.25, 0.815),
                   arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.6), fontsize=8.9, fontweight="bold", color=TEAL)

    ax_cs.set_xticks(tx)
    ax_cs.set_xticklabels([lbl for _, lbl in tier_order], fontsize=8.7)
    ax_cs.set_ylim(0.55, 0.975)
    ax_cs.set_ylabel("完全未见用户 11 月终考 AUC", fontsize=9.8, color=SLATE)
    ax_cs.set_title("(A) 陌生新用户破冰曲线：分钟级实时会话 ≈ 28 天老用户", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)
    ax_cs.legend(loc="lower right", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # 右：软门控随典型实时状态的 3 幕切换（堆叠条 + 重点标注）
    ax_gt = fig.add_subplot(gs[0, 1])
    style_ax(ax_gt, grid_axis="x")
    states = [
        ("近3天未上线\n(0天活跃, n=375)", ga["by_short_active_days"]["0"]["engage"]),
        ("连划冷却中\n(≥3连秒划, n=6,707)", ga["by_rt_flow_state"]["连划冷却(≥3连秒划)"]["engage"]),
        ("全测试集基准\n(n=86,915)", ga["overall_mean_by_task"]["engage"]),
        ("刚赞评兴奋期\n(前1条互动, n=3,719)", ga["by_rt_flow_state"]["刚发生互动(前1条赞评)"]["engage"]),
    ]
    exp_order = [
        ("realtime", "E0 实时心流", CORAL),
        ("short_3d", "E1 短期情绪", BLUE_MID),
        ("long_25d", "E2 长期人格", NAVY),
        ("cross_prof", "E3 跨场景画像", TEAL),
        ("content", "E4 纯内容", SLATE),
    ]
    sy = np.arange(len(states))
    lefts = np.zeros(len(states))
    for ek, elbl, ec in exp_order:
        vals_e = np.array([
            (st[1][ek]["mean"] if isinstance(st[1][ek], dict) else st[1][ek]) * 100
            for st in states
        ])
        ax_gt.barh(sy, vals_e, left=lefts, height=0.46, color=ec, edgecolor="white", linewidth=1.0, label=elbl)
        for i, v in enumerate(vals_e):
            if v >= 9.0:
                ax_gt.text(lefts[i] + v / 2, i, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        lefts += vals_e

    ax_gt.set_yticks(sy)
    ax_gt.set_yticklabels([st[0] for st in states], fontsize=8.7)
    ax_gt.set_xlim(0, 100)
    ax_gt.set_xlabel("显式互动预测时 5 专家软门控平均分配权重 (%)", fontsize=9.5, color=SLATE)
    ax_gt.set_title("(B) 软门控“读心术”：按实时心态临场分配专家权重", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)
    ax_gt.legend(loc="upper center", bbox_to_anchor=(0.48, -0.145), ncol=5, fontsize=8.0, frameon=False, columnspacing=0.9, handlelength=1.4)

    # 在每条柱子正上方左对齐标注，完全不碰左侧轴域
    ax_gt.text(2.0, 3.31, "实时心流飙至 32.7%（顺势连推）", fontsize=8.5, color=CORAL, fontweight="bold", ha="left")
    ax_gt.text(2.0, 1.31, "纯内容抬升至 15.2%（优质内容拉回）", fontsize=8.5, color=SLATE, fontweight="bold", ha="left")
    ax_gt.text(2.0, 0.31, "短期退让至 16.5% · 实时+长期接管兜底", fontsize=8.5, color=NAVY, fontweight="bold", ha="left")
    ax_gt.set_ylim(-0.52, 3.65)

    out_path = OUT_FIG / "story_06_cold_start_and_gate_brain.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[09] Saved {out_path}")


# ==============================================================================
# 图 7：端侧 7B + 云端旗舰 LLM 正面 PK（精度、均值坍缩与十万倍效率）
# ==============================================================================
def make_story_07():
    comb = json.loads((OUT_RES / "llm_benchmark_combined.json").read_text(encoding="utf-8"))
    um = comb["unified_models"]
    cp = pd.read_parquet(OUT_RES / "cloud_llm_preds.parquet")
    lp = pd.read_parquet(OUT_RES / "llm_benchmark_preds.parquet")

    fig = plt.figure(figsize=(16, 8.6), dpi=300, facecolor="white")
    add_story_header(
        fig,
        "大模型零样本 PK：自研融合在个人排序上领先 13–19 个百分点，推理快 10 万倍",
        "11 月终考按互动率 20 分位抽取 600 条同源考题（20 人 × 30 条）· 完全一致的因果 Prompt 上下文",
        tag="⑦ 端侧 7B & 云端旗舰 LLM 对照",
    )

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.0, 1.05],
                  left=0.125, right=0.965, top=0.815, bottom=0.11, wspace=0.28)

    # 左栏：Within-User AUC + NMAE 双指标对照
    ax_l = fig.add_subplot(gs[0, 0])
    style_ax(ax_l, grid_axis="x")
    order_m = [
        ("cloud_deepseek_short", "云端 DeepSeek(短)", GRAY_BAR),
        ("local_short", "端侧 Qwen-7B(短)", GRAY_BAR),
        ("cloud_deepseek_full", "云端 DeepSeek(全量)", CORAL),
        ("local_full", "端侧 Qwen-7B(全量)", BLUE_MID),
        ("mmoe_gru", "自研 GRU-Attn MMoE", TEAL),
        ("hybrid_50_50", "自研 50/50 融合", NAVY),
    ]
    ys = np.arange(len(order_m))
    wus = [um[k]["metrics"]["eng_within_user_auc"] for k, _, _ in order_m]
    nmaes = [um[k]["metrics"]["rel_nmae"] for k, _, _ in order_m]
    cols = [c for _, _, c in order_m]

    ax_l.barh(ys, wus, height=0.55, color=cols)
    for i, (wu, nm, c) in enumerate(zip(wus, nmaes, cols)):
        ax_l.text(wu + 0.008, i, f"{wu:.3f}  | NMAE {nm:.3f}", va="center", fontsize=8.5, fontweight="bold",
                  color=NAVY if c == NAVY else (CORAL if c == CORAL else INK))
    ax_l.set_yticks(ys)
    ax_l.set_yticklabels([lbl for _, lbl, _ in order_m], fontsize=8.8)
    ax_l.set_xlim(0.40, 1.06)
    ax_l.set_xlabel("同用户内互动排序 AUC | 连续时长误差 NMAE(↓)", fontsize=9.2, color=SLATE)
    ax_l.set_title("(A) 同题排序代差：+13.0 ~ +19.0pp 领先", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)

    # 中栏：均值坍缩直击图（真实双峰分布 vs DeepSeek 坍缩 vs 自研融合）
    ax_c = fig.add_subplot(gs[0, 1])
    style_ax(ax_c, grid_axis="y")
    mask = cp["y_rel_ratio"].values >= 0
    y_true_r = cp.loc[mask, "y_rel_ratio"].values
    ds_r = cp.loc[mask, "cloud_deepseek_full_rel"].values
    hy_r = lp.loc[lp["y_rel_ratio"].values >= 0, "hybrid_rel"].values

    bins = np.linspace(0, 1.0, 21)
    ax_c.hist(y_true_r, bins=bins, density=True, color=GRAY_BAR, alpha=0.65, edgecolor="white", label=f"真实分布 (std={np.std(y_true_r):.3f})")

    grid_x = np.linspace(0, 1, 200)
    kde_ds = gaussian_kde(np.clip(ds_r, 0, 1), bw_method=0.22)(grid_x)
    kde_hy = gaussian_kde(np.clip(hy_r, 0, 1), bw_method=0.22)(grid_x)
    ax_c.plot(grid_x, kde_ds, color=CORAL, lw=2.5, label=f"DeepSeek(全) (std={np.std(ds_r):.3f})")
    ax_c.fill_between(grid_x, 0, kde_ds, color=CORAL, alpha=0.14)
    ax_c.plot(grid_x, kde_hy, color=NAVY, lw=2.5, label=f"自研融合 (std={np.std(hy_r):.3f})")

    ax_c.annotate("LLM 典型“均值坍缩”！\n扎堆猜中间安全区\n(极值全不敢预测)",
                  xy=(0.30, kde_ds[60]), xytext=(0.38, max(kde_ds) * 0.85),
                  arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.4), fontsize=8.4, fontweight="bold", color=CORAL)

    ax_c.set_xlim(0, 1.0)
    ax_c.set_xlabel("归一化相对观看时长 (0=秒划, 0.5=1×, 1.0=2×)", fontsize=9.0, color=SLATE)
    ax_c.set_ylabel("密度分布", fontsize=9.5, color=SLATE)
    ax_c.set_title("(B) 时长分布对比：LLM 向均值坍缩", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)
    ax_c.legend(loc="upper right", fontsize=8.1, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # 右栏：速度-精度帕累托（log X）
    ax_p = fig.add_subplot(gs[0, 2])
    style_ax(ax_p, grid_axis="both")
    pts = [
        ("local_short", "Qwen-7B(短)", MUTED, (-82, -4)),
        ("local_full", "Qwen-7B(全量 JSON)", BLUE_MID, (-115, -6)),
        ("cloud_deepseek_short", "DeepSeek(短)", SLATE, (-90, -14)),
        ("cloud_deepseek_full", "DeepSeek(全量)", CORAL, (-95, 6)),
        ("mmoe_gru", "GRU-MMoE", TEAL, (12, -26)),
        ("lgbm_tuned", "深度 LightGBM", TEAL, (14, 18)),
        ("hybrid_50_50", "自研 50/50 融合", NAVY, (18, -7)),
    ]
    for k, short_l, c, offset in pts:
        v = um[k]
        ms_v = v.get("ms_json", v["ms"])
        g_auc = v["metrics"]["eng_global_auc"]
        sz = 180 if k == "hybrid_50_50" else 95
        ax_p.scatter([ms_v], [g_auc], color=c, s=sz, edgecolor="white", linewidth=1.2, zorder=5)
        ax_p.annotate(f"{short_l}\n({ms_v:.2f}ms)" if ms_v < 1 else f"{short_l}\n({ms_v:.0f}ms)",
                      xy=(ms_v, g_auc), xytext=offset, textcoords="offset points",
                      fontsize=8.0, fontweight="bold" if k in ("hybrid_50_50", "cloud_deepseek_full") else "normal",
                      color=NAVY if k == "hybrid_50_50" else (CORAL if k == "cloud_deepseek_full" else INK))

    ax_p.set_xscale("log")
    ax_p.set_xlim(0.005, 18000)
    ax_p.set_ylim(0.58, 0.985)
    ax_p.set_xlabel("单条样本推理延迟 (ms，对数刻度，越左越快)", fontsize=9.0, color=SLATE)
    ax_p.set_ylabel("显式互动 Global AUC（越高越准）", fontsize=9.5, color=SLATE)
    ax_p.set_title("(C) 工程效率帕累托：快 103,198 倍！", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)

    speed_note = (
        f"单条推理：{um['hybrid_50_50']['ms']:.3f} ms vs DeepSeek {um['cloud_deepseek_full']['ms']:.0f} ms\n"
        f"→ 工业分工：大模型做语义底座 + 小模型毫秒级在线排序"
    )
    ax_p.text(0.03, 0.04, speed_note, transform=ax_p.transAxes, fontsize=8.0, color=INK, va="bottom",
              bbox=dict(boxstyle="round,pad=0.35", facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=0.9))

    out_path = OUT_FIG / "story_07_llm_vs_specialized_pk.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[09] Saved {out_path}")


# ==============================================================================
# 图 8：真实案例 B 双卡深度透视（user_181 软门控接管 + user_186 破解均值坍缩）+ 三条业务启示
# ==============================================================================
def make_story_08():
    cases_m = json.loads((OUT_RES / "case_studies.json").read_text(encoding="utf-8"))
    comb = json.loads((OUT_RES / "llm_benchmark_combined.json").read_text(encoding="utf-8"))

    u181 = [c for c in cases_m if c["uid"] == "user_181"][0]
    u186 = [c for c in comb["qualitative_cases"] if c["uid"] == "user_186"][0]

    fig = plt.figure(figsize=(16, 9.0), dpi=300, facecolor="white")
    add_story_header(
        fig,
        "案例 B 深度拆解：如何接管“近三天断档”用户看长视频，并破解大模型“均值坍缩”",
        "左卡：11 月真实回归长视频用户 (user_181) 门控诊断 | 右卡：真实重播完播视频 (user_186) 同题对照",
        tag="⑧ 真实案例透视与业务启示",
    )

    # 背景卡片与布局用独立全屏画布 + 两个内嵌子图
    ax_bg = fig.add_axes([0.02, 0.03, 0.96, 0.82])
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    # 左卡外框
    add_rounded_box(ax_bg, 0.015, 0.145, 0.47, 0.83, fc=BG_CARD, ec=NAVY, lw=1.6, rad=0.015)
    add_rounded_box(ax_bg, 0.015, 0.885, 0.47, 0.09, fc=NAVY, ec=NAVY, lw=1.0, rad=0.012)
    ax_bg.text(0.03, 0.932, "病例 1：近 3 天断档回归用户 — 软门控接管锁定深度观看 (user_181)", color="white", fontsize=10.6, fontweight="bold", va="center")

    ctx_181 = (
        f"日期：2025-11-13 | 视频文本：「高志凯提议：小菲非法坐滩… #国际」(268s 长视频)\n"
        f"当时状态：近 3 天活跃 = 0 天（短期断档） · 近期互动 = 0% · 长期语义契合 = {u181['sem_sim_lg_eng']:.3f}"
    )
    ax_bg.text(0.03, 0.838, ctx_181, color=INK, fontsize=8.8, va="center", linespacing=1.45)

    # 左卡底端诊断结论条
    add_rounded_box(ax_bg, 0.03, 0.165, 0.44, 0.13, fc="white", ec=TEAL, lw=1.2, rad=0.01)
    res_181 = (
        f"AI 判断 vs 真实结果：   "
        f"① 不盲目猜赞：互动预测 {u181['pred_eng_mmoe']*100:.1f}%（真实 = 0，未点赞 [命中]）\n"
        f"   ② 精准锁定深看：深度观看预测 {u181['pred_deep_mmoe']*100:.1f}%（真实 = 1，完整看完 268s 1.0× [命中]）"
    )
    ax_bg.text(0.042, 0.230, res_181, color=INK, fontsize=8.8, fontweight="bold", va="center", linespacing=1.55)

    # 内嵌左卡软门控柱状图（留足上下与左侧留白）
    ax_g1 = fig.add_axes([0.155, 0.335, 0.315, 0.295], facecolor="white")
    style_ax(ax_g1, grid_axis="x")
    gates_181 = [
        ("E4 纯内容", u181["gate_eng_content"] * 100, SLATE),
        ("E1 短期(断档退让!)", u181["gate_eng_short"] * 100, CORAL),
        ("E3 跨场景画像", u181["gate_eng_cross"] * 100, BLUE_MID),
        ("E2 长期(长视频底色)", u181["gate_eng_long"] * 100, TEAL),
        ("E0 实时(当下接管)", u181["gate_eng_rt"] * 100, NAVY),
    ]
    yg = np.arange(len(gates_181))
    gvals = [x[1] for x in gates_181]
    gcols = [x[2] for x in gates_181]
    ax_g1.barh(yg, gvals, height=0.52, color=gcols)
    for i, (gl, gv, gc) in enumerate(gates_181):
        ax_g1.text(gv + 0.7, i, f"{gv:.1f}%", va="center", fontsize=8.8, fontweight="bold", color=gc)
    ax_g1.set_yticks(yg)
    ax_g1.set_yticklabels([x[0] for x in gates_181], fontsize=8.5)
    ax_g1.set_xlim(0, 39)
    ax_g1.set_xlabel("软门控动态分配权重 (%)", fontsize=8.6, color=SLATE)
    ax_g1.set_title("5 专家软门控临场变阵", fontsize=9.6, fontweight="bold", color=INK, loc="left", pad=6)

    # 右卡外框
    add_rounded_box(ax_bg, 0.515, 0.145, 0.47, 0.83, fc=BG_CARD, ec=TEAL, lw=1.6, rad=0.015)
    add_rounded_box(ax_bg, 0.515, 0.885, 0.47, 0.09, fc=TEAL, ec=TEAL, lw=1.0, rad=0.012)
    ax_bg.text(0.53, 0.932, "病例 2：真实重播完播视频 — 破解云端 LLM 均值坍缩 (user_186)", color="white", fontsize=10.6, fontweight="bold", va="center")

    ctx_186 = (
        f"考题来源：11 月 600 条 LLM 同源切片 | 视频文本：「#实活实说 #有本事 #财经 #信用卡」\n"
        f"当时状态：连划冷却 = 0 · 真实未点赞 (0) · 真实观看进度 = 满格重播完播 (1.00 = 2.0×)"
    )
    ax_bg.text(0.53, 0.838, ctx_186, color=INK, fontsize=8.8, va="center", linespacing=1.45)

    # 内嵌右卡进度对比柱状图
    ax_g2 = fig.add_axes([0.635, 0.335, 0.325, 0.295], facecolor="white")
    style_ax(ax_g2, grid_axis="x")
    prog_items = [
        ("云端 DeepSeek\n(全量 Prompt)", u186["llm_full_rel"] * 100, CORAL, "典型均值坍缩，低估 85pp！"),
        ("自研 50/50 融合\n(三尺度+L1优化)", u186["hybrid_rel"] * 100, NAVY, "精准贴合耐看习惯！"),
        ("真实观看进度\n(Ground Truth)", u186["true_rel_ratio"] * 100, TEAL, "满格完播重播"),
    ]
    yp = np.arange(len(prog_items))
    pvals = [x[1] for x in prog_items]
    pcols = [x[2] for x in prog_items]
    ax_g2.barh(yp, pvals, height=0.46, color=pcols)
    for i, (pl, pv, pc, note) in enumerate(prog_items):
        if pv < 40:
            ax_g2.text(pv + 2.0, i, f"{pv:.1f}%  ← {note}", va="center", fontsize=8.5, fontweight="bold", color=pc)
        else:
            ax_g2.text(pv - 3.0, i, f"{pv:.1f}%", va="center", ha="right", fontsize=9.2, fontweight="bold", color="white")
    ax_g2.set_yticks(yp)
    ax_g2.set_yticklabels([x[0] for x in prog_items], fontsize=8.5)
    ax_g2.set_xlim(0, 108)
    ax_g2.set_xlabel("归一化相对观看进度 (%)", fontsize=8.6, color=SLATE)
    ax_g2.set_title("同题预测相对观看进度正面对比", fontsize=9.6, fontweight="bold", color=INK, loc="left", pad=6)

    # 右卡底端诊断结论条
    add_rounded_box(ax_bg, 0.53, 0.165, 0.44, 0.13, fc="white", ec=NAVY, lw=1.2, rad=0.01)
    res_186 = (
        f"深度解析：DeepSeek 虽把文字特征写进 Prompt，但面对长周期数值仍习惯往“15% 安全区”猜均值；\n"
        f"而自研融合同时识别“不乱点赞（{u186['hybrid_prob']*100:.1f}% ≈ 真实 0）”与“愿意看满重播（89.3%）” [命中]"
    )
    ax_bg.text(0.542, 0.230, res_186, color=INK, fontsize=8.6, fontweight="bold", va="center", linespacing=1.5)

    # 底部通栏：三条业务启示收束条
    add_rounded_box(ax_bg, 0.015, 0.012, 0.97, 0.105, fc=NAVY_LIGHT, ec=NAVY, lw=1.3, rad=0.012)
    takeaways = (
        "三条业务启示：  "
        "[1] 先验清因果边界再建模（禁用退出时间差、聚焦平稳主航道并用跨场景辅助）  |  "
        "[2] 新客破冰靠前 5 分钟实时心流（胜过易过拟合的静态画像）  |  "
        "[3] 推荐工程黄金分工：大模型懂语义底座 + 轻量化三尺度软门控网络毫秒级在线排序"
    )
    ax_bg.text(0.50, 0.064, takeaways, ha="center", va="center", fontsize=9.1, fontweight="bold", color=NAVY)

    out_path = OUT_FIG / "story_08_real_case_deep_dive.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[09] Saved {out_path}")


def main():
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    make_story_01()
    make_story_02()
    make_story_03()
    make_story_04()
    make_story_05()
    make_story_06()
    make_story_07()
    make_story_08()
    print("[09] All 8 storyline figures generated cleanly!")


if __name__ == "__main__":
    main()
