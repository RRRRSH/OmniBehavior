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
# 图 1：数据全景、三大业务目标分布与因果时间边界
# ==============================================================================
def load_res(name: str) -> dict:
    return json.loads((OUT_RES / name).read_text(encoding="utf-8"))


def sig_word(d: dict) -> str:
    return "显著" if d["significant_95"] else "不显著"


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

    # 右下：时间边界核验（退出时间差 + 热度计数快照）
    ax_rb = fig.add_subplot(gs[1, 1])
    ax_rb.spines["top"].set_visible(False)
    ax_rb.spines["right"].set_visible(False)
    ax_rb.spines["left"].set_visible(False)
    ax_rb.spines["bottom"].set_color("#CBD5E1")
    ax_rb.set_yticks([])

    r2 = ts_audit["gap_matches_curr_play_dur_within_2s_rate"] * 100
    r5 = ts_audit["gap_matches_curr_play_dur_within_5s_rate"] * 100
    other = 100 - r5

    ax_rb.barh([0.66], [r2], height=0.30, color=CORAL, label=f"误差 ≤ 2s（{r2:.1f}%）")
    ax_rb.barh([0.66], [r5 - r2], left=[r2], height=0.30, color="#FDBA74", label=f"2s–5s（{r5-r2:.1f}%）")
    ax_rb.barh([0.66], [other], left=[r5], height=0.30, color=GRAY_BAR, label=f"> 5s（{other:.1f}%）")

    ax_rb.text(r2 / 2, 0.66, f"{r2:.1f}% 误差 ≤ 2 秒", color="white", fontsize=10.5, fontweight="bold", ha="center", va="center")
    ax_rb.text(r5 + other / 2, 0.66, f"{other:.1f}%", color=SLATE, fontsize=9.5, fontweight="bold", ha="center", va="center")
    ax_rb.set_xlim(0, 100)
    ax_rb.set_ylim(0.0, 1.08)
    ax_rb.set_xlabel("相邻视频时间戳差值 |Δt - 当前播放时长| 的吻合占比 (%)", fontsize=9.2, color=SLATE)
    ax_rb.set_title("(C) 时间边界核验：禁用“退出时间差”，只用曝光前已完结的行为", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)
    ax_rb.text(
        0.02, 0.10,
        f"核验 {ts_audit['in_session_consecutive_video_pairs_le_600s']:,} 对相邻视频：{r2:.1f}% 的相邻时间差即本次播放耗时（日志时间戳=播放结束时刻）。\n"
        f"→ 建模禁用当前时间差，实时线索只取当前视频曝光前已完结的行为 (j < i)。\n"
        f"→ 热度计数是播放结束时的快照、含本人本次行为：已扣除本人点赞/完播/减少推荐，\n"
        f"    无法扣除的计数（评论/分享/收藏/关注/下载）弃用。",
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
# 图 2：作息分化、跨场景上下文（池化 vs 用户内复核）、文本语义排序力与跨场景鸿沟
# ==============================================================================
def make_story_02():
    dyn = json.loads((OUT_RES / "cross_scene_dynamics.json").read_text(encoding="utf-8"))
    base = json.loads((OUT_RES / "baselines_and_ablation.json").read_text(encoding="utf-8"))
    sem = json.loads((OUT_RES / "semantic_gap_audit.json").read_text(encoding="utf-8"))
    rob = load_res("robustness_audit.json")
    meta = base.get("timing_order_sensitivity_meta", {})

    fig = plt.figure(figsize=(16, 8.8), dpi=300, facecolor="white")
    add_story_header(
        fig,
        "三类实证观察：作息分化、跨场景上下文需在用户内复核、文本语义有用但跨场景存在鸿沟",
        f"全量 212 万跨场景时空规律 + {meta.get('n_rows', 0):,} 条测试样本模型敏感度（非因果）+ 带文本视频纯语义排序评测（含 95% CI）",
        tag="② 从数据发现出发",
    )

    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.05, 1.15, 0.98], height_ratios=[1.25, 0.85],
                  left=0.05, right=0.97, top=0.81, bottom=0.09, wspace=0.31, hspace=0.42)

    # 左列通高：24小时作息律动
    ax_h = fig.add_subplot(gs[:, 0])
    style_ax(ax_h, grid_axis="y")
    hrs = np.arange(24)
    hr_cfg = [
        ("视频浏览", NAVY, "-", 2.4, "娱乐峰值"),
        ("搜索行为", TEAL, "--", 2.0, "主动找内容"),
        ("商城购物", CORAL, "-.", 1.9, "夜间下单"),
        ("电商客服对话", MUTED, ":", 1.8, "售后咨询峰值"),
    ]
    hr = dyn["hourly_rhythm"]
    for name, c, ls, lw, lbl in hr_cfg:
        y = hr[name]["hourly_pct"]
        ax_h.plot(hrs, y, color=c, ls=ls, lw=lw, label=f"{name} ({hr[name]['peak_hour']:02d}:00 {lbl})")
    # 标出三大峰值点（峰值时段与占比均取自数据）
    pk_cs, pk_mall, pk_vid = hr["电商客服对话"]["peak_hour"], hr["商城购物"]["peak_hour"], hr["视频浏览"]["peak_hour"]
    v_cs, v_mall = hr["电商客服对话"]["hourly_pct"][pk_cs], hr["商城购物"]["hourly_pct"][pk_mall]
    ax_h.scatter([pk_cs], [v_cs], color=SLATE, s=45, zorder=5)
    ax_h.annotate(f"{pk_cs:02d}:00 客服高峰\n({v_cs:.1f}%)", xy=(pk_cs, v_cs), xytext=(pk_cs + 1.5, v_cs + 0.8),
                  arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.2), fontsize=8.6, fontweight="bold", color=SLATE)
    ax_h.scatter([pk_mall], [v_mall], color=CORAL, s=45, zorder=5)
    ax_h.annotate(f"{pk_mall:02d}:00 商城峰值\n({v_mall:.1f}%)", xy=(pk_mall, v_mall), xytext=(max(pk_mall - 6.2, 0.5), v_mall + 2.2),
                  arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2), fontsize=8.6, fontweight="bold", color=CORAL)
    ax_h.scatter([pk_vid], [hr["视频浏览"]["hourly_pct"][pk_vid]], color=NAVY, s=45, zorder=5)

    ax_h.set_ylim(0, max(max(hr[n]["hourly_pct"]) for n, *_ in hr_cfg) * 1.3)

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
    se = rob["search_effect"]["engage"]
    ci_se = se["within_user_diff_ci"]
    se_sig = ci_se[0] > 0 or ci_se[1] < 0
    pooled_chg = (vals_m[3] / max(vals_m[0], 1e-9) - 1.0) * 100
    ax_m1.annotate(
        f"池化看 {pooled_chg:+.0f}%（30 分钟口径）\n"
        f"同一用户内复核（搜索后≤10 条）：\n{se['within_user_mean_diff']*100:+.2f}pp [{ci_se[0]*100:+.2f}, {ci_se[1]*100:+.2f}]，"
        + ("显著" if se_sig else "不显著\n→ 主要是“哪些用户在搜索”的构成差异"),
        xy=(3, vals_m[3] + 0.35), xytext=(0.62, max(vals_m) * 1.12),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.4), fontsize=8.2, color=CORAL, fontweight="bold")
    ax_m1.set_xticks(range(4))
    ax_m1.set_xticklabels(labels_m, fontsize=8.5)
    ax_m1.set_ylim(0, max(vals_m) * 1.75)
    ax_m1.set_ylabel("短视频显式互动率 (%)", fontsize=9.5, color=SLATE)
    ax_m1.set_title("(B1) 刚搜完互动率池化更低，但用户内" + ("差异显著" if se_sig else "无显著差异"),
                    fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)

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
    ax_m2.barh(y_pos, cf_p90, height=0.45, color=NAVY_LIGHT, label="|变动| 90 分位 (P90)")
    ax_m2.barh(y_pos, cf_mean, height=0.45, color=NAVY, label="深看概率均值变动")
    for i, (m, p) in enumerate(zip(cf_mean, cf_p90)):
        ax_m2.text(max(p, m, 0) + 0.3, i, f"均值 {m:+.2f}pp · P90 {p:.1f}pp", va="center", fontsize=8.6, color=INK, fontweight="bold")
    ax_m2.set_yticks(y_pos)
    ax_m2.set_yticklabels(cf_labels, fontsize=8.5)
    ax_m2.set_xlim(min(0.0, min(cf_mean) * 1.3), max(cf_p90 + cf_mean) * 1.75)
    ax_m2.axvline(0, color=SLATE, lw=0.8)
    ax_m2.set_xlabel("模型深度观看预测变动幅度 (百分点)", fontsize=9.2, color=SLATE)
    ax_m2.set_title(f"(B2) 模型敏感度：成对改时间/顺序（{meta.get('n_rows', 0):,} 条，非因果）", fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=8)
    ax_m2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    # 对照：同一用户内实测的“刚搜索后”深看率差（与模型敏感度对比方向）
    sd = rob["search_effect"].get("deep10")
    if sd:
        d_obs, (lo_obs, hi_obs) = sd["within_user_mean_diff"] * 100, [v * 100 for v in sd["within_user_diff_ci"]]
        sig_obs = lo_obs > 0 or hi_obs < 0
        same_dir = (d_obs > 0) == (cf_mean[2] > 0)
        ax_m2.text(0.3, 1.5,
                   f"对照：同一用户内实测，刚搜后 ≤10 条视频的深看率 {d_obs:+.1f}pp [{lo_obs:+.1f}, {hi_obs:+.1f}]（{'显著' if sig_obs else '不显著'}）\n"
                   + ("与模型敏感度方向一致" if same_dir else "与模型敏感度方向相反") + " → 敏感度只反映模型依赖，不代表因果",
                   fontsize=7.8, color=CORAL, fontweight="bold", va="center", ha="left")

    # 右列通高：纯中文语义排序力与跨场景语义鸿沟（误差棒 = 按用户重抽样 95% CI）
    ax_r = fig.add_subplot(gs[:, 2])
    style_ax(ax_r, grid_axis="x")
    sci = rob["semantic_gap_ci"]
    sem_items = [
        ("跨场景词→猜深看\n(搜索/商城文本)", "sem_sim_cross", "deep10"),
        ("长期点赞词→猜深看\n(历史视频文本)", "sem_sim_lg_eng", "deep10"),
        ("短期综合词→猜深看\n(近3天视频文本)", "sem_sim_sh_comb", "deep10"),
        ("跨场景词→猜互动\n(搜索/商城文本)", "sem_sim_cross", "engage"),
        ("长期综合词→猜互动\n(前25天视频文本)", "sem_sim_lg_comb", "engage"),
        ("长期点赞词→猜互动\n(前25天点赞文本)", "sem_sim_lg_eng", "engage"),
    ]
    ys = np.arange(len(sem_items))
    aucs = [sci[c][t]["within_user_auc"] for _, c, t in sem_items]
    los = [sci[c][t]["ci"][0] for _, c, t in sem_items]
    his = [sci[c][t]["ci"][1] for _, c, t in sem_items]
    cols = [CORAL if h < 0.5 else (NAVY if lo > 0.5 else MUTED) for lo, h in zip(los, his)]
    ax_r.axvline(0.50, color=SLATE, ls="--", lw=1.4, zorder=2)
    ax_r.text(0.5015, 5.42, "0.50 随机基线", fontsize=8.4, color=SLATE, fontweight="bold")
    ax_r.barh(ys, aucs, height=0.52, color=cols,
              xerr=np.array([[a - lo for a, lo in zip(aucs, los)], [h - a for a, h in zip(aucs, his)]]),
              error_kw=dict(ecolor=INK, lw=1.0, capsize=3))
    for y_i, auc_v, lo, h in zip(ys, aucs, los, his):
        tag_s = "显著<0.5" if h < 0.5 else ("显著>0.5" if lo > 0.5 else "与0.5无显著差异")
        ax_r.text(max(h, auc_v) + 0.004, y_i, f"{auc_v:.3f} ({tag_s})", va="center", fontsize=8.3, fontweight="bold",
                  color=CORAL if h < 0.5 else (NAVY if lo > 0.5 else INK))
    ax_r.set_yticks(ys)
    ax_r.set_yticklabels([it[0] for it in sem_items], fontsize=8.7)
    ax_r.set_xlim(0.45, max(his) + 0.075)
    ax_r.set_ylim(-2.75, 5.75)
    ax_r.set_xlabel("零表格特征 · 纯文本余弦相似度用户内 AUC（95% CI）", fontsize=9.2, color=SLATE)
    ax_r.set_title("(C) 文本语义的用户内排序力与跨场景鸿沟", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)
    pdif = sci["paired_differences"]
    d_e, d_d = pdif["cross_minus_short_engage"], pdif["cross_minus_short_deep10"]

    def _pd_txt(d):
        sig = d["ci"][0] > 0 or d["ci"][1] < 0
        return f"{d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]（{'显著' if sig else '不显著'}）"

    ax_r.text(
        0.04, 0.025,
        f"跨场景 − 短期视频语义（同批用户配对）：\n深看 {_pd_txt(d_d)}\n互动 {_pd_txt(d_e)}\n"
        "→ 搜/逛“买什么”的文字不等于刷视频“爱看什么”，需要行为记忆补充",
        transform=ax_r.transAxes, fontsize=8.0, color=INK, va="bottom",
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
    base = load_res("baselines_and_ablation.json")
    mmoe = load_res("mmoe_results.json")
    n_full = base["feature_counts"]["full_all"]
    n_params = mmoe.get("n_params_soft_gated_mmoe")
    hyb = mmoe["models"]["hybrid_gbdt_mmoe"]["test"]
    bl = mmoe["business_lift"]["hybrid_gbdt_mmoe"]
    heur_nmae = base["baselines"]["heuristic_realtime_r10"]["test"]["rel_nmae"]

    fig = plt.figure(figsize=(16, 9.0), dpi=300, facecolor="white")
    add_story_header(
        fig,
        "对准数据特点的双引擎架构：BGE 语义打底 · 三尺度序列协同 · 树网互补输出",
        "每个模型组件对应一类数据线索与业务痛点 —— 全部为曝光前特征，热度计数已扣除本人本次行为",
        tag="③ 模型设计与数据特征映射",
    )

    ax = fig.add_axes([0.02, 0.03, 0.96, 0.82])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 三大列容器标题
    col_titles = [
        (0.145, "一、五类曝光前数据线索", SLATE),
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
        (0.08, "5. 多模态文本与质量", "45.4万文本 BGE 主题坐标\n+ 全站热度(扣除本人行为)/时长", SLATE),
    ]
    for y0, title, desc, ec in inputs:
        add_rounded_box(ax, 0.015, y0, 0.26, 0.135, fc=BG_CARD, ec=ec, lw=1.4, rad=0.012)
        ax.text(0.026, y0 + 0.095, title, fontsize=10.0, fontweight="bold", color=ec, va="center")
        ax.text(0.026, y0 + 0.042, desc, fontsize=8.4, color=INK, va="center", linespacing=1.35)

    # 中栏上：5 专家三时间尺度软门控 MMoE
    add_rounded_box(ax, 0.325, 0.25, 0.375, 0.685, fc="#F8FAFC", ec=NAVY, lw=1.8, rad=0.015)
    ax.text(0.512, 0.905, "深度学习引擎：GRU-Attn 软门控 MMoE" + (f"（约 {n_params / 1e4:.0f} 万参数）" if n_params else ""),
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=NAVY)

    experts = [
        (0.79, "E0 实时心流专家 [GRU + Target-Attention]", "有序读出连划/兴奋动量，并用当前视频反向检索前 12 条相关反应", CORAL),
        (0.68, "E1 短期情绪专家", "捕捉近 3 天热点波动或活动期临时偏好", BLUE_MID),
        (0.57, "E2 长期人格专家", "刻画跨月稳定口味与“长/短视频耐受度”", NAVY),
        (0.46, "E3 跨场景与画像专家", "捕捉搜/逛切回心态变化（高正则防小样本过拟合）", TEAL),
        (0.35, "E4 纯内容情境专家", "看懂视频自身质量与文本主题，兜底近期历史稀疏的样本", SLATE),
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
    ax.text(0.512, 0.172, f"树模型引擎：多尺度深度集成 LightGBM（{n_full} 维全场景特征）", ha="center", va="center", fontsize=10.2, fontweight="bold", color=TEAL)
    ax.text(0.512, 0.115, "擅长表格特征硬阈值非线性切分与个人高分排序 · 回归头原生 L1 优化", ha="center", va="center", fontsize=8.8, color=INK)

    # 左到树模型汇总虚线
    arr_lt = FancyArrowPatch((0.278, 0.14), (0.322, 0.14), arrowstyle="-|>", mutation_scale=11, color=TEAL, lw=1.3, transform=ax.transAxes)
    ax.add_patch(arr_lt)

    # 融合节点
    add_rounded_box(ax, 0.72, 0.34, 0.036, 0.29, fc=NAVY, ec=NAVY, lw=1.2, rad=0.008)
    ax.text(0.738, 0.485, "50/50\n互补\n融合\n\n权重\n预先\n固定", ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")

    ax.add_patch(FancyArrowPatch((0.692, 0.56), (0.718, 0.53), arrowstyle="-|>", mutation_scale=12, color=NAVY, lw=1.6, transform=ax.transAxes))
    ax.add_patch(FancyArrowPatch((0.692, 0.15), (0.718, 0.41), arrowstyle="-|>", mutation_scale=12, color=TEAL, lw=1.6, transform=ax.transAxes))

    # 右栏：三大业务目标
    t1 = bl["engage_topk"]["top_1pct"]
    biz = [
        (0.67, "目标 1：显式互动率（赞/评/藏/转）",
         f"业务关注：社区活跃与爆款发现\n实测成果：Global AUC {hyb['eng_global_auc']:.4f}，用户内 AUC {hyb['eng_within_user_auc']:.4f}\n"
         f"              Top 1% 命中 {t1['hit_rate']*100:.1f}% ({t1['lift']:.1f}×，覆盖 {t1['n_users']} 人)", NAVY),
        (0.39, "目标 2：深度观看率（≥ 10 秒）",
         f"业务关注：防秒划留存与完播基本盘\n实测成果：准确率 {bl['deep_accuracy_05']*100:.2f}% (AUC {hyb['deep_global_auc']:.4f})\n"
         f"              前 10% vs 后 20% = {bl['deep_top10_rate']*100:.1f}% vs {bl['deep_bot20_rate']*100:.1f}%", TEAL),
        (0.11, "目标 3：连续相对观看时长（0~2×）",
         f"业务关注：消费进度与广告时长 KPI\n实测成果：平均偏差 NMAE {hyb['rel_nmae']*100:.2f}%\n"
         f"              比强启发式（近 10 条）降低 {(1 - hyb['rel_nmae'] / heur_nmae) * 100:.0f}% 误差", CORAL),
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
    rob = load_res("robustness_audit.json")
    sab = rob["significance"]["ablations_vs_full"]  # 差值 = 全量 − 消融
    n_full = base["feature_counts"]["full_all"]
    n_test = base["baselines"]["gbdt_full"]["test"]["n_samples"]
    d_rt = sab["no_realtime_full"]["eng_within_user_auc"]
    d_pop = sab["full_no_pop"]["eng_within_user_auc"]

    fig = plt.figure(figsize=(16, 8.8), dpi=300, facecolor="white")
    add_story_header(
        fig,
        f"因果验证 + 特征体检：去掉实时序列用户内 AUC 降 {d_rt['diff']*100:.1f}pp；热度计数扣除本人行为后去热度降 {d_pop['diff']*100:.1f}pp",
        f"单向时间轴测试 (n={n_test:,}) + 统一基准树 12 组减法消融（95% CI 为按用户重抽样）+ 五档视频时长控制完播审计",
        tag="④ 实验设计与防泄露消融验证",
    )

    # 顶部独立全宽因果时间轴，防止与下方左边距联动裁切
    ax_top = fig.add_axes([0.04, 0.70, 0.92, 0.13])
    ax_top.set_xlim(0, 1)
    ax_top.set_ylim(0, 1)
    ax_top.axis("off")

    stages = [
        (0.008, 0.147, "1. 历史特征热身期\n9/01–9/14 (14天)", GRAY_BAR, SLATE),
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
    ax_top.text(0.907, 0.50, "防泄露措施\n· 禁用播放结束时间差\n· 热度计数扣除本人行为\n· 5 折未见用户交叉考\n· 融合权重预先固定 50/50",
                ha="center", va="center", fontsize=7.9, color=INK, fontweight="bold")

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
        (f"全场景三时间尺度全量融合（{n_full} 维）", abl["full_all"]["test"]["eng_within_user_auc"], NAVY),
    ]
    ys = np.arange(len(abl_rows))
    vals = [r[1] for r in abl_rows]
    cols = [r[2] for r in abl_rows]
    ax_abl.barh(ys, vals, height=0.58, color=cols)
    for i, (lbl, v, c) in enumerate(abl_rows):
        extra = ""
        if "拔除全部实时" in lbl:
            extra = f"  ← 比全量 {-d_rt['diff']*100:+.1f}pp [{-d_rt['ci_high']*100:+.1f}, {-d_rt['ci_low']*100:+.1f}]"
        elif "删光所有" in lbl:
            extra = (f"  ← 比全量 {-d_pop['diff']*100:+.1f}pp [{-d_pop['ci_high']*100:+.1f}, {-d_pop['ci_low']*100:+.1f}]"
                     f"（Global {abl['full_no_pop']['test']['eng_global_auc']:.3f}）")
        ax_abl.text(v + 0.005, i, f"{v:.3f}{extra}", va="center", fontsize=8.5, fontweight="bold",
                    color=CORAL if c == CORAL else (TEAL if c == TEAL else INK))
    ax_abl.set_yticks(ys)
    ax_abl.set_yticklabels([r[0] for r in abl_rows], fontsize=8.8)
    ax_abl.set_xlim(0.45, 0.98)
    ax_abl.set_xlabel("同用户内显式互动排序 Within-User AUC（越右越强）", fontsize=9.5, color=SLATE)
    ax_abl.set_title("(A) 关键特征减法体检：实时序列贡献最大" + ("；去全站热度也显著下降" if d_pop["significant_95"] else "；去全站热度无显著下降"),
                     fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)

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
    ax_dur.set_title(f"(B) 控制视频时长后：各档完播 AUC 在 {min(bin_aucs):.2f}–{max(bin_aucs):.2f}", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)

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
    rob = load_res("robustness_audit.json")
    bl = mmoe["business_lift"]["hybrid_gbdt_mmoe"]
    n_full = base["feature_counts"]["full_all"]
    bsl, mmm = base["baselines"], mmoe["models"]
    hyb = mmm["hybrid_gbdt_mmoe"]["test"]
    sig_main = rob["significance"]["main"]

    # 模型阶梯：前 7 个为同口径 train-only，后 2 个为 train+val 重训（虚线分隔）
    ladder = [
        ("启发式\n历史均值", bsl["heuristic_user_hist"]["test"]),
        ("强启发式\n近10条", bsl["heuristic_realtime_r10"]["test"]),
        (f"线性基线\n({n_full}维)", bsl["linear_full"]["test"]),
        ("单塔拼接\nMLP", mmm["single_mlp"]["test"]),
        ("固定融合\n5专家", mmm["fixed_blend_dual_expert"]["test"]),
        ("GRU-Attn\n软门控MMoE", mmm["soft_gated_mmoe_tronly"]["test"]),
        ("深度集成\nLightGBM", bsl["gbdt_tuned_tronly"]["test"]),
        ("LightGBM\n(重训)", bsl["gbdt_full"]["test"]),
        ("树网 50/50\n融合(重训)", hyb),
    ]
    n_tr_only = 7
    t1 = bl["engage_topk"]["top_1pct"]

    fig = plt.figure(figsize=(16, 8.8), dpi=300, facecolor="white")
    add_story_header(
        fig,
        f"融合模型：互动 Top 1% 命中率 {t1['hit_rate']*100:.1f}%（{t1['lift']:.1f}×），同用户前 20% vs 后 20% 互动率差 {bl['engage_within_user_ratio']:.1f} 倍",
        f"11 月测试集 (n={hyb['n_samples']:,})：前 7 个模型同口径 train-only，后 2 个为按 val 锁定轮数的 train+val 重训",
        tag="⑤ 核心成绩与业务收益",
    )

    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.05], height_ratios=[1.05, 0.95],
                  left=0.06, right=0.96, top=0.815, bottom=0.10, wspace=0.22, hspace=0.34)

    xs = np.arange(len(ladder))
    wu_vals = [m["eng_within_user_auc"] for _, m in ladder]
    g_vals = [m["eng_global_auc"] for _, m in ladder]
    nmae_vals = [m["rel_nmae"] * 100 for _, m in ladder]
    m_colors = [GRAY_BAR, MUTED, GRAY_BAR, "#93C5FD", "#60A5FA", BLUE_MID, TEAL, TEAL, NAVY]

    # 左上：Within-User AUC 阶梯
    ax_lt = fig.add_subplot(gs[0, 0])
    style_ax(ax_lt, grid_axis="y")
    bars_lt = ax_lt.bar(xs, wu_vals, width=0.56, color=m_colors)
    for b, wv, gv in zip(bars_lt, wu_vals, g_vals):
        ax_lt.text(b.get_x() + b.get_width() / 2, wv + 0.009, f"{wv:.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=INK)
    ax_lt.axvline(n_tr_only - 0.5, color=SLATE, ls=":", lw=1.2)
    ax_lt.set_ylim(0.40, max(wu_vals) + 0.12)
    ax_lt.set_xticks(xs)
    ax_lt.set_xticklabels([])
    ax_lt.set_ylabel("同用户内互动排序 AUC (↑)", fontsize=9.5, color=SLATE)
    ax_lt.set_title(f"(A1) 同用户内互动排序（融合 Global AUC {hyb['eng_global_auc']:.4f}）", fontsize=10.8, fontweight="bold", color=INK, loc="left", pad=8)
    d_g = sig_main["hybrid_vs_gbdt_full"]["eng_within_user_auc"]
    d_h = sig_main["hybrid_vs_heuristic_realtime"]["eng_within_user_auc"]
    ax_lt.text(0.02, 0.96,
               f"融合 − LightGBM(重训)：{d_g['diff']:+.4f} [{d_g['ci_low']:+.4f}, {d_g['ci_high']:+.4f}]，{sig_word(d_g)}\n"
               f"融合 − 强启发式：{d_h['diff']:+.4f} [{d_h['ci_low']:+.4f}, {d_h['ci_high']:+.4f}]，{sig_word(d_h)}",
               transform=ax_lt.transAxes, fontsize=8.4, fontweight="bold", color=NAVY, va="top")

    # 左下：相对观看时长 NMAE 阶梯
    ax_lb = fig.add_subplot(gs[1, 0])
    style_ax(ax_lb, grid_axis="y")
    bars_lb = ax_lb.bar(xs, nmae_vals, width=0.56, color=m_colors)
    for b, nv in zip(bars_lb, nmae_vals):
        ax_lb.text(b.get_x() + b.get_width() / 2, nv + 0.35, f"{nv:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=INK)
    ax_lb.axvline(n_tr_only - 0.5, color=SLATE, ls=":", lw=1.2)
    ax_lb.set_ylim(10.0, max(nmae_vals) * 1.22)
    ax_lb.set_xticks(xs)
    ax_lb.set_xticklabels([n for n, _ in ladder], fontsize=7.9)
    ax_lb.set_ylabel("连续相对时长 NMAE (↓ 越低越好)", fontsize=9.5, color=SLATE)
    i_best = int(np.argmin(nmae_vals))
    ax_lb.set_title(f"(A2) 相对时长 NMAE：最低为 {ladder[i_best][0].replace(chr(10), '')} {nmae_vals[i_best]:.2f}%",
                    fontsize=10.8, fontweight="bold", color=INK, loc="left", pad=8)
    heur_nmae = bsl["heuristic_realtime_r10"]["test"]["rel_nmae"] * 100
    ax_lb.annotate(f"比强启发式降低 {(1 - nmae_vals[-1] / heur_nmae) * 100:.1f}%", xy=(len(ladder) - 1, nmae_vals[-1] + 1.2),
                   xytext=(3.0, max(nmae_vals) * 1.08),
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
        f"{tk['top_1pct']['lift']:.1f}× · {tk['top_1pct']['n_users']} 人",
        f"{tk['top_5pct']['lift']:.1f}× · {tk['top_5pct']['n_users']} 人",
        f"{tk['top_10pct']['lift']:.1f}× · 捕获{tk['top_10pct']['recall']*100:.0f}%",
        f"{tk['top_20pct']['lift']:.1f}× · 捕获{tk['top_20pct']['recall']*100:.0f}%",
        f"{bl['engage_bottom_50pct_hit_rate'] / max(bl['engage_base_rate'], 1e-9):.2f}×",
    ]
    k_cols = [MUTED, TEAL, TEAL, BLUE_MID, NAVY, GRAY_BAR]
    kx = np.arange(len(k_labels))
    bars_k = ax_r.bar(kx, k_hits, width=0.54, color=k_cols)
    ax_r.axhline(bl["engage_base_rate"] * 100, color=CORAL, ls="--", lw=1.2)
    y_top = max(k_hits) * 1.22
    for b, hv, note, c in zip(bars_k, k_hits, k_notes, k_cols):
        y_txt = hv + y_top * 0.015 if hv > 1.0 else y_top * 0.055
        ax_r.text(b.get_x() + b.get_width() / 2, y_txt, f"{hv:.1f}%\n({note})", ha="center", va="bottom",
                  fontsize=8.2, fontweight="bold", color=TEAL if c == TEAL else INK)
    ax_r.set_xticks(kx)
    ax_r.set_xticklabels(k_labels, fontsize=8.7)
    ax_r.set_ylim(0, y_top)
    ax_r.set_ylabel("真实显式互动命中率 (%)", fontsize=9.8, color=SLATE)
    ax_r.set_title(f"(B) 全局 Top-K：前 20% 覆盖 {tk['top_20pct']['recall']*100:.1f}% 真实互动（Top 1% 只覆盖 {tk['top_1pct']['n_users']} 个用户）",
                   fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=10)

    rep = rob["repeat_exposure"]
    biz_box = (
        f"单用户自身视角 & 深度观看：\n"
        f"· 同用户前 20% vs 后 20% 互动差 {bl['engage_within_user_ratio']:.2f}×\n"
        f"  （{bl['engage_within_user_top20_rate']*100:.2f}% vs {bl['engage_within_user_bot20_rate']*100:.2f}%）\n"
        f"· 深度观看≥10s 准确率 {bl['deep_accuracy_05']*100:.2f}%\n"
        f"  （前 10% {bl['deep_top10_rate']*100:.1f}% vs 后 20% {bl['deep_bot20_rate']*100:.1f}%）\n"
        f"· 注意：Top 1% 中 {rep['test_share_of_hybrid_top1pct_from_repeat']*100:.0f}% 为 11 月重复曝光"
    )
    ax_r.text(0.62, 0.78, biz_box, transform=ax_r.transAxes, fontsize=8.5, color=INK, ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.45", facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=1.0))

    out_path = OUT_FIG / "story_05_performance_and_business_lift.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[09] Saved {out_path}")


# ==============================================================================
# 图 6：未见用户泛化阶梯（含折间标准差）+ 不同状态下的门控分配
# ==============================================================================
def make_story_06():
    cs = json.loads((OUT_RES / "cold_start_transfer.json").read_text(encoding="utf-8"))
    ga = json.loads((OUT_RES / "mmoe_gate_analysis.json").read_text(encoding="utf-8"))
    n_te = sum(v["n"] for v in ga["by_short_active_days"].values())

    fig = plt.figure(figsize=(16, 8.6), dpi=300, facecolor="white")
    add_story_header(
        fig,
        "未见用户泛化：加入实时会话特征带来最大跃升；软门控随用户状态变化（需结合屏蔽实验解读）",
        f"左：5 折跨用户 × 跨时间留出（测试用户未参与训练，但都是成熟账号；误差棒=折间标准差） | 右：重训 MMoE 显式互动门控（n={n_te:,}）",
        tag="⑥ 泛化与可解释机制",
    )

    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.02, 1.0],
                  left=0.055, right=0.965, top=0.815, bottom=0.145, wspace=0.35)

    # 左：5 折未见用户信息阶梯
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
    g_std = [cs["tiers"][k].get("fold_summary", {}).get("eng_global_auc", {}).get("std", 0.0) for k, _ in tier_order]
    w_std = [cs["tiers"][k].get("fold_summary", {}).get("eng_within_user_auc", {}).get("std", 0.0) for k, _ in tier_order]
    pr_aucs = [cs["tiers"][k]["test"]["eng_pr_auc"] for k, _ in tier_order]

    ax_cs.errorbar(tx, g_aucs, yerr=g_std, color=NAVY, marker="o", ms=7.5, lw=2.5, capsize=3, label="互动 Global AUC")
    ax_cs.errorbar(tx, w_aucs, yerr=w_std, color=TEAL, marker="s", ms=6.5, lw=2.2, ls="--", capsize=3, label="同用户内排序 Within-User AUC")

    for i, (gv, wv) in enumerate(zip(g_aucs, w_aucs)):
        ax_cs.text(i, gv + max(g_std[i], 0.004) + 0.008, f"{gv:.3f}", ha="center", va="bottom", fontsize=8.7, fontweight="bold",
                   color=CORAL if i == 1 else (TEAL if i == 2 else NAVY))
        ax_cs.text(i, wv - max(w_std[i], 0.004) - 0.012, f"{wv:.3f}", ha="center", va="top", fontsize=8.3, fontweight="bold", color=TEAL)

    ax_cs.scatter([1], [g_aucs[1]], color=CORAL, s=110, zorder=6)
    ax_cs.scatter([2], [g_aucs[2]], color=TEAL, s=120, zorder=6)

    d_prof = g_aucs[1] - g_aucs[0]
    y_free = (max(w_aucs[i] + w_std[i] for i in range(len(w_aucs))) + min(g_aucs[i] - g_std[i] for i in range(2, len(g_aucs)))) / 2
    # 三行窄文本放在左上空白区（x<1.3 时折线仍低于文本），避免压住 0天+画像→实时会话 的上升线段
    ax_cs.annotate(f"加入静态画像：\nGlobal AUC {g_aucs[0]:.3f} → {g_aucs[1]:.3f}\n（{d_prof:+.3f}，折间标准差约 {max(g_std[0], g_std[1]):.3f}）",
                   xy=(1, g_aucs[1]), xytext=(-0.3, max(g_aucs[0] + g_std[0], g_aucs[1] + g_std[1]) + 0.08),
                   arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.5, shrinkB=7, relpos=(0.2, 0.0)), fontsize=8.5, fontweight="bold", color=CORAL,
                   ha="left", va="bottom")
    ax_cs.annotate(f"加入实时会话：Global AUC 升至 {g_aucs[2]:.3f}\n（PR-AUC {pr_aucs[1]:.3f} → {pr_aucs[2]:.3f}，{pr_aucs[2] / max(pr_aucs[1], 1e-9):.1f} 倍）",
                   xy=(2.05, g_aucs[2] - 0.01), xytext=(2.7, y_free),
                   arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.6), fontsize=8.7, fontweight="bold", color=TEAL, va="center")

    ax_cs.set_xticks(tx)
    ax_cs.set_xticklabels([lbl for _, lbl in tier_order], fontsize=8.7)
    ax_cs.set_ylim(min(g_aucs + w_aucs) - 0.10, max(g_aucs) + 0.05)
    ax_cs.set_ylabel("未见用户 11 月测试 AUC", fontsize=9.8, color=SLATE)
    ax_cs.set_title(f"(A) 未见用户信息阶梯：实时会话 {g_aucs[2]:.3f} vs 28 天全量 {g_aucs[-1]:.3f}（Global AUC）",
                    fontsize=10.6, fontweight="bold", color=INK, loc="left", pad=10)
    ax_cs.legend(loc="lower right", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # 右：软门控随典型实时状态的分配（堆叠条 + 数据驱动标注）
    ax_gt = fig.add_subplot(gs[0, 1])
    style_ax(ax_gt, grid_axis="x")
    s0 = ga["by_short_active_days"]["0"]
    s_skip = ga["by_rt_flow_state"]["连划冷却(≥3连秒划)"]
    s_eng = ga["by_rt_flow_state"]["刚发生互动(前1条赞评)"]
    states = [
        (f"近3天未上线\n(0天活跃, n={s0['n']:,})", s0["engage"]),
        (f"连划冷却中\n(≥3连秒划, n={s_skip['n']:,})", s_skip["engage"]),
        (f"全测试集基准\n(n={n_te:,})", ga["overall_mean_by_task"]["engage"]),
        (f"刚赞评兴奋期\n(前1条互动, n={s_eng['n']:,})", s_eng["engage"]),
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
            if v >= 6.0:
                ax_gt.text(lefts[i] + v / 2, i, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        lefts += vals_e

    ax_gt.set_yticks(sy)
    ax_gt.set_yticklabels([st[0] for st in states], fontsize=8.7)
    ax_gt.set_xlim(0, 100)
    ax_gt.set_xlabel("显式互动预测时 5 专家软门控平均分配权重 (%)", fontsize=9.5, color=SLATE)
    ax_gt.set_title("(B) 不同状态下的互动门控分配（门控≠重要性，见屏蔽实验）", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)
    ax_gt.legend(loc="upper center", bbox_to_anchor=(0.48, -0.145), ncol=5, fontsize=8.0, frameon=False, columnspacing=0.9, handlelength=1.4)

    def gv(st, ek):
        v = st[1][ek]
        return (v["mean"] if isinstance(v, dict) else v) * 100

    base_st = states[2]
    # 每个状态标注相对全测试集基准“升幅最大”和“降幅最大”的专家（由数据决定，不预设哪位专家会变化）
    enames = {"realtime": "实时", "short_3d": "短期", "long_25d": "长期", "cross_prof": "跨场景画像", "content": "纯内容"}
    ecolor = {ek: ec for ek, _, ec in exp_order}
    for i in (0, 1, 3):
        diffs = {ek: gv(states[i], ek) - gv(base_st, ek) for ek, _, _ in exp_order}
        e_up = max(diffs, key=diffs.get)
        e_dn = min(diffs, key=diffs.get)
        txt = (f"升幅最大：{enames[e_up]} {gv(states[i], e_up):.1f}%（基准 {gv(base_st, e_up):.1f}%）  "
               f"降幅最大：{enames[e_dn]} {gv(states[i], e_dn):.1f}%（基准 {gv(base_st, e_dn):.1f}%）")
        ax_gt.text(1.0, i + 0.31, txt, fontsize=8.0, color=ecolor[e_up] if ecolor[e_up] != BLUE_MID else NAVY, fontweight="bold", ha="left")
    ax_gt.set_ylim(-0.52, 3.65)

    out_path = OUT_FIG / "story_06_cold_start_and_gate_brain.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[09] Saved {out_path}")


# ==============================================================================
# 图 7：端侧 7B + 云端 LLM 对照（排序精度含 CI、时长分布、精度-延迟）
# ==============================================================================
def make_story_07():
    comb = json.loads((OUT_RES / "llm_benchmark_combined.json").read_text(encoding="utf-8"))
    um = comb["unified_models"]
    sig_l = comb["significance"]
    cp = pd.read_parquet(OUT_RES / "cloud_llm_preds.parquet")
    lp = pd.read_parquet(OUT_RES / "llm_benchmark_preds.parquet")
    # 融合模型的切片预测按 te_row_idx 从最新的测试集预测中取（与 08b 合并口径一致）
    mm_now = pd.read_parquet(OUT_RES / "mmoe_test_preds_and_gates.parquet", columns=["p_rel_hybrid"])
    hy_rel_now = mm_now["p_rel_hybrid"].values[lp["te_row_idx"].values]

    llm_keys = ("local_short", "local_full", "cloud_deepseek_short", "cloud_deepseek_full")
    gaps = [(um["hybrid_50_50"]["metrics"]["eng_within_user_auc"] - um[k]["metrics"]["eng_within_user_auc"]) * 100 for k in llm_keys]
    n_wu = comb["benchmark_slice"].get("n_users_with_within_user_auc", "?")
    n_sig_g = sum(sig_l[f"hybrid_minus_{k}"]["eng_global_auc"]["significant_95"] for k in llm_keys)

    fig = plt.figure(figsize=(16, 8.6), dpi=300, facecolor="white")
    add_story_header(
        fig,
        f"大模型零样本对照：融合模型用户内 AUC 高 {min(gaps):.1f}–{max(gaps):.1f}pp（仅 {n_wu} 个用户可算，CI 宽），"
        f"Global AUC 在 {n_sig_g}/4 组对比中显著领先",
        "11 月测试集按互动率 20 分位抽取 600 条同源考题（20 人 × 30 条）· LLM 提示词中的热度比率仍为修正前计数（对专用模型偏保守）",
        tag="⑦ 端侧 7B & 云端 LLM 对照",
    )

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.0, 1.05],
                  left=0.125, right=0.965, top=0.815, bottom=0.11, wspace=0.28)

    # 左栏：Within-User AUC（含 95% CI）+ NMAE
    ax_l = fig.add_subplot(gs[0, 0])
    style_ax(ax_l, grid_axis="x")
    order_m = [
        ("cloud_deepseek_short", "云端 DeepSeek(短)", GRAY_BAR),
        ("local_short", "端侧 Qwen-7B(短)", GRAY_BAR),
        ("cloud_deepseek_full", "云端 DeepSeek(全量)", CORAL),
        ("local_full", "端侧 Qwen-7B(全量)", BLUE_MID),
        ("heuristic_rt", "强启发式(近10条)", MUTED),
        ("mmoe_gru", "自研 GRU-Attn MMoE", TEAL),
        ("hybrid_50_50", "自研 50/50 融合", NAVY),
    ]
    ys = np.arange(len(order_m))
    wus = [um[k]["metrics"]["eng_within_user_auc"] for k, _, _ in order_m]
    lo_ci = [um[k]["eng_within_user_auc_ci"][0] for k, _, _ in order_m]
    hi_ci = [um[k]["eng_within_user_auc_ci"][1] for k, _, _ in order_m]
    nmaes = [um[k]["metrics"]["rel_nmae"] for k, _, _ in order_m]
    cols = [c for _, _, c in order_m]

    ax_l.barh(ys, wus, height=0.55, color=cols,
              xerr=np.array([[w - lo for w, lo in zip(wus, lo_ci)], [h - w for w, h in zip(wus, hi_ci)]]),
              error_kw=dict(ecolor=INK, lw=1.0, capsize=3))
    for i, (wu, h, nm, c) in enumerate(zip(wus, hi_ci, nmaes, cols)):
        ax_l.text(max(h, wu) + 0.008, i, f"{wu:.3f}  | NMAE {nm:.3f}", va="center", fontsize=8.3, fontweight="bold",
                  color=NAVY if c == NAVY else (CORAL if c == CORAL else INK))
    ax_l.set_yticks(ys)
    ax_l.set_yticklabels([lbl for _, lbl, _ in order_m], fontsize=8.8)
    ax_l.set_xlim(0.30, max(hi_ci) + 0.25)
    ax_l.set_xlabel("同用户内互动排序 AUC（95% CI）| 连续时长误差 NMAE(↓)", fontsize=9.2, color=SLATE)
    ax_l.set_title(f"(A) 同题用户内排序：融合高 {min(gaps):.1f}~{max(gaps):.1f}pp", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)

    # 中栏：时长分布对比（DeepSeek 只看有效 JSON 行，避免兜底常数造成假性“坍缩”）
    ax_c = fig.add_subplot(gs[0, 1])
    style_ax(ax_c, grid_axis="y")
    mask = cp["y_rel_ratio"].values >= 0
    y_true_r = cp.loc[mask, "y_rel_ratio"].values
    ds_valid = mask & cp["cloud_deepseek_full_valid"].values.astype(bool)
    ds_r = cp.loc[ds_valid, "cloud_deepseek_full_rel"].values
    qw_r = lp.loc[lp["y_rel_ratio"].values >= 0, "llm_full_rel"].values
    hy_r = hy_rel_now[lp["y_rel_ratio"].values >= 0]

    bins = np.linspace(0, 1.0, 21)
    ax_c.hist(y_true_r, bins=bins, density=True, color=GRAY_BAR, alpha=0.65, edgecolor="white", label=f"真实分布 (std={np.std(y_true_r):.3f})")

    grid_x = np.linspace(0, 1, 200)
    kde_ds = gaussian_kde(np.clip(ds_r, 0, 1), bw_method=0.22)(grid_x)
    kde_qw = gaussian_kde(np.clip(qw_r, 0, 1), bw_method=0.22)(grid_x)
    kde_hy = gaussian_kde(np.clip(hy_r, 0, 1), bw_method=0.22)(grid_x)
    ax_c.plot(grid_x, kde_ds, color=CORAL, lw=2.3, label=f"DeepSeek(全量,有效 {ds_valid.sum()} 行) (std={np.std(ds_r):.3f})")
    ax_c.fill_between(grid_x, 0, kde_ds, color=CORAL, alpha=0.12)
    ax_c.plot(grid_x, kde_qw, color=BLUE_MID, lw=2.0, ls="--", label=f"Qwen-7B(全量) (std={np.std(qw_r):.3f})")
    ax_c.plot(grid_x, kde_hy, color=NAVY, lw=2.5, label=f"自研融合 (std={np.std(hy_r):.3f})")

    ax_c.set_xlim(0, 1.0)
    ax_c.set_ylim(0, max(kde_ds.max(), kde_qw.max(), kde_hy.max()) * 1.45)
    ax_c.set_xlabel("归一化相对观看时长 (0=秒划, 0.5=1×, 1.0=2×)", fontsize=9.0, color=SLATE)
    ax_c.set_ylabel("密度分布", fontsize=9.5, color=SLATE)
    std_t = np.std(y_true_r)
    shrink = [nm for nm, s in (("DeepSeek", np.std(ds_r)), ("Qwen", np.std(qw_r)), ("融合", np.std(hy_r))) if s < 0.6 * std_t]
    ax_c.set_title("(B) 时长分布：" + ("、".join(shrink) + " 明显向中间收缩" if shrink else "各模型离散度均低于真实分布"),
                   fontsize=10.6, fontweight="bold", color=INK, loc="left", pad=10)
    ax_c.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # 右栏：精度-延迟（log X），延迟口径不同，仅作量级参考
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
    g_all = [um[k]["metrics"]["eng_global_auc"] for k, _, _, _ in pts]
    ax_p.set_ylim(min(g_all) - 0.05, max(g_all) + 0.04)
    ax_p.set_xlabel("单条样本推理延迟 (ms，对数刻度，越左越快)", fontsize=9.0, color=SLATE)
    ax_p.set_ylabel("显式互动 Global AUC（越高越准）", fontsize=9.5, color=SLATE)
    ax_p.set_title("(C) 精度-延迟（延迟口径不同，仅作量级参考）", fontsize=10.6, fontweight="bold", color=INK, loc="left", pad=10)

    speed_note = (
        f"云端为单次 API 往返，端侧 LLM 为单条生成，专用模型为批量均摊\n"
        f"→ 工业分工：大模型做语义底座 + 小模型毫秒级在线排序"
    )
    ax_p.text(0.03, 0.04, speed_note, transform=ax_p.transAxes, fontsize=8.0, color=INK, va="bottom",
              bbox=dict(boxstyle="round,pad=0.35", facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=0.9))

    out_path = OUT_FIG / "story_07_llm_vs_specialized_pk.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[09] Saved {out_path}")


# ==============================================================================
# 图 8：按公开规则选取的案例双卡（近 3 天断档深看样本 + LLM 时长极端例及反方向例）+ 三条业务启示
# ==============================================================================
def make_story_08():
    cases_m = json.loads((OUT_RES / "case_studies.json").read_text(encoding="utf-8"))
    comb = json.loads((OUT_RES / "llm_benchmark_combined.json").read_text(encoding="utf-8"))
    ga = load_res("mmoe_gate_analysis.json")

    c = next(x for x in cases_m if x["case_key"] == "short_gap_deep")
    q = next(x for x in comb["qualitative_cases"] if x["case_key"] == "rel_llm_worse__local_full")
    qr = next(x for x in comb["qualitative_cases"] if x["case_key"] == "rel_hybrid_worse__local_full")

    fig = plt.figure(figsize=(16, 9.0), dpi=300, facecolor="white")
    add_story_header(
        fig,
        "案例透视（按公开规则选取）：近 3 天断档用户的深看样本 · LLM 时长误差最大的样本（附反方向例）",
        f"左卡：{c['uid']} 门控诊断（类内中位数样本） | 右卡：600 条 LLM 切片中的示意性极端例 {q['uid']}",
        tag="⑧ 真实案例透视与业务启示",
    )

    ax_bg = fig.add_axes([0.02, 0.03, 0.96, 0.82])
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    # ---------------- 左卡：近 3 天断档用户的深看样本 ----------------
    add_rounded_box(ax_bg, 0.015, 0.145, 0.47, 0.83, fc=BG_CARD, ec=NAVY, lw=1.6, rad=0.015)
    add_rounded_box(ax_bg, 0.015, 0.885, 0.47, 0.09, fc=NAVY, ec=NAVY, lw=1.0, rad=0.012)
    ax_bg.text(0.03, 0.932, f"病例 1：近 3 天断档、长期活跃用户的深看样本 ({c['uid']})", color="white", fontsize=10.6, fontweight="bold", va="center")

    def fmt_dur(d):
        return f"{d:.0f}s" if d is not None and d > 0 else "时长缺失"

    snip = c["video_text_snippet"].replace("\n", " ")
    ctx_l = (
        f"日期：{c['date']} | 视频文本：「{snip[:26]}{'…' if len(snip) > 26 else ''}」({fmt_dur(c['duration_sec'])})\n"
        f"当时状态：近 3 天活跃 {c['sh_active_days']} 天 · 长期活跃 {c['lg_active_days']} 天 · 近 10 条互动率 {c['rt_r10_eng_rate']*100:.0f}% · "
        f"长期语义契合 {c['sem_sim_lg_eng']:.3f}"
    )
    ax_bg.text(0.03, 0.838, ctx_l, color=INK, fontsize=8.6, va="center", linespacing=1.45)

    add_rounded_box(ax_bg, 0.03, 0.165, 0.44, 0.13, fc="white", ec=TEAL, lw=1.2, rad=0.01)
    gate_shift = c["explanation"].split("。", 1)[1] if "。" in c["explanation"] else ""
    if "：" in gate_shift:  # 在冒号处折行，避免截断门控数字
        gs_head, gs_tail = gate_shift.split("：", 1)
        gate_shift = f"{gs_head}：\n{gs_tail}"
    rel_txt = f"相对时长 {c['y_rel_ratio']:.2f}" if c["y_rel_ratio"] >= 0 else "相对时长缺失"
    cat_rate_txt = ("类内样本均为真实深看" if c["category_deep10_rate"] >= 0.999
                    else f"类内深看率 {c['category_deep10_rate']*100:.0f}%")
    res_l = (
        f"选取：该类 {c['category_n']:,} 条 / {c['category_n_users']} 人，按 MMoE 深看预测取中位数样本（{cat_rate_txt}）\n"
        f"预测 vs 真实：互动 {c['pred_eng_mmoe']*100:.1f}%（真实 {c['y_engage']}）· 深看 {c['pred_deep_mmoe']*100:.1f}%（真实 {c['y_deep10']}，{rel_txt}）\n"
        f"{gate_shift}"
    )
    ax_bg.text(0.042, 0.230, res_l, color=INK, fontsize=7.9, fontweight="bold", va="center", linespacing=1.45)

    # 该样本的深看门控 vs 全体测试样本均值
    ax_g1 = fig.add_axes([0.155, 0.335, 0.315, 0.295], facecolor="white")
    style_ax(ax_g1, grid_axis="x")
    overall_d = ga["overall_mean_by_task"]["deep10"]
    gates_l = [
        ("E4 纯内容", "gate_deep_content", "content", SLATE),
        ("E3 跨场景画像", "gate_deep_cross", "cross_prof", BLUE_MID),
        ("E2 长期", "gate_deep_long", "long_25d", TEAL),
        ("E1 短期", "gate_deep_short", "short_3d", CORAL),
        ("E0 实时", "gate_deep_rt", "realtime", NAVY),
    ]
    yg = np.arange(len(gates_l))
    gvals = [c[k] * 100 for _, k, _, _ in gates_l]
    bvals = [overall_d[e]["mean"] * 100 for _, _, e, _ in gates_l]
    ax_g1.barh(yg + 0.18, gvals, height=0.34, color=[x[3] for x in gates_l], label="该样本")
    ax_g1.barh(yg - 0.18, bvals, height=0.34, color=GRAY_BAR, label="全体测试样本均值")
    for i, (gv_, bv_) in enumerate(zip(gvals, bvals)):
        ax_g1.text(gv_ + 0.6, i + 0.18, f"{gv_:.1f}%", va="center", fontsize=8.3, fontweight="bold", color=gates_l[i][3])
        ax_g1.text(bv_ + 0.6, i - 0.18, f"{bv_:.1f}%", va="center", fontsize=7.6, color=SLATE)
    ax_g1.set_yticks(yg)
    ax_g1.set_yticklabels([x[0] for x in gates_l], fontsize=8.5)
    ax_g1.set_xlim(0, max(gvals + bvals) * 1.3)
    ax_g1.set_xlabel("深看任务软门控权重 (%)", fontsize=8.6, color=SLATE)
    ax_g1.set_title("深看任务门控：该样本 vs 全体均值（门控≠重要性）", fontsize=9.4, fontweight="bold", color=INK, loc="left", pad=6)
    ax_g1.legend(loc="lower right", fontsize=7.6, frameon=False)

    # ---------------- 右卡：LLM 相对时长误差最大的样本 ----------------
    add_rounded_box(ax_bg, 0.515, 0.145, 0.47, 0.83, fc=BG_CARD, ec=TEAL, lw=1.6, rad=0.015)
    add_rounded_box(ax_bg, 0.515, 0.885, 0.47, 0.09, fc=TEAL, ec=TEAL, lw=1.0, rad=0.012)
    ax_bg.text(0.53, 0.932, f"病例 2：相对时长 — Qwen2.5-7B 误差远大于融合模型的极端例 ({q['uid']})", color="white", fontsize=10.2, fontweight="bold", va="center")

    qtxt = q["text"].replace("\n", " ")
    ctx_r = (
        f"考题来源：11 月 600 条 LLM 同源切片 | 视频文本：「{qtxt[:24]}{'…' if len(qtxt) > 24 else ''}」({fmt_dur(q['duration_sec'])})\n"
        f"当时状态：连划 {q['rt_skip_streak']} 条 · 真实互动 {q['true_engage']} · 真实相对时长 {q['true_rel_ratio']:.2f}（≈{q['true_rel_ratio']*2:.1f}× 视频时长）"
        f" · 重复曝光 {q['is_repeat_exposure']}"
    )
    ax_bg.text(0.53, 0.838, ctx_r, color=INK, fontsize=8.6, va="center", linespacing=1.45)

    ax_g2 = fig.add_axes([0.635, 0.335, 0.325, 0.295], facecolor="white")
    style_ax(ax_g2, grid_axis="x")
    prog_items = [
        ("端侧 Qwen2.5-7B\n(全量 Prompt)", q["qwen_full_rel"] * 100, BLUE_MID),
        ("云端 DeepSeek\n(全量 Prompt)", q["deepseek_full_rel"] * 100, CORAL),
        ("自研 50/50 融合", q["hybrid_rel"] * 100, NAVY),
        ("真实观看进度", q["true_rel_ratio"] * 100, TEAL),
    ]
    yp = np.arange(len(prog_items))
    pvals = [x[1] for x in prog_items]
    ax_g2.barh(yp, pvals, height=0.46, color=[x[2] for x in prog_items])
    for i, (pl, pv, pc) in enumerate(prog_items):
        if pv < 40:
            ax_g2.text(pv + 2.0, i, f"{pv:.1f}%", va="center", fontsize=8.6, fontweight="bold", color=pc)
        else:
            ax_g2.text(pv - 3.0, i, f"{pv:.1f}%", va="center", ha="right", fontsize=9.0, fontweight="bold", color="white")
    ax_g2.set_yticks(yp)
    ax_g2.set_yticklabels([x[0] for x in prog_items], fontsize=8.4)
    ax_g2.set_xlim(0, 108)
    ax_g2.set_xlabel("归一化相对观看进度 (%，100% = 2× 视频时长)", fontsize=8.6, color=SLATE)
    ax_g2.set_title("同题预测相对观看进度对比", fontsize=9.6, fontweight="bold", color=INK, loc="left", pad=6)

    add_rounded_box(ax_bg, 0.53, 0.165, 0.44, 0.13, fc="white", ec=NAVY, lw=1.2, rad=0.01)
    res_r = (
        f"选取：{q['selection_rule']}（示意性极端例，不代表平均表现）\n"
        f"反方向例（融合误差远大于 Qwen，{qr['uid']}）：真实 {qr['true_rel_ratio']:.2f} / Qwen {qr['qwen_full_rel']:.2f} / "
        f"DeepSeek {qr['deepseek_full_rel']:.2f} / 融合 {qr['hybrid_rel']:.2f}"
    )
    ax_bg.text(0.542, 0.230, res_r, color=INK, fontsize=8.0, fontweight="bold", va="center", linespacing=1.5)

    # 底部通栏：三条业务启示
    add_rounded_box(ax_bg, 0.015, 0.012, 0.97, 0.105, fc=NAVY_LIGHT, ec=NAVY, lw=1.3, rad=0.012)
    takeaways = (
        "三条业务启示：  "
        "[1] 先验清因果边界再建模（禁用退出时间差、热度计数扣除本人行为）  |  "
        "[2] 未见用户：实时会话特征带来最大增益，静态画像增益有限  |  "
        "[3] 工程分工：大模型做语义底座 + 轻量模型毫秒级在线排序"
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
