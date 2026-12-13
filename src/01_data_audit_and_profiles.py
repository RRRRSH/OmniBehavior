"""
模块 1：OmniBehavior 全量数据质量审计、用户画像清洗与探索性可视化
-----------------------------------------------------------------
输出：
  - outputs/data/user_profiles.parquet     (200 用户结构化画像与 91 天全场景行为统计)
  - outputs/results/daily_scene_stats.csv  (91 天逐日场景事件量、活跃人数与直播交互率)
  - outputs/results/audit_summary.json     (全量体检与防泄露核查关键指标)
  - outputs/figures/fig01_live_logging_audit.png
  - outputs/figures/fig02_scene_and_video_overview.png
  - outputs/figures/fig03_user_profile_behavior.png
"""

import glob
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

# 全局中文字体与高级绘图风格
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "raw_user_data" / "zh"
OUT_DATA = BASE_DIR / "outputs" / "data"
OUT_RES = BASE_DIR / "outputs" / "results"
OUT_FIG = BASE_DIR / "outputs" / "figures"

SCENES_6 = ["视频浏览", "直播间", "商城购物", "搜索行为", "广告推荐", "电商客服对话"]
START_DATE = date(2025, 9, 1)
END_DATE = date(2025, 11, 30)
EXPLICIT_POS_ACTS = {"like", "comment", "share", "follow", "collect", "download"}


def parse_profile_text(raw: str) -> dict:
    """稳健解析 user_profile 自然语言文本，兼容异构表述与缺失。"""
    if not raw or not isinstance(raw, str) or not raw.strip():
        return {
            "has_profile": 0,
            "age_group": "unknown",
            "gender": "unknown",
            "edu": "unknown",
            "marital": "unknown",
            "has_children": "unknown",
        }
    s = raw.strip()
    # 年龄段
    age_group = "unknown"
    m_age = re.search(r"(12-17|18-23|24-30|31-40|41-49|50\+)", s)
    if m_age:
        age_group = m_age.group(1)
    elif "50岁以上" in s or "50以上" in s:
        age_group = "50+"
    elif "中年" in s:
        age_group = "31-40"

    # 性别
    if "男" in s:
        gender = "male"
    elif "女" in s:
        gender = "female"
    else:
        gender = "unknown"

    # 学历
    if "本科" in s or "硕士" in s or "博士" in s:
        edu = "bachelor_plus"
    elif "大专" in s:
        edu = "college"
    elif "高中" in s or "初中" in s or "小学" in s:
        edu = "high_school_or_below"
    else:
        edu = "unknown"

    # 婚姻/伴侣
    if "有伴侣" in s or "已婚" in s:
        marital = "partnered"
    elif "无伴侣" in s or "单身" in s or "未婚" in s:
        marital = "single"
    else:
        marital = "unknown"

    # 育儿
    if "已育" in s or "有子女" in s:
        has_children = "yes"
    elif "未育" in s or "无子女" in s:
        has_children = "no"
    else:
        has_children = "unknown"

    return {
        "has_profile": 1,
        "age_group": age_group,
        "gender": gender,
        "edu": edu,
        "marital": marital,
        "has_children": has_children,
    }


def scan_single_user(path_str: str) -> dict:
    with open(path_str, "r", encoding="utf-8") as f:
        data = json.load(f)
    uid = next(iter(data))
    uobj = data[uid]
    raw_profile = uobj.get("user_profile", "") or ""
    pinfo = parse_profile_text(raw_profile)
    history = uobj.get("action_history", [])

    scene_counts_all = Counter()
    scene_counts_91d = Counter()
    daily_counts = defaultdict(Counter)
    daily_live_acts = defaultdict(Counter)
    active_days = set()

    max_date_by_scene = {}
    out_of_range = 0

    # Video stats (91d)
    vid_n = 0
    vid_has_caption = 0
    vid_has_ocr = 0
    vid_has_asr = 0
    vid_has_dur = 0
    vid_engage = 0
    vid_like = 0
    vid_dislike = 0
    vid_deep10 = 0
    vid_comp = 0
    vid_like_with_likecnt0 = 0
    vid_like_with_likecnt_missing = 0  # like_cnt 字段缺失（统计缺失≠真实 0 赞）
    vid_play_durs = []

    # Live stats (all + audit periods)
    live_n = 0
    live_isl_true = 0
    live_isl_false = 0
    live_isl_none = 0
    live_cart = 0
    live_items_when_cart = 0
    live_items_when_nocart = 0
    live_oct19_28 = 0
    live_oct19_28_acts = Counter()
    live_nov06_30 = 0
    live_nov06_30_acts = Counter()
    live_oct19_nov04 = 0

    # Search / Mall / Ad
    mall_add_cart = 0
    mall_pay = 0
    mall_pay_nonord = 0
    ad_conv = 0

    for ev in history:
        t = ev.get("type")
        if not t:
            continue
        scene_counts_all[t] += 1
        ts = ev.get("timestamp", "")
        dstr = ts[:10] if len(ts) >= 10 else ""
        in_91d = "2025-09-01" <= dstr <= "2025-11-30"
        if not in_91d:
            out_of_range += 1
            continue

        scene_counts_91d[t] += 1
        daily_counts[dstr][t] += 1
        active_days.add(dstr)
        if t not in max_date_by_scene or dstr > max_date_by_scene[t]:
            max_date_by_scene[t] = dstr

        ctx = ev.get("context") or {}
        acts = ev.get("action") or []

        if t == "视频浏览":
            vid_n += 1
            if ctx.get("caption"):
                vid_has_caption += 1
            if ctx.get("ocr"):
                vid_has_ocr += 1
            if ctx.get("asr"):
                vid_has_asr += 1
            dur = ctx.get("duration")
            has_dur = isinstance(dur, (int, float)) and dur > 0
            if has_dur:
                vid_has_dur += 1

            pd_val = 0.0
            has_eng = False
            has_like = False
            has_dis = False
            for a in acts:
                if not isinstance(a, dict):
                    continue
                at = a.get("type")
                if at == "watch":
                    v = a.get("play_duration")
                    if isinstance(v, (int, float)) and v >= 0:
                        pd_val = float(v)
                elif at in EXPLICIT_POS_ACTS:
                    has_eng = True
                    if at == "like":
                        has_like = True
                elif at == "dislike":
                    has_dis = True

            if len(vid_play_durs) < 5000:
                vid_play_durs.append(min(pd_val, 300.0))
            if pd_val >= 10.0:
                vid_deep10 += 1
            if has_dur and pd_val >= dur:
                vid_comp += 1
            if has_eng:
                vid_engage += 1
            if has_like:
                vid_like += 1
                lc = ctx.get("like_cnt")
                if lc is None:
                    vid_like_with_likecnt_missing += 1
                elif lc == 0:
                    vid_like_with_likecnt0 += 1
            if has_dis:
                vid_dislike += 1

        elif t == "直播间":
            live_n += 1
            isl = ctx.get("is_shop_live")
            if isl is True:
                live_isl_true += 1
            elif isl is False:
                live_isl_false += 1
            else:
                live_isl_none += 1

            has_items = bool(ctx.get("items"))
            act_set = {a.get("type") for a in acts if isinstance(a, dict) and a.get("type")}
            has_cart = "click_cart" in act_set
            if has_cart:
                live_cart += 1
                if has_items:
                    live_items_when_cart += 1
            else:
                if has_items:
                    live_items_when_nocart += 1

            for an in ("click_cart", "comment", "like", "send_gift"):
                if an in act_set:
                    daily_live_acts[dstr][an] += 1

            if "2025-10-19" <= dstr <= "2025-10-28":
                live_oct19_28 += 1
                for an in act_set:
                    live_oct19_28_acts[an] += 1
            if "2025-10-19" <= dstr <= "2025-11-04":
                live_oct19_nov04 += 1
            if "2025-11-06" <= dstr <= "2025-11-30":
                live_nov06_30 += 1
                for an in act_set:
                    live_nov06_30_acts[an] += 1

        elif t == "商城购物":
            src = ctx.get("product_source")
            for a in acts:
                if not isinstance(a, dict):
                    continue
                if a.get("type") == "cart" and a.get("is_add_to_cart") is True:
                    mall_add_cart += 1
                if a.get("type") == "purchase" and a.get("is_pay") is True:
                    mall_pay += 1
                    if src not in ("订单列表页", "订单详情页"):
                        mall_pay_nonord += 1

        elif t == "广告推荐":
            if any(isinstance(a, dict) and a.get("type") in ("conversion", "purchase") for a in acts):
                ad_conv += 1

    user_row = {
        "uid": uid,
        "raw_profile": raw_profile,
        **pinfo,
        "active_days_91d": len(active_days),
        "total_events_91d": sum(scene_counts_91d.values()),
        "n_scenes_used": sum(1 for sc in SCENES_6 if scene_counts_91d[sc] > 0),
        "vid_cnt": vid_n,
        "vid_engage_cnt": vid_engage,
        "vid_engage_rate": vid_engage / vid_n if vid_n > 0 else np.nan,
        "vid_deep10_cnt": vid_deep10,
        "vid_deep10_rate": vid_deep10 / vid_n if vid_n > 0 else np.nan,
        "vid_comp_cnt": vid_comp,
        "vid_comp_rate": vid_comp / vid_has_dur if vid_has_dur > 0 else np.nan,
        "vid_med_play_dur": float(np.median(vid_play_durs)) if vid_play_durs else np.nan,
        "live_cnt": live_n,
        "live_cart_cnt": live_cart,
        "live_oct19_nov04": live_oct19_nov04,
        "live_nov06_30": live_nov06_30,
        "mall_cnt": scene_counts_91d["商城购物"],
        "search_cnt": scene_counts_91d["搜索行为"],
        "ad_cnt": scene_counts_91d["广告推荐"],
        "ad_conv_cnt": ad_conv,
        "cs_cnt": scene_counts_91d["电商客服对话"],
        "vid_max_date": max_date_by_scene.get("视频浏览"),
        "live_max_date": max_date_by_scene.get("直播间"),
    }

    return {
        "user_row": user_row,
        "scene_counts_all": dict(scene_counts_all),
        "scene_counts_91d": dict(scene_counts_91d),
        "daily_counts": {k: dict(v) for k, v in daily_counts.items()},
        "daily_live_acts": {k: dict(v) for k, v in daily_live_acts.items()},
        "out_of_range": out_of_range,
        "vid_meta": {
            "n": vid_n, "caption": vid_has_caption, "ocr": vid_has_ocr, "asr": vid_has_asr,
            "dur": vid_has_dur, "engage": vid_engage, "like": vid_like, "dislike": vid_dislike,
            "deep10": vid_deep10, "comp": vid_comp, "like_with_lc0": vid_like_with_likecnt0, "like_with_lc_missing": vid_like_with_likecnt_missing,
        },
        "live_audit": {
            "n": live_n, "isl_true": live_isl_true, "isl_false": live_isl_false, "isl_none": live_isl_none,
            "cart": live_cart, "items_cart": live_items_when_cart, "items_nocart": live_items_when_nocart,
            "oct19_28_n": live_oct19_28, "oct19_28_acts": dict(live_oct19_28_acts),
            "nov06_30_n": live_nov06_30, "nov06_30_acts": dict(live_nov06_30_acts),
        },
        "mall_audit": {"add_cart": mall_add_cart, "pay": mall_pay, "pay_nonord": mall_pay_nonord},
    }


def make_fig01_live_audit(daily_df: pd.DataFrame, u_df: pd.DataFrame, summary: dict):
    """图 1：直播间工业日志断层、分批截断与口径突变法医级审计（3 联图）。"""
    fig = plt.figure(figsize=(15, 9.2), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.36, wspace=0.26)

    # Panel A (Top full width): Daily Video vs Live events
    ax1 = fig.add_subplot(gs[0, :])
    dates = pd.to_datetime(daily_df["date"])
    c_vid = "#2563EB"
    c_live = "#DC2626"

    ln1 = ax1.plot(dates, daily_df["视频浏览"] / 1000.0, color=c_vid, lw=2.0, label="视频浏览（左轴，千条/天）")
    ax1.set_ylabel("视频浏览事件量（千条/天）", color=c_vid, fontsize=11, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=c_vid)
    ax1.set_ylim(0, 34)
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    ln2 = ax1_r.plot(dates, daily_df["直播间"], color=c_live, lw=2.2, label="直播间（右轴，条/天）")
    ax1_r.fill_between(dates, 0, daily_df["直播间"], color=c_live, alpha=0.10)
    ax1_r.set_ylabel("直播间事件量（条/天）", color=c_live, fontsize=11, fontweight="bold")
    ax1_r.tick_params(axis="y", labelcolor=c_live)
    ax1_r.set_ylim(0, 4800)
    ax1_r.spines["top"].set_visible(False)

    # Shaded anomaly zones
    ax1.axvspan(pd.Timestamp("2025-10-09"), pd.Timestamp("2025-10-17"), color="#EF4444", alpha=0.18)
    ax1.axvspan(pd.Timestamp("2025-11-06"), pd.Timestamp("2025-11-30"), color="#F59E0B", alpha=0.16)
    ax1.annotate("9 天全局断档\n(10/09–10/17, 最低 0 条)",
                 xy=(pd.Timestamp("2025-10-13"), 1.2), xytext=(pd.Timestamp("2025-09-20"), 27.5),
                 arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.5),
                 fontsize=9.5, fontweight="bold", color="#991B1B",
                 bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec="#DC2626", alpha=0.96))
    ax1.annotate("11/06 起采集暴跌 95%\n(~3,900/天 → ~190/天, 仅剩 ~32 人)",
                 xy=(pd.Timestamp("2025-11-12"), 3.0), xytext=(pd.Timestamp("2025-11-06"), 11.5),
                 arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.4),
                 fontsize=9.5, fontweight="bold", color="#92400E",
                 bbox=dict(boxstyle="round,pad=0.35", fc="#FFFBEB", ec="#D97706", alpha=0.95))

    ax1.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    lns = ln1 + ln2
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=10)
    ax1.set_title("(A) 91 天逐日事件量监控：视频浏览全程平稳 vs 直播间多次断档与 11 月断崖坍塌",
                  fontsize=12, fontweight="bold", loc="left", pad=8)

    # Panel B (Bottom Left): Last active date spike for Live vs Video
    ax2 = fig.add_subplot(gs[1, 0])
    key_dates = ["2025-10-28", "2025-11-04", "2025-11-29", "2025-11-30"]
    live_mc = u_df["live_max_date"].value_counts()
    vid_mc = u_df["vid_max_date"].value_counts()
    live_vals = [int(live_mc.get(d, 0)) for d in key_dates]
    vid_vals = [int(vid_mc.get(d, 0)) for d in key_dates]
    other_live = int(u_df["live_max_date"].notna().sum()) - sum(live_vals)
    other_vid = int(u_df["vid_max_date"].notna().sum()) - sum(vid_vals)
    labels_b = ["10-28\n(硬截断日1)", "11-04\n(硬截断日2)", "11-29", "11-30\n(正常收尾)", "其他日期"]
    live_vals.append(other_live)
    vid_vals.append(other_vid)

    x = np.arange(len(labels_b))
    w = 0.36
    b1 = ax2.bar(x - w/2, live_vals, width=w, color="#DC2626", alpha=0.85, label="直播间最后记录日")
    b2 = ax2.bar(x + w/2, vid_vals, width=w, color="#2563EB", alpha=0.85, label="视频浏览最后记录日")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax2.text(bar.get_x() + bar.get_width()/2, h + 1.8, f"{int(h)}",
                         ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_b, fontsize=9.5)
    ax2.set_ylabel("用户数（人）", fontsize=10.5)
    ax2.set_ylim(0, 142)
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=9.5)
    ax2.set_title("(B) 用户末次记录日期分布：79 人直播被分批硬截断", fontsize=11.5, fontweight="bold", loc="left", pad=8)

    # Panel C (Bottom Right): Action composition jump + leakage callout
    ax3 = fig.add_subplot(gs[1, 1])
    la = summary["live_audit"]
    acts_show = [("click_cart", "点击购物车"), ("like", "点赞"), ("comment", "评论"), ("send_gift", "打赏")]
    oct_rates = [la["oct19_28_rates"].get(k, 0.0) * 100 for k, _ in acts_show]
    nov_rates = [la["nov06_30_rates"].get(k, 0.0) * 100 for k, _ in acts_show]
    x3 = np.arange(len(acts_show))
    b3 = ax3.bar(x3 - w/2, oct_rates, width=w, color="#64748B", alpha=0.85, label="10/19–10/28 完整期 (n=38,276)")
    b4 = ax3.bar(x3 + w/2, nov_rates, width=w, color="#F59E0B", alpha=0.90, label="11/06–11/30 坍塌期 (n=4,932)")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2, h + 0.6, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels([cn for _, cn in acts_show], fontsize=10)
    ax3.set_ylabel("占当期直播记录比例 (%)", fontsize=10.5)
    ax3.set_ylim(0, 44)
    ax3.grid(axis="y", ls="--", alpha=0.35)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper left", fontsize=8.8)
    # Leakage annotation box
    ax3.text(0.98, 0.97,
             f"附加审计：字段泄露风险\ncontext.items 非空率：\n• 点击购物车=True: {la['items_rate_when_cart']*100:.1f}%\n• 点击购物车=False: {la['items_rate_when_nocart']*100:.1f}% (0条)",
             transform=ax3.transAxes, ha="right", va="top", fontsize=8.5,
             color="#7F1D1D", bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec="#EF4444", alpha=0.96))
    ax3.set_title("(C) 11 月留存直播互动率飙升 2.4–5.3 倍（口径突变）", fontsize=11.5, fontweight="bold", loc="left", pad=8)

    fig.suptitle("图 1：OmniBehavior 原始日志深度质量审计——为什么主建模必须规避直播间跨月特征",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.savefig(OUT_FIG / "fig01_live_logging_audit.png", bbox_inches="tight")
    plt.close(fig)


def make_fig02_scene_and_video(summary: dict):
    """图 2：全量 6 场景分布（对数轴 + 平稳性标注）与短视频多模态元数据/行为漏斗。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), facecolor="white")

    # Panel A: 6 scenes horizontal log bar
    sc_order = ["视频浏览", "直播间", "商城购物", "搜索行为", "广告推荐", "电商客服对话"]
    counts = [summary["scene_counts_91d"][s] for s in sc_order]
    ucov = [summary["scene_user_coverage"][s] for s in sc_order]
    colors = ["#2563EB", "#DC2626", "#059669", "#0D9488", "#6366F1", "#8B5CF6"]
    y = np.arange(len(sc_order))
    bars = ax1.barh(y, counts, color=colors, alpha=0.88, height=0.6)
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(sc_order, fontsize=11, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("91 天事件总量（对数刻度）", fontsize=10.5)
    ax1.set_xlim(500, 1.8e7)
    ax1.grid(axis="x", ls="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, cnt, u, s in zip(bars, counts, ucov, sc_order):
        tag = "存在断档截断" if s == "直播间" else "91天平稳"
        tcolor = "#B91C1C" if s == "直播间" else "#065F46"
        ax1.text(cnt * 1.18, bar.get_y() + bar.get_height()/2,
                 f"{cnt:,} 条 ({u}/200人)  [{tag}]",
                 va="center", ha="left", fontsize=9.2, fontweight="bold", color=tcolor)
    ax1.set_title("(A) 全量跨场景事件体量与 91 天采集平稳性", fontsize=12, fontweight="bold", loc="left", pad=10)

    # Panel B: Video multimodal coverage & behavior targets
    vm = summary["vid_meta"]
    vn = vm["n"]
    items = [
        ("视频标题 (Caption)", vm["caption"] / vn * 100, "#3B82F6"),
        ("视频时长 (Duration)", vm["dur"] / vn * 100, "#60A5FA"),
        ("画面文字 (OCR)", vm["ocr"] / vn * 100, "#0EA5E9"),
        ("语音转写 (ASR)", vm["asr"] / vn * 100, "#38BDF8"),
        ("深度观看 (≥10s)", vm["deep10"] / vn * 100, "#10B981"),
        ("完整播放 (≥时长)", vm["comp"] / vn * 100, "#059669"),
        ("显式正反馈互动", vm["engage"] / vn * 100, "#F59E0B"),
        ("显式负反馈 (Dislike)", vm["dislike"] / vn * 100, "#EF4444"),
    ]
    y2 = np.arange(len(items))
    vals2 = [it[1] for it in items]
    cols2 = [it[2] for it in items]
    bars2 = ax2.barh(y2, vals2, color=cols2, alpha=0.90, height=0.62)
    ax2.axhline(3.5, color="#94A3B8", ls="--", lw=1.2)
    ax2.text(78, 3.35, "▲ 多模态上下文覆盖", ha="right", va="bottom", fontsize=9, color="#1D4ED8", fontweight="bold")
    ax2.text(78, 3.70, "▼ 多维行为预测标签", ha="right", va="top", fontsize=9, color="#047857", fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([it[0] for it in items], fontsize=10)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 84)
    ax2.set_xlabel("占全部短视频曝光比例 (%)", fontsize=10.5)
    ax2.grid(axis="x", ls="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, v in zip(bars2, vals2):
        ax2.text(v + 1.0, bar.get_y() + bar.get_height()/2, f"{v:.2f}%",
                 va="center", ha="left", fontsize=9.5, fontweight="bold")
    ax2.set_title(f"(B) 短视频主干数据资产（n={vn:,} 条）", fontsize=12, fontweight="bold", loc="left", pad=10)

    fig.suptitle("图 2：OmniBehavior 跨场景资产全景与短视频多模态/多维行为标签分布",
                 fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig02_scene_and_video_overview.png", bbox_inches="tight")
    plt.close(fig)


def make_fig03_user_profiles(u_df: pd.DataFrame):
    """图 3：200 名用户人口统计画像、分群行为差异与个体异质性分布。"""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), facecolor="white")
    active_u = u_df[u_df["vid_cnt"] >= 50].copy()

    # (A) Age distribution & mean explicit engage / deep watch rate
    ax = axes[0, 0]
    age_order = ["12-17", "18-23", "24-30", "31-40", "41-49", "50+", "unknown"]
    age_labels = ["12-17", "18-23", "24-30", "31-40", "41-49", "50+", "未知"]
    age_cnts = [int((u_df["age_group"] == a).sum()) for a in age_order]
    age_eng = [active_u.loc[active_u["age_group"] == a, "vid_engage_rate"].mean() * 100 for a in age_order]
    x = np.arange(len(age_order))
    b = ax.bar(x, age_cnts, color="#3B82F6", alpha=0.75, width=0.55, label="用户人数（左轴）")
    for bar, c in zip(b, age_cnts):
        ax.text(bar.get_x() + bar.get_width()/2, c + 1.0, f"{c}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(age_labels, fontsize=9.5)
    ax.set_ylabel("用户人数", color="#1D4ED8", fontsize=10)
    ax.set_ylim(0, 76)
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.spines["top"].set_visible(False)

    ax_r = ax.twinx()
    ax_r.plot(x, age_eng, color="#D97706", marker="o", lw=2.2, ms=7, label="平均显式互动率（右轴）")
    ax_r.set_ylabel("平均显式互动率 (%)", color="#B45309", fontsize=10)
    ax_r.spines["top"].set_visible(False)
    ax.set_title("(A) 年龄分布与各年龄段视频显式互动率", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.8)

    # (B) Gender x Cross-scene engagement (Mall / Search usage rate & video engage rate)
    ax = axes[0, 1]
    g_groups = [("male", "男性"), ("female", "女性"), ("unknown", "未标注")]
    metrics = [
        ("逛商城用户占比", lambda d: (d["mall_cnt"] > 0).mean() * 100, "#10B981"),
        ("主动搜索用户占比", lambda d: (d["search_cnt"] > 0).mean() * 100, "#0EA5E9"),
        ("有广告转化占比", lambda d: (d["ad_conv_cnt"] > 0).mean() * 100, "#8B5CF6"),
        ("视频深度观看率", lambda d: d.loc[d["vid_cnt"] >= 50, "vid_deep10_rate"].mean() * 100, "#F59E0B"),
    ]
    xg = np.arange(len(g_groups))
    bw = 0.19
    for idx, (mlab, mfn, col) in enumerate(metrics):
        vals = [mfn(u_df[u_df["gender"] == g]) for g, _ in g_groups]
        bars = ax.bar(xg + (idx - 1.5)*bw, vals, width=bw, color=col, alpha=0.88, label=mlab)
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(bar.get_x() + bar.get_width()/2, v + 1.2, f"{v:.0f}%",
                        ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xg)
    ax.set_xticklabels([f"{cn}\n(n={(u_df['gender']==g).sum()})" for g, cn in g_groups], fontsize=9.8)
    ax.set_ylabel("比例 (%)", fontsize=10)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    ax.set_title("(B) 不同性别用户的跨场景使用率与视频观看深度", fontsize=11.5, fontweight="bold", loc="left", pad=8)

    # (C) Extreme user heterogeneity in explicit engagement rate
    ax = axes[1, 0]
    rates = (active_u["vid_engage_rate"].dropna() * 100).values
    bins = np.linspace(0, min(25, np.percentile(rates, 98) + 2), 26)
    ax.hist(np.clip(rates, 0, bins[-1]), bins=bins, color="#2563EB", alpha=0.78, edgecolor="white")
    med_r = np.median(rates)
    mean_r = np.mean(rates)
    ax.axvline(med_r, color="#DC2626", ls="--", lw=2.0, label=f"中位数 = {med_r:.2f}%")
    ax.axvline(mean_r, color="#D97706", ls="-.", lw=2.0, label=f"均值 = {mean_r:.2f}%")
    ax.set_xlabel("单用户短视频显式互动率（%，≥25% 截断并入右端）", fontsize=10)
    ax.set_ylabel("用户数", fontsize=10)
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=9.5)
    ax.set_title(f"(C) 个体互动率高度长尾异质（≥50 条视频用户 n={len(active_u)}）", fontsize=11.5, fontweight="bold", loc="left", pad=8)

    # (D) Scatter: User log video volume vs deep watch rate, colored by cross-scene count
    ax = axes[1, 1]
    sc = ax.scatter(np.log10(active_u["vid_cnt"] + 1), active_u["vid_deep10_rate"] * 100,
                    c=active_u["n_scenes_used"], cmap="viridis", s=45, alpha=0.82, edgecolors="white", lw=0.5)
    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("使用场景数（共 6 类）", fontsize=9.5)
    ax.set_xlabel("用户 91 天短视频浏览量（log10）", fontsize=10)
    ax.set_ylabel("用户深度观看率 ≥10s (%)", fontsize=10)
    ax.grid(True, ls="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(D) 活跃度、观看深度与跨场景广度三维散点分布", fontsize=11.5, fontweight="bold", loc="left", pad=8)

    fig.suptitle("图 3：OmniBehavior 200 名用户画像结构与个体行为高度异质性",
                 fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "fig03_user_profile_behavior.png", bbox_inches="tight")
    plt.close(fig)


def main():
    for d in (OUT_DATA, OUT_RES, OUT_FIG):
        d.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(str(RAW_DIR / "user_*.json")))
    print(f"[01] Scanning {len(files)} user JSON files in parallel...")
    with ProcessPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(scan_single_user, files))

    # 1. Build user_profiles.parquet
    u_df = pd.DataFrame([r["user_row"] for r in results])
    u_df.to_parquet(OUT_DATA / "user_profiles.parquet", index=False)
    print(f"[01] Saved {OUT_DATA / 'user_profiles.parquet'} ({len(u_df)} users)")

    # 2. Build daily_scene_stats.csv (all 91 days)
    day_ev = defaultdict(Counter)
    day_usr = defaultdict(Counter)
    day_live_act = defaultdict(Counter)
    for r in results:
        for dstr, c in r["daily_counts"].items():
            for sc, val in c.items():
                day_ev[dstr][sc] += val
                day_usr[dstr][sc] += 1
        for dstr, c in r["daily_live_acts"].items():
            day_live_act[dstr].update(c)

    daily_rows = []
    cur = START_DATE
    while cur <= END_DATE:
        ds = cur.isoformat()
        row = {"date": ds}
        for sc in SCENES_6:
            row[sc] = day_ev[ds][sc]
            row[f"{sc}_users"] = day_usr[ds][sc]
        ln = day_ev[ds]["直播间"]
        row["live_cart_rate"] = day_live_act[ds]["click_cart"] / ln if ln > 0 else np.nan
        row["live_comment_rate"] = day_live_act[ds]["comment"] / ln if ln > 0 else np.nan
        daily_rows.append(row)
        cur += timedelta(days=1)

    daily_df = pd.DataFrame(daily_rows)
    daily_df.to_csv(OUT_RES / "daily_scene_stats.csv", index=False, encoding="utf-8-sig")
    print(f"[01] Saved {OUT_RES / 'daily_scene_stats.csv'} ({len(daily_df)} days)")

    # 3. Aggregate audit_summary.json
    sc_all = Counter()
    sc_91d = Counter()
    sc_ucov = Counter()
    vid_meta = Counter()
    la_tot = Counter()
    oct_acts = Counter()
    nov_acts = Counter()
    mall_tot = Counter()

    for r in results:
        sc_all.update(r["scene_counts_all"])
        sc_91d.update(r["scene_counts_91d"])
        for sc, v in r["scene_counts_91d"].items():
            if v > 0:
                sc_ucov[sc] += 1
        vid_meta.update(r["vid_meta"])
        la = r["live_audit"]
        for k in ("n", "isl_true", "isl_false", "isl_none", "cart", "items_cart", "items_nocart", "oct19_28_n", "nov06_30_n"):
            la_tot[k] += la[k]
        oct_acts.update(la["oct19_28_acts"])
        nov_acts.update(la["nov06_30_acts"])
        mall_tot.update(r["mall_audit"])

    cart_per_u = sorted([r["user_row"]["live_cart_cnt"] for r in results if r["user_row"]["live_cart_cnt"] > 0], reverse=True)
    tot_cart = sum(cart_per_u)

    summary = {
        "n_users": len(results),
        "users_with_profile": int(u_df["has_profile"].sum()),
        "total_events_all": int(sum(sc_all.values())),
        "total_events_91d": int(sum(sc_91d.values())),
        "out_of_range_events": int(sum(r["out_of_range"] for r in results)),
        "scene_counts_all": dict(sc_all),
        "scene_counts_91d": dict(sc_91d),
        "scene_user_coverage": dict(sc_ucov),
        "vid_meta": {
            **dict(vid_meta),
            "caption_rate": vid_meta["caption"] / vid_meta["n"],
            "ocr_rate": vid_meta["ocr"] / vid_meta["n"],
            "asr_rate": vid_meta["asr"] / vid_meta["n"],
            "dur_rate": vid_meta["dur"] / vid_meta["n"],
            "engage_rate": vid_meta["engage"] / vid_meta["n"],
            "deep10_rate": vid_meta["deep10"] / vid_meta["n"],
            "comp_rate_all": vid_meta["comp"] / vid_meta["n"],
            "comp_rate_with_dur": vid_meta["comp"] / vid_meta["dur"],
            "like_with_likecnt0_rate": vid_meta["like_with_lc0"] / vid_meta["like"],
            "like_with_likecnt_missing_rate": vid_meta["like_with_lc_missing"] / vid_meta["like"],
        },
        "live_audit": {
            "total": int(la_tot["n"]),
            "isl_true": int(la_tot["isl_true"]),
            "isl_false": int(la_tot["isl_false"]),
            "isl_none": int(la_tot["isl_none"]),
            "isl_none_rate": la_tot["isl_none"] / la_tot["n"],
            "cart_total": int(tot_cart),
            "cart_positive_users": len(cart_per_u),
            "cart_top1_share": cart_per_u[0] / tot_cart,
            "cart_top5_share": sum(cart_per_u[:5]) / tot_cart,
            "cart_top10_share": sum(cart_per_u[:10]) / tot_cart,
            "items_rate_when_cart": la_tot["items_cart"] / tot_cart,
            "items_rate_when_nocart": la_tot["items_nocart"] / (la_tot["n"] - tot_cart),
            "cutoff_10_28_users": int((u_df["live_max_date"] == "2025-10-28").sum()),
            "cutoff_11_04_users": int((u_df["live_max_date"] == "2025-11-04").sum()),
            "oct19_nov04_ge20_dropped_zero_nov": int(((u_df["live_oct19_nov04"] >= 20) & (u_df["live_nov06_30"] == 0)).sum()),
            "oct19_28_n": int(la_tot["oct19_28_n"]),
            "nov06_30_n": int(la_tot["nov06_30_n"]),
            "oct19_28_rates": {k: oct_acts[k] / la_tot["oct19_28_n"] for k in ("click_cart", "like", "comment", "send_gift")},
            "nov06_30_rates": {k: nov_acts[k] / la_tot["nov06_30_n"] for k in ("click_cart", "like", "comment", "send_gift")},
        },
        "mall_audit": dict(mall_tot),
        "profile_counts": {
            "age_group": u_df["age_group"].value_counts().to_dict(),
            "gender": u_df["gender"].value_counts().to_dict(),
            "edu": u_df["edu"].value_counts().to_dict(),
            "marital": u_df["marital"].value_counts().to_dict(),
            "has_children": u_df["has_children"].value_counts().to_dict(),
        },
    }

    with open(OUT_RES / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[01] Saved {OUT_RES / 'audit_summary.json'}")

    # 4. Generate 3 high-res Chinese figures
    make_fig01_live_audit(daily_df, u_df, summary)
    make_fig02_scene_and_video(summary)
    make_fig03_user_profiles(u_df)
    print(f"[01] Saved 3 figures to {OUT_FIG}")


if __name__ == "__main__":
    main()
