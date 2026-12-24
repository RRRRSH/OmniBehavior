"""Shared result tables for the chapter figures and the written report."""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "outputs" / "results"
TASKS = ("eng_within_user_auc", "deep_within_user_auc", "rel_nmae")
HEAD = ["模型", "互动 AUC ↑", "深看 AUC ↑", "时长 NMAE ↓"]
ARCH = [
    ("A  单塔 MLP", "single_mlp_tronly", "blend_mlp_tronly"),
    ("B  单塔 GRU-Attention", "single_mlp_gru_attn_tronly", "blend_mlp_gru_tronly"),
    ("C  固定权重五专家", "fixed_blend_tronly", "blend_fixed_tronly"),
    ("D  五专家 MMoE", "soft_gated_mmoe_tronly", "blend_mmoe_tronly"),
]
REFIT = [
    ("LightGBM", "gbdt_full"), ("B 单塔 GRU-Attention", "mlp_gru_refit"),
    ("D 五专家 MMoE", "mmoe_refit"), ("LightGBM + B", "hybrid_mlp_gru"),
    ("LightGBM + D（主模型）", "hybrid"),
]


def metrics(row):
    return [f"{row[k]:.4f}" for k in TASKS]


def tables(rob):
    m = rob["unified_blend_train_only_metrics"]
    r = rob["refit_comparison_metrics"]
    no = json.loads((RESULTS / "no_popularity_sensitivity.json").read_text(encoding="utf8"))["models"]
    return {
        "arch": [HEAD] + [[name, *metrics(m[k])] for name, k, _ in ARCH],
        "blend": [HEAD] + [[name, *metrics(m[k])] for name, _, k in ARCH],
        "refit": [HEAD] + [[name, *metrics(r[k])] for name, k in REFIT],
        "nopop": [HEAD] + [[name, *metrics(no[k]["test"])] for name, k in [
            ("无热度 LightGBM", "gbdt_nopop_refit"), ("无热度 MMoE", "mmoe_nopop_refit"),
            ("无热度主模型", "hybrid_nopop_50_50")]] + [["完整主模型", *metrics(r["hybrid"])]],
    }


def comparison_report(rob):
    t = tables(rob)
    lines = []
    add = lines.append

    def table(rows):
        add("")
        for i, row in enumerate(rows):
            add("| " + " | ".join(row) + " |")
            if i == 0:
                add("|---|" + "---:|" * (len(row)-1))
        add("")

    traditional = RESULTS / "traditional"
    paired = traditional / "hybrid_vs_recent.json"
    if paired.is_file():
        def read(path):
            return json.loads(path.read_text(encoding="utf8"))

        baselines = read(traditional / "metrics.json")["models"]
        stats = read(paired)
        main = rob["refit_comparison_metrics"]["hybrid"]
        add("## 三个预测任务和建模依据")
        add("")
        add("一条样本对应一次视频浏览。互动标签在点赞、评论、分享、关注、收藏、下载任一发生时取 1。深看标签在播放达到 10 秒时取 1。相对时长目标为 min(播放秒数 / max(片长秒数, 1), 2) / 2，片长缺失或非正时排除。观看一条 60 秒视频 15 秒且没有互动时，三个标签分别为 0、1、0.125。")
        add("")
        eda_path = RESULTS.parent / "eda/analysis.json"
        if eda_path.is_file():
            eda = read(eda_path)
            targets = eda["targets"]
            recent = eda["recent"]["train"]["deep"]
            history = eda["history"]
            add(f"- 91 天全量视频中，{targets['deep_without_eng']:.1%} 的深看没有互动，{targets['eng_without_deep']:.1%} 的互动发生在未满 10 秒的记录中。三个任务分别描述主动行为、绝对停留和相对观看程度。")
            add(f"- 在训练期，按同一用户分组，前 10 条深看从 0 至 1 次变为 8 至 10 次时，下一条深看率从 {recent['matched'][0]:.1%} 升至 {recent['matched'][-1]:.1%}。该关联也可能包含推荐内容的连续性。")
            add(f"- 在 {history['days']:,} 个用户日上，用近 3 天与此前 25 天深看率的均值估计当日深看率，平均绝对误差为 {100*history['mae']['avg']:.2f} 个百分点。日级估计与单条视频排序分开评价。")
            add("- [五项探索性分析](outputs/eda/index.html)使用训练期的相似度分组说明特征选择依据。下文第三节使用测试集上的配对 AUC 比较语义来源。")
            add("")
        add("## 特征增量与完整系统表现")
        add("")
        add("第 15 页固定 LightGBM 三配置集成，Basic 使用视频与时间属性、校正热度、画像及近 3 天行为。Recent 增加最近 10 条的六项统计。Full 再加入更丰富的历史、文本语义、跨场景和交叉特征。两项 AUC 均按用户等权计算。")
        table([HEAD] + [[f"{name}（{dim} 维）", *metrics(baselines['lgb_' + name])] for name, dim in [("Basic",66),("Recent",72),("Full",247)]])
        add("[传统模型实验](outputs/results/traditional/report.md)给出每一步的配对区间。Full 重训中断后复用了原 04 脚本的同协议预测，并核对测试标签与融合关系。第 22 页用 Full 和独立 MMoE 检验融合本身。")
        add("")
        add("第 24 页比较四套方案在相同测试曝光上的结果。这里的差异包含输入和模型两方面，不能全部归因于融合。")
        table([HEAD] + [[name, *metrics(baselines[k])] for name,k in [("LR / Ridge（66 维）","linear_Basic"),("随机森林（66 维）","forest_Basic"),("LightGBM-Recent（72 维）","lgb_Recent")]] + [["本文模型（247 维及序列）", *metrics(main)]])
        rows = [["本文减 Recent", "绝对差", "用户级 95% 区间"]]
        for label,k in zip(HEAD[1:],TASKS):
            d = stats[k]
            if abs(main[k] - baselines['lgb_Recent'][k] - d['diff']) > 1e-7:
                raise ValueError("Predictions changed. Rerun 16_compare_hybrid_recent.py")
            rows.append([label, f"{d['diff']:+.5f}", f"[{d['ci_low']:+.5f}, {d['ci_high']:+.5f}]"])
        table(rows)
        add(f"相对 Recent 的时长误差降幅为 {stats['relative_error_reduction']:.2%}。三项差值区间均未跨零。该对照在查看早期结果后补充，未校正多重比较。[检验结果](outputs/results/traditional/hybrid_vs_recent.json)")
        add("")
    supplement = RESULTS / "validation_v4/report.md"
    if supplement.exists() and not json.loads((supplement.parent/"evaluation.json").read_text(encoding="utf8"))["pending"]:
        add(supplement.read_text(encoding="utf8").replace("# 用户多维反馈预测补充验证","## V4 补充验证").replace("## E","### E"))
        add("")
    add("## 主模型的选择与简化对照")
    add("")
    add("全文以 LightGBM 与五专家 GRU-Attention MMoE 的等权融合（D 融合）为主模型。专家屏蔽、案例、无热度实验和大模型对照均沿用这一架构。B 融合用单塔 GRU-Attention 替换五专家网络，作为审阅初步测试结果后追加的探索性对照。下表的两个 AUC 均为用户内等权均值。")
    add("")
    add("### 四种网络如何利用近期行为")
    add("")
    add("各网络使用相同的 3 个随机种子，在训练集上拟合，验证集早停。第一张表比较独立网络。")
    table(t["arch"])
    add("A 使用表格特征。B 增加最近 12 条行为的 GRU 编码和候选内容注意力，深看 AUC 提高 0.0078，95% CI [0.0045, 0.0116]。这项实验同时改变输入和参数量，无法分别归因于注意力、GRU 或序列顺序。C 改用分组专家，D 进一步引入动态门控。C 相对 B 的深看增量未达到显著，D 相对 C 下降约 0.0030。")
    add("")
    add("下表将各网络与同一训练集版 LightGBM 集成等权融合。各列仍使用同一测试集。")
    table(t["blend"])
    add("### 正式重训后的五模型比较")
    add("")
    add("树模型在训练期内部留出样本选轮，神经网络用验证集早停，再合并训练集和验证集重训。B 的三个种子分别训练 12、13、8 轮。两套融合都取各任务预测的算术平均。")
    table(t["refit"])
    add("互动补充指标如下。第一列分数排除了与近期正反馈文本高度相似的曝光。该筛选不验证视频 ID 是否相同。")
    extra = [["模型", "剔除高相似曝光后的用户内 AUC", "Global AUC", "PR-AUC"]]
    for name, key in REFIT:
        item = rob["refit_comparison_metrics"][key]
        extra.append([name] + [f"{item[k]:.4f}" for k in ("eng_within_user_auc_norepeat", "eng_global_auc", "eng_pr_auc")])
    table(extra)
    add("下表给出前者减后者的差值和用户级 Bootstrap 95% 区间。AUC 为正、NMAE 为负时前者更好。用户内 AUC 重抽 2,000 次，NMAE 按用户整群重抽 1,000 次。所有配对检验均未做多重比较校正。")
    sig = rob["significance"]["main_refit_comparison"]
    rows = [["对照", "互动 AUC", "深看 AUC", "时长 NMAE"]]
    for name, k in [
        ("B 融合 − LightGBM", "hybrid_mlp_gru_vs_gbdt_full"),
        ("B 融合 − B", "hybrid_mlp_gru_vs_mlp_gru_refit"),
        ("B 融合 − D 融合", "hybrid_mlp_gru_vs_hybrid_mmoe"),
        ("B − D", "mlp_gru_refit_vs_mmoe_refit"),
        ("B − LightGBM", "mlp_gru_refit_vs_gbdt_full"),
        ("B 融合 − 近 10 条启发式", "hybrid_mlp_gru_vs_heuristic_realtime"),
    ]:
        rows.append([name] + [f"{d['diff']:+.5f} [{d['ci_low']:+.5f}, {d['ci_high']:+.5f}]" for d in (sig[k][m] for m in TASKS)])
    table(rows)
    add("两种融合在深看上均显著超过各自的两个组成模型。互动排序由 LightGBM 取得最高点估计。时长方面，两种融合相对各自神经网络的改善均不显著。两种融合的三个主指标及互动 Global AUC、PR-AUC 均未检出显著差异，尚未做等效性检验。B 将单个网络参数从 484,086 减至 340,468，减少 29.7%。此比例不涵盖树模型或文本编码器，也不能推算线上延迟。")
    add("")
    add("### 去掉全站热度后，深看增益仍可见")
    table(t["nopop"])
    add("从所有分支移除 12 个热度字段和 3 个交叉项后，用 232 维输入重训 D 架构。无热度融合的深看 AUC 比无热度树模型高 0.0058，比无热度 MMoE 高 0.0048，两项配对区间均不含零。该实验只能检验对热度快照的依赖，退出时间特征和跨场景事件先后仍需核查。")
    add("")
    add("### 窗口、语义与标签复核")
    add("")
    spans = rob["rolling_sequence_timespan"]["all_post_warmup_videos"]
    s12, s25 = [spans[k]["history_span"] for k in ("last_12_seq", "last_25_buf")]
    add(f"- 预热后全量视频中，有足够历史的最近 12 条和 25 条记录自身跨度中位数分别为 {s12['median_min']:.1f} 和 {s25['median_min']:.1f} 分钟，超过 30 分钟的比例分别为 {s12['share_gt_30m']:.1%} 和 {s25['share_gt_30m']:.1%}。队列可以跨日。")
    add("- 搜索后前 10 条与其余曝光在同用户内比较，96 人的互动与深看差异均未达显著。固定这批人后，窗口从 10 条扩大至 11 条，深看差值仅变化约 −0.09 个百分点。4 个窗口与 3 种门槛的探索性分析显示结果对入选条件敏感。")
    add("- 大模型提示词少列下载。600 条切片有 2 条仅下载正例。保留全部曝光并将其改为负例后，主模型、Qwen、DeepSeek 互动用户内 AUC 分别为 0.8433、0.7055、0.6567。该复核固定了预测，未测试更改提示词后的输出。")
    add("- 仅看 DeepSeek 全量上下文输出合法 JSON 的 465 条，主模型与 DeepSeek 的互动用户内 AUC 分别为 0.8519 和 0.6826，时长 NMAE 分别为 0.1470 和 0.2139。")
    add("")
    return lines
