# 基于多时间尺度行为特征的短视频用户多维反馈预测研究

**推荐系统已经选好一条视频。给定这条视频和用户此前的行为，我们能否预测他会不会互动、会不会看满 10 秒，以及会看多大比例？** 本项目研究一次曝光后的用户反馈，不负责从视频库挑选下一条视频。

我们用快手 OmniBehavior 中文日志做离线实验。最清楚的发现是，**最近几条视频的行为很有用**。只增加最近 10 条的六项统计，互动用户内 AUC 就从 0.6391 提高到 0.7224。进一步利用完整特征后，树模型本身已能很好地预测互动。把树模型与序列网络结合，最明确的额外收益出现在深看排序上。

## 0. 第一次接手项目

**负责 PPT 的同学从 [PPT 制作交接指南](PPT制作交接指南.md) 开始。** 直接编辑 [北邮版 V4.1 演示文稿（28 页）](outputs/OmniBehavior_BUPT_v4_1.pptx) 的副本即可。制作和排练不需要安装 Python、下载用户日志或重新训练。

| 你要做什么 | 打开哪份材料 |
|---|---|
| 快速理解汇报顺序、图表和数字 | [制作交接指南](PPT制作交接指南.md) · [逐页讲稿](presentation_guide.md) |
| 替换配图、准备老师追问 | [新版配图](outputs/figures/defense_v4/) · [按页查图与 28 个答辩问题](ppt_outline_and_qa.md) |
| 查原始数据分布和标签 | [五项探索性分析](outputs/eda/index.html)（下载后在浏览器打开） |
| 核对性能、样本量和置信区间 | [实验总报告](experiment_report.md) · [传统基线](outputs/results/traditional/report.md) · [V4 补充验证](outputs/results/validation_v4/report.md) |
| 核对某个实验的详细数字 | [本文与 Recent 的配对检验](outputs/results/traditional/hybrid_vs_recent.json) · [逐折结果](outputs/results/validation_v4/evaluation.json) · [特征依赖](outputs/results/validation_v4/dependencies.json) |

## 1. 为什么需要三个预测目标

一条样本对应一名用户浏览一条候选视频。输入来自前序行为、用户画像和候选视频属性。当前播放秒数和本次互动用于生成标签。以一条 60 秒的视频为例，用户播放了 15 秒，未发生任何互动。

| 目标 | 标签定义 | 示例标签 | 评价指标 |
|---|---|---:|---|
| 显式互动 | 点赞、评论、分享、关注、收藏、下载中任一发生记 1，均未发生记 0 | 0 | 用户内 AUC ↑ |
| 深度观看 | 播放至少 10 秒记 1，否则记 0 | 1 | 用户内 AUC ↑ |
| 相对观看时长 | 播放秒数除以片长，比例封顶为 2，再除以 2 | 0.125 | NMAE ↓ |

片长缺失或非正的样本不参与时长回归，有效片长的分母最低取 1 秒。完整播放一遍对应 0.5，播放两遍或更多对应 1。NMAE 在这里是归一化目标上的平均绝对误差，单位并非秒。

全量短视频记录中，**95.5% 的深看没有互动，49.1% 的互动发生在播放不足 10 秒的记录中**。同样看 15 秒，对于 15 秒和 5 分钟的视频也意味着不同的观看程度。这些差异解释了为什么要分别评价三个任务。是否值得联合训练，另做实验检验。

## 2. 从真实记录到预测样本

2025 年 9 月 1 日至 11 月 30 日，200 名用户在 91 天内留下 **2,119,502 条事件**，覆盖短视频、直播、商城、搜索、广告和客服。短视频共 1,945,331 条，占 91.8%，有 187 名用户参与。直播记录曾连续断档 9 天，因此主任务选择记录较连续的短视频。数据适合观察同一个人的高频行为变化，独立用户数量限制了对整个平台的外推。

- **整理记录。** 按用户和时间串联场景。视频有标题、画面文字、语音转写、片长与反馈，搜索有查询词与点击，商城有商品信息和加购、支付标记。
- **构造样本。** 前 14 天预热。训练期每 2 条视频抽 1 条，验证和测试期每 8 条抽 1 条。历史统计仍利用抽样前的记录。最终得到 519,820 条样本。
- **控制事后信息。** 视频时间戳接近退出时刻，禁用本次退出与上次退出的时间差。校正可识别的本人行为，删除无法校正的部分计数，并另做无热度实验。热度快照、退出小时和场景事件先后仍有残余风险。

## 3. 模型为什么这样设计

近期记录可能反映连看或连划的状态，短期统计反映最近几天的变化，长期统计提供个人基准。我们还希望区分用户在其他场景的活动和视频本身的吸引力。由此形成五类输入。

| 数据线索 | 怎样构建输入 | 神经网络中的对应模块 |
|---|---|---|
| 最近 10 条中深看 0–1 次和 8–10 次时，下一条深看率分别为 23.4% 和 65.7% | 最近 12 条有序记录及最多 25 条滚动统计，可以跨日 | E0 近期专家，用 GRU 读顺序，用候选内容引导注意力 |
| 22.3% 的有效用户日中，长短期深看率相差至少 10 个百分点 | 近 3 个完整自然日的反馈率与文本匹配 | E1 短期专家 |
| 两段历史的深看率取均值，估计当天深看率时误差更小 | 近 3 天之前的 25 天，统计习惯和分片长偏好 | E2 长期专家 |
| 搜索、商城文本与深看率的关联方向不同于视频文本 | 单独整理跨场景活动与画像 | E3 场景与画像专家 |
| 候选视频越像此前观看的视频，深看率总体越高 | BGE 中文文本向量、视频属性与校正后的热度 | E4 内容专家，内容编码也供其他专家使用 |

[查看完整架构图](outputs/figures/defense_v4/p12_architecture.png)

**树分支**用 247 维表格特征，分别为三个任务训练 LightGBM 集成。**神经网络分支**额外读取 12 × 10 的有序行为序列。五个专家输出向量，三个任务根据用户状态分别计算权重，组合专家表示并加入共享旁路，最后各自预测。每个任务取两条分支预测值的算术平均。

假设是三个任务可能共享信息，又可能依赖不同的历史。动态门控是否有效、共享能否节省参数、双分支是否互补，都需要单独验证。

## 4. 哪些设计得到了实验支持

| 问题 | 对照与页码 | 可以说到哪一步 |
|---|---|---|
| 近期信息和其余特征有用吗？ | 第 15 页，固定 LightGBM 比较 Basic、Recent、Full | 互动 AUC 依次为 0.6391、0.7224、0.7658，两步均有增益 |
| 三个时间尺度都必要吗？ | 第 16 页，两个分支同步删除对应历史并重训 | 去掉近期行为后互动 AUC 下降 0.1122。已有近期信息时，三尺度相对仅近期的三个增益均未达显著 |
| 文本和跨场景信息贡献相同吗？ | 第 17 页，标准树模型分组消融 | 去掉中文语义后深看 AUC 下降约 0.005。跨场景特征对排序的额外增益较小 |
| 哪个专家影响最大？ | 第 18 页，逐个屏蔽已训练专家 | 近期专家影响最大。门控权重不能直接当作贡献率 |
| 原始顺序有用吗？ | 第 19–20 页，结构对照和打乱重训 | 单塔和五专家网络保留顺序时，深看 AUC 分别高 0.00352、0.00274。动态门控未显示稳定的额外优势 |
| 三个任务值得共享主干吗？ | 第 21 页，独立三网络与共享网络 | 五专家网络有效训练参数合计减少 65.2%，三项精度差异均未达显著。不能据此推算延迟或证明等效 |
| 融合是否值得？ | 第 22 页，两个分支与等权融合，另做无热度重训 | 深看同时优于两个分支。互动没有显著超过完整树模型，时长没有显著超过独立网络 |

第 7 页研究每天的平均深看率，第 16 页预测单条曝光，任务和已有输入都不同。数据中的关联是设计动机，模型对照才回答新增模块能带来多少改善。

## 5. 如何读最终结果

正式实验在 9 月 15 日至 10 月 26 日训练，10 月 27 日至 11 月 2 日验证，选轮后合并重训。11 月 3 至 30 日测试集有 171 人、86,915 条曝光。互动和深看在每位用户内部计算 AUC 后等权平均，分别有 99、123 人满足样本条件。时长误差按 60,284 条有效曝光计算。

| 正式重训方案 | 互动用户内 AUC ↑ | 深看用户内 AUC ↑ | 时长 NMAE ↓ |
|---|---:|---:|---:|
| LightGBM-Recent，72 维增强基线 | 0.7224 | 0.7105 | 0.1412 |
| LightGBM-Full，247 维树分支 | **0.7658** | 0.7357 | 0.1377 |
| 独立五专家网络 MMoE | 0.7444 | 0.7358 | 0.1353 |
| **本文主模型，Full 与 MMoE 各占一半** | 0.7622 | **0.7396** | **0.1351** |

**第 24 页比较整套方案。** 相对 Recent，互动和深看 AUC 分别提高 0.0398 和 0.0291，时长误差相对降低 4.31%。这些差异包含输入特征和模型结构的共同作用。单看融合，第 22 页相对 Full 的深看 AUC 增益是 0.0039。

**两个扩展实验分开读。** 第 25 页只在 600 条曝光上比较专用模型和零样本大模型。第 26 页展示[完整融合模型八档曲线](outputs/results/validation_v4/ladder/report.md)。加入近期行为后互动用户内 AUC 由 0.6196 升至 0.7444，28 天全量为 0.7559。

显著性来自用户级配对 Bootstrap 95% 区间，未做多重比较校正。部分对照在查看早期测试结果后追加，应按探索性结果理解。部署成本与线上收益仍需实测。

## 6. 汇报交接

按 **数据发现（4–9 页）— 模型设计（11–12 页）— 逐项验证（14–22 页）— 系统比较与结论（24–28 页）** 组织材料。讲述时始终区分用户反馈预测与视频召回。需要换图、查数、调整页序时，参见 [PPT 制作交接指南](PPT制作交接指南.md)。

以下面向开发与复现。仅参与 PPT 制作可读到这里。

## 7. 项目目录与代码

```text
OmniBehavior/
├── README.md                        # 本使用指南
├── PPT制作交接指南.md               # 按页制作、换图与交付检查
├── ppt_outline_and_qa.md            # 逐页图索引与答辩问题
├── presentation_guide.md            # ★ 汇报组必看：28 页逐页讲稿
├── experiment_report.md             # 自动汇总的完整实验报告（全部指标表、消融、业务 Lift 与案例）
├── topic-discussion.md              # 选题演进、与原论文差异化定位与分工计划
├── raw_user_data/zh/                # [不入库，约 3.35 GiB] 200 名快手用户原始中文日志（需单独下载）
├── src/
│   ├── utils_eval.py                # 247 维特征分组、热度计数扣除本人行为、重复曝光标记、评估器与用户级显著性检验
│   ├── 01_data_audit_and_profiles.py # 模块 1：全量日志体检、直播断层/泄露审计、画像清洗与 fig01–03
│   ├── 02_build_dataset.py          # 4倍扩容训练集（41.5万）+ 同口径验证/测试集 + 负反馈/认证/分时长桶习惯
│   ├── 02b_extract_realtime_session.py # 4 场景实时序列（只用曝光前已完结行为）+ rt_seq_12.npz(12×10) + 跨场景统计
│   ├── 03_encode_text_embeddings.py # GPU (CUDA) BAAI/bge-small-zh-v1.5 编码 45.4 万文本与因果语义匹配
│   ├── 04_train_baselines_and_ablation.py # 启发式/线性/LightGBM 基线、3深度集成（train-only 与重训）、12组消融、切片A/B与模型敏感度
│   ├── 05_train_mmoe.py             # 单塔MLP/单塔GRU-Attention/静态加权/动态门控 MMoE（统一3种子 train-only）、重训、50/50 融合、案例与专家屏蔽实验
│   ├── 06_cold_start_transfer.py    # 旧版 LightGBM 五折信息阶梯（非融合模型）
│   ├── 07_generate_report_figures.py # 生成 fig00、fig04–fig09 高清图并自动产出 experiment_report.md
│   ├── 08_llm_benchmark_comparison.py # 冻结 600 条零样本切片 + 端侧 Qwen2.5-7B (4-bit) 对照基准
│   ├── 08b_cloud_llm_benchmark.py   # 云端 DeepSeek-Flash 对照 + 按最新预测重算的合并汇总、置信区间与 fig10
│   ├── 09_generate_story_figures.py # ★ 围绕业务主线生成 8 张叙事 PPT 图表 (story_01–story_08)
│   ├── 10_significance_and_robustness.py # 计数泄露审计、重复曝光、曝光量分桶、逐周稳定性、搜索效应用户内复核与配对显著性
│   ├── 11_generate_ppt_figures.py    # 历史技术附图（V4 使用 defense/）
│   ├── 12_no_popularity_sensitivity.py # 无热度主模型重训及配对检验
│   ├── 13_explore_behavior.py        # 训练期探索与全量标签分布
│   ├── 14_traditional_baselines.py   # 传统基线和三组特征对照
│   ├── 15_baseline_report.py         # 指标复核与传统基线报告
│   ├── 16_compare_hybrid_recent.py   # 主系统与 Recent 的用户配对区间
│   ├── 17_validation.py              # 多任务、顺序、时间尺度及五折留出训练
│   ├── 18_validation_report.py       # 从断点重算补充实验指标和配对区间
│   ├── 19_unseen_curve.py            # 完整融合的未见用户分档实验
│   ├── defense/                      # 新版模板、数据图与演讲备注生成代码
│   └── report_comparisons.py          # 报告和章节图共用的模型对照表
└── outputs/
    ├── OmniBehavior_BUPT_v4_1.pptx     # 28 页课堂汇报，含演讲备注
    ├── data/                        # 已附带全部 Parquet 特征表与压缩有序序列张量 rt_seq_12.npz（免下原始数据直接建模）
    ├── results/                     # 全部 JSON / NPZ / Parquet 实验结果、预测、门控分析与 robustness_audit.json
    └── figures/                     # defense_v4/ 下为新版配图，ppt/ 为旧版技术素材
```

---

## 8. 环境配置与实验复现

### 1. 复用已有预测更新报告

使用[第 12 页架构图](outputs/figures/defense_v4/p12_architecture.png)、[第 24 页整体对照](outputs/figures/defense_v4/p24_systems.png)及[按页索引](ppt_outline_and_qa.md)。14 张原生图表的工作簿嵌在 PPT 内。第 25 页使用 600 条分层切片，第 26 页使用完整融合模型做五折未见用户检验。两者都不与第 24 页直接混排。早期 PPT、story 系列和旧版 fig10 留作历史参考。

使用现有预测重算配对统计及更新实验报告可运行以下命令。PPT 和独立图片使用 [defense 构建流程](src/defense/README.md)。

```bash
python src/16_compare_hybrid_recent.py
python src/07_generate_report_figures.py
```

序列跨度和五类互动审计依赖原始日志。未下载原始日志时请保留已有完整审计文件，重新运行统计脚本前先备份结果。大模型对照依赖仓库中的预测文件。

### 2. 开发队友 — 路线 A：直接用仓库内置特征表跑模型/调参（免下 3.35 GB 原始数据）
本仓库已在 `outputs/data/` 内附带除 `unique_text_embs_f16.npy`（443.7 MB，超 GitHub 单文件 100 MB 限制）外的全部核心特征与序列文件（`dataset_tabular.parquet`、`text_features.parquet`、`realtime_features.parquet`、`rt_seq_12.npz`、`unique_texts.parquet`、`daily_text_events.parquet`、`user_profiles.parquet`）。

配置好 Python 3.10+ 环境（安装依赖：`pip install numpy pandas scipy scikit-learn lightgbm pyarrow matplotlib torch transformers`）后，直接运行建模与出图脚本即可（无 GPU 时 05 会自动用 CPU，耗时更长，17 号神经网络另需 CUDA）：

```bash
python src/04_train_baselines_and_ablation.py   # 启发式/线性/LightGBM 基线 + 深度集成（train-only 与重训）+ 12组消融
python src/05_train_mmoe.py                     # 统一 3 种子协议的 MMoE 阶梯、重训、50/50 融合、案例与专家屏蔽
python src/06_cold_start_transfer.py            # 5 折未见用户泛化阶梯
python src/08b_cloud_llm_benchmark.py --merge-only  # 用最新预测重算 LLM 对照（不重新调用大模型）与 fig10
python src/05_train_mmoe.py --only-refit-single-gru-attn
python src/12_no_popularity_sensitivity.py
python src/10_significance_and_robustness.py --require-four-stage --require-mlp-gru-refit
python src/14_traditional_baselines.py
python src/15_baseline_report.py
python src/16_compare_hybrid_recent.py
python src/07_generate_report_figures.py        # 刷新 fig00、fig04–09 与 experiment_report.md
python src/11_generate_ppt_figures.py
```

### 3. 开发队友 — 路线 B：从原始日志重建特征与主实验
如需自行重跑数据审计（`01`）、修改抽样/特征构造（`02`、`02b`）或重新编码 BGE 向量（`03`），请先下载中文版原始用户日志（200 个 JSON，约 3.35 GiB）到 `raw_user_data/zh/`：

```bash
pip install -U huggingface_hub
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='jiawei-ucas/OmniBehavior',
    repo_type='dataset',
    allow_patterns='raw_user_data/zh/*.json',
    local_dir='.'
)
"
```

放好 `raw_user_data/zh/user_001.json` ～ `user_200.json` 后，按以下顺序从零复现：

```bash
python src/01_data_audit_and_profiles.py        # 全量审计、画像表与 fig01–03
python src/02_build_dataset.py                  # 4倍扩容建模表（519,820行）与文本去重
python src/03_encode_text_embeddings.py         # GPU BGE 编码 45.4 万文本与因果语义匹配
python src/02b_extract_realtime_session.py      # 4 场景实时序列 + rt_seq_12.npz
python src/13_explore_behavior.py
python src/04_train_baselines_and_ablation.py   # LightGBM 深度集成、12 组消融与模型敏感度
python src/05_train_mmoe.py                     # GRU-Attn 软门控 MMoE 阶梯与 50/50 融合
python src/06_cold_start_transfer.py            # 5 折未见用户泛化阶梯
python src/08b_cloud_llm_benchmark.py --merge-only  # 重算 LLM 对照（需已有 08/08b 的 LLM 预测文件）
python src/05_train_mmoe.py --only-refit-single-gru-attn
python src/12_no_popularity_sensitivity.py
python src/10_significance_and_robustness.py --require-four-stage --require-mlp-gru-refit
python src/14_traditional_baselines.py
python src/15_baseline_report.py
python src/16_compare_hybrid_recent.py
python src/07_generate_report_figures.py        # 生成 fig00、fig04–09 与总报告
python src/11_generate_ppt_figures.py
```

> 热度计数的“扣除本人本次行为”在 `utils_eval.load_full_dataframe()` 加载数据时完成，`dataset_tabular.parquet` 里保留的是原始计数（10 号脚本用它复现修正前的泄露幅度）。

---

### 4. 硬件与环境参考
- 实测环境：Windows + RTX 3070 Ti Laptop（8GB 显存，亦可在 RTX 5060 Laptop 等 8GB 显卡上流畅运行）
- 复核重跑（dev 分支）在无 GPU 的 CPU 环境完成，耗时参考：04 约 36 分钟、05 约 2.5 小时（9,062 秒）、06 约 40 分钟、10 约 13 分钟（761 秒），07 / 08b `--merge-only` / 09 各约 1 分钟
- 主要依赖：`Python 3.10+`、`PyTorch (CUDA)`、`lightgbm >= 4.0`、`transformers`（自动拉取约 95 MB 的 `BAAI/bge-small-zh-v1.5`）、`scikit-learn >= 1.5`、`pandas`、`pyarrow`、`scipy`、`matplotlib`

### 5. 参考链接
- [OmniBehavior 原论文 (arXiv:2604.08362)](https://arxiv.org/html/2604.08362v3)
- [OmniBehavior 官方仓库](https://github.com/icip-cas/OmniBehavior)
- [Hugging Face 中文原始数据](https://huggingface.co/datasets/jiawei-ucas/OmniBehavior/tree/main/raw_user_data/zh)

### 6. V4 受控实验

先准备 13 号脚本的本地视频缓存、原始文本嵌入 unique_text_embs_f16.npy、已有特征表和 rt_seq_12.npz。使用 CUDA 环境。结果目录为 outputs/results/validation_v4，默认跳过同名训练断点。若输入、超参、代码发生变化，请使用新的结果目录，不要混用历史断点。

```powershell
python src/17_validation.py smoke
python src/17_validation.py tree
python src/17_validation.py neural
python src/18_validation_report.py
```

本轮与原主实验单独列示。E1、E2 采用相同实现的同期训练对照。单任务模型仅更新对应任务头、门控和共享参数，训练时仍实例化其他冻结分支，因此有效参数比不等于模型文件大小或端到端延迟比。原序列打乱保留行为字段配对、有效位置及表格顺序统计。E3 时间尺度指视频历史，其他场景独立历史保留。依赖短期与长期的 28 天混合特征仅在两个时间尺度同时存在时保留。E3、E4 的树分支用时间验证集早停，不与不同选轮方式的原主表跨表检验。五折沿用原有用户分组，每折单独拟合 PCA 与标准化。窗口补充对照采用同种轻量树模型，使用同一组基础输入和四个按日汇总的历史量。
