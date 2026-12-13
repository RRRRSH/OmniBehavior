# OmniBehavior：快手用户短视频多维交互预测与跨场景行为分析

本仓库包含课程汇报《长周期跨场景视角下的快手用户短视频多维交互预测：内容语义、三时间尺度记忆与未见用户泛化》的完整可复现代码、全套核心特征表与序列张量、**8 张 300 DPI 主线叙事汇报图（`story_01`–`story_08`）+ 11 张技术附录原图（`fig00`–`fig10`）**、实验总报告以及大白话演讲主线指南。

> **复核修正版（dev 分支）**：复核中发现并修正了两处会抬高指标的数据问题（视频热度计数含本人本次行为；11 月重复曝光口径突变），统一了模型对比协议，并补充了用户级显著性检验与稳健性分析。所有数字均已按修正后的流程重跑，修正清单见 [experiment_report.md](experiment_report.md) 第〇节。

---

## 一、核心结果速览（11 月测试集，n=86,915，171 名用户）

- **长周期跨场景数据与因果边界**：200 名快手用户 91 天、212 万条全场景日志，以连续平稳的短视频（194.5 万条）为主预测场景，融合搜索、商城、客服的跨场景上下文。禁用“播放退出时间戳”的相邻差值（73.8% 的差值与本次播放时长相差 ≤2 秒），并在加载数据时从热度计数中扣除本人本次行为（低曝光视频上，本人点过赞时“点赞数 ≥1”的比例为 100%，没点赞时为 21%；用原始计数训练的标准 LightGBM 互动用户内 AUC 为 `0.7754`，修正后为 `0.7423`）。
- **跨场景顺序与语义**：4 个场景的 24 小时节律分化（客服 14 点、视频与搜索 20 点、商城 22 点见峰）。刚搜完 ≤30 分钟切回视频的互动率池化看是 `4.01% → 2.16%`；但在建模样本里按“搜索后 ≤10 条视频”在同一用户内比较，互动率差值仅 `+0.22pp`（95% CI `[−0.24, +0.66]`，101 名用户，不显著），属于“谁在搜索”的人群差异，不能解读为因果。同口径下深看率反而显著低 `2.0pp`（`[−3.9, −0.3]`），与模型敏感度（深看预测 `+7.06pp`）方向相反。BGE 纯文本相似度的用户内排序力：前 25 天点赞文本猜互动 `0.574`（`[0.535, 0.613]`）；跨场景文本猜互动 `0.543`，猜深看只有 `0.482`（显著低于 0.5，比近 3 天视频文本低 `0.057`）。
- **主结果：LightGBM 深度集成 + GRU-Attn 软门控 MMoE，预先固定 50/50 融合（按 val 锁定轮数在 train+val 上重训）**：
  - 显式互动：Global AUC **`0.9244`** · Within-User AUC **`0.7622`**（95% CI `[0.726, 0.796]`，99 名用户；剔除重复曝光后 `0.7210`）· PR-AUC **`0.5166`**（自然基础率 4.17%）。单独的 LightGBM（重训）用户内 AUC 为 `0.7658`，与融合差异不显著（`−0.0036`，`[−0.012, +0.005]`）。
  - 深度观看 ≥10s：Global AUC **`0.8184`** · Within-User AUC **`0.7396`**（比单独 LightGBM 显著高 `0.0039`）· 准确率 **`73.95%`**。
  - 连续相对时长：NMAE **`0.1351`**（常数基线 `0.2175`，最近 10 条启发式 `0.1762`；比单独 LightGBM 显著低 `0.0026`）· Spearman **`0.6937`**。
  - 同口径阶梯（只用训练集、3 种子，互动用户内 AUC）：最近 10 条启发式 `0.667` → 线性 `0.727` → 标准 LightGBM `0.742` → 调参 LightGBM 集成 `0.756`；单塔 MLP `0.737` → 固定权重 5 专家 `0.739` → 软门控 MMoE `0.744`。软门控相对固定权重在互动上不显著，在深看上显著更差（`−0.003`）。
  - 消融（互动用户内 AUC）：去掉全部实时序列 `0.7423 → 0.6378`（显著，影响最大）；删光全站热度 `−0.018`（显著，Global AUC 仍有 `0.9088`）；去掉中文语义或全部跨场景特征，互动排序变化都不显著（中文语义对 Global AUC 与深看有显著贡献）。
  - 业务换算：Top 1% 互动命中率 **`79.6%`（19.1×）**，但这 869 条集中在 28 名用户（前 10 名占 91%，重复曝光占 35%）；Top 20% 捕获 **`86.8%`** 的真实互动；同一用户内前 20% vs 后 20% 互动率为 `18.98% vs 1.57%`（约 12 倍；单独 LightGBM 约 15 倍）。
- **未见用户泛化（5 折跨用户留出，测试用户为成熟账号）**：纯内容 Global AUC `0.713` → 加静态画像 `0.693`（变化小于折间标准差 `0.047`，用户内 AUC 反而 `0.598 → 0.612`）→ **加入实时会话 `0.896`**（PR-AUC `0.132 → 0.395`）→ 28 天全量 `0.906`。
- **大模型零样本对照（600 条同源分层切片，20 名用户）**：融合模型互动 Global AUC `0.923`，端侧 Qwen2.5-7B（4-bit，全量上下文）`0.768`、云端 DeepSeek-Flash（全量上下文）`0.814`，差距 `+0.155`（`[0.111, 0.210]`）/ `+0.110`（`[0.062, 0.185]`）；不训练的“最近 10 条互动率”启发式也有 `0.836`。NMAE `0.147` vs `0.245` / `0.225`；DeepSeek 有 22.5% 的输出不是合法 JSON。切片里只有 10 名用户能算用户内 AUC，置信区间很宽。两边延迟口径不同（本地批量推理 vs 单条 API 调用），只说“亚毫秒级 vs 秒级”。
- **复核局限**：原始数据不在本机，01/02/02b/03 未重跑；LLM 推理未重跑，08b 只用最新预测重算了专用模型一侧，LLM 提示词里的热度计数仍是修正前的原始值（含本人行为，对 LLM 有利）；“减少推荐”计数扣除本人行为后仍与标签有残余关联；评论/分享/收藏/关注/下载 5 类计数没有对应的本人标签、无法扣除，已从特征中删除（共 10 列）；举报计数同样无法核验是否含本人行为，仍保留在特征中；验证集 10/27–11/02 含 11 月的两天（重复曝光口径变化之后）。

演讲故事主线与 10 页主线配图口播稿见 [presentation_guide.md](presentation_guide.md)；详细数据表格与消融附录见 [experiment_report.md](experiment_report.md)。

---

## 二、目录结构

```text
OmniBehavior/
├── README.md                        # 本使用指南
├── presentation_guide.md            # ★ 汇报组必看：6 步统一演讲主线、通俗指标、10 页 PPT 大纲与 10 个答辩 Q&A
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
│   ├── 05_train_mmoe.py             # 单塔MLP/固定权重/软门控MMoE（统一3种子 train-only）、重训、50/50 融合、案例与专家屏蔽实验
│   ├── 06_cold_start_transfer.py    # 5 折未见用户泛化阶梯（含逐折指标）
│   ├── 07_generate_report_figures.py # 生成 fig00、fig04–fig09 高清图并自动产出 experiment_report.md
│   ├── 08_llm_benchmark_comparison.py # 冻结 600 条零样本切片 + 端侧 Qwen2.5-7B (4-bit) 对照基准
│   ├── 08b_cloud_llm_benchmark.py   # 云端 DeepSeek-Flash 对照 + 按最新预测重算的合并汇总、置信区间与 fig10
│   ├── 09_generate_story_figures.py # ★ 围绕业务主线生成 8 张叙事 PPT 图表 (story_01–story_08)
│   └── 10_significance_and_robustness.py # 计数泄露审计、重复曝光、曝光量分桶、逐周稳定性、搜索效应用户内复核与配对显著性
└── outputs/
    ├── data/                        # 已附带全部 Parquet 特征表与压缩有序序列张量 rt_seq_12.npz（免下原始数据直接建模）
    ├── results/                     # 全部 JSON / NPZ / Parquet 实验结果、预测、门控分析与 robustness_audit.json
    └── figures/                     # 8 张主线定制 PPT 图（story_01–08）+ 11 张附录原图（fig00–10）
```

---

## 三、队友快速上手指南（按角色）

### 1. 报告与 PPT 组（无需装环境、无需下数据集）
克隆仓库后直接查看：
- **核心演讲稿与大纲**：[presentation_guide.md](presentation_guide.md)（10 页紧扣“数据→业务”主线大纲、4 个大白话指标、现成口播词、10 个答辩 Q&A）
- **汇总数据报告**：[experiment_report.md](experiment_report.md)（全部精准数字、消融与真实案例）
- **首选！8 张围绕业务主线重构的 300 DPI PPT 叙事图（`outputs/figures/`，图中数字与结论均由结果文件自动计算）**：
  - `story_01_data_landscape_and_scope.png`：91 天平稳主航道 + 三大业务目标分布 + 时间边界核验（退出时间戳、热度计数快照）
  - `story_02_time_order_and_semantics.png`：24 小时作息分化 + “刚搜完”互动率的池化 vs 用户内复核 + 文本语义排序力（95% CI）与跨场景鸿沟
  - `story_03_architecture_data_to_business.png`：五类曝光前数据线索 → 双引擎 5 专家架构 → 三大业务目标映射全景
  - `story_04_experimental_rigor_and_ablation.png`：单向时间轴 + 防泄露措施 + 特征减法体检（带 95% CI）+ 分时长完播稳健性
  - `story_05_performance_and_business_lift.png`：同口径模型阶梯（train-only 与重训分组）+ Top-K 命中与用户集中度
  - `story_06_cold_start_and_gate_brain.png`：5 折未见用户信息阶梯（误差棒=折间标准差）+ 不同状态下的门控分配
  - `story_07_llm_vs_specialized_pk.png`：端侧 `Qwen2.5-7B` + 云端 `DeepSeek-Flash` 对照（用户内 AUC 含 CI、时长分布、精度-延迟）
  - `story_08_real_case_deep_dive.png`：按公开规则选取的案例（近 3 天断档用户的深看样本 + LLM 时长误差极端例及反方向例）+ 三条启示
- **全部 11 张技术附录原图（`outputs/figures/fig00`–`fig10`）**：
  - `fig00_system_architecture.png`：GRU+目标注意力三时间尺度 5 专家软门控 MMoE 架构全景图
  - `fig01_live_logging_audit.png`：直播间 9 天断档、79 人硬截断与 `context.items` 泄露审计
  - `fig02_scene_and_video_overview.png`：6 场景资产体量平稳性与短视频多模态/标签全景
  - `fig03_user_profile_behavior.png`：200 人画像结构、年龄/性别差异与个体长尾异质性
  - `fig04_semantic_gap_and_ablation.png`：BGE 纯文本语义排序力（95% CI）+ 12 组特征消融（标注显著性）
  - `fig05_model_comparison_and_dur_strat.png`：统一协议的模型阶梯对比 + 视频时长受控完播稳健性
  - `fig06_mmoe_gate_interpretability.png`：门控权重分布 + 专家屏蔽实验 + 门控随实时状态 / 近 3 天活跃度的变化
  - `fig07_cold_start_transfer_curve.png`：5 折未见用户泛化阶梯（误差棒=折间标准差）
  - `fig08_business_topk_lift.png`：Top-K 命中率、提升倍数、用户集中度与同用户首尾差距
  - `fig09_cross_scene_dynamics.png`：4 大场景 24 小时节律、30 分钟转移矩阵与“刚搜索后”效应的用户内复核
  - `fig10_llm_vs_specialized_benchmark.png`：端侧 Qwen2.5-7B + 云端 DeepSeek-Flash 与专用模型 600 样本对照（AUC+CI / 同 K 精确率 / 时长分布 / 延迟）

### 2. 开发队友 — 路线 A：直接用仓库内置特征表跑模型/调参（免下 3.35 GB 原始数据）
本仓库已在 `outputs/data/` 内附带除 `unique_text_embs_f16.npy`（443.7 MB，超 GitHub 单文件 100 MB 限制）外的全部核心特征与序列文件（`dataset_tabular.parquet`、`text_features.parquet`、`realtime_features.parquet`、`rt_seq_12.npz`、`unique_texts.parquet`、`daily_text_events.parquet`、`user_profiles.parquet`）。

配置好 Python 3.10+ 环境（安装依赖：`pip install numpy pandas scipy scikit-learn lightgbm pyarrow matplotlib torch transformers`）后，直接运行建模与出图脚本即可（无 GPU 时 05 会自动用 CPU，耗时更长）：

```bash
python src/04_train_baselines_and_ablation.py   # 启发式/线性/LightGBM 基线 + 深度集成（train-only 与重训）+ 12组消融
python src/05_train_mmoe.py                     # 统一 3 种子协议的 MMoE 阶梯、重训、50/50 融合、案例与专家屏蔽
python src/06_cold_start_transfer.py            # 5 折未见用户泛化阶梯
python src/08b_cloud_llm_benchmark.py --merge-only  # 用最新预测重算 LLM 对照（不重新调用大模型）与 fig10
python src/10_significance_and_robustness.py    # 计数泄露 / 重复曝光 / 分桶 / 逐周 / 搜索效应 / 配对显著性
python src/07_generate_report_figures.py        # 刷新 fig00、fig04–09 与 experiment_report.md
python src/09_generate_story_figures.py         # 刷新 story_01–08
```

### 3. 开发队友 — 路线 B：下载原始数据集并从零全流程复现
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
python src/04_train_baselines_and_ablation.py   # LightGBM 深度集成、12 组消融与模型敏感度
python src/05_train_mmoe.py                     # GRU-Attn 软门控 MMoE 阶梯与 50/50 融合
python src/06_cold_start_transfer.py            # 5 折未见用户泛化阶梯
python src/08b_cloud_llm_benchmark.py --merge-only  # 重算 LLM 对照（需已有 08/08b 的 LLM 预测文件）
python src/10_significance_and_robustness.py    # 稳健性与显著性审计
python src/07_generate_report_figures.py        # 生成 fig00、fig04–09 与总报告
python src/09_generate_story_figures.py         # 生成 story_01–08
```

> 热度计数的“扣除本人本次行为”在 `utils_eval.load_full_dataframe()` 加载数据时完成，`dataset_tabular.parquet` 里保留的是原始计数（10 号脚本用它复现修正前的泄露幅度）。

---

## 四、硬件与环境参考
- 实测环境：Windows + RTX 3070 Ti Laptop（8GB 显存，亦可在 RTX 5060 Laptop 等 8GB 显卡上流畅运行）
- 复核重跑（dev 分支）在无 GPU 的 CPU 环境完成，耗时参考：04 约 36 分钟、05 约 2.5 小时（9,062 秒）、06 约 40 分钟、10 约 13 分钟（761 秒），07 / 08b `--merge-only` / 09 各约 1 分钟
- 主要依赖：`Python 3.10+`、`PyTorch (CUDA)`、`lightgbm >= 4.0`、`transformers`（自动拉取约 95 MB 的 `BAAI/bge-small-zh-v1.5`）、`scikit-learn >= 1.5`、`pandas`、`pyarrow`、`scipy`、`matplotlib`

## 五、参考链接
- [OmniBehavior 原论文 (arXiv:2604.08362)](https://arxiv.org/html/2604.08362v3)
- [OmniBehavior 官方仓库](https://github.com/icip-cas/OmniBehavior)
- [Hugging Face 中文原始数据](https://huggingface.co/datasets/jiawei-ucas/OmniBehavior/tree/main/raw_user_data/zh)
