# OmniBehavior：快手用户短视频多维交互预测与跨场景行为分析

本仓库包含课程汇报《长周期跨场景视角下的快手用户短视频多维交互预测：内容语义、三时间尺度记忆与冷启动泛化》的完整可复现代码、全套核心特征表与序列张量、**8 张 300 DPI 主线叙事汇报图（`story_01`–`story_08`）+ 11 张技术附录原图（`fig00`–`fig10`）**、实验总报告以及大白话演讲主线指南。

---

## 一、核心结果速览（11 月未见未来测试集，n=86,915）

- **长周期跨场景数据与零泄露边界**：基于 200 名快手用户 91 天、212 万条全场景日志，以连续平稳的短视频（194.5 万条）为主航道，融合搜索、商城、客服、广告跨场景上下文，并严格禁用“播放退出时间戳”相邻差值（73.8% 误差 `≤ 2s`），确保全流程因果零泄露。
- **跨场景瞬时顺序效应与语义鸿沟**：揭示 4 大平稳场景 24h 节律分化与 30 分钟跨场景切换规律，发现**刚搜完 ≤30 分钟切回视频流互动率近腰斩（`4.01% → 2.16%`）**，并量化搜索/商城与深看停留之间的语义鸿沟（`0.5425 vs 0.4825`）。
- **终极版融合（4 倍训练集 · 257 维零泄露特征 · 12×10 有序实时序列 · 深度 LightGBM + GPU GRU-Attn MMoE 50/50 融合）**：
  - 显式互动：Global AUC **`0.9304`** · Within-User AUC **`0.7913`**（强树单模 **`0.7942`**）· PR-AUC **`0.5256`**（自然基础率 4.17%）
  - 深度观看 ≥10s：Global AUC **`0.8195`** · Within-User AUC **`0.7410`** · 准确率 **`73.98%`**
  - 连续相对时长（对齐原论文）：NMAE **`0.1344`**（比常数基线 `0.2175` 降约 38%）· Spearman **`0.6960`**
  - 业务落地效果：Top 1% 互动命中率 **`78.60%`（18.84× Lift）**，Top 20% 捕获 **`87.9%`** 全部真实互动，同用户内前 20% vs 后 20% 互动率差距 **`15.81 倍`**（树模型 **`21.74 倍`**）；陌生新用户仅靠分钟级实时会话即可将 AUC 从 `0.7504`（加静态画像掉至 `0.7234`）跃升至 **`0.9082`（用户内 `0.7535`）**。
  - **大模型零样本对照**（600 条同源分层切片）：专项 Hybrid 对比端侧 **Qwen2.5-7B (4-bit)** 与云端 **DeepSeek-Flash**，高价值互动 Global AUC 领先 **+0.115~0.296**（`0.9291` vs `0.8138`/`0.7685`）、用户内排序 AUC 领先 **+0.130~0.333**（`0.8359` vs `0.7059`/`0.6460`）、NMAE 误差降低 **34.9%~59.7%**，且单条推理延迟快 **`103,198×`**。

演讲故事主线与 10 页主线配图口播稿见 [presentation_guide.md](presentation_guide.md)；详细数据表格与消融附录见 [experiment_report.md](experiment_report.md)。

---

## 二、目录结构

```text
OmniBehavior/
├── README.md                        # 本使用指南
├── presentation_guide.md            # ★ 汇报组必看：4幕统一演讲主线、通俗指标、11页PPT大纲与答辩Q&A
├── experiment_report.md             # 自动汇总的完整实验报告（全部指标表、消融、业务 Lift 与案例）
├── topic-discussion.md              # 选题演进、与原论文差异化定位与分工计划
├── raw_user_data/zh/                # [不入库，约 3.35 GiB] 200 名快手用户原始中文日志（需单独下载）
├── src/
│   ├── utils_eval.py                # 统一 257 维特征分组（含物理期望时长与比值交互）与评估器
│   ├── 01_data_audit_and_profiles.py # 模块 1：全量日志体检、直播断层/泄露审计、画像清洗与 fig01–03
│   ├── 02_build_dataset.py          # 4倍扩容训练集（41.5万）+ 同口径验证/终考集 + 负反馈/认证/分时长桶习惯
│   ├── 02b_extract_realtime_session.py # 100%零泄露4场景实时序列 + rt_seq_12.npz(12×10) + 跨场景统计
│   ├── 03_encode_text_embeddings.py # GPU (CUDA) BAAI/bge-small-zh-v1.5 编码 45.4 万文本与因果语义匹配
│   ├── 04_train_baselines_and_ablation.py # LightGBM 3深度因果重训集成、12组消融、局部切片A/B与反事实检验
│   ├── 05_train_mmoe.py             # PyTorch GRU+目标注意力 5 专家 MMoE、门控可解释性与 50/50 互补融合
│   ├── 06_cold_start_transfer.py    # 5 折跨用户 × 跨时间双重留出冷启动曲线（含分钟级实时破冰）
│   ├── 07_generate_report_figures.py # 生成 fig00、fig04–fig09 高清图并自动产出 experiment_report.md
│   ├── 08_llm_benchmark_comparison.py # 冻结 600 条零样本切片 + 端侧 Qwen2.5-7B (4-bit) 对照基准
│   ├── 08b_cloud_llm_benchmark.py   # 云端 DeepSeek-Flash 对照基准 + 7 模型合并汇总与 fig10 出图
│   └── 09_generate_story_figures.py # ★ 围绕业务主线生成 8 张咨询级叙事 PPT 图表 (story_01–story_08)
└── outputs/
    ├── data/                        # 已附带全部 Parquet 特征表与压缩有序序列张量 rt_seq_12.npz（免下原始数据直接建模）
    ├── results/                     # 全部 JSON / NPZ / Parquet 实验结果、预测与门控分析
    └── figures/                     # 8 张主线定制 PPT 图（story_01–08）+ 11 张附录原图（fig00–10）
```

---

## 三、队友快速上手指南（按角色）

### 1. 报告与 PPT 组（无需装环境、无需下数据集）
克隆仓库后直接查看：
- **核心演讲稿与大纲**：[presentation_guide.md](presentation_guide.md)（10 页紧扣“数据→业务”主线大纲、4 个大白话指标、现成口播词、9 个答辩 Q&A）
- **汇总数据报告**：[experiment_report.md](experiment_report.md)（全部精准数字、消融与真实案例）
- **首选！8 张围绕业务主线重构的 300 DPI PPT 叙事图（`outputs/figures/`）**：
  - `story_01_data_landscape_and_scope.png`：91 天平稳主航道 + 三大业务目标分布 + 零泄露因果边界
  - `story_02_time_order_and_semantics.png`：24 小时作息分化 + 刚搜完互动腰斩 (`-46%`) + 跨场景语义鸿沟
  - `story_03_architecture_data_to_business.png`：五大零泄露线索 → 双引擎 5 专家架构 → 三大业务决策映射全景
  - `story_04_experimental_rigor_and_ablation.png`：单向时间轴终考 + 特征减法体检（实时流核心、去热度稳健）+ 分时长稳健性
  - `story_05_performance_and_business_lift.png`：树网互补全模型演进 + 业务 Top 1% (`78.6%`) / Top 20% 捕获 `87.9%` 互动
  - `story_06_cold_start_and_gate_brain.png`：5 折未见用户冷启动（查户口掉点 vs 分钟级破冰 `0.908`）+ 软门控临场变阵
  - `story_07_llm_vs_specialized_pk.png`：端侧 `Qwen2.5-7B` + 云端 `DeepSeek-Flash` PK（排序领先 13–19pp、均值坍缩与 10 万倍加速）
  - `story_08_real_case_deep_dive.png`：案例 B 双病例诊断卡（`user_181` 断档深看接管 + `user_186` 完播破解均值坍缩）+ 三条启示
- **全部 11 张技术附录原图（`outputs/figures/fig00`–`fig10`）**：
  - `fig00_system_architecture.png`：GRU+目标注意力三时间尺度 5 专家软门控 MMoE 架构全景图
  - `fig01_live_logging_audit.png`：直播间 9 天断档、79 人硬截断与 `context.items` 泄露审计
  - `fig02_scene_and_video_overview.png`：6 场景资产体量平稳性与短视频多模态/标签全景
  - `fig03_user_profile_behavior.png`：200 人画像结构、年龄/性别差异与个体长尾异质性
  - `fig04_semantic_gap_and_ablation.png`：BGE 跨场景语义鸿沟专项实证 + 12 组系统特征消融
  - `fig05_model_comparison_and_dur_strat.png`：三时间尺度模型阶梯对比 + 视频时长受控完播稳健性
  - `fig06_mmoe_gate_interpretability.png`：5 专家软门控随任务、实时心流与活跃度的动态路由
  - `fig07_cold_start_transfer_curve.png`：5 折未见用户冷启动迁移曲线（含分钟级实时会话破冰）
  - `fig08_business_topk_lift.png`：Top-K 业务命中率、提升倍数（Lift）与同用户首尾差距
  - `fig09_cross_scene_dynamics.png`：4 大场景 24 小时节律分化、30 分钟转移矩阵与搜后即刷效应
  - `fig10_llm_vs_specialized_benchmark.png`：端侧 Qwen2.5-7B + 云端 DeepSeek-Flash 与三时间尺度专项模型 600 样本头对头对照（精度/校准/均值塌缩/速度帕累托）

### 2. 开发队友 — 路线 A：直接用仓库内置特征表跑模型/调参（免下 3.35 GB 原始数据）
本仓库已在 `outputs/data/` 内附带除 `unique_text_embs_f16.npy`（443.7 MB，超 GitHub 单文件 100 MB 限制）外的全部核心特征与序列文件（`dataset_tabular.parquet`、`text_features.parquet`、`realtime_features.parquet`、`rt_seq_12.npz`、`unique_texts.parquet`、`daily_text_events.parquet`、`user_profiles.parquet`）。

配置好 Python 3.10+ 环境（安装依赖：`pip install numpy pandas scipy scikit-learn lightgbm pyarrow matplotlib torch transformers`）后，直接运行建模与出图脚本即可：

```bash
python src/04_train_baselines_and_ablation.py   # 传统基线 + 深度LightGBM集成 + 12组消融
python src/05_train_mmoe.py                     # GPU 训练 GRU-Attn 5专家 MMoE 与 50/50 融合
python src/06_cold_start_transfer.py            # 5 折冷启动迁移曲线
python src/07_generate_report_figures.py        # 刷新全部高清图与 experiment_report.md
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
python src/02b_extract_realtime_session.py      # 零泄露4场景实时序列 + rt_seq_12.npz
python src/04_train_baselines_and_ablation.py   # LightGBM 深度集成、12 组消融与反事实检验
python src/05_train_mmoe.py                     # GPU GRU-Attn 软门控 MMoE 与 50/50 融合
python src/06_cold_start_transfer.py            # 5 折跨用户冷启动曲线
python src/07_generate_report_figures.py        # 生成 fig00、fig04–09 与总报告
```

---

## 四、硬件与环境参考
- 实测环境：Windows + RTX 3070 Ti Laptop（8GB 显存，亦可在 RTX 5060 Laptop 等 8GB 显卡上流畅运行）
- 主要依赖：`Python 3.10+`、`PyTorch (CUDA)`、`lightgbm >= 4.0`、`transformers`（自动拉取约 95 MB 的 `BAAI/bge-small-zh-v1.5`）、`scikit-learn >= 1.5`、`pandas`、`pyarrow`、`scipy`、`matplotlib`

## 五、参考链接
- [OmniBehavior 原论文 (arXiv:2604.08362)](https://arxiv.org/html/2604.08362v3)
- [OmniBehavior 官方仓库](https://github.com/icip-cas/OmniBehavior)
- [Hugging Face 中文原始数据](https://huggingface.co/datasets/jiawei-ucas/OmniBehavior/tree/main/raw_user_data/zh)
