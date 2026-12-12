# OmniBehavior：快手用户短视频多维交互预测与跨场景行为分析

本仓库包含课程汇报《长周期跨场景视角下的快手用户短视频多维交互预测：内容语义、三时间尺度记忆与冷启动泛化》的完整可复现代码、核心零泄露特征表、9 张 300 DPI 中文高清汇报图及自动汇总实验报告。

---

## 一、核心结果速览（11 月未见未来测试集，n=86,915）

- **3 项工业日志法医级审计**：独立发现公开数据集 `直播间` 9 天全局断档（10/09–17）与 79 人分批硬截断、`context.items` 100% 事后泄露，以及视频浏览 `timestamp` 为播放结束时间戳（73.8% 相邻视频时间差与播放时长误差 `≤ 2s`，已严格禁用防泄露）。
- **三时间尺度融合（GBDT + 5 专家软门控 MMoE）**：
  - 显式互动：Global AUC **`0.9210`** · Within-User AUC **`0.7638`** · PR-AUC **`0.4976`**（自然基础率仅 4.17%）
  - 深度观看 ≥10s：Global AUC **`0.8035`** · Within-User AUC **`0.7260`** · 准确率 **`72.6%`**
  - 连续相对时长（对齐原论文）：NMAE **`0.1420`** · Spearman **`0.6783`**
  - 业务落地效果：Top 1% 互动命中率 **`79.3%`（19.0 倍 Lift）**，Top 20% 捕获 **`86.0%`** 全部真实互动，同用户内前 20% vs 后 20% 互动率差距 **`12.6 倍`**；陌生新用户仅靠分钟级实时会话即可将 AUC 从 `0.743` 跃升至 **`0.901`**。

详细数据表格与案例剖析见 [experiment_report.md](experiment_report.md)。

---

## 二、目录结构

```text
OmniBehavior/
├── README.md                        # 本使用指南
├── topic-discussion.md              # 选题演进、与原论文差异化定位与分工计划
├── experiment_report.md             # 自动汇总的最终实验报告（含全部指标表、业务 Lift 与案例）
├── raw_user_data/zh/                # [不入库，约 3.35 GiB] 200 名快手用户原始中文日志（需单独下载）
├── src/
│   ├── utils_eval.py                # 统一特征分组（184 维）与多任务 / Top-K 业务评估器
│   ├── 01_data_audit_and_profiles.py # 模块 1：全量日志体检、直播断层/泄露审计、画像清洗与 fig01–03
│   ├── 02_build_dataset.py          # 全量零泄露日级历史特征与黄金规模抽样建模表（20.9 万条）
│   ├── 02b_extract_realtime_session.py # 100% 零泄露分钟级实时会话特征与时间戳结束语义防泄露审计
│   ├── 03_encode_text_embeddings.py # GPU (CUDA) BAAI/bge-small-zh-v1.5 编码与严格因果语义匹配
│   ├── 04_train_baselines_and_ablation.py # 启发式/LR/GBDT 基线、时长分桶核查与 11 组特征消融
│   ├── 05_train_mmoe.py             # PyTorch 5 专家三时间尺度软门控 MMoE、门控可解释性与案例剖析
│   ├── 06_cold_start_transfer.py    # 5 折跨用户 × 跨时间双重留出冷启动曲线（含分钟级实时破冰）
│   └── 07_generate_report_figures.py # 生成 fig00、fig04–fig08 高清图并自动产出 experiment_report.md
└── outputs/
    ├── data/                        # 已附带 4 张核心特征 Parquet（约 85 MB，可免下原始数据直接建模）
    ├── results/                     # 全部 JSON / CSV 实验结果、预测与门控分析
    └── figures/                     # 9 张 300 DPI 中文高清 PPT 图表（fig00–fig08）
```

---

## 三、队友快速上手指南（按角色）

### 1. 报告与 PPT 组（无需装环境、无需下数据集）
克隆仓库后直接查看：
- 汇总文档：[experiment_report.md](experiment_report.md)（全部数字、表格、业务 Lift、4 个真实案例）
- 选题与创新点对比：[topic-discussion.md](topic-discussion.md)
- 全部 9 张高清 PPT 原图（`outputs/figures/`）：
  - `fig00_system_architecture.png`：三时间尺度 5 专家软门控 MMoE 算法架构与防泄露训练流程图
  - `fig01_live_logging_audit.png`：直播间 9 天断档、79 人硬截断与 `context.items` 泄露审计
  - `fig02_scene_and_video_overview.png`：6 场景资产体量平稳性与短视频多模态/标签全景
  - `fig03_user_profile_behavior.png`：200 人画像结构、年龄/性别差异与个体长尾异质性
  - `fig04_semantic_gap_and_ablation.png`：BGE 跨场景语义鸿沟专项实证 + 11 组系统特征消融
  - `fig05_model_comparison_and_dur_strat.png`：三时间尺度模型阶梯对比 + 视频时长受控完播稳健性
  - `fig06_mmoe_gate_interpretability.png`：5 专家软门控随任务、实时心流与活跃度的动态路由
  - `fig07_cold_start_transfer_curve.png`：5 折未见用户冷启动迁移曲线（含分钟级实时会话破冰）
  - `fig08_business_topk_lift.png`：Top-K 业务命中率、提升倍数（Lift）与同用户首尾差距

### 2. 开发队友 — 路线 A：直接用仓库内置特征表跑模型/调参（免下 3.35 GB 原始数据）
本仓库已在 `outputs/data/` 内附带 4 张处理好的核心特征表（`user_profiles.parquet`、`dataset_tabular.parquet`、`text_features.parquet`、`realtime_features.parquet`，合计约 85 MB）。

配置好 Python 3.10+ 环境（安装依赖：`pip install numpy pandas scipy scikit-learn pyarrow matplotlib torch transformers`）后，直接运行建模与出图脚本即可：

```bash
python src/04_train_baselines_and_ablation.py   # 传统基线 + 11 组消融（约 2–3 分钟）
python src/05_train_mmoe.py                     # GPU 训练 5 专家三尺度 MMoE（约 2–3 分钟）
python src/06_cold_start_transfer.py            # 5 折冷启动迁移曲线（约 4–5 分钟）
python src/07_generate_report_figures.py        # 刷新全部高清图与 experiment_report.md（约 5 秒）
```

### 3. 开发队友 — 路线 B：下载原始数据集并从零全流程复现
如需自行重跑数据审计（`01`）、修改抽样/特征构造（`02`、`02b`）或更换中文语义编码器（`03`），请先下载中文版原始用户日志（200 个 JSON，约 3.35 GiB）到 `raw_user_data/zh/`：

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
> 若下载速度较慢，可先设置环境变量 `HF_ENDPOINT=https://hf-mirror.com` 或直接由组内局域网/网盘拷贝 `raw_user_data/zh/` 放入仓库根目录。

放好 `raw_user_data/zh/user_001.json` ～ `user_200.json` 后，按以下顺序一键从零复现：

```bash
python src/01_data_audit_and_profiles.py        # ~25s：全量审计、画像表与 fig01–03
python src/02_build_dataset.py                  # ~22s：零泄露日级特征与 20.9 万建模表
python src/03_encode_text_embeddings.py         # ~2.5m (GPU)：BGE 编码 27.4 万去重文本
python src/02b_extract_realtime_session.py      # ~21s：零泄露分钟级实时会话特征与时间戳审计
python src/04_train_baselines_and_ablation.py   # ~3m：基线与 11 组特征消融
python src/05_train_mmoe.py                     # ~3m (GPU)：5 专家三时间尺度软门控 MMoE
python src/06_cold_start_transfer.py            # ~5m：5 折跨用户冷启动曲线
python src/07_generate_report_figures.py        # ~5s：生成 fig00、fig04–08 与总报告
```

---

## 四、硬件与环境参考
- 实测环境：Windows + RTX 3070 Ti Laptop（8GB 显存，亦可在 RTX 5060 Laptop 等 8GB 显卡上流畅运行）
- 主要依赖：`Python 3.10+`、`PyTorch (CUDA)`、`transformers`（自动拉取约 95 MB 的 `BAAI/bge-small-zh-v1.5`）、`scikit-learn >= 1.5`、`pandas`、`pyarrow`、`scipy`、`matplotlib`

## 五、参考链接
- [OmniBehavior 原论文 (arXiv:2604.08362)](https://arxiv.org/html/2604.08362v3)
- [OmniBehavior 官方仓库](https://github.com/icip-cas/OmniBehavior)
- [Hugging Face 中文原始数据](https://huggingface.co/datasets/jiawei-ucas/OmniBehavior/tree/main/raw_user_data/zh)
