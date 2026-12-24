# v5 复核与重建

## 直接验证本地结果

在项目根目录的 PowerShell 中运行。下面三条 Python 命令独立执行，不调用网关，不重新训练，不写正式结果。不要加 `-O`，那会禁用脚本内的断言。

```powershell
$train = 'D:/Users/RSH/anaconda3/envs/mathmodel311'
$env:Path = "$train/Library/bin;" + $env:Path
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OPENBLAS_NUM_THREADS = '1'
& "$train/python.exe" -B src/verify_v5.py
& "$train/python.exe" -B src/verify_v5.py --weights
& "$train/python.exe" -B src/verify_v5.py --raw
```

- 默认模式从正式分组预测重新组装集成和折外预测，核对 28 组指标、区间和 271 维 LightGBM 对照。对 5,000 条双模型、2,191 条三模型冻结结果重新对齐测试行号、标签和预测，重算用户内 AUC、时长误差和配对区间。两个子集不能合并。
- `--weights` 需要 CUDA。核对 151 列清单、12 × 10 序列形状和五折 PCA 训练行号，再用三份主模型权重分别推理 86,915 条记录，容差为 0.00001。
- `--raw` 从 200 份中文日志按用户重新生成抽样记录与序列，核对时间、序号、数据划分、三项标签及全部序列。此模式不重算文本编码、表格全部字段或模型训练。

## 环境分工

本机有两套可用环境，系统默认 Python 不等同于这两套环境。下列为核验时读取的关键包版本，不代表历史每次训练的完整环境锁。

| 用途 | 解释器或环境 | 已核实的主要版本 |
|---|---|---|
| 训练与复核 | mathmodel311，Python 3.11.16 | torch 2.14.0+cu130、numpy 2.4.6、pandas 3.0.6、pyarrow 25.0.1、scikit-learn 1.9.1、scipy 1.17.1、lightgbm 4.7.0、xgboost 3.2.0、threadpoolctl 3.7.0、matplotlib 3.11.2 |
| 文本编码、原补充树实验、云端脚本 | D:/Users/RSH/anaconda3/envs/llamafactory/python.exe | torch 2.5.1、transformers 4.57.1、numpy 2.2.6、pandas 2.3.3、pyarrow 22.0.0、scikit-learn 1.7.2、lightgbm 4.7.0 |

mathmodel311 缺少 transformers。03、23 在 llamafactory 环境执行，23 强制离线并使用 CUDA。BGE 权重在用户目录的 Hugging Face 缓存中，模型名 BAAI/bge-small-zh-v1.5，本机快照 7999e1d3359715c523056ef9478215996d62a620。换机时需另备同版本权重、CUDA 运行环境，以及 Git 忽略的 raw_user_data/zh 和大型数组，或从日志重新生成数组。仅克隆 Git 不足以离线复现。

## 从原始输入重新训练

以下为代码依赖顺序。为保护现有定稿，在另一份工作目录中运行，保留 src 和 raw_user_data/zh，使用新的 outputs。多个脚本遇到同名结果会直接复用，不能以返回成功判断已重新训练。部分脚本也会覆盖旧结果。

1. 先运行 01、02，再运行 03，最后运行 02b。02b 需要 03 生成的 unique_text_embs_f16.npy。13 可重建探索分析及图表，首次不要加 --reuse。
2. 运行 22、23、24，准备 29 中语义对照需要的额外文本、序列索引及投影。20 和 25 作为模块被导入，不需要执行其旧主程序。
3. 运行 27 生成 tree151 白名单及树模型预测，再运行 29 生成 mmoe151 输入分组和三类序列对照。运行 31 时不传任务参数，执行完整三种子和五折训练。若缺少五折 PCA，31 会调用 17 的拟合函数按每折训练用户生成。已有文件会核对训练行号。
4. 执行 32 和 33 汇总主结果。33 默认只评估本地模型；如需原 600 条的旧实验字段，需另备 llm_benchmark_preds.parquet 和 cloud_llm_preds.parquet 并传 --legacy-llm。旧网页和报告生成器不参与数值复核。
5. 补充对照依次执行 35、36。云端实验是独立步骤。38、39、41 真实推理会产生 API 用量，依赖本机网关和后端路由。40、42 从日志汇总，42 的 --partial 会按当前成功集合计算，不能替代冻结结果核验。必须保留 flash5000 和 tiny5000/partial_2191 中的 paired.npz 和 comparison.json，路径均在 outputs/results 下。

## 已归档入口与边界

04、05、08b、10、14、17、20、25 均有被正式脚本复用的函数。不要按文件编号整目录顺序执行。尤其是以下历史分支，表内路径相对于 outputs/results；归档副本位于 .local-archive/v5-history/outputs/results。

| 旧入口 | 仍可能读取的历史产物 |
|---|---|
| 04 的局部重算分支、05 的旧融合流程 | ablation_test_preds.npz、baselines_and_ablation.json、gbdt_test_preds.npz、gbdt_val_preds.npz |
| 08b 的 600 条旧云端评测与合并流程 | llm_benchmark_slice_600.parquet、llm_benchmark_results.json、cloud_llm_results.json、mmoe_results.json 及旧预测 |
| 10 的历史显著性分析、14 的旧基线对照 | mmoe_test_preds_and_gates.parquet、mmoe_ladder_test_preds.npz、ablation_test_preds.npz、传统基线及旧树预测等 |

这些路径不属于 v5 主训练和离线复核的输入。若专门恢复历史流程，按归档 manifest.csv 在单独副本恢复对应输入与旧脚本。当前代码不承诺从零重训后逐位相同，尤其是 GPU 训练和外部服务。SenseNova 路由无法逐条确认后端版本，2,191 条共同样本是已冻结评估集，并非完整 5,000 条三模型推理。
