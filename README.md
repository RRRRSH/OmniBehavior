# OmniBehavior · 第 11 组

基于多时间尺度行为特征的短视频用户多维反馈预测研究

## 汇报材料

- [实际使用的 v5 提词版 PPT](outputs/OmniBehavior_v5_提词版.pptx) 保留原始页面和 26 页备注。
- [网页版讲稿](outputs/OmniBehavior_v5_10min.html) 支持切换讲稿和提示。
- [实验报告](outputs/results/formal151/report.md) 包括消融、传统基线、用户留出和大模型对照。
- [数据分析图表](outputs/eda/index.html) 与[补充 LightGBM 实验](outputs/results/tree271/实验对照.md)。

**第 22 页数据说明**　提词版沿用 5,000 条、168 人的抽样说明，表中部分数字来自不同进度。三模型统一比较请使用[冻结的 2,191 条共同预测](outputs/results/tiny5000/partial_2191/comparison.json)，覆盖 160 人。5,000 条完整结果只适用于[本文模型与 DeepSeek 的双模型对照](outputs/results/flash5000/comparison.json)。SenseNova 通过 group/tiny 路由调用，具体后端版本未逐条验证。

## 代码和数据

先读[离线核验与重建步骤](REPRODUCE.md)。在项目根目录用 mathmodel311 环境运行 `python -B src/verify_v5.py`，即可核对正式模型和冻结的大模型对照，不会向网关发送请求。

| 工作 | 入口与依赖 |
|---|---|
| 日志、特征和探索分析 | raw_user_data、outputs/data、src 下的 01、02、02b、03、13 和 eda_view.py |
| 主模型训练与评价 | 27、29、31、32、33。保留 tree151、mmoe151、validation_v4 的五折 PCA 及训练模块依赖 |
| 主结果 | [formal151/results.json](outputs/results/formal151/results.json) 中的 models 和 fold_scores。已有 llm 字段为早期评估，33 仅在使用 --legacy-llm 时读取两份旧预测表 |
| 补充对照 | 35、36 为 LightGBM 展平序列实验。38 至 42 为云端评估和对齐统计，部分脚本会调用收费接口 |

编号沿用原文件名，便于保留模块导入关系。查看结果无需训练或调用网关。原始回复保存在本地 .cache 下。复查已定稿的三模型对照时读取冻结文件，避免后续日志追加改变样本范围。

## 历史归档

[归档清单](.local-archive/v5-history/manifest.csv) 记录所移动的文件或目录。历史版本按原相对路径存放在 .local-archive/v5-history 下。恢复时先核对同名现用文件，按需复制，避免覆盖。更早的 sequence48 归档仍在原处。
