# 北邮版课堂汇报的生成方法

在仓库根目录运行。依赖 PowerPoint 模板原件、Codex 本地运行时的 `@oai/artifact-tool`、`sharp`、`lxml`、`openpyxl` 及演示文稿辅助工具。图表、表格、架构图与演讲备注由 `create.mjs` 构建。`template.py` 将这些对象合并至参考稿对应版式，并为每幅图表嵌入可编辑的数据工作簿。

1. 先确认 `outputs/eda/analysis.json`、`outputs/results/traditional/metrics.json`、`outputs/results/robustness_audit.json`、未见用户、无热度和大模型对照结果齐全。若有新预测，在分析环境运行 `python src/16_compare_hybrid_recent.py`。变更数据后，检查讲解、结论和讲稿引用的数字。
2. 将下列变量设为自己的模板、演示文稿技能目录和运行时目录。保留模板的绝对路径。`check.mjs` 仅发布新文件，若 v4 已存在，请指定新的输出文件名。

```powershell
$env:TEMPLATE = 'D:/Sync/backup/My_WORKS/正上的课/军事通信/军事通信合并_final.v4.pptx'
$env:SKILL_DIR = 'D:/ChatGPTData/.codex/plugins/cache/openai-primary-runtime/presentations/26.1213.12000/skills/presentations'
$deps = "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies"
$env:RUNTIME_NODE_MODULES = "$deps/node/node_modules"
$env:RUNTIME_PYTHON = "$deps/python/python.exe"
$node = "$deps/node/bin/node.exe"
& $node --check src/defense/create.mjs
& $node src/defense/create.mjs
& $env:RUNTIME_PYTHON -B src/defense/template.py $env:TEMPLATE
& $node --check src/defense/render.mjs
& $node src/defense/render.mjs --figures
& $node --check src/defense/check.mjs
& $node src/defense/check.mjs OmniBehavior_BUPT_rebuild.pptx
```

预览在 `.cache/v4/`，默认独立图表在 `outputs/figures/defense_v4/`。图表 1 至 3 的编号对应当页从左到右的顺序。`src/11_generate_ppt_figures.py` 仍用于生成早期技术附图。重新排页时请同步调整讲稿与答辩索引。


V4 还需要 outputs/results/validation_v4/evaluation.json。按项目根目录下的命令生成。
