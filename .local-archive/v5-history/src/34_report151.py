"""Render all formal151 comparisons. Run after 33_evaluate151.py."""
from pathlib import Path
import json

out=Path(__file__).resolve().parents[1]/"outputs/results/formal151"
data=json.loads((out/"results.json").read_text(encoding="utf8"))
stats=data["models"]
lines=[]
add=lines.append
names=dict(main="五专家 GRU-Attention",no_gru="无序列五专家",no_attention="GRU 仅末状态",
           shuffle="打乱后重训",test_shuffle="仅测试打乱",semantic="追加历史语义",
           short_off="去掉短期视频历史",long_off="去掉长期视频历史",cross_off="去掉跨场景行为",
           fixed="样本间共享专家权重",tower="共享单塔 GRU-Attention",separate="三个独立单任务网络",
           mlp="单塔 MLP",tree="决策树",forest="随机森林",linear="逻辑回归 / Ridge",xgb="XGBoost",
           lightgbm="LightGBM 三配置",history="个人长期历史均值",blend="主模型与 LightGBM 等权融合",
           unseen="五折未见用户（合并折外预测）")
names["global"]="训练及验证集总体均值"
experts=["实时","短期","长期","跨场景与画像","内容"]
names.update({f"mask{i}":"屏蔽"+n for i,n in enumerate(experts)})


def row(label,x):
    add("| "+label+" | "+" | ".join(f"{v:.5f}" for v in x)+" |")


def head():
    add("")
    add("| 模型 | 互动 AUC ↑ | 深看 AUC ↑ | 时长 NMAE ↓ |")
    add("|---|---:|---:|---:|")


def table(title,items):
    add("\n## "+title)
    head()
    for k in ["main"]+items:
        row(names[k],stats[k]["metrics"])


add("# 151 维五专家模型实验记录")
add("\n## 汇报要点")
add("\n- **真实行为顺序的作用最明确。** 与打乱后重训相比，保留顺序使互动和深看 AUC 分别提高 0.01270 和 0.01474，时长误差降低 0.00197，三个配对区间均未跨零。")
add("- **跨场景信息的收益集中在互动。** 互动 AUC 提高 0.01478，95% 区间为 [0.00508, 0.02595]。深看和时长的区间跨零。")
add("- **联合训练有取舍。** 相对独立单任务，互动 AUC 提高 0.02893，深看 AUC 降低 0.00338，时长差异未达显著。")
add("- **结构复杂度的收益有限。** 未观察到注意力、动态门控或五专家相对各自对照的一致显著优势。去除短期或长期视频窗口后，三项差值的区间也都包含零。")
add("- **泛化存在差距。** 未见用户的互动 AUC 在各折间波动较大。五折均保留用户自己的历史，不能外推到零历史新用户。")
add("\n主模型以 151 维结构化特征和最近 12 条、每条 10 维的有序行为为输入。实时专家接收序列与候选内容编码。短期、长期、跨场景与画像、内容四个专家和实时专家分别输出 112 维表示。三个任务独立门控。LightGBM 仅作对照。")
add("\n训练、验证、测试依次为 414,884、18,021、86,915 条曝光。神经网络使用 42、1024、2026 三个种子，训练最多 28 轮、耐心 7 轮，按验证表现选轮后合并训练与验证集，至少重训 8 轮，取三个种子的平均预测。单任务只用对应验证指标。")
add(f"\n互动和深看分别在 {data['user_counts'][0]} 和 {data['user_counts'][1]} 位用户内计算 AUC 后等权平均，每位至少 20 条且有正负例。时长 NMAE 在 {data['valid']:,} 条有效曝光上计算。结果文件保留未舍入值。")
table("序列编码",["no_gru","no_attention","shuffle","test_shuffle","semantic"])
add("\n无序列与语义增强组复用已完成的 151 维三种子预测。无注意力组保留 GRU 末状态，将原注意力输出位置填零。打乱组仅重排每个样本内的有效行为，十个字段整体移动。无序列对比衡量整个序列模块，打乱对比更直接检验顺序。")
table("多时间尺度和跨场景",["short_off","long_off","cross_off"])
add("\n短期组删除 3 天视频历史及依赖它的跨窗口列，剩 127 维。长期组删除此前 25 天的视频历史及相关列，剩 122 维。两组同时关闭相应专家，保留独立的搜索、商城等场景历史。跨场景组删除 17 列，清空行为序列中的场景标记，保留用户画像。")
table("多任务与专家结构",["separate","tower","fixed"])
add("\n固定权重组按任务学习一套与样本无关的权重。单塔组保留 GRU 与候选注意力。结构变化也会改变参数量。")
table("横向对比",["global","history","linear","tree","forest","xgb","lightgbm","mlp","blend"])
add("\n传统监督模型和单塔 MLP 只读同一套 151 维表格，主模型额外读取行为序列。该比较包含输入差异。线性模型沿用 C=0.2 和 Ridge α=150。决策树、随机森林和 XGBoost 采用固定配置、种子 42；LightGBM 复用 151 维正式三配置重训预测。")
table("五折未见用户",["unseen"])
for j,x in enumerate(data["fold_scores"]):
    row(f"第 {j+1} 折",x)
add("\n留出用户不参与该折训练、标准化、选轮或 PCA 拟合。核验每折 PCA 的训练行号，按原始测试行号合并折外预测。保留留出用户自己的过去行为，不对应零历史新用户。")
table("推理时专家屏蔽",[f"mask{i}" for i in range(5)])
add("\n每次清零一个专家的权重并对其余专家重新归一化。共享残差仍在，因此屏蔽对比与删除输入后重训回答不同问题。")
add("\n| 全测试集平均门控权重 | "+" | ".join(experts)+" |")
add("|---|---:|---:|---:|---:|---:|")
for task,weights in zip(["互动","深看","时长"],data["explanation"]["mean_gates"]):
    row(task,weights)
add("\n门控权重表示混合比例。衡量模型敏感度时请同时参考上方专家屏蔽结果。")
add("\n## 真实曝光案例")
add("\n按同一用户的互动预测百分位分组，在时长有效的组内选取互动预测中位记录。高位指前 10%，低位指后 50%。高位未互动是排序反例，不代表使用了 0.5 分类阈值。")
add("\n| 组别 | 组内条数 | 测试行号（从0起） | 实际互动 / 深看 / 时长标签 | 预测互动 / 深看 / 时长 |")
add("|---|---:|---:|---|---|")
for label,a in zip(["高位互动","高位未互动","低位互动","互动未深看"],data["explanation"]["cases"].values()):
    fmt=lambda x:" / ".join(f"{v:.4f}" for v in x)
    add(f"| {label} | {a['n']} | {a['test_row']} | {fmt(a['y'])} | {fmt(a['pred'])} |")
add("\n## LLM 同样本对照")
add("\n复用历史 20 位用户各 30 条的分层切片和已有推理，核对测试行号、用户、日期索引与标签。以下均为全局指标，不与全量用户内 AUC 直接比较。切片按互动率筛选且要求有文本和时长。旧提示词使用未扣除当次行为的原始热度快照，模型可见输入不同。Qwen 短、全上下文 JSON 有效率为 100% 和 86.33%，DeepSeek 为 80.33% 和 77.50%。全样本沿用原预测文件中的解析结果，另列云端解析成功子集。")
for name,a in data["llm"].items():
    add("\n### "+{"all":"原始切片","short_valid":"云端短上下文解析成功","full_valid":"云端全上下文解析成功"}[name]+f"（{a['n']} 条）")
    add("\n| 模型 | 互动全局 AUC | 互动 AP | 深看全局 AUC | 时长 NMAE |")
    add("|---|---:|---:|---:|---:|")
    for k,x in a["scores"].items():
        row(names.get(k,k),x)
add("\n### 原始 600 条上主模型减对照的用户整群配对差值")
add("\n| 模型 | 互动全局 AUC | 互动 AP | 深看全局 AUC | 时长 NMAE |")
add("|---|---:|---:|---:|---:|")
for tag,tests in data["llm"]["all"]["paired"].items():
    add("| "+tag+" | "+" | ".join(f"{a['diff']:+.4f} [{a['ci_low']:+.4f}, {a['ci_high']:+.4f}]" for a in tests)+" |")
add("\n## 配对差值及 95% 区间")
add("\n统一按主模型减对照模型计算。AUC 正值、NMAE 负值有利于主模型。用户级配对 Bootstrap 2,000 次，时长整群抽样。仅反映测试用户抽样波动，未校正多重比较，区间跨零不能据此断言等效。")
add("\n| 对照 | 互动 AUC 差值 | 深看 AUC 差值 | NMAE 差值 |")
add("|---|---|---|---|")
for k,a in stats.items():
    if k in ("main","original"):
        continue
    cells=[f"{d:+.5f} [{lo:+.5f}, {hi:+.5f}]" for d,(lo,hi) in zip(a["main_minus_model"],a["delta_ci"])]
    add("| "+names[k]+" | "+" | ".join(cells)+" |")
add("\n## 复现记录")
add("\n本机使用 mathmodel311 环境。Windows 下先将该环境的 Library\\bin 加入当前进程 PATH，设置 MKL_THREADING_LAYER=SEQUENTIAL 和 OPENBLAS_NUM_THREADS=1，可避免 threadpoolctl 加载错误。训练脚本会跳过已有预测文件，若修改训练配置请换用新输出目录。")
add("\n依次运行 src/31_formal151.py、32_baselines151.py、33_evaluate151.py、34_report151.py。另需保留已有的 mmoe151、tree151、validation_v4 中五折 PCA 和原 LLM 预测。各组列名见 *_columns.json。逐种子选轮、重训轮数和秒数见 [results.json](results.json) 的 training 字段。旧 247 维实验不参与本轮模型排名。")
(out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
