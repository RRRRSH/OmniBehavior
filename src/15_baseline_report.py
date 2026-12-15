"""Validate the saved predictions independently and publish the matched baseline results."""
from pathlib import Path
from xml.sax.saxutils import escape
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/results/traditional"
TASKS = ["eng_within_user_auc", "deep_within_user_auc", "rel_nmae"]
NAMES = {"linear_Basic": "Logistic / Ridge", "forest_Basic": "Random Forest",
         "lgb_Basic": "LightGBM-Basic", "lgb_Recent": "LightGBM-Recent", "lgb_Full": "LightGBM-Full"}
PAIRS = [("lgb_Full", "lgb_Basic"), ("lgb_Recent", "lgb_Basic"), ("lgb_Full", "lgb_Recent"),
         ("train_only_Full", "train_only_Basic"), ("lgb_Basic","forest_Basic"), ("lgb_Basic","linear_Basic")]


def auc_by_user(frame, target, p):
    values = {}
    for uid, idx in frame.groupby("uid").indices.items():
        y = frame[target].to_numpy()[idx].astype(bool)
        n = int(y.sum())
        if len(idx) >= 20 and 0 < n < len(idx):
            ranks = rankdata(p[idx].clip(1e-6, 1-1e-6))
            values[uid] = (ranks[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
    return pd.Series(values)


def validate(results):
    tab = pd.read_parquet(ROOT/"outputs/data/dataset_tabular.parquet", columns=[
        "uid","vid_seq_idx","split","y_engage","y_deep10","y_rel_ratio"])
    test = tab[tab.split == "test"].reset_index(drop=True)
    y = test.y_rel_ratio.to_numpy()
    ok = y >= 0
    for key,m in results.items():
        with np.load(OUT/f"{key}.npz") as z:
            assert np.array_equal(z["uid"], test.uid)
            assert np.array_equal(z["idx"], test.vid_seq_idx)
            p = z["pred"]
        eng = auc_by_user(test,"y_engage",p[0])
        deep = auc_by_user(test,"y_deep10",p[1])
        assert len(eng)==m["eng_within_users"] and len(deep)==m["deep_within_users"]
        check = [eng.mean(),deep.mean(),np.abs(y[ok]-p[2,ok]).mean()]
        np.testing.assert_allclose(check,[m[k] for k in TASKS],rtol=0,atol=1e-10)
        print(key,*(round(x,6) for x in check))


def effect_plot(tests):
    """All signs point right for improvement. Intervals apply to each difference."""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="420" viewBox="0 0 1320 420" font-family="Microsoft YaHei, sans-serif">',
             '<rect width="1320" height="420" fill="white"/>']
    def text(x,y,s,size=18,anchor="start",color="#192F4D"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{escape(s)}</text>')

    def line(x1,x2,y,c,width):
        parts.append(f'<path d="M{x1} {y} H{x2}" stroke="{c}" stroke-width="{width}"/>')

    text(32,44,"固定 LightGBM 训练流程，比较三组特征的预测增益",28)
    labels = ["Full 相对 Basic", "Recent 相对 Basic", "Full 相对 Recent"]
    for j,label in enumerate(labels):
        text(32,166+j*80,label,20)
    for i,(metric,title,color) in enumerate(zip(TASKS,["互动 AUC 提升","深看 AUC 提升","时长 NMAE 降低"],
                                                 ["#2449CF","#007C74","#AC4A08"])):
        start=295+i*350
        text(start+126,99,title,21,"middle",color)
        points=[]
        for a,b in PAIRS[:3]:
            d=tests[a+"_minus_"+b][metric]
            sign=-1 if i==2 else 1
            points.append(sorted([sign*d[k] for k in ["ci_low","diff","ci_high"]]))
        lo=min(0,min(p[0] for p in points))
        hi=max(p[2] for p in points)
        def pos(v):
            return start+250*(v-lo)/(hi-lo)
        for j,(l,v,h) in enumerate(points):
            y=164+j*80
            line(start,start+250,y,"#DAE3F0",2)
            line(pos(l),pos(h),y,color,5)
            parts.append(f'<circle cx="{pos(v)}" cy="{y}" r="8" fill="{color}"/>')
            text(pos(v),y-17,f"{v:+.4f}",18,"middle",color)
        text(start,360,f"{lo:.3f}",15,"middle")
        text(start+250,360,f"{hi:.3f}",15,"middle")
    text(32,400,"点为增益，线段为用户级 95% 置信区间。三列刻度不同，向右均表示改善。",17)
    (OUT/"effects.svg").write_text("".join(parts)+"</svg>",encoding="utf8")


def main():
    meta = json.loads((OUT/"metrics.json").read_text(encoding="utf8"))
    m = meta["models"]
    validate(m)
    tests = json.loads((OUT/"paired.json").read_text(encoding="utf8"))
    effect_plot(tests)
    labels = ["互动用户内 AUC ↑","深看用户内 AUC ↑","时长 NMAE ↓"]
    lines = ["# 传统模型对照与特征增量","",
        "同一测试集比较 3 种传统方法，再固定 LightGBM 训练流程，只改变特征集合。原融合模型不参与基线训练。",
        ("本轮重新训练了 Basic、Recent、线性模型和随机森林。Full 重训中断，改用原 04 脚本同协议保存的预测。已按当前标签重算指标、核对原结果，并逐行核验正式树预测和 MMoE 的平均值与历史融合预测一致。历史 Full 的运行环境可能不同。" if meta.get("full_source") else "全部模型使用本次训练预测。"),
        "", "## 合并训练集与验证集后的结果","",
        "| 方法 | 维度 | 互动用户内 AUC ↑ | 深看用户内 AUC ↑ | 时长 NMAE ↓ | 互动 PR-AUC | 排除高相似曝光后互动 AUC |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    records = []
    for k,name in NAMES.items():
        dims = len(meta["columns"][k.split("_")[-1]])
        vals = [m[k][met] for met in TASKS+["eng_pr_auc","eng_within_user_auc_norepeat"]]
        lines.append(f"| {name} | {dims} | " + " | ".join(f"{v:.5f}" for v in vals)+" |")
        records.append(dict(model=name,n_features=dims,**m[k]))
    pd.DataFrame(records).to_csv(OUT/"models.csv",encoding="utf-8-sig",index=False)
    lines += ["","![特征增量和配对区间](effects.svg)","","## 用户配对检验","",
        "差值为前者减后者。正的 AUC 差值、负的 NMAE 差值代表前者更好。方括号内是 95% 置信区间，粗体表示区间不含零。最后两行比较同一组基础特征下不同学习方法的表现。","",
        "| 对照 | "+" | ".join(labels)+" |","|---|---:|---:|---:|"]
    for a,b in PAIRS:
        comp = tests[a+"_minus_"+b]
        cells = []
        for k in TASKS + ["eng_within_user_auc_norepeat","eng_global_auc","eng_pr_auc"]:
            d = comp[k]
            assert abs(d["diff"]-(m[a][k]-m[b][k]))<1e-7,(a,b,k)
            v=f"{d['diff']:+.5f} [{d['ci_low']:+.5f}, {d['ci_high']:+.5f}]"
            cells.append("**"+v+"**" if d["significant_95"] else v)
        label = "Full − Basic（仅训练期）" if a.startswith("train_only") else NAMES[a]+" − "+NAMES[b]
        lines.append("| "+label+" | "+" | ".join(cells[:3])+" |")
    p=tests["lgb_Full_minus_lgb_Basic"]
    lines+=["",f"Full 相对 Basic 的互动排序在 {p[TASKS[0]]['share_users_a_better']:.1%} 的有效用户上提高，深看排序在 {p[TASKS[1]]['share_users_a_better']:.1%} 的有效用户上提高。", "",
        "## 如何阅读三组特征","",
        "- Basic 的 66 维包括视频属性及时间等 23 维、校正后热度 12 维、静态画像 21 维、近三天基础行为统计 10 维。保留热度以避免把热度差异归给复杂特征。",
        "- Recent 在相同基础上增加前 10 条的互动率、深看率、完播率、平均对数播放时长、平均相对时长和点赞率，共 72 维。",
        "- Full 使用全部 247 维表格特征，还包含长期窗口、更多近期状态、BGE 文本、跨场景信息和交叉特征。没有直接输入原始 GRU 序列。三组严格嵌套，列名详见 metrics.json。",
        "- Recent 到 Full 检验更丰富特征的合计增量。不能仅据此判断某个专家、某个时间窗口或某种语义编码的独立贡献。","",
        "## 训练与复核","",
        "2025 年 9 月 15 日至 10 月 26 日训练，10 月 27 日至 11 月 2 日验证，11 月 3 至 30 日测试。正式拟合 432,905 行，其中时长有效 309,756 行。测试 86,915 行，时长有效 60,284 行。分类按用户等权平均 AUC，每人至少 20 条且有正负例，互动 99 人，深看 123 人。时长以截断并归一化至 0–1 的比例计算平均绝对误差。",
        "",
        "三种 LightGBM 复用 04 脚本的三配置集成。各配置在训练期内部使用同种子随机留出 10% 早停，按 max(80, floor(1.08 × 最佳迭代数)) 决定重训轮数。最终均拟合 train+val。相同的是选轮规则，各组实际轮数允许不同。仅训练期结果采用早停阶段的集成预测。",
        "",
        "线性模型和随机森林使用固定参数，均在 train+val 上拟合。分类用标准化 Logistic 回归 C=0.2，时长用标准化 Ridge 回归 α=150。随机森林每任务 200 棵树，每叶至少 20 条，候选特征数取平方根。不同模型的调参预算和训练目标并不完全一致。",
        "",
        "用户内 AUC 做 2,000 次用户配对重抽样，时长和全局指标做 1,000 次按用户整群重抽样。沿用既有热度校正规则，退出时刻快照和小时字段仍有时间边界风险。基线在查看早前测试结果后追加，区间未校正多重比较，属于探索性证据。",
        "",
        "在项目根目录运行 python src/14_traditional_baselines.py，再运行 python src/15_baseline_report.py。后者核对测试行标识，用秩和独立复算用户内 AUC，并核对时长误差与各配对差值。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

