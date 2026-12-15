"""Recompute V4 evaluation from verified checkpoints; --partial publishes available sections."""
import json
from pathlib import Path
import sys
import importlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

import utils_eval as u
v=importlib.import_module('17_validation')
nmae=importlib.import_module('10_significance_and_robustness').nmae_diff_cluster
out=v.OUT
seeds=v.SEEDS


def read(key,idx,field='pred'):
    with np.load(out/(key+'.npz')) as z:
        assert np.array_equal(z['ids'],idx),key
        p=z[field].astype('float64')
        assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
        return p


def scores(d,p):
    assert p.shape==(3,len(d))
    m={}
    for j,k in enumerate(['eng','deep']):
        y=d[v.Y[j]].values
        t=pd.DataFrame({'y':y,'p':p[j].clip(1e-6,1-1e-6),'u':d.uid.values})
        t['rank']=t.groupby('u').p.rank()*y
        a=t.groupby('u').agg(n=('y','size'),s=('y','sum'),r=('rank','sum'))
        a=a[(a.n>=20)&(a.s>0)&(a.s<a.n)]
        wu=((a.r-a.s*(a.s+1)/2)/(a.s*(a.n-a.s))).mean()
        assert np.isfinite(wu)
        m[k+'_within_user_auc']=float(wu)
        m[k+'_users']=len(a)
        m[k+'_global_auc']=float(roc_auc_score(y,t.p))
        m[k+'_pr_auc']=float(average_precision_score(y,t.p))
    y=d.y_rel_ratio.values
    m['rel_nmae']=float(np.abs(y[y>=0]-p[2,y>=0]).mean())
    m['valid_rel']=int((y>=0).sum())
    return m


def test(d,a,b):
    uid=d.uid.values
    return {k:u.paired_within_user_test(uid,d[v.Y[j]].values,a[j],b[j]) if j<2
            else nmae(uid,d.y_rel_ratio.values,a[j],b[j],n_boot=1000,seed=3) for j,k in enumerate(v.KEYS)}


def neural(tag,arch,idx,kind='ordered'):
    def one(sd):
        if kind=='single':
            return np.stack([read(f'{tag}_{arch}_{j}_ordered_{sd}',idx) for j in range(3)])
        order='shuffle' if kind=='shuffle' else 'ordered'
        field='test_shuffle' if kind=='test_shuffle' else 'pred'
        return read(f'{tag}_{arch}_-1_{order}_{sd}',idx,field)
    return np.stack([one(sd) for sd in seeds])


def tree(tag,idx):
    return np.array([[read(f'{tag}_tree_{sd}_{j}',idx) for j in range(3)] for sd in seeds])


def summary(df,partial):
    idx=np.flatnonzero(df.split=='test')
    te=df.iloc[idx]
    sections={}
    missing=[]
    def add(title,models,pairs,desc):
        score={k:scores(te,p.mean(0)) for k,p in models.items()}
        raw={k:[scores(te,a) for a in p] for k,p in models.items()}
        tests={}
        for a,b in pairs:
            cmp=test(te,models[a].mean(0),models[b].mean(0))
            for m in v.KEYS:
                assert abs(cmp[m]['diff']-(score[a][m]-score[b][m]))<1e-7
            tests[a+' − '+b]=cmp
        sections[title]=dict(models=score,individual=raw,tests=tests,method=desc)
    def ready(fn):
        try:fn()
        except FileNotFoundError as e:
            if not partial:raise
            missing.append(Path(e.filename).name)

    for arch in ['B','D']:
        def single():
            models={k:neural('control',arch,idx,key) for k,key in [('独立三网络','single'),('共享网络','ordered')]}
            label='E1 '+arch+' 的多任务学习'
            add(label,models,[('共享网络','独立三网络')],'同一主干独立拟合三个单任务，与一个联合网络比较。按各自目标早停，独立任务只计算相应损失。参数量统计有效训练参数，耗时为本机单次训练过程，受并行负载影响。')
            for k,tasks in [('共享网络',[-1]),('独立三网络',[0,1,2])]:
                params=secs=0
                for sd in seeds:
                    for j in tasks:
                        with np.load(out/f'control_{arch}_{j}_ordered_{sd}.npz') as z:
                            params+=int(z['params'])
                            secs+=float(z['seconds'])
                sections[label]['models'][k].update(params=params//len(seeds),seconds=secs)
        def order():
            models={k:neural('control',arch,idx,key) for k,key in [('按序训练','ordered'),('打乱重训','shuffle'),('仅测试打乱','test_shuffle')]}
            add('E2 '+arch+' 的顺序检验',models,[('按序训练','打乱重训'),('按序训练','仅测试打乱')],
                '同一种子下固定有效位置的随机排列。每条行为的十个字段整体移动，填充位置不变。保留表格中的近期趋势和次序信息，仅测试原始序列排序的增量。')
        ready(single)
        ready(order)
    def timescales():
        names=['三尺度','仅近期','近期与短期','近期与长期','短期与长期']
        models={}
        for name,mode in zip(names,v.SETS):
            models[name]=(tree(mode,idx)+neural(mode,'D',idx))/2
        add('E3 时间尺度消融',models,[(names[0],n) for n in names[1:]]+[(names[2],names[3])],
            '移除对应视频行为输入、混合派生项、专家权重和共享旁路相关输入。保留其他场景独立历史。两分支都重新训练，并对三个输出分别等权融合。')
        sections['E3 时间尺度消融']['branches']={name:{k:scores(te,ps.mean(0)) for k,ps in [('tree',tree(mode,idx)),('network',neural(mode,'D',idx))]} for name,mode in zip(names,v.SETS)}
    def unseen():
        models={};folds={}
        used=np.zeros(len(te),int)
        for f in range(5):
            mask=(te.user_fold.to_numpy()==f)
            ids=idx[mask]
            assert not set(df.uid[(df.split!='test')&(df.user_fold!=f)])&set(df.uid.iloc[ids])
            t=tree(f'fold{f}',ids)
            d=neural(f'fold{f}','D',ids)
            b=neural(f'fold{f}','B',ids)
            used+=mask
            for name,p in [('Recent',tree(f'recent{f}',ids)),('Full',t),('MMoE',d),('主模型',(t+d)/2),('单塔融合',(t+b)/2)]:
                models.setdefault(name,np.zeros((3,3,len(te))))[:,:,mask]=p
                folds.setdefault(name,[]).append(scores(te.iloc[mask],p.mean(0)))
        assert np.all(used==1)
        add('E4 五折未见用户',models,[('主模型',x) for x in ['Recent','Full','MMoE','单塔融合']],
            '各折留出用户完全不参与训练、验证选轮、标准化和 PCA 拟合。主表按折外预测合并计算。留出账号已有个人历史，不能外推到零历史用户。')
        sec=sections['E4 五折未见用户']
        sec['folds']=folds
        sec['fold_stats']={k:{m:[float(fn([z[m] for z in rows])) for fn in [np.mean,np.std]] for m in v.KEYS} for k,rows in folds.items()}
    def sweep():
        ps={f'{k} 天':np.stack([read(f'days{k}_{sd}',idx) for sd in seeds]) for k in [1,3,7,14,28]}
        add('E3 补充窗口对照',ps,[('28 天',k) for k in list(ps)[:-1]],'轻量 LightGBM。在固定视频、画像、热度输入上增加历史曝光量、互动率、深看率、相对时长。仅取具备完整日历窗口的训练期，验证集早停。')
    for fn in [timescales,unseen,sweep]:ready(fn)
    return sections,missing


def report(sections,missing):
    lines=['# 用户多维反馈预测补充验证','']
    if missing:lines+=['**中间结果。仅展示已完成的对照。**','']
    lines+=['B 为单塔 GRU-Attention，D 为动态门控五专家。三种子为 42、1024、2026。E1 和 E2 只在训练集拟合。E3 主实验和 E4 采用时间验证集选轮，合并训练集与验证集重训。树分支使用三种配置，神经网络重训至少 8 轮。测试期为 11 月 3 至 30 日。','',
    '差值为前者减后者。互动与深看用用户内 AUC，时长用归一化目标的平均绝对误差。粗体差值的用户级 95% 区间不含零。AUC 重抽 2,000 次，误差整群重抽 1,000 次。区间未校正多重检验，也不含重训变异。已查看过测试集，本轮均为探索性分析。','']
    for title,sec in sections.items():
        lines+=['## '+title,'',sec['method'],'','| 模型 | 互动 ↑ | 深看 ↑ | 时长 ↓ | 参数量 / 单种子 | 三种子总秒数 |','|---|---:|---:|---:|---:|---:|']
        for name,m in sec['models'].items():
            vals=[f'{m[k]:.5f}' for k in v.KEYS]+[str(m.get('params','—')),str(round(m['seconds'])) if 'seconds' in m else '—']
            lines.append('| '+name+' | '+' | '.join(vals)+' |')
        lines+=['','| 配对差值 | 互动 | 深看 | 时长 |','|---|---:|---:|---:|']
        for pair,stats in sec['tests'].items():
            vals=[]
            for k in v.KEYS:
                d=stats[k]
                z=f"{d['diff']:+.5f} [{d['ci_low']:+.5f}, {d['ci_high']:+.5f}]"
                vals.append('**'+z+'**' if d['significant_95'] else z)
            lines.append('| '+pair+' | '+' | '.join(vals)+' |')
        if 'fold_stats' in sec:
            lines+=['','| 五折均值 ± 折间标准差 | 互动 | 深看 | 时长 |','|---|---:|---:|---:|']
            for name,stats in sec['fold_stats'].items():
                lines.append('| '+name+' | '+' | '.join(f'{stats[k][0]:.5f} ± {stats[k][1]:.5f}' for k in v.KEYS)+' |')
        lines+=['']
    return '\n'.join(lines)


def main(partial):
    df=pd.read_parquet(u.OUT_DATA/'dataset_tabular.parquet',columns=['uid','user_fold','split',*v.Y])
    sections,missing=summary(df,partial)
    v.dump(out/'evaluation.json',dict(sections=sections,pending=missing))
    tmp=out/'report.tmp'
    tmp.write_text(report(sections,missing),encoding='utf8')
    tmp.replace(out/'report.md')
    print('Reported',list(sections),'waiting for',missing,flush=True)


if __name__=='__main__':
    main('--partial' in sys.argv)

