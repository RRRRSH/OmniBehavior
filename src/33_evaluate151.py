"""Report row-aligned tests and 2,000 paired user bootstrap replicates."""
import importlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
import utils_eval as u

v=importlib.import_module("17_validation")
out=u.OUT_RES/"formal151"
df=pd.read_parquet(u.OUT_DATA/"dataset_tabular.parquet",
                   columns=["uid","date","split","day_idx","vid_seq_idx","user_fold","duration"]+v.Y)
te=df[df.split=="test"]
ids=te.index.to_numpy()
y=te[v.Y].to_numpy(dtype=float).T
uid=te.uid.to_numpy()
valid=y[2]>=0
assert len(ids)==86915 and valid.sum()==60284


def read(file,rows,key="pred"):
    with np.load(file) as z:
        np.testing.assert_array_equal(z["test_ids"],rows)
        p=z[key].astype(float)
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1 and p.shape[-1]==len(rows)
    return p


def ensemble(name,rows=ids,key="pred"):
    return np.mean([read(out/f"{name}_{seed}.npz",rows,key) for seed in v.SEEDS],axis=0)


def score(p,ix=None):
    if ix is None:
        ix=np.arange(len(uid))
    good=ix[valid[ix]]
    return [u.within_user_auc(uid[ix],y[j,ix],p[j,ix])[0] for j in (0,1)]+[
        float(np.abs(y[2,good]-p[2,good]).mean())]


def bootstrap(p):
    estimates=[]
    for j in (0,1):
        a=u.per_user_auc(uid,y[j],p[j])
        x=np.array([a[k][0] for k in sorted(a)])
        estimates.append(np.random.default_rng(0).choice(x,(2000,len(x))).mean(1))
    labels,idx=np.unique(uid[valid],return_inverse=True)
    draws=np.random.default_rng(0).integers(len(labels),size=(2000,len(labels)))
    error=np.bincount(idx,weights=np.abs(y[2,valid]-p[2,valid]))
    estimates.append(error[draws].sum(1)/np.bincount(idx)[draws].sum(1))
    return np.stack(estimates,axis=1)


def llm(p,tree):
    local=pd.read_parquet(u.OUT_RES/"llm_benchmark_preds.parquet")
    cloud=pd.read_parquet(u.OUT_RES/"cloud_llm_preds.parquet")
    ix=local.te_row_idx.to_numpy(dtype=int)
    assert len(set(ix))==600
    for a in (local,cloud):
        np.testing.assert_array_equal(a.te_row_idx,ix)
        np.testing.assert_array_equal(a.uid,uid[ix])
        np.testing.assert_array_equal(a.day_idx,te.day_idx.iloc[ix])
        np.testing.assert_allclose(a[v.Y].to_numpy().T,y[:,ix],atol=1e-6)
    preds={"main":p[:,ix],"lightgbm":tree[:,ix]}
    masks={"all":np.ones(len(ix),bool)}
    for ctx in ("short","full"):
        for tag,a,prefix in [("Qwen",local,"llm_"),("DeepSeek",cloud,"cloud_deepseek_")]:
            k=prefix+ctx+"_"
            preds[tag+"_"+ctx]=a[[k+c for c in ("eng_prob","deep_prob","rel")]].to_numpy(dtype=float).T
        masks[ctx+"_valid"]=cloud["cloud_deepseek_"+ctx+"_valid"].to_numpy(dtype=bool)
    results={}
    for name,keep in masks.items():
        yt=y[:,ix[keep]]
        assert (yt[2]>=0).all()
        rows={}
        for tag,pr in preds.items():
            a=pr[:,keep]
            rows[tag]=[float(roc_auc_score(yt[0],a[0])),float(average_precision_score(yt[0],a[0])),
                       float(roc_auc_score(yt[1],a[1])),float(np.abs(yt[2]-a[2]).mean())]
        results[name]={"n":int(sum(keep)),"scores":rows}
        if name=="all":
            pair={}
            users,code=np.unique(uid[ix],return_inverse=True)
            draws=np.random.default_rng(0).integers(len(users),size=(2000,len(users)))
            for tag,a in preds.items():
                if tag=="main":
                    continue
                ref=preds["main"]
                tests=[u.cluster_bootstrap_metric_diff(uid[ix],yt[j],ref[j],a[j],metric=metric,n_boot=2000)
                       for j,metric in [(0,"roc_auc"),(0,"ap"),(1,"roc_auc")]]
                delta=np.abs(yt[2]-ref[2])-np.abs(yt[2]-a[2])
                bs=np.bincount(code,weights=delta)[draws].sum(1)/np.bincount(code)[draws].sum(1)
                lo,hi=np.quantile(bs,[.025,.975])
                tests.append(dict(diff=float(delta.mean()),ci_low=float(lo),ci_high=float(hi)))
                pair[tag]=tests
            results[name]["paired"]=pair
    return results


def explain(main):
    gates=np.mean([np.load(out/f"main_{seed}.npz")["gates"].astype(float) for seed in v.SEEDS],axis=0)
    assert gates.shape==(len(uid),3,5)
    np.testing.assert_allclose(gates.sum(2),1,atol=1e-6)
    pct=pd.Series(main[0]).groupby(uid).rank(pct=True).values
    cases={}
    for label,mask in {"high_rank_hit":(pct>=.9)&(y[0]==1),
                       "high_rank_miss":(pct>=.9)&(y[0]==0),
                       "low_rank_miss":(pct<=.5)&(y[0]==1),
                       "engaged_not_deep":(y[0]==1)&(y[1]==0)}.items():
        a=np.flatnonzero(mask & valid)
        i=a[np.argsort(main[0,a],kind="stable")[len(a)//2]]
        cases[label]=dict(n=len(a),test_row=int(i),data_row=int(ids[i]),uid=str(uid[i]),
            date=str(te.date.iloc[i]),duration=float(te.duration.iloc[i]),rank=float(pct[i]),
            y=y[:,i].tolist(),pred=main[:,i].tolist(),gates=gates[i].tolist())
    return dict(order=["realtime","short","long","cross_profile","content"],
                mean_gates=gates.mean(0).tolist(),cases=cases)


def evaluate(*, save=True, legacy_llm=False):
    main=ensemble("main")
    preds={"main":main}
    for name in ("no_attention","shuffle","short_off","long_off","cross_off","fixed","tower","mlp"):
        preds[name]=ensemble(name)
    preds["separate"]=np.stack([ensemble(f"task{j}") for j in range(3)])
    preds["test_shuffle"]=ensemble("main",key="test_shuffle")
    for j in range(5):
        preds[f"mask{j}"]=ensemble("main",key=f"mask{j}")
    for name in ("global","history","tree","linear","forest","xgb"):
        preds[name]=read(out/f"{name}.npz",ids)
    for name in ("no_gru","semantic","original"):
        preds[name]=np.mean([read(u.OUT_RES/f"mmoe151/{name}_{seed}.npz",ids) for seed in v.SEEDS],axis=0)
    preds["lightgbm"]=read(u.OUT_RES/"tree151/test.npz",ids)
    preds["blend"]=(main+preds["lightgbm"])/2
    oof=np.full_like(main,np.nan)
    fold_scores=[]
    for f in range(5):
        i=np.flatnonzero(te.user_fold.to_numpy()==f)
        oof[:,i]=ensemble(f"fold{f}",ids[i])
        fold_scores.append(score(oof,i))
    assert np.isfinite(oof).all()
    preds["unseen"]=oof
    ref=bootstrap(main)
    assert np.allclose(preds["original"],main,rtol=0,atol=1e-5)
    stats={}
    for k,p in preds.items():
        assert p.shape==y.shape
        observed=score(p)
        b=bootstrap(p)
        stats[k]=dict(metrics=observed,interval=np.quantile(b,[.025,.975],axis=0).T.tolist(),
                      main_minus_model=(np.array(score(main))-observed).tolist(),
                      delta_ci=np.quantile(ref-b,[.025,.975],axis=0).T.tolist())
        print(k,np.round(observed,5))
    rounds={}
    for file in out.glob("*_*.npz"):
        with np.load(file) as z:
            if "best" in z:
                rounds[file.stem]=[int(z["best"]),int(z["rounds"]),round(float(z["seconds"]),1)]
    data=dict(metrics=["eng_within_user_auc","deep_within_user_auc","rel_nmae"],
              n=len(ids),valid=int(valid.sum()),user_counts=[len(u.per_user_auc(uid,y[i],main[i])) for i in (0,1)],
              models=stats,fold_scores=fold_scores,training=rounds,explanation=explain(main))
    if legacy_llm:
        data.update(llm_metrics=["eng_auc","eng_pr_auc","deep_auc","rel_nmae"],
                    llm=llm(main,preds["lightgbm"]))
    if save:
        v.dump(out/"results.json",data)
        np.savez(out/"ensemble.npz",test_ids=ids,**preds)
    return data


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--legacy-llm", action="store_true", help="Also score the original 600-row pilot")
    evaluate(legacy_llm=parser.parse_args().legacy_llm)
