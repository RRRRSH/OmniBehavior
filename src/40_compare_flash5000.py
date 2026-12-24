"""Recompute paired v5 metrics on frozen test rows without making network calls."""
import json
import importlib
from collections import Counter
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

run=importlib.import_module("39_flash5000")
ev=importlib.import_module("33_evaluate151")
out=run.out


def main():
    ids=np.load(out/"sample.npz")["ids"]
    ix=np.searchsorted(ev.ids,ids)
    np.testing.assert_array_equal(ev.ids[ix],ids)
    assert len(set(ids))==5000
    logs=run.load_log()
    first={}
    valid={}
    for rec in logs:
        i=rec["row"]
        first.setdefault(i,rec)
        if rec["status"]=="ok":
            assert i not in valid
            assert run.p.parse(rec["raw"])==rec["prediction"]
            valid[i]=rec["prediction"]
    assert set(valid)==set(ids)
    pred=np.array([[valid[i][k] for i in ids] for k in run.p.KEYS])
    d=ev.te.iloc[ix]
    assert (d.duration>0).all() and (d.y_rel_ratio>=0).all()
    sec=pred[2].copy()
    pred[2]=np.minimum(sec/np.maximum(1,d.duration.to_numpy()),2)/2
    base=ev.ensemble("main")
    old=json.loads((ev.out/"results.json").read_text(encoding="utf8"))
    np.testing.assert_allclose(ev.score(base),old["models"]["main"]["metrics"],atol=1e-9,rtol=0)
    model=base[:,ix]
    assert np.isfinite(pred).all() and model.shape==pred.shape==(3,5000)
    ev.uid=ev.uid[ix]
    ev.y=ev.y[:,ix]
    ev.valid=ev.y[2]>=0
    assert ev.valid.all()
    counts=np.unique(ev.uid,return_counts=True)[1]
    scores={}
    boot={}
    for name,a in [("main",model),("flash",pred)]:
        scores[name]=dict(primary=ev.score(a),
            global_auc=[roc_auc_score(ev.y[j],a[j]) for j in (0,1)],
            ap=[average_precision_score(ev.y[j],a[j]) for j in (0,1)],
            mean_prob=a[:2].mean(axis=1).tolist())
        boot[name]=ev.bootstrap(a)
    delta=np.subtract(scores["main"]["primary"],scores["flash"]["primary"])
    ci=np.quantile(boot["main"]-boot["flash"],[.025,.975],axis=0).T
    stats=dict(rows=len(ids),users=len(counts),at_least_20=int(sum(counts>=20)),
        eligible=[len(ev.u.per_user_auc(ev.uid,ev.y[j],pred[j])) for j in (0,1)],
        positives=ev.y[:2].sum(axis=1).astype(int).tolist(),metrics=old["metrics"],scores=scores,
        main_minus_flash=delta.tolist(),ci95=ci.tolist(),paired_user_draws=2000,
        calls=len(logs),first_ok=sum(x["status"]=="ok" for x in first.values()),
        statuses=Counter(x["status"] for x in logs),models=Counter(str(x.get("model")) for x in logs),
        finishes=Counter(str(x.get("finish")) for x in logs),
        seconds=max(x["ts"]+x["seconds"] for x in logs)-min(x["ts"] for x in logs),
        mean_seconds=float(np.mean([x["seconds"] for x in logs])),
        tokens={k:sum((r.get("usage") or {}).get(k,0) or 0 for r in logs)
                        for k in ["prompt_tokens","completion_tokens"]})
    np.savez_compressed(out/"paired.npz",test_ids=ids,main=model,flash=pred,flash_seconds=sec,labels=ev.y)
    report=json.dumps(stats,indent=2,allow_nan=False)
    (out/"comparison.json").write_text(report,encoding="utf8")
    print(report)


if __name__=="__main__":
    main()
