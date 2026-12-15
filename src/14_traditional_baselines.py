"""Paired traditional baselines; use the same time splits and evaluation as 04/10."""
import importlib
import json
import sys
import pandas as pd
import time
import platform
from pathlib import Path

import numpy as np
import sklearn
import lightgbm
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import utils_eval as ev

fit_lgb = importlib.import_module("04_train_baselines_and_ablation").fit_tuned_lgb_ensemble
compare = importlib.import_module("10_significance_and_robustness").compare
OUT = ev.OUT_RES / "traditional"
Y = ["y_engage", "y_deep10", "y_rel_ratio"]
METRICS = ["eng_within_user_auc", "deep_within_user_auc", "rel_nmae"]
RECENT = ["rt_r10_eng_rate", "rt_r10_deep10_rate", "rt_r10_comp_rate",
          "rt_r10_log_pd_mean", "rt_r10_rel_mean", "rt_r10_like_rate"]
RF = dict(n_estimators=200, min_samples_leaf=20, max_features="sqrt",
          random_state=42, n_jobs=8, bootstrap=True)


def write_json(name, obj):
    target = OUT / name
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(target)


def features(profiles):
    basic = ev.INTRINSIC_COLS + ev.POP_COLS + profiles + ev.SHORT_TAB_COLS
    full = ev.get_feature_sets(profiles)["full_all"]
    assert len(set(basic)) == 66 and len(set(full)) == 247
    assert set(basic) < set(basic + RECENT) < set(full)
    return {"Basic": basic, "Recent": basic + RECENT, "Full": full}


def conventional(train, test, cols, forest):
    x = train[cols].to_numpy(dtype=np.float32)
    xt = test[cols].to_numpy(dtype=np.float32)
    results = []
    for j, col in enumerate(Y):
        y = train[col].to_numpy()
        valid = y >= 0
        if forest:
            model = (RandomForestClassifier if j < 2 else RandomForestRegressor)(**RF)
        else:
            estimator = LogisticRegression(C=0.2, max_iter=1000) if j < 2 else Ridge(alpha=150.)
            model = make_pipeline(StandardScaler(), estimator)
        with threadpool_limits(limits=1, user_api="blas"):
            model.fit(x[valid], y[valid])
            p = model.predict_proba(xt)[:, 1] if j < 2 else model.predict(xt)
        results.append(np.clip(p, 0, 1))
        print("   fitted", col, valid.sum())
        del model
    return results


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    df, profiles = ev.load_full_dataframe()
    groups = features(profiles)
    keep = groups["Full"] + Y + ["uid","date","day_idx","vid_seq_idx","split","y_comp","is_repeat_exposure"]
    df = df[keep].copy()
    tr, va, te = [df[df.split==k].reset_index(drop=True) for k in ("train","val","test")]
    assert tr.day_idx.max() < va.day_idx.min() <= va.day_idx.max() < te.day_idx.min()
    assert not te.duplicated(["uid","vid_seq_idx"]).any()
    meta = {k:dict(rows=len(d), users=d.uid.nunique(), valid_duration=int((d.y_rel_ratio>=0).sum()),
                   days=[int(d.day_idx.min()),int(d.day_idx.max())]) for k,d in zip(("train","val","test"),(tr,va,te))}
    print(meta)
    record = dict(splits=meta, columns=groups, rf=RF, versions=dict(python=platform.python_version(),
                  lightgbm=lightgbm.__version__, sklearn=sklearn.__version__, numpy=np.__version__), models={})
    pred = {}
    def save(key, ps):
        p = np.array(ps[:3],dtype=np.float64)
        assert p.shape==(3,len(te)) and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
        pred[key]=p
        m = ev.evaluate_predictions(te,*p)
        record["models"][key]=m
        print(key, [round(m[k],6) for k in METRICS])
        np.savez_compressed(OUT/(key+".npz"), pred=p, uid=te.uid.to_numpy(dtype=str), idx=te.vid_seq_idx.to_numpy())
        write_json("metrics.json",record)

    cached = "--resume-with-original-full" in sys.argv
    if cached:
        prior = json.loads((OUT/"metrics.json").read_text(encoding="utf8"))
        assert prior["columns"] == groups and prior["splits"] == meta
        for name in ["Basic","Recent"]:
            for prefix in ["lgb_","train_only_"]:
                k = prefix+name
                with np.load(OUT/(k+".npz")) as z:
                    assert np.array_equal(z["uid"],te.uid) and np.array_equal(z["idx"],te.vid_seq_idx)
                    pred[k] = z["pred"]
                record["models"][k] = prior["models"][k]
        record["full_source"]="Original 04 predictions (gbdt_test_preds and ablation_test_preds)"
        ref = json.loads((ev.OUT_RES/"baselines_and_ablation.json").read_text(encoding="utf8"))["baselines"]
        mm = pd.read_parquet(ev.OUT_RES/"mmoe_test_preds_and_gates.parquet")
        assert np.array_equal(mm.uid,te.uid) and np.array_equal(mm.date,te.date)
        for key,src,prefix,refkey in [
            ("lgb_Full","gbdt_test_preds","p_","gbdt_full"),
            ("train_only_Full","ablation_test_preds","gbdt_tuned_tronly__","gbdt_tuned_tronly")]:
            with np.load(ev.OUT_RES/(src+".npz")) as z:
                ps=[z[prefix+t] for t in ("eng","deep","rel")]
            if key=="lgb_Full":
                for t,p in zip(("eng","deep","rel"),ps):
                    np.testing.assert_allclose((mm["p_"+t+"_mmoe"]+p)/2,mm["p_"+t+"_hybrid"],atol=1e-6)
            save(key,ps)
            for metric in METRICS:
                assert abs(record["models"][key][metric]-ref[refkey]["test"][metric])<1e-5
    for name in ([] if cached else ["Basic","Recent","Full"]):
        print("LightGBM",name,len(groups[name]),time.ctime())
        _,_,_,_,refit,train_only = fit_lgb(tr,va,te,groups[name])
        save("lgb_"+name,refit)
        save("train_only_"+name,train_only)
    tv = df[df.split!="test"]
    for key, forest in [("linear", False),("forest", True)]:
        print(key,time.ctime())
        k=key+"_Basic"
        if cached and k in prior["models"]:
            with np.load(OUT/(k+".npz")) as z:
                assert np.array_equal(z["uid"],te.uid) and np.array_equal(z["idx"],te.vid_seq_idx)
                save(k,z["pred"])
        else:
            save(k,conventional(tv,te,groups["Basic"],forest))
    with np.load(ev.OUT_RES/"gbdt_test_preds.npz") as old:
        record["full_reference_max_abs_diff"] = [float(np.max(np.abs(p-old["p_"+k]))) for p,k in zip(pred["lgb_Full"],["eng","deep","rel"])]
    write_json("metrics.json",record)
    print("Reference check",record["full_reference_max_abs_diff"])
    tests={}
    for a,b in [("lgb_Full","lgb_Basic"),("lgb_Recent","lgb_Basic"),("lgb_Full","lgb_Recent"),
                ("train_only_Full","train_only_Basic"),("lgb_Basic","forest_Basic"),("lgb_Basic","linear_Basic")]:
        print("Comparing",a,b,time.ctime())
        tests[a+"_minus_"+b]=compare(te,pred[a],pred[b],n_boot=1000)
        write_json("paired.json",tests)
    print("Done",time.ctime())


if __name__ == "__main__":
    main()

