"""Paired user bootstrap for the MMoE feature ablation and matched fusions."""
import json
import numpy as np
import pandas as pd
import utils_eval as u

out = u.OUT_RES / "tree151"
df = pd.read_parquet(u.OUT_DATA / "dataset_tabular.parquet",
                     columns="uid date split y_engage y_deep10 y_rel_ratio".split())
t = df[df.split == "test"]
g = pd.read_parquet(u.OUT_RES / "mmoe_test_preds_and_gates.parquet")
for key in ("uid", "date"):
    np.testing.assert_array_equal(t[key].values, g[key].values)
keys = ["p_eng", "p_deep", "p_rel"]
with np.load(u.OUT_RES / "gbdt_test_preds.npz") as z:
    full = np.stack([z[k] for k in keys])
orig = g[[k+"_mmoe" for k in keys]].values.T.astype(float)
np.testing.assert_allclose((full+orig)/2, g[[k+"_hybrid" for k in keys]].values.T, atol=1e-7)


def load(path):
    with np.load(path) as z:
        np.testing.assert_array_equal(z["test_ids"], t.index)
        p = z["pred"]
        assert p.shape == full.shape and p.min() >= 0 and p.max() <= 1
        return p


def ensemble(folder):
    return np.mean([load(u.OUT_RES/folder/f"seed_{seed}.npz")
                    for seed in (42,1024,2026)], axis=0, dtype=float)


net = {"semantic": ensemble("history_semantic"), "original": orig,
       "no_gru": ensemble("no_gru_attention")}
print("Verified all six seed files and original fusion", full.shape)
trees = {"247": full, "151": load(out/"test.npz")}

out = u.OUT_RES/"mmoe151"
nets = {"247": net, "151": {}}
epochs = {}
for name in net:
    files = [out/f"{name}_{seed}.npz" for seed in (42,1024,2026)]
    nets["151"][name] = np.mean([load(f) for f in files],axis=0,dtype=float)
    epochs[name] = [int(np.load(f)["best"]) for f in files]

pred = trees.copy()
for width, models in nets.items():
    for name, p in models.items():
        pred["NN_"+width+"_"+name] = p
        for tree, q in trees.items():
            pred[tree+"_"+width+"_"+name] = (p+q)/2
valid = t.y_rel_ratio.values >= 0
users, ids = np.unique(t.uid.values[valid], return_inverse=True)
rng = np.random.default_rng(0)
draw = rng.integers(len(users), size=(2000,len(users)))
counts = np.bincount(ids)[draw].sum(1)
scores = {}
boot = {}
for name, p in pred.items():
    values, reps = [], []
    for i, col in enumerate(("y_engage","y_deep10")):
        a = u.per_user_auc(t.uid.values,t[col].values,p[i],20)
        x = np.array([a[k][0] for k in sorted(a)])
        values.append(x.mean())
        reps.append(np.random.default_rng(0).choice(x,(2000,len(x))).mean(1))
    err = np.abs(p[2,valid]-t.y_rel_ratio.values[valid])
    values.append(err.mean())
    reps.append(np.bincount(ids, weights=err)[draw].sum(1)/counts)
    scores[name] = np.array(values)
    boot[name] = np.stack(reps,axis=1)
    print(name, scores[name].round(6))


def report(d):
    # All differences take the second model minus the first.
    result = {}
    for tree in ("NN","151","247"):
        for tag,a,b in (("gru","no_gru","original"),("sem","original","semantic"),
                        ("total","no_gru","semantic")):
            for width in nets:
                k = tree+"_"+width+"_"
                result[k+tag] = d[k+b]-d[k+a]
            result[tree+"_interaction_"+tag] = result[tree+"_151_"+tag]-result[tree+"_247_"+tag]
        for name in net:
            result[tree+"_reduction_"+name] = d[tree+"_151_"+name]-d[tree+"_247_"+name]
    for name in net:
        result["vs_151tree_"+name] = d["151_151_"+name]-d["151"]
        result["vs_published_"+name] = d["151_151_"+name]-d["247_247_original"]
    return result


res = {"metrics":["eng_auc","deep_auc","rel_nmae"],"n":len(t),"n_rel":int(valid.sum()),
       "best_epochs":epochs,"scores":{k:v.tolist() for k,v in scores.items()},"comparisons":{}}
bs = report(boot)
for k,v in report(scores).items():
    rows = np.vstack([v,np.quantile(bs[k],[.025,.975],axis=0)]).T
    res["comparisons"][k] = rows.tolist()
    if k.startswith(("NN_151","NN_interaction","151_151","vs_published_semantic")):
        print(k,rows.round(6).tolist())
(out/"comparison.json").write_text(json.dumps(res,indent=2),encoding="utf8")
