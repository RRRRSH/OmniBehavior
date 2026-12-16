"""Paired user bootstrap for the tree feature ablation and 2 x 3 fusions."""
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
pred = trees.copy()
for name, tree in trees.items():
    for k, p in net.items():
        pred[name+"_"+k] = (tree+p)/2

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
    r = {}
    for k in ["","_semantic","_original","_no_gru"]:
        r["151-247"+k] = d["151"+k]-d["247"+k]
    for w in trees:
        for name in net:
            r[w+"_"+name+"_vs_tree"] = d[w+"_"+name]-d[w]
        r[w+"_gru_gain"] = d[w+"_original"]-d[w+"_no_gru"]
        r[w+"_semantic_gain"] = d[w+"_semantic"]-d[w+"_original"]
    for k in ("gru_gain","semantic_gain"):
        r["interaction_"+k] = r["151_"+k]-r["247_"+k]
    r["new_vs_published"] = d["151_semantic"]-d["247_original"]
    r["new_vs_full_tree"] = d["151_semantic"]-d["247"]
    return r

res = {"metrics":["eng_auc","deep_auc","rel_nmae"],"n":len(t),"n_rel":int(valid.sum()),
       "scores":{k:v.tolist() for k,v in scores.items()},"comparisons":{}}
bs = report(boot)
for k,v in report(scores).items():
    rows = np.vstack([v,np.quantile(bs[k],[.025,.975],axis=0)]).T
    res["comparisons"][k] = rows.tolist()
    print(k,rows.round(6).tolist())
(out/"comparison.json").write_text(json.dumps(res,indent=2),encoding="utf8")

