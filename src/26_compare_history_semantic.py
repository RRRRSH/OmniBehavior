"""Compare paired predictions from the ablation and the published refit."""
import json
import numpy as np
import pandas as pd
import utils_eval as u

out = u.OUT_RES / "history_semantic"
df = pd.read_parquet(u.OUT_DATA / "dataset_tabular.parquet",
                     columns="uid date split y_engage y_deep10 y_rel_ratio".split())
t = df[df.split == "test"]
g = pd.read_parquet(u.OUT_RES / "mmoe_test_preds_and_gates.parquet")
for key in ("uid", "date"):
    assert np.array_equal(t[key].values, g[key].values)
keys = ["p_eng", "p_deep", "p_rel"]
tree = np.stack([np.load(u.OUT_RES / "gbdt_test_preds.npz")[k] for k in keys])
base = g[[k + "_mmoe" for k in keys]].values.T.astype(float)
hybrid = g[[k + "_hybrid" for k in keys]].values.T.astype(float)
np.testing.assert_allclose((base + tree)/2, hybrid, atol=1e-7)
runs = []
results = {"best_epochs": {}}
for seed in (42, 1024, 2026):
    z = np.load(out / f"seed_{seed}.npz")
    assert np.array_equal(z["test_ids"], t.index)
    runs.append(z["pred"])
    results["best_epochs"][seed] = int(z["best"])
pred = np.mean(runs, axis=0, dtype=float)
assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
uid = t.uid.values
valid = t.y_rel_ratio.values >= 0
users, ids = np.unique(uid[valid], return_inverse=True)
draw = np.random.default_rng(0).integers(len(users), size=(2000, len(users)))
for name, a, b in (("MMoE", base, pred), ("Hybrid", hybrid, (pred + tree)/2)):
    stats = {}
    for i, label in enumerate(("y_engage", "y_deep10")):
        y = t[label].values
        row = u.paired_within_user_test(uid, y, b[i], a[i])
        row.update(full=u.within_user_auc(uid,y,a[i])[0], semantic=u.within_user_auc(uid,y,b[i])[0])
        stats[label] = row
    x, y = [np.abs(p[2,valid] - t.y_rel_ratio.values[valid]) for p in (a,b)]
    boot = np.bincount(ids, weights=y-x)[draw].sum(1) / np.bincount(ids)[draw].sum(1)
    lo, hi = np.quantile(boot, [.025, .975])
    stats["NMAE"] = dict(full=x.mean(), semantic=y.mean(), diff=(y-x).mean(),
                          ci_low=lo, ci_high=hi, n=len(x))
    results[name] = stats
s = json.dumps(results, indent=2)
print(s)
(out / "comparison.json").write_text(s, encoding="utf8")

