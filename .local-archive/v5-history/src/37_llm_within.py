"""Re-score the frozen v5 full-context comparison using within-user AUC."""
import importlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import utils_eval as u

ev = importlib.import_module("33_evaluate151")
root = u.OUT_RES
local = pd.read_parquet(root / "llm_benchmark_preds.parquet")
cloud = pd.read_parquet(root / "cloud_llm_preds.parquet")
ix = local.te_row_idx.to_numpy(dtype=int)
assert len(ix) == len(set(ix)) == 600
uid = ev.uid[ix]
assert np.unique(uid, return_counts=True)[1].tolist() == [30]*20
for df in (local, cloud):
    np.testing.assert_array_equal(df.te_row_idx, ix)
    np.testing.assert_array_equal(df.uid, uid)
    np.testing.assert_array_equal(df.day_idx, ev.te.day_idx.iloc[ix])
    np.testing.assert_allclose(df[ev.v.Y].to_numpy().T, ev.y[:, ix], atol=1e-6)
pred = {"main": ev.ensemble("main")[:2, ix]}
for key, df, prefix in [("Qwen_full", local, "llm_full_"),
                        ("DeepSeek_full", cloud, "cloud_deepseek_full_")]:
    pred[key] = df[[prefix+s for s in ("eng_prob", "deep_prob")]].to_numpy(dtype=float).T
ref = json.loads((ev.out / "results.json").read_text(encoding="utf8"))["llm"]["all"]["scores"]


def evaluate(keep):
    results = {"rows": int(keep.sum())}
    for j, task in enumerate(["engage", "deep"]):
        labels = ev.y[j, ix[keep]]
        scores = {}
        for name, p in pred.items():
            global_auc = roc_auc_score(labels, p[j, keep])
            if keep.all():
                np.testing.assert_allclose(global_auc, ref[name][2*j])
            a = u.per_user_auc(uid[keep], labels, p[j, keep])
            scores[name] = np.array([a[k][0] for k in sorted(a)])
        n = len(scores["main"])
        draw = np.random.default_rng(0).integers(n, size=(2000, n))
        results[task] = dict(users=n, auc={k: float(v.mean()) for k,v in scores.items()},
                             main_minus_llm_ci95={k: np.quantile((scores["main"]-v)[draw].mean(1),
                                                                  [.025,.975]).tolist()
                                                  for k,v in scores.items() if k!="main"})
    return results


out = {"all": evaluate(np.ones(600, bool)),
       "cloud_valid_only": evaluate(cloud.cloud_deepseek_full_valid.to_numpy(dtype=bool))}
report = json.dumps(out, indent=2)
(root / "llm_within_v5.json").write_text(report, encoding="utf8")
print(report)
