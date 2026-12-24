"""Three-way paired evaluation; group/tiny is a route, not a verified backend."""
import importlib
import json
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def main(partial=False):
    tiny = importlib.import_module("41_tiny")
    ev = importlib.import_module("33_evaluate151")
    out = tiny.base.out.parent / "tiny5000"
    out.mkdir(exist_ok=True)
    rows = [json.loads(s) for s in tiny.log.read_text(encoding="utf8").splitlines() if s]
    valid = {}
    first = {}
    for r in rows:
        i = r["row"]
        first.setdefault(i, r["status"])
        if r["status"] == "ok":
            assert i not in valid
            valid[i] = tiny.p.parse(r["raw"])
    pair = np.load(tiny.base.out / "paired.npz")
    keep = np.isin(pair["test_ids"], list(valid))
    ids = pair["test_ids"][keep]
    assert (partial or len(valid) == 5000) and set(ids) == set(valid)
    if partial:
        out = out / f"partial_{len(ids)}"
        out.mkdir(exist_ok=True)
    ix = np.searchsorted(ev.ids, ids)
    np.testing.assert_array_equal(ev.ids[ix], ids)
    np.testing.assert_allclose(ev.y[:, ix], pair["labels"][:,keep])
    ev.uid, ev.y, ev.valid = ev.uid[ix], ev.y[:, ix], ev.valid[ix]
    assert ev.valid.all()
    pred = np.array([[valid[i][k] for i in ids] for k in tiny.p.KEYS], dtype=float)
    seconds = pred[2].copy()
    pred[2] = np.minimum(seconds / np.maximum(1, ev.te.duration.to_numpy()[ix]), 2) / 2
    models = dict(main=pair["main"][:,keep], flash=pair["flash"][:,keep], tiny=pred)
    reference = json.loads((tiny.base.out / "comparison.json").read_text(encoding="utf8"))
    scores, samples, differences = {}, {}, {}
    for name, a in models.items():
        scores[name] = dict(primary=ev.score(a),
                            global_auc=[roc_auc_score(ev.y[j], a[j]) for j in (0,1)],
                            ap=[average_precision_score(ev.y[j], a[j]) for j in (0,1)])
        if name != "tiny" and not partial:
            np.testing.assert_allclose(scores[name]["primary"], reference["scores"][name]["primary"])
        samples[name] = ev.bootstrap(a)
    for a,b in [("main","tiny"), ("main","flash"), ("flash","tiny")]:
        differences[a+"_minus_"+b] = dict(
            delta=np.subtract(scores[a]["primary"], scores[b]["primary"]).tolist(),
            ci95=np.quantile(samples[a]-samples[b], [.025,.975], axis=0).T.tolist())
    counts = np.unique(ev.uid,return_counts=True)[1]
    eligible = [len(ev.u.per_user_auc(ev.uid,ev.y[j],pred[j])) for j in (0,1)]
    exploratory = {}
    for name,a in models.items():
        exploratory[name]=[]
        for j in (0,1):
            v=ev.u.per_user_auc(ev.uid,ev.y[j],a[j],min_rows=10)
            exploratory[name].append([len(v),float(np.mean([x[0] for x in v.values()]))])
    for k in differences:
        for j,n in enumerate(eligible):
            if n<2:
                differences[k]["ci95"][j]=None
    print("Exploratory min 10",exploratory)
    stats = dict(rows=len(ids), users=len(set(ev.uid)), eligible=eligible,
                 exploratory_min10=exploratory,
                 users_ge20=int(sum(counts>=20)),positives=ev.y[:2].sum(1).tolist(),
                 metrics=reference["metrics"], scores=scores, paired_2000=differences,
                 route="group/tiny (individual backend versions unverified)",
                 attempts=len(rows), first_ok=list(first.values()).count("ok"),
                 statuses=Counter(r["status"] for r in rows),
                 routes=Counter(str(r.get("model")) for r in rows))
    result=json.dumps(stats,indent=2,allow_nan=False)
    (out/"comparison.json").write_text(result, encoding="utf8")
    np.savez_compressed(out/"paired.npz",test_ids=ids,labels=ev.y,tiny_seconds=seconds,**models)
    print(result)


if __name__=="__main__":
    import sys
    main("--partial" in sys.argv)
