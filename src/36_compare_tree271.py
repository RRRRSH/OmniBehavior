"""Compare tree271 with frozen v5 predictions using v5 paired user resamples."""
import importlib
import json
import numpy as np
import utils_eval as u


def main():
    ev = importlib.import_module("33_evaluate151")
    folder = u.OUT_RES / "tree271"
    original = json.loads((ev.out / "results.json").read_text(encoding="utf8"))
    predictions = {
        "lightgbm": ev.read(u.OUT_RES / "tree151/test.npz", ev.ids),
        "main": ev.ensemble("main"),
        "tree271": ev.read(folder / "test.npz", ev.ids),
    }
    scores = {}
    draws = {}
    for key, pred in predictions.items():
        assert pred.shape == ev.y.shape
        scores[key] = ev.score(pred)
        draws[key] = ev.bootstrap(pred)
        if key != "tree271":
            np.testing.assert_allclose(scores[key], original["models"][key]["metrics"], atol=1e-9, rtol=0)
    comparisons = {}
    for other in ("lightgbm", "main"):
        delta = np.subtract(scores["tree271"], scores[other])
        ci = np.quantile(draws["tree271"] - draws[other], [.025, .975], axis=0).T
        comparisons["tree271_minus_" + other] = dict(delta=delta.tolist(), ci95=ci.tolist())
    report = dict(metrics=original["metrics"], rows=len(ev.ids), valid_duration=int(ev.valid.sum()),
                  paired_user_draws=2000, scores=scores, comparisons=comparisons)
    result = json.dumps(report, indent=2, allow_nan=False)
    (folder / "comparison.json").write_text(result, encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
