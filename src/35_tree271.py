"""V5 paired control: add only the flattened, ordered sequence to tree151."""
import importlib
import json
import time
import numpy as np
import pandas as pd
import utils_eval as u


def main():
    started = time.monotonic()
    tree = importlib.import_module("27_tree151")
    trainer = importlib.import_module("04_train_baselines_and_ablation")
    out = u.OUT_RES / "tree271"
    out.mkdir(exist_ok=True)
    df, profile = u.load_full_dataframe()
    base, _ = tree.features(profile)
    assert base == json.loads((tree.OUT / "features.json").read_text())["kept"]
    seq = np.load(u.OUT_DATA / "rt_seq_12.npz")["rt_seq"]
    assert seq.shape == (len(df), 12, 10) and np.isfinite(seq).all()
    assert df.index.equals(pd.RangeIndex(len(df)))
    fields = "valid engage like deep complete dislike log_play relative log_duration cross".split()
    added = [f"lag{lag:02d}_{field}" for lag in range(12, 0, -1) for field in fields]
    cols = base + added
    assert len(set(cols)) == 271 and not set(added).intersection(df.columns)
    flat = pd.DataFrame(seq.reshape(len(df), 120), columns=added)
    df = pd.concat([df, flat], axis=1)
    parts = [df[df.split == split] for split in ("train", "val", "test")]
    assert list(map(len, parts)) == [414884, 18021, 86915]
    ids = parts[2].index.to_numpy()
    np.testing.assert_array_equal(ids, np.load(tree.OUT / "test.npz")["test_ids"])
    (out / "features.json").write_text(json.dumps(cols, indent=2))
    print("Inputs verified", seq.shape, len(cols), flush=True)
    trainer.evaluate_predictions = lambda *args: None
    result = trainer.fit_tuned_lgb_ensemble(*parts, cols)
    pred = np.stack(result[4][:3])
    assert pred.shape == (3, len(ids)) and np.isfinite(pred).all()
    np.savez(out / "test.npz", pred=pred, test_ids=ids)
    print("Saved", pred.shape, time.monotonic() - started, flush=True)


if __name__ == "__main__":
    main()
