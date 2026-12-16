"""Train the reduced tree using the same 04 refit, leaving original results intact."""
import importlib
import json
import numpy as np
import utils_eval as u

OUT = u.OUT_RES / "tree151"


def features(prof):
    full = u.get_feature_sets(prof)["full_all"]
    daily = (u.SHORT_TAB_COLS + u.LONG_TAB_COLS + u.CROSS_TAB_COLS +
             u.SEM_SHORT_COLS + u.SEM_LONG_COLS + u.SEM_CROSS_COLS +
             ["exp_rel_sh", "exp_rel_lg", "dur_minus_lg_pd",
              "pop_like_vs_user_lg", "sem_eng_minus_deep"])
    base = u.INTRINSIC_COLS + u.POP_COLS + u.SEM_PCA_COLS + ["sem_has_video_vec"] + prof
    kept = [c for c in full if c in base + daily]
    removed = [c for c in full if c not in kept]
    assert len(full) == len(set(full)) == 247
    assert len(base) == 89 and len(daily) == 62 and len(kept) == 151
    assert not any("rt" in c.split("_") or c.startswith(("gate_", "rt_")) for c in kept)
    return kept, removed


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    m = importlib.import_module("04_train_baselines_and_ablation")
    df, prof = u.load_full_dataframe()
    kept, dropped = features(prof)
    (OUT / "features.json").write_text(json.dumps(dict(kept=kept, removed=dropped), indent=2))
    print("kept", len(kept), "removed", len(dropped))
    # All scoring is done separately in 28, skip unused Spearman diagnostics.
    m.evaluate_predictions = lambda *args: None
    parts = [df[df.split == s] for s in ("train", "val", "test")]
    res = m.fit_tuned_lgb_ensemble(*parts, kept)
    np.savez(OUT / "test.npz", pred=np.stack(res[4][:3]), test_ids=parts[2].index.values)
