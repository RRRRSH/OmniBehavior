"""Run the five-expert ablation with the original 05 training protocol."""
import importlib
import numpy as np
import torch

m = importlib.import_module("05_train_mmoe")
OUT = m.OUT_RES / "no_gru_attention"
SEEDS = (42, 1024, 2026)


class StatsExpert(m.RealtimeGRUAttentionExpert):
    def __init__(self, *args, **kwargs):
        # Preserve initial weights and RNG state for all retained layers.
        super().__init__(*args, **kwargs)
        self.pad = 2 * self.gru.hidden_size
        del self.seq_in, self.gru, self.q_proj, self.attn_net

    def forward(self, x_seq, x_rt, hc):
        return self.fuse(torch.nn.functional.pad(torch.cat((x_rt, hc), -1), (0, self.pad)))


def selection_metrics(df, pe, pd, pr):
    # Only compute the four metrics used by train_one_model for early stopping.
    import utils_eval as u
    ids = df.uid.values
    pe, pd = [np.clip(a.astype(float), 1e-6, 1-1e-6) for a in (pe,pd)]
    y = df.y_rel_ratio.values.astype(float)
    ok = y >= 0
    return dict(eng_within_user_auc=u.within_user_auc(ids, df.y_engage.values, pe)[0],
                deep_within_user_auc=u.within_user_auc(ids, df.y_deep10.values, pd)[0],
                eng_global_auc=u.roc_auc_score(df.y_engage.values, pe),
                rel_nmae=np.abs(y[ok] - pr[ok]).mean().item())


def train():
    OUT.mkdir(exist_ok=True)
    m.RealtimeGRUAttentionExpert = StatsExpert
    m.evaluate_predictions = selection_metrics
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    df, prof = m.load_full_dataframe()
    fs = m.get_feature_sets(prof)
    groups = {k: fs["mmoe_" + v] for k, v in zip(
        "c rt s l cr p g".split(), "content rt short long cross profile gate".split())}
    groups["all"] = fs["full_all"]
    parts = [df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")]
    seq = [np.zeros((len(d), 12, 10), dtype="f") for d in parts]
    tensors = m.fit_scalers_and_tensors(*parts, *seq, groups, device)
    print({k: len(v) for k, v in groups.items()})
    for seed in SEEDS:
        result = m.train_one_model("soft_gated_mmoe", tensors, *parts, device, seed=seed)
        epoch = result["best_epoch"]
        print(seed, "best", epoch)
        *pred, gates, model = m.refit_trainval_mmoe(tensors, *parts, device, seed, max(8, epoch))
        assert not any(isinstance(layer, torch.nn.GRU) for layer in model.modules())
        np.savez(OUT / f"seed_{seed}.npz", pred=np.stack(pred), best=epoch,
                 test_ids=df.index[df.split == "test"].values)
        print(seed, "done")


if __name__ == "__main__":
    train()
