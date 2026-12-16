"""Three matched five-expert refits on the tree151 whitelist."""
import importlib
import json
import time
import numpy as np
import torch

sem = importlib.import_module("25_train_history_semantic")
m, prev = sem.m, sem.prev
out = m.OUT_RES / "mmoe151"


def train():
    torch.set_num_threads(5)
    out.mkdir(exist_ok=True)
    device = torch.device("cuda")
    m.evaluate_predictions = prev.selection_metrics
    original = m.RealtimeGRUAttentionExpert
    manifest = json.loads((m.OUT_RES / "tree151/features.json").read_text(encoding="utf8"))
    keep, drop = set(manifest["kept"]), set(manifest["removed"])
    df, prof = m.load_full_dataframe()
    fs = m.get_feature_sets(prof)
    assert len(keep)==151 and len(drop)==96 and keep.isdisjoint(drop)
    assert keep | drop == set(fs["full_all"])
    groups = {k:[c for c in fs["mmoe_"+v] if c in keep] for k,v in zip(
        "c rt s l cr p g".split(),"content rt short long cross profile gate".split())}
    assert set().union(*groups.values()) == keep and not groups["rt"]
    groups["all"] = manifest["kept"]
    (out/"inputs.json").write_text(json.dumps(groups,indent=2), encoding="utf8")
    print("dimensions", {k: len(v) for k,v in groups.items()})
    parts = [df[df.split==s] for s in ("train","val","test")]
    base = np.load(m.OUT_DATA/"rt_seq_12.npz")["rt_seq"]
    seq = [base[d.index] for d in parts]
    tensors = m.fit_scalers_and_tensors(*parts,*seq,{k:v for k,v in groups.items() if v},device)
    for sp in tensors.values():
        # Zero-width input, including the shared residual path.
        sp["rt"] = sp["c"][:,:0]
    del df,seq
    for mode in ("no_gru","original","semantic"):
        m.RealtimeGRUAttentionExpert = prev.StatsExpert if mode=="no_gru" else original
        if mode=="semantic":
            b, table, ids = sem.history()
            assert np.array_equal(base,b)
            for key,d in zip(("train","val","test"),parts):
                x = np.concatenate([base[d.index],table[ids[d.index]]],axis=2)
                tensors[key]["seq"] = torch.as_tensor(x,device=device)
                del x
            del b,table,ids
        for seed in prev.SEEDS:
            dest = out/f"{mode}_{seed}.npz"
            if dest.exists():
                continue
            start = time.monotonic()
            r = m.train_one_model("soft_gated_mmoe",tensors,*parts,device,seed=seed)
            epoch = r["best_epoch"]
            print(mode,seed,"best",epoch)
            *pred, gates, net = m.refit_trainval_mmoe(tensors,*parts,device,seed,max(8,epoch))
            assert hasattr(net.exp_rt,"gru") == (mode!="no_gru")
            assert gates.shape==(len(parts[2]),3,5)
            n = sum(p.numel() for p in net.parameters())
            pred = np.stack(pred)
            assert np.isfinite(pred).all()
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(tmp,pred=pred,best=epoch,test_ids=parts[2].index.values,params=n)
            tmp.replace(dest)
            print(mode,seed,"refit",max(8,epoch),"parameters",n,"seconds",round(time.monotonic()-start))
            del net,r


if __name__=="__main__":
    train()
