"""Append 32 per-event content coordinates to the ten original behavior fields."""
import importlib
import pandas as pd
import numpy as np
import torch

prev=importlib.import_module("20_no_gru_attention")
m=prev.m
out=m.OUT_RES/"history_semantic"
root=m.OUT_DATA/"history_semantic"


def history():
    ids=np.load(root/"ids.npy")
    known=np.load(root/"known.npy")
    table=np.zeros((max(ids.max()+1,len(known)),32),dtype="f")
    table[:len(known)]=known
    extra=pd.read_parquet(root/"extra.parquet").index.values
    w=torch.from_numpy(np.load(root/"projection.npy"))
    emb=np.load(root/"extra.npy",mmap_mode="r")
    assert len(emb)==len(extra)
    for j in range(0,len(extra),16384):
        sl=slice(j,j+16384)
        table[extra[sl]]=(torch.tensor(emb[sl],dtype=torch.float32)@w[:-1]+w[-1]).numpy()
    assert np.isfinite(table).all()
    base=np.load(m.OUT_DATA/"rt_seq_12.npz")["rt_seq"]
    assert not ids[base[:,:,0]==0].any()
    assert (np.any(table[ids[ids>0][:5000]]!=0,axis=1)).all()
    return base,table,ids


def train():
    torch.set_num_threads(5)
    out.mkdir(exist_ok=True)
    m.evaluate_predictions=prev.selection_metrics
    device=torch.device("cuda")
    base,table,ids=history()
    df,prof=m.load_full_dataframe()
    fs=m.get_feature_sets(prof)
    groups={k:fs["mmoe_"+v] for k,v in zip(
        "c rt s l cr p g".split(),"content rt short long cross profile gate".split())}
    groups["all"]=fs["full_all"]
    parts=[df[df.split==s] for s in ("train","val","test")]
    seq=[np.concatenate((base[d.index],table[ids[d.index]]),axis=2) for d in parts]
    print([a.shape for a in seq])
    tensors=m.fit_scalers_and_tensors(*parts,*seq,groups,device)
    del seq,base,table,ids
    for seed in prev.SEEDS:
        dest=out/f"seed_{seed}.npz"
        if dest.exists():
            continue
        r=m.train_one_model("soft_gated_mmoe",tensors,*parts,device,seed=seed)
        epoch=r["best_epoch"]
        print(seed,"best",epoch)
        *pred,gates,net=m.refit_trainval_mmoe(tensors,*parts,device,seed,max(8,epoch))
        n=sum(p.numel() for p in net.parameters())
        print(seed,"refit",max(8,epoch),"parameters",n)
        assert n==484086+1536
        np.savez(dest,pred=np.stack(pred),best=epoch,test_ids=parts[2].index.values)


if __name__=="__main__":
    train()
