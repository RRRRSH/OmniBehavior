"""Refit the 151-feature sequence model and matched controls. Run without args for all."""
import importlib
import sys
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
import utils_eval as u

v = importlib.import_module("17_validation")
m = importlib.import_module("05_train_mmoe")
out = u.OUT_RES / "formal151"
groups = json.loads((u.OUT_RES/"mmoe151/inputs.json").read_text())
assert len(set(groups["all"])) == 151 and not groups["rt"]
keys = ["seq","c","rt","s","l","cr","p","g"]
jobs = ["main","no_attention","shuffle","short_off","long_off","cross_off",
        "fixed","tower","task0","task1","task2","mlp"] + [f"fold{i}" for i in range(5)]


class LastOnly(m.RealtimeGRUAttentionExpert):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        del self.q_proj, self.attn_net

    def forward(self,x_seq,x_rt,hc):
        _, state = self.gru(self.seq_in(x_seq))
        last = state.squeeze(0)*(x_seq[:,:,0]>.5).any(1,keepdim=True)
        return self.fuse(torch.cat([x_rt,hc,last,torch.zeros_like(last)],-1))


def features(job):
    dropped = set()
    if job in ("short_off","long_off"):
        code = job[0]
        dropped.update(k for k,d in v.dependencies().items() if code in d)
    if job == "cross_off":
        dropped.update(groups["cr"])
    return {k:[c for c in cs if c not in dropped] for k,cs in groups.items()}


def arrays(df,idx,job,seq,seed):
    cols = features(job)
    v.dump(out/(job+"_columns.json"),cols)
    parts = [df.iloc[i] for i in idx]
    xs = [seq[i] for i in idx]
    if job=="shuffle":
        xs = [v.shuffle(x,seed*10+j) for j,x in enumerate(xs)]
    if job=="cross_off":
        for x in xs:
            x[:,:,-1] = 0
    sp = m.fit_scalers_and_tensors(*parts,*xs,{k:c for k,c in cols.items() if c},"cuda")
    for s in sp.values():
        for k,c in cols.items():
            if not c:
                s[k] = s["c"][:,:0]
    return sp


def fit(df,idx,sp,job,seed):
    start=time.monotonic()
    dest=out/f"{job}_{seed}.npz"
    tr,va,te=idx
    task=int(job[-1]) if job.startswith("task") else -1
    arch={"tower":"single_mlp_gru_attn","fixed":"fixed_blend","mlp":"single_mlp"}.get(job,"soft_gated_mmoe")
    inputs={"tower":["all","seq","c"],"mlp":["all"]}.get(job,keys)
    y=df[v.Y].to_numpy(dtype=np.float32)
    uid=df.uid.to_numpy()[va]

    def build():
        m.set_seed(seed)
        net=m.build_model(arch,sp,"cuda")
        if job in ("short_off","long_off"):
            mask=torch.ones(5,device="cuda")
            mask[1 if job=="short_off" else 2]=0
            net.expert_mask=mask
        if task>=0:
            for j in range(3):
                if j!=task:
                    net.towers[j].requires_grad_(False)
                    net.gates[j].requires_grad_(False)
        return net

    @torch.no_grad()
    def predict(net,x):
        net.eval()
        preds, gates=[],[]
        for i in range(0,len(x[inputs[0]]),8192):
            e,d,r,g=net(*(x[k][i:i+8192] for k in inputs))
            preds.append(torch.stack([e.sigmoid(),d.sigmoid(),r]))
            if g is not None:
                gates.append(g)
        return torch.cat(preds,1).cpu().numpy(),torch.cat(gates).cpu().numpy() if gates else None

    def train(net,epochs,x,targets,early):
        params=list(net.parameters())
        opt=torch.optim.AdamW(params,lr=.0009,weight_decay=.0015)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(10,epochs),eta_min=.00005)
        yt=torch.as_tensor(targets,device="cuda")
        best=-np.inf
        epoch=0
        for ep in range(1,epochs+1):
            net.train()
            for b in torch.randperm(len(yt),device="cuda").split(2048):
                opt.zero_grad(set_to_none=True)
                a,d,c,_=net(*(x[k][b] for k in inputs))
                e,g,r=yt[b].unbind(1)
                loss=0
                if task in (-1,0):
                    loss=loss+2*F.binary_cross_entropy_with_logits(a,e)
                if task in (-1,1):
                    loss=loss+F.binary_cross_entropy_with_logits(d,g)
                if task in (-1,2):
                    valid=(r>=0).float()
                    loss=loss+3.5*((F.smooth_l1_loss(c,r.clamp(0,1),beta=.015,reduction="none")*valid).sum()/(valid.sum()+1e-6))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,2.)
                opt.step()
            sched.step()
            if early:
                score=v.val_stat(y[va],predict(net,sp["val"])[0],uid,task)
                if score>best:
                    best,epoch=score,ep
                if ep-epoch>=7:
                    break
        return epoch

    best=train(build(),28,sp["train"],y[tr],True)
    assert best>0
    rounds=max(8,best)
    net=build()
    tv={k:torch.cat([sp["train"][k],sp["val"][k]]) for k in inputs}
    train(net,rounds,tv,y[np.r_[tr,va]],False)
    pred,gates=predict(net,sp["test"])
    assert pred.shape==(3,len(te)) and np.isfinite(pred).all()
    extra={}
    if job=="main":
        extra["gates"]=gates
        alt=v.shuffle(sp["test"]["seq"].cpu().numpy(),seed*10+2)
        extra["test_shuffle"]=predict(net,dict(sp["test"],seq=torch.as_tensor(alt,device="cuda")))[0]
        for j in range(5):
            net.expert_mask=torch.ones(5,device="cuda")
            net.expert_mask[j]=0
            extra[f"mask{j}"]=predict(net,sp["test"])[0]
        net.expert_mask=None
        torch.save(net.state_dict(),out/f"main_{seed}.pt")
    if task>=0:
        pred=pred[task]
    tmp=dest.with_suffix(".tmp.npz")
    np.savez(tmp,test_ids=te,pred=pred,best=best,rounds=rounds,seconds=time.monotonic()-start,**extra)
    tmp.replace(dest)
    print(job,seed,best,rounds,round(time.monotonic()-start),flush=True)


def run(selected):
    out.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    df,prof=v.data()
    assert set(groups["all"])==set(json.loads((u.OUT_RES/"tree151/features.json").read_text())["kept"])
    seq=np.load(u.OUT_DATA/"rt_seq_12.npz")["rt_seq"]
    original=m.RealtimeGRUAttentionExpert
    for job in sorted(selected,key=lambda x:x.startswith("fold")):
        assert job in jobs
        pending=[s for s in v.SEEDS if not (out/f"{job}_{s}.npz").exists()]
        if not pending:
            continue
        print("starting",job,flush=True)
        fold=int(job[-1]) if job.startswith("fold") else None
        idx=v.split(df,fold)
        if fold is not None:
            assert (v.OUT/f"pca_{fold}.npz").exists()
            v.pca_for_fold(df,fold,idx)
        m.RealtimeGRUAttentionExpert=LastOnly if job=="no_attention" else original
        for seed in pending:
            sp=arrays(df,idx,job,seq,seed)
            fit(df,idx,sp,job,seed)
            del sp


if __name__=="__main__":
    run(sys.argv[1:] or jobs)
