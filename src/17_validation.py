"""V4 controlled studies. Outputs isolated from 04/05. Run smoke first."""
import argparse
import gc
import importlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import utils_eval as u

OUT = u.OUT_RES / 'validation_v4'
SEEDS = [42, 1024, 2026]
Y = ['y_engage','y_deep10','y_rel_ratio']
SETS = ['rsl','r','rs','rl','sl']
BRANCHES = dict(c='content',rt='rt',s='short',l='long',cr='cross',p='profile',g='gate')
KEYS = ('eng_within_user_auc','deep_within_user_auc','rel_nmae')


def dependencies():
    # Windows refer to VIDEO behavior. Search/mall histories remain a separate source.
    dep = {}
    for code,cols in [
        ('r', u.RT_TAB_COLS+u.RT_SEM_COLS+u.INTERACT_RT_COLS+['pop_comp_x_exp_rel_med','pop_like_x_rt10_eng','rt_sem_max_x_rt10_eng','rt_x_log_prev_vid_to_cross','rt_x_cross_after_prev_vid']),
        ('s',u.SHORT_TAB_COLS+u.SEM_SHORT_COLS+['exp_rel_sh']),
        ('l',u.LONG_TAB_COLS+u.SEM_LONG_COLS+['exp_rel_lg','dur_minus_lg_pd','pop_like_vs_user_lg','sem_eng_minus_deep']),
        ('rs',['rt_drift_eng_sh','rt_drift_deep_sh']),
        ('rl',['rt_drift_eng_lg','rt_drift_deep_lg','ratio_rt10_lg_eng','ratio_rt10_lg_deep']),
        ('sl',u.GATE_TAB_COLS+['sem_drift_sh_lg','sem_sim_diff_sh_lg','cross_nonvid_ratio'])]:
        for col in cols:
            assert col not in dep
            dep[col]=code
    # lg_u_* and lg_dur_dev_from_pref use the pooled 28d denominator.
    for col in u.LONG_TAB_COLS:
        if col.startswith('lg_u_') or col=='lg_dur_dev_from_pref':
            dep[col]='sl'
    return dep


def groups(prof,mode):
    f=u.get_feature_sets(prof)
    allcols={'all':f['full_all'], **{k:f['mmoe_'+v] for k,v in BRANCHES.items()}}
    dep=dependencies()
    assert set(dep)<=set(allcols['all']),set(dep)-set(allcols['all'])
    out={k:[c for c in cols if set(dep.get(c,''))<=set(mode)] for k,cols in allcols.items()}
    for k,t in [('rt','r'),('s','s'),('l','l')]:
        if t not in mode:
            out[k]=[]
    assert all(set(c)<=set(out['all']) for c in out.values())
    return out


def dump(p,obj):
    q=p.with_suffix('.writing')
    q.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    q.replace(p)


def data():
    df,prof=u.load_full_dataframe()
    cols=groups(prof,'rsl')['all']
    assert len(cols)==len(set(cols))==247
    keep=['uid','day_idx','vid_seq_idx','user_fold','split','text_id','is_repeat_exposure']+Y
    df=df[keep+cols].copy()
    assert len(df)==519820 and df.groupby('uid').user_fold.nunique().max()==1
    return df,prof


def split(df,fold=None):
    ii=[np.flatnonzero((df.split==s)&(True if fold is None else ((df.user_fold==fold) if s=='test' else (df.user_fold!=fold)))) for s in ('train','val','test')]
    a,b,c=[df.iloc[k] for k in ii]
    assert a.day_idx.max()<b.day_idx.min()<=b.day_idx.max()<c.day_idx.min()
    if fold is not None:
        held=set(df.uid[df.user_fold==fold])
        assert not held.intersection(set(a.uid)|set(b.uid)) and set(c.uid)<=held
    return ii


def pca_for_fold(df,fold,idx,smoke=False):
    p=OUT/f'pca_{fold}.npz'
    tid=df.text_id.to_numpy()
    fit=np.unique(tid[idx[0]])
    fit=fit[fit>0]
    if not p.exists() or smoke:
        emb=np.load(u.OUT_DATA/'unique_text_embs_f16.npy',mmap_mode='r')
        model=PCA(n_components=32,random_state=42)
        with threadpool_limits(limits=4):
            model.fit(emb[fit[:1024] if smoke else fit].astype('float32'))
        if smoke:
            assert model.transform(emb[fit[:32]].astype('float32')).shape==(32,32)
            return
        np.savez(p,components=model.components_,mean=model.mean_,train_idx=idx[0])
    with np.load(p) as z:
        assert np.array_equal(z['train_idx'],idx[0])
        emb=np.load(u.OUT_DATA/'unique_text_embs_f16.npy',mmap_mode='r')
        transformed=np.zeros((len(emb),32),np.float32)
        with threadpool_limits(limits=4):
            for j in range(1,len(emb),16000):
                transformed[j:j+16000]=(emb[j:j+16000].astype('float32')-z['mean'])@z['components'].T
        df[u.SEM_PCA_COLS]=transformed[tid]


def checkpoint(name,ids,pred,**stats):
    path=OUT/(name+'.npz')
    assert np.isfinite(pred).all() and pred.shape[-1]==len(ids)
    q=path.with_suffix('.tmp.npz')
    np.savez_compressed(q,ids=ids,pred=np.array(pred,dtype='float32'),**stats)
    q.replace(path)
    print(time.strftime('%H:%M:%S'),name,stats.get('rounds',''),round(stats.get('seconds',0),1),flush=True)


def tree(df,idx,cols,tag,smoke=False,targets=None):
    import lightgbm as lgb
    # Same three configurations and L1 duration objective for every ablation.
    cfg=[(63,50,.03,.70,1.,3.),(127,80,.025,.60,2.,6.),(47,40,.03,.75,.5,2.)]
    tr,va,te=idx
    x=df[cols].to_numpy(dtype=np.float32)
    for seed,(leaves,child,lr,frac,alpha,lam) in zip(SEEDS,cfg):
        for j,label in enumerate(Y if targets is None else targets):
            name=f'{tag}_tree_{seed}_{j}'
            if (OUT/(name+'.npz')).exists() and not smoke:
                continue
            start=time.monotonic()
            target=df[label].to_numpy()
            a,b=[k[target[k]>=0] for k in (tr,va)]
            params=dict(objective='binary' if j<2 else 'regression_l1',learning_rate=lr,num_leaves=leaves,
                min_child_samples=child,feature_fraction=frac,lambda_l1=alpha,lambda_l2=lam,extra_trees=seed==2026,
                bagging_fraction=.8,bagging_freq=1,seed=seed,verbosity=-1,num_threads=7,force_col_wise=True)
            def ds(k):
                return lgb.Dataset(x[k],label=target[k])
            model=lgb.train(params,ds(a),num_boost_round=3 if smoke else 1200,valid_sets=[ds(b)],callbacks=[lgb.early_stopping(45,verbose=False)])
            rounds=model.best_iteration
            del model
            model=lgb.train(params,ds(np.r_[a,b]),num_boost_round=rounds)
            pred=model.predict(x[te],num_threads=7).clip(0,1)
            del model
            if not smoke:
                checkpoint(name,te,pred,rounds=rounds,seconds=time.monotonic()-start)
            else:
                assert np.isfinite(pred).all()
        if smoke: break


def windows(df):
    # One matched set of raw video counts/rates across 1,3,7,14,28 calendar days.
    raw=pd.read_parquet(u.BASE_DIR/'.cache/behavior13/videos.parquet')
    raw['ratio']=np.where(raw.dur>0,np.minimum(raw.play/raw.dur.clip(lower=1),2)/2,np.nan)
    byday=raw.groupby(['uid','day']).agg(count=('deep','size'),eng=('eng','sum'),deep=('deep','sum'),valid=('ratio','count'),total=('ratio','sum'))
    ids=pd.MultiIndex.from_frame(df[['uid','day_idx']])
    for k in [1,3,7,14,28]:
        hist={c:byday[c].unstack(fill_value=0).reindex(columns=range(91),fill_value=0).T.shift(1).rolling(k,min_periods=1).sum().T.stack().reindex(ids).fillna(0).to_numpy() for c in byday}
        x=np.stack([np.log1p(hist['count']), (hist['eng']+0.039*5)/(hist['count']+5),(hist['deep']+.441*5)/(hist['count']+5),(hist['total']+.35*5)/(hist['valid']+5)],axis=1)
        yield k,x


def run_tree(df,prof,smoke):
    if smoke:
        tree(df,[k[:2048] for k in split(df)],groups(prof,'r')['all'],'smoke',True)
        return
    for mode in SETS:
        tree(df,split(df),groups(prof,mode)['all'],mode)
    for f in range(5):
        idx=split(df,f)
        pca_for_fold(df,f,idx)
        tree(df,idx,groups(prof,'rsl')['all'],f'fold{f}')
        tree(df,idx,u.INTRINSIC_COLS+u.POP_COLS+prof+u.SHORT_TAB_COLS+['rt_r10_eng_rate','rt_r10_deep10_rate','rt_r10_comp_rate','rt_r10_log_pd_mean','rt_r10_rel_mean','rt_r10_like_rate'],f'recent{f}')


def sweep(df,prof,smoke=False):
    import lightgbm as lgb
    idx=[k[df.day_idx.to_numpy()[k]>=28] for k in split(df)]
    cols=u.INTRINSIC_COLS+u.POP_COLS+prof
    fix=df[cols].to_numpy(np.float32)
    for k,x in windows(df):
        a,b,c=idx
        if smoke:
            a,b,c=a[:2048],b[:512],c[:512]
        xx=np.column_stack([fix,x]).astype('float32')
        for seed in SEEDS[:1] if smoke else SEEDS:
            name=f'days{k}_{seed}'
            if (OUT/(name+'.npz')).exists() and not smoke: continue
            ps=[]
            for j,key in enumerate(Y):
                y=df[key].to_numpy()
                tr,va=[r[y[r]>=0] for r in (a,b)]
                model=lgb.train(dict(objective='binary' if j<2 else 'regression_l1',num_leaves=31,
                    min_data_in_leaf=60,learning_rate=.06,feature_fraction=.8,bagging_fraction=.8,
                    bagging_freq=1,num_threads=7,seed=seed,verbosity=-1,force_col_wise=True),
                    lgb.Dataset(xx[tr],label=y[tr]),num_boost_round=3 if smoke else 300,
                    valid_sets=[lgb.Dataset(xx[va],label=y[va])],callbacks=[lgb.early_stopping(30,verbose=False)])
                ps.append(model.predict(xx[c],num_threads=7).clip(0,1))
            if not smoke:checkpoint(name,c,np.array(ps))
            else:assert np.isfinite(ps).all()
        if smoke:break



def shuffle(seq,seed):
    """Uniform permutation of valid rows within each sample. Padding never moves."""
    rng=np.random.default_rng(seed)
    out=np.empty_like(seq)
    for lo in range(0,len(seq),32768):
        x=seq[lo:lo+32768]
        mask=x[:,:,0]>.5
        ix=np.broadcast_to(np.arange(x.shape[1]),mask.shape)
        dst=np.where(mask,ix,x.shape[1]+ix).argsort(1)
        src=np.where(mask,rng.random(mask.shape),2+ix).argsort(1)
        shuffled=np.take_along_axis(src,dst.argsort(1),axis=1)
        assert np.all(shuffled[~mask]==ix[~mask]) and np.all(np.sort(shuffled,axis=1)==ix)
        out[lo:lo+len(x)]=np.take_along_axis(x,shuffled[:,:,None],axis=1)
    return out


def val_stat(y,p,uid,task):
    # Same score as 05, restricted to available tasks. Rank sums handle ties.
    from scipy.stats import rankdata
    def wu(j):
        f=pd.DataFrame({'u':uid,'y':y[:,j],'p':p[j].clip(1e-6,1-1e-6)})
        f['r']=f.groupby('u').p.rank()*f.y
        a=f.groupby('u').agg(n=('y','size'),t=('y','sum'),r=('r','sum'))
        a=a[(a.n>=20)&(a.t>0)&(a.t<a.n)]
        if not len(a):return .5
        return float(((a.r-a.t*(a.t+1)/2)/(a.t*(a.n-a.t))).mean())
    score=0.
    if task in (-1,0):
        score+=.35*wu(0)+.25*roc_auc_score(y[:,0],p[0])
    if task in (-1,1):score+=.20*wu(1)
    if task in (-1,2):
        good=y[:,2]>=0
        score+=.20*(1-np.abs(y[good,2]-p[2,good]).mean())
    return score


def run_nn(df,prof,smoke,ladder=None):
    import torch
    from torch.nn import functional as F
    from sklearn.preprocessing import StandardScaler
    mod=importlib.import_module('05_train_mmoe')
    assert torch.cuda.is_available()
    device=torch.device('cuda')
    torch.set_num_threads(2)
    seq=np.load(u.OUT_DATA/'rt_seq_12.npz')['rt_seq']
    assert len(seq)==len(df)
    all_y=df[Y].to_numpy(np.float32)
    def tensors(mode,idx):
        cols=groups(prof,mode) if ladder is None else ladder[mode]
        tr,va,te=idx
        sp={}
        # Standardize each distinct field once, share the same transform across branches.
        x=df[cols['all']].to_numpy(np.float32)
        fit=StandardScaler().fit(x[tr])
        for key,ix in [('train',tr),('val',va),('test',te)]:
            t=torch.tensor(fit.transform(x[ix]).clip(-5,5),device=device)
            sp[key]={k:t[:,[cols['all'].index(c) for c in cs]] if cs else t[:,:0] for k,cs in cols.items() if k!='all'}
            sp[key]['all']=t
            use_seq = 'r' in mode if ladder is None else mode>=3
            sp[key]['seq']=torch.tensor(seq[ix],device=device,dtype=torch.float32) if use_seq else torch.zeros(len(ix),12,10,device=device)
        return sp

    def fit(tag,mode,idx,sp,arch,seed,task=-1,order='ordered',refit=False):
        name=f'{tag}_{arch}_{task}_{order}_{seed}'
        if (OUT/(name+'.npz')).exists() and not smoke:return
        start=time.monotonic()
        tr,va,te=idx
        valid=all_y[va]
        uid=df.uid.to_numpy()[va]
        mt='soft_gated_mmoe' if arch=='D' else 'single_mlp_gru_attn'
        keys=['all','seq','c'] if arch=='B' else ['seq','c','rt','s','l','cr','p','g']
        sets={k:{f:v[f] for f in keys} for k,v in sp.items()}
        alt=None
        if ladder is None and 'r' in mode and (order=='shuffle' or not refit and task==-1):
            for j,(key,ix) in enumerate(zip(('train','val','test'),idx)):
                if order!='shuffle' and key!='test':continue
                perm=shuffle(seq[ix],seed*10+j)
                z=torch.tensor(perm,dtype=torch.float32,device=device)
                if order=='shuffle':sets[key]['seq']=z
                else:alt={**sets[key],'seq':z}
        def build():
            mod.set_seed(seed)
            net=mod.build_model(mt,sp,device)
            if arch=='D':
                if ladder is not None:
                    return net
                net.expert_mask=torch.tensor([float(t in mode) for t in 'rsl']+[1.,1.],device=device)
                if mode=='rsl':net.expert_mask=None
                for code,sub in zip('rsl',[net.exp_rt,net.exp_short,net.exp_long]):
                    if code not in mode:sub.requires_grad_(False)
            if task>=0:
                # Inactive heads have no loss and no optimizer updates.
                heads=[net.trunk.head_eng,net.trunk.head_deep,net.trunk.head_rel] if arch=='B' else net.towers
                for j,head in enumerate(heads):
                    if j!=task:
                        head.requires_grad_(False)
                        if arch=='D':net.gates[j].requires_grad_(False)
            return net

        @torch.no_grad()
        def predict(net,t):
            net.eval()
            out=[]
            for lo in range(0,len(t['seq']),8192):
                a,b,c,_=net(*(t[k][lo:lo+8192] for k in keys))
                out.append(torch.stack([a.sigmoid(),b.sigmoid(),c]))
            return torch.cat(out,dim=1).cpu().numpy()

        def train(net,epochs,t,y,early):
            params=[p for p in net.parameters() if p.requires_grad]
            opt=torch.optim.AdamW(params,lr=.0009,weight_decay=.0015,fused=True)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(10,epochs),eta_min=.00005)
            yt=torch.tensor(y,device=device)
            best=-np.inf
            state=None
            epoch=0
            for ep in range(1,epochs+1):
                net.train()
                for b in torch.randperm(len(y),device=device).split(2048):
                    opt.zero_grad(set_to_none=True)
                    a,d,c,_=net(*(t[k][b] for k in keys))
                    e,g,r=yt[b].unbind(dim=1)
                    loss=0
                    if task in (-1,0):loss=loss+2*F.binary_cross_entropy_with_logits(a,e)
                    if task in (-1,1):loss=loss+F.binary_cross_entropy_with_logits(d,g)
                    if task in (-1,2):
                        m=(r>=0).float()
                        loss=loss+3.5*(F.smooth_l1_loss(c,r.clamp(0,1),beta=.015,reduction='none')*m).sum()/(m.sum()+1e-6)
                    loss.backward()
                    if smoke:
                        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
                    torch.nn.utils.clip_grad_norm_(params,2.)
                    opt.step()
                sched.step()
                if early:
                    score=val_stat(valid,predict(net,sets['val']),uid,task)
                    if score>best:
                        epoch,best=ep,score
                        state={k:v.detach().clone() for k,v in net.state_dict().items()}
                    if ep-epoch>=7:break
            if early:net.load_state_dict(state)
            return epoch

        net=build()
        count=sum(p.numel() for p in net.parameters() if p.requires_grad)
        if task>=0 and arch=='D':count-=2
        best=train(net,1 if smoke else 28,sets['train'],all_y[tr],True)
        rounds=best
        if refit:
            rounds=1 if smoke else max(8,best)
            net=build()
            tv={k:torch.cat([sets['train'][k],sets['val'][k]]) for k in keys}
            train(net,rounds,tv,all_y[np.r_[tr,va]],False)
        pred=predict(net,sets['test'])
        extras={} if alt is None else dict(test_shuffle=predict(net,alt))
        if task>=0:pred=pred[task]
        assert np.isfinite(pred).all() and pred.min()>=0 and pred.max()<=1
        if not smoke:
            checkpoint(name,te,pred,rounds=rounds,best=best,params=count,seconds=time.monotonic()-start,**extras)
        else:print('passed',name,count)

    if ladder is not None:
        for f in range(1 if smoke else 5):
            idx=split(df,f)
            pca_for_fold(df,f,idx)
            if smoke:idx=[k[:2048] for k in idx]
            for mode in ladder:
                sp=tensors(mode,idx)
                for sd in SEEDS[:1] if smoke else SEEDS:
                    fit(f'tier{mode}_fold{f}',mode,idx,sp,'D',sd,refit=True)
                del sp
        return
    idx=split(df)
    if smoke:
        idx=[k[:2048] for k in idx]
        for f in range(5):pca_for_fold(df,f,split(df,f),True)
    sp=tensors('rsl',idx)
    for arch in ['B','D']:
        for task,order in [(-1,'ordered'),(-1,'shuffle'),(0,'ordered'),(1,'ordered'),(2,'ordered')]:
            for seed in SEEDS[:1] if smoke else SEEDS:
                fit('control','rsl',idx,sp,arch,seed,task,order)
    del sp
    for mode in SETS:
        sp=tensors(mode,idx)
        for sd in SEEDS[:1] if smoke else SEEDS:fit(mode,mode,idx,sp,'D',sd,refit=True)
        del sp
        gc.collect()
    if smoke:return
    for f in range(5):
        idx=split(df,f)
        pca_for_fold(df,f,idx)
        sp=tensors('rsl',idx)
        for arch in ['D','B']:
            for sd in SEEDS:fit(f'fold{f}','rsl',idx,sp,arch,sd,refit=True)
        del sp
        gc.collect()



def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("job",choices=['tree','neural','smoke','sweep'])
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    df,prof=data()
    if args.job=='tree':
        dump(OUT/'dependencies.json',dict(dependency=dependencies(),groups={m:groups(prof,m) for m in SETS}))
        run_tree(df,prof,False)
        sweep(df,prof)
    elif args.job=='sweep':
        sweep(df,prof)
    elif args.job=='smoke':
        run_tree(df,prof,True)
        sweep(df,prof,True)
        run_nn(df,prof,True)
    else:
        run_nn(df,prof,False)
    print('COMPLETE',args.job,flush=True)


if __name__=='__main__':
    main()

