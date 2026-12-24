"""Five-fold information ladder, fixed dual branch architecture. Only the engagement tree output is needed."""
import importlib
import sys
import json
import numpy as np
import pandas as pd
import utils_eval as u

v=importlib.import_module('17_validation')
orig=v.OUT
dest=orig/'ladder'
dest.mkdir(exist_ok=True)
labels=['视频与文本','加热度','加画像','加近期行为','1 天历史','3 天历史','7 天历史','28 天全量']


def prepare():
    df,prof=v.data()
    extra=['d1_vid_cnt','d1_vid_eng_rate','d1_vid_deep10_rate','d1_vid_rel_mean',
           'd7_active_days','d7_vid_cnt','d7_vid_eng_rate','d7_vid_deep10_rate','d7_vid_rel_mean']
    tab=pd.read_parquet(u.OUT_DATA/'dataset_tabular.parquet',columns=extra+['uid','vid_seq_idx'])
    assert np.array_equal(tab.uid,df.uid) and np.array_equal(tab.vid_seq_idx,df.vid_seq_idx)
    df[extra]=tab[extra]
    df[['sem_sim_d1_comb','sem_sim_d7_comb']]=pd.read_parquet(u.OUT_DATA/'text_features.parquet',columns=['sem_sim_d1_comb','sem_sim_d7_comb'])
    parts=v.groups(prof,'rsl')
    ladder={}
    for k in range(7):
        cols=u.INTRINSIC_COLS+u.SEM_PCA_COLS+['sem_has_video_vec']
        if k>=1:cols+=u.POP_COLS
        if k>=2:cols+=prof
        if k>=3:cols+=u.RT_TAB_COLS+u.RT_SEM_COLS+u.INTERACT_RT_COLS
        more=[]
        if k==4:more=extra[:4]+['sem_sim_d1_comb']
        if k>=5:cols+=u.SHORT_TAB_COLS+u.SEM_SHORT_COLS+['exp_rel_sh']
        if k==6:more=extra[4:]+['sem_sim_d7_comb']
        cols+=more
        # Keep all five experts. Empty branch inputs are constant zero.
        groups={g:[c for c in cs if c in cols] for g,cs in parts.items()}
        groups['s']+=more
        groups['all']=cols
        for g in ['s','l','cr','p','rt']:
            if not groups[g]:groups[g]=['zero']
        assert set(cols)==set().union(*(set(cs) for g,cs in groups.items() if g!='all'))-{'zero'}
        ladder[k]=groups
    df['zero']=0.
    for g in ladder.values():g['all']=g['all']+['zero']
    return df,ladder


def evaluate():
    t=pd.read_parquet(u.OUT_DATA/'dataset_tabular.parquet',columns=['uid','split','user_fold','y_engage'])
    ix=np.flatnonzero(t.split=='test')
    te=t.iloc[ix]
    y=te.y_engage.to_numpy()
    uid=te.uid.to_numpy()
    result=[]
    for k,label in enumerate(labels):
        p=np.zeros(len(te))
        counts=np.zeros(len(te))
        folds=[]
        for f in range(5):
            root=dest if k<7 else orig
            tag=f'tier{k}_fold{f}' if k<7 else f'fold{f}'
            mask=te.user_fold.to_numpy()==f
            def read(name):
                with np.load(root/name) as a:
                    assert np.array_equal(a['ids'],ix[mask])
                    return a['pred'].astype(float)
            pred=np.mean([.5*(read(f'{tag}_tree_{sd}_0.npz')+read(f'{tag}_D_-1_ordered_{sd}.npz')[0]) for sd in v.SEEDS],axis=0)
            p[mask]=pred
            counts[mask]+=1
            folds.append(u.within_user_auc(uid[mask],y[mask],pred)[0])
        assert (counts==1).all() and np.isfinite(p).all()
        row=u.within_user_auc_ci(uid,y,p)
        row.update(label=label,folds=folds)
        if k:row['delta']=u.paired_within_user_test(uid,y,p,last)
        last=p
        result.append(row)
        print(label,row['mean'],row.get('delta',{}).get('diff'))
    ref=json.loads((orig/'evaluation.json').read_text('utf8'))['sections']['E4 五折未见用户']['models']['主模型']['eng_within_user_auc']
    assert abs(result[-1]['mean']-ref)<1e-7
    v.dump(dest/'curve.json',result)


if __name__=='__main__':
    job=sys.argv[1]
    if job=='evaluate':
        evaluate()
    else:
        df,ladder=prepare()
        for f in range(5):
            assert (orig/f'pca_{f}.npz').exists()
        v.OUT=dest
        # 17 loads PCA checkpoints from its output directory.
        import shutil
        for f in range(5):
            if not (dest/f'pca_{f}.npz').exists():
                shutil.copyfile(orig/f'pca_{f}.npz',dest/f'pca_{f}.npz')
        if job=='smoke':v.dump(dest/'features.json',ladder)
        if job in ['smoke','tree']:
            for f in range(1 if job=='smoke' else 5):
                idx=v.split(df,f)
                v.pca_for_fold(df,f,idx)
                if job=='smoke':idx=[x[:2048] for x in idx]
                for k,g in ladder.items():
                    v.tree(df,idx,g['all'][:-1],f'tier{k}_fold{f}',job=='smoke',v.Y[:1])
        if job in ['smoke','neural']:v.run_nn(df,[],job=='smoke',ladder)
        print('COMPLETE',job)

