"""Recover original frozen affine PCA map from training pairs, check stored coordinates."""
import numpy as np
import pandas as pd
import torch
import utils_eval as u
root=u.OUT_DATA
out=root/"history_semantic"
torch.set_num_threads(5)
tab=pd.read_parquet(root/"dataset_tabular.parquet",columns=["text_id","split"])
emb=np.load(root/"unique_text_embs_f16.npy",mmap_mode="r")
targets=pd.read_parquet(root/"text_features.parquet",columns=[f"sem_pca_{i:02d}" for i in range(32)]).values
rows=tab[(tab.split=="train") & (tab.text_id>0)].drop_duplicates("text_id")
x=torch.tensor(emb[rows.text_id.values],dtype=torch.float64)
y=torch.tensor(targets[rows.index],dtype=torch.float64)
x=torch.nn.functional.pad(x,(0,1),value=1)
w=torch.linalg.solve(x.T@x,x.T@y).float()
del x,y
def project(a):
    return (torch.tensor(a,dtype=torch.float32)@w[:-1]+w[-1]).numpy()
a=project(emb)
a[0]=0
err=np.abs(a[tab.text_id.values]-targets)
print("recovered map MAE, max:",err.mean(),err.max(), "feature std",targets.std())
assert err.mean()<0.0001
a[tab.text_id.values]=targets
np.save(out/"projection.npy",w.numpy())
np.save(out/"known.npy",a)

