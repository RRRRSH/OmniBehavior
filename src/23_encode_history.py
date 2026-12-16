import os,importlib,time
os.environ["HF_HUB_OFFLINE"]="1"
import pandas as pd
import torch
import numpy as np
b=importlib.import_module("03_encode_text_embeddings")
out=b.OUT_DATA/"history_semantic"
extra=pd.read_parquet(out/"extra.parquet")
device=torch.device("cuda")
tok, model=b.load_encoder(device)
items=extra.text.tolist()
order=sorted(range(len(items)),key=lambda i:len(items[i]))
arr=np.zeros((len(items),512),dtype="f2")
start=time.time()
with torch.inference_mode(), torch.autocast("cuda",dtype=torch.float16):
    for j in range(0,len(order),512):
        ix=order[j:j+512]
        batch=tok([items[i] for i in ix],padding=True,truncation=True,max_length=96,return_tensors="pt").to(device)
        cls=model(**batch).last_hidden_state[:,0]
        arr[ix]=torch.nn.functional.normalize(cls.float(),dim=1).cpu().numpy()
        if j%51200==0: print(j,time.time()-start)
assert np.isfinite(arr).all()
np.save(out/"extra.npy",arr)
