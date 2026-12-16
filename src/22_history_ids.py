"""Align prior video text IDs with the original unsampled GRU history."""
import importlib, json
import numpy as np
import pandas as pd
d = importlib.import_module("02_build_dataset")
root = d.OUT_DATA
out = root / "history_semantic"
out.mkdir(exist_ok=True)
tab = pd.read_parquet(root/"dataset_tabular.parquet",columns=["uid","vid_seq_idx","text_id","split"])
texts = pd.read_parquet(root/"unique_texts.parquet").text.tolist()
lookup = {t:i for i,t in enumerate(texts)}
assert lookup[""]==0
size = len(lookup)
seq = np.load(root/"rt_seq_12.npz")["rt_seq"]
ids = np.zeros((len(tab),12),dtype="i")
for user, group in tab.groupby("uid"):
    hist = json.loads((d.RAW_DIR/f"{user}.json").read_bytes())[user]["action_history"]
    vid = [e for e in hist if e["type"]=="视频浏览" and "2025-09-01"<=e["timestamp"][:10]<="2025-11-30"]
    ts = [e["timestamp"] for e in vid]
    assert ts==sorted(ts)
    ix = np.array([i for i,t in enumerate(ts) if t[:10]>="2025-09-15"])[group.vid_seq_idx.values]
    tids = np.array([lookup.setdefault(d.build_video_text(e.get("context") or {}),len(lookup)) for e in vid])
    assert np.array_equal(tids[ix],group.text_id)
    dur = np.array([next(a["play_duration"] for a in reversed(e["action"]) if a.get("type")=="watch") for e in vid])
    prev = ix[:,None]+np.arange(12)
    assert np.array_equal((np.log1p(np.r_[np.zeros(12),dur][prev].clip(0,300))/6).astype("f2"),seq[group.index,:,6])
    ids[group.index]=np.r_[np.zeros(12,dtype="i"),tids][prev]
np.save(out/"ids.npy",ids)
extra = list(lookup)[size:]
used = np.unique(ids[ids>=size])
pd.Series([extra[i-size] for i in used],index=used,name="text").to_frame().to_parquet(out/"extra.parquet")
print(size,len(extra),len(used),np.count_nonzero(ids),seq[:,:,0].sum(dtype=float))
