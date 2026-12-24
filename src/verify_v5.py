"""Offline v5 checks. Never run a training job, submit an API request or write metrics."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import utils_eval as u

R = u.OUT_RES


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_scores():
    ev = importlib.import_module("33_evaluate151")
    saved = read(ev.out / "results.json")
    now = ev.evaluate(save=False)
    assert now["models"].keys() == saved["models"].keys()
    for name, model in now["models"].items():
        for key in ("metrics", "delta_ci", "interval"):
            np.testing.assert_allclose(model[key], saved["models"][name][key], atol=1e-8, rtol=0,
                                       err_msg=f"{name} {key}")
    print("PASS formal models + paired intervals:", len(now["models"]))
    main = ev.ensemble("main")
    folder = R / "tree271"
    new = ev.read(folder / "test.npz", ev.ids)
    tree = read(folder / "comparison.json")
    np.testing.assert_allclose(ev.score(new), tree["scores"]["tree271"], atol=1e-8)
    for name, pred in (("main", main), ("lightgbm", ev.read(R/"tree151/test.npz", ev.ids))):
        ci = np.quantile(ev.bootstrap(new)-ev.bootstrap(pred), [.025,.975], axis=0).T
        np.testing.assert_allclose(ci, tree["comparisons"]["tree271_minus_"+name]["ci95"], atol=1e-8)
    print("PASS tree271")
    # Both evaluations below use the original test labels and UID order, never the evolving API log.
    all_ids, labels, uid = ev.ids, ev.y, ev.uid
    for folder, n in ((R/"flash5000",5000), (R/"tiny5000/partial_2191",2191)):
        ref = read(folder/"comparison.json")
        with np.load(folder/"paired.npz") as z:
            ids = z["test_ids"]
            assert len(ids) == len(set(ids)) == n
            ix = np.searchsorted(all_ids,ids)
            np.testing.assert_array_equal(all_ids[ix], ids)
            np.testing.assert_array_equal(z["labels"], labels[:,ix])
            np.testing.assert_allclose(main[:,ix], z["main"], atol=1e-8)
            if n == 5000:
                flash = dict(zip(ids,z["flash"].T))
            else:
                np.testing.assert_array_equal(z["flash"].T,np.stack([flash[i] for i in ids]))
            ev.uid, ev.y = uid[ix], labels[:,ix]
            ev.valid = ev.y[2]>=0
            assert ev.valid.all()
            counts = [len(u.per_user_auc(ev.uid, ev.y[j], z["main"][j])) for j in (0,1)]
            assert counts == ref["eligible"]
            draws = {}
            for name,entry in ref["scores"].items():
                vals = ev.score(z[name])
                np.testing.assert_allclose(vals, entry["primary"], atol=1e-8, rtol=0)
                draws[name] = ev.bootstrap(z[name])
                print(n,name,counts,np.round(vals,6))
            pairs = ref["paired_2000"] if n==2191 else {"main_minus_flash":ref}
            for key, entry in pairs.items():
                a,b = key.split("_minus_")
                ci = np.quantile(draws[a]-draws[b],[.025,.975],axis=0).T
                np.testing.assert_allclose(ci,entry["ci95"],atol=1e-8)
    ev.uid, ev.y, ev.valid = uid, labels, labels[2]>=0
    print("PASS frozen cloud comparisons and paired intervals")


def check_raw():
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    build = importlib.import_module("02_build_dataset")
    rt = importlib.import_module("02b_extract_realtime_session")
    files = sorted(build.RAW_DIR.glob("user_*.json"))
    assert len(files)==200
    cols = ["day_idx","vid_seq_idx","y_engage","y_deep10","y_rel_ratio"]
    table = pd.read_parquet(u.OUT_DATA/"dataset_tabular.parquet",columns=["uid","split"]+cols)
    seq = np.load(u.OUT_DATA/"rt_seq_12.npz")["rt_seq"]
    assert len(table)==len(seq)==519820
    pos = table.groupby("uid").indices
    def check_user(path):
        indices = pos.get(path.stem, np.array([],dtype=int))
        rows = build.process_single_user(str(path))["sampled_videos"]
        assert len(indices)==len(rows), path.stem
        if rows:
            saved = table.iloc[indices]
            np.testing.assert_array_equal(saved.split,[r["split"] for r in rows])
            np.testing.assert_allclose(saved[cols].to_numpy(dtype=float),
                [[r[c] for c in cols] for r in rows],atol=1e-7,rtol=0)
        del rows
        np.testing.assert_array_equal(seq[indices], rt.process_user_unified(str(path))["seqs"])
        return len(indices)
    with ThreadPoolExecutor(max_workers=2) as pool:
        count = 0
        for j,n in enumerate(pool.map(check_user,files),1):
            count += n
            if j%25==0:
                print("Checked raw users",j,"rows",count)
    assert count==len(table)
    print("PASS raw rows, splits, labels and sequences")


def check_weights():
    import tempfile
    import torch
    mod = importlib.import_module("31_formal151")
    torch.set_num_threads(4)
    df, prof = mod.v.data()
    seq = np.load(u.OUT_DATA/"rt_seq_12.npz")["rt_seq"]
    assert seq.shape == (len(df),12,10)
    idx = mod.v.split(df)
    for fold in range(5):
        with np.load(mod.v.OUT/f"pca_{fold}.npz") as z:
            np.testing.assert_array_equal(z["train_idx"],mod.v.split(df,fold)[0])
    assert mod.groups["all"] == importlib.import_module("27_tree151").features(prof)[0]
    print("PASS 151 columns, sequence shape, five PCA training splits")
    original = mod.out
    with tempfile.TemporaryDirectory() as scratch:
        mod.out = Path(scratch)
        try:
            x = mod.arrays(df,idx,"main",seq,42)
        finally:
            mod.out = original
    with torch.inference_mode():
        for seed in mod.v.SEEDS:
            net = mod.m.build_model("soft_gated_mmoe",x,"cuda")
            net.load_state_dict(torch.load(original/f"main_{seed}.pt",map_location="cuda",weights_only=True))
            net.eval()
            parts = []
            for start in range(0,len(idx[2]),8192):
                a,b,c,_ = net(*(x["test"][k][start:start+8192] for k in mod.keys))
                parts.append(torch.stack([a.sigmoid(),b.sigmoid(),c]).cpu().numpy())
            pred = np.concatenate(parts,axis=1)
            with np.load(original/f"main_{seed}.npz") as z:
                np.testing.assert_array_equal(idx[2],z["test_ids"])
                diff = np.abs(z["pred"]-pred)
                print("seed",seed,"max abs diff",diff.max(),"mean",diff.mean())
                np.testing.assert_allclose(pred,z["pred"],rtol=0,atol=1e-5)
    print("PASS checkpoint inference")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--weights",action="store_true",help="Check all three CUDA checkpoints instead of scoring")
    parser.add_argument("--raw",action="store_true",help="Rebuild labels and sequences from the 200 logs")
    args=parser.parse_args()
    if args.raw:
        check_raw()
    elif args.weights:
        check_weights()
    else:
        check_scores()
