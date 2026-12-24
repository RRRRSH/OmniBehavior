"""Frozen broad-coverage test slice, resumable cloud inference only."""
import importlib
import hashlib
import json
import time
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import utils_eval as u

p = importlib.import_module("38_flash_pilot")
out = u.OUT_RES / "flash5000"
cache = p.ROOT / ".cache" / "flash5000"
lock = threading.Lock()


def select(df):
    test = df[(df.split=="test") & (df.has_meta==1) & (df.text_id>0) & (df.duration>0)]
    groups = [g.sort_values(["day_idx","vid_seq_idx"]).index.to_numpy()
              for _,g in test.groupby("uid",sort=True)]
    rng = np.random.default_rng(42)
    cap = np.array(list(map(len,groups)))
    assert cap.sum()>=5000
    counts = np.zeros_like(cap)
    while counts.sum()<5000:
        active=rng.permutation(np.flatnonzero(counts<cap))
        counts[active[:5000-counts.sum()]]+=1
    rows=np.concatenate([g[np.linspace(0,len(g)-1,n).round().astype(int)]
                         for g,n in zip(groups,counts)])
    assert len(np.unique(rows))==5000 and (counts>=np.minimum(20,cap)).all()
    print("users",len(groups),"sizes",min(counts),max(counts),"eligible",sum(counts>=20))
    return rows


def load_log():
    path=cache/"calls.jsonl"
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s] if path.exists() else []


def main():
    p.test()
    gw=importlib.import_module("08b_cloud_llm_benchmark")
    assert gw.GATEWAY_URL=="http://127.0.0.1:3540/v1/chat/completions"
    cache.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    data,tasks=p.prepare(select)
    ids=data.index.to_numpy()
    sig=hashlib.sha256(json.dumps([p.SYSTEM,tasks]).encode()).hexdigest()
    manifest=out/"sample.npz"
    if manifest.exists():
        old=np.load(manifest)
        np.testing.assert_array_equal(ids,old["ids"])
        assert str(old["sha256"])==sig
    else:
        np.savez(manifest,ids=ids,sha256=sig)
    logs=load_log()
    ok={x["row"] for x in logs if x["status"]=="ok"}
    assert ok.issubset(tasks)
    queue=np.random.default_rng(2026).permutation(ids).tolist()
    todo=[i for i in queue if i not in ok]
    print("Remaining",len(todo),flush=True)
    if not todo:
        return
    started=time.monotonic()
    def work(i):
        def save(rec):
            rec["row"]=i
            with lock:
                with (cache/"calls.jsonl").open("a",encoding="utf8") as f:
                    f.write(json.dumps(rec,ensure_ascii=False)+"\n")
                logs.append(rec)
                if rec["status"]=="ok":
                    ok.add(i)
        return p.predict(gw,tasks[i],save)["status"]
    def progress():
        print("OK",len(ok),"elapsed",round(time.monotonic()-started,1),
              Counter(r["status"] for r in logs),flush=True)
    workers=10
    for cycle in range(3):
        if not todo:
            break
        if cycle:
            time.sleep(30*cycle)
            workers=3
        probe=work(todo[0])
        progress()
        if probe in ("http_401","http_402","http_403"):
            raise RuntimeError(probe)
        if probe!="ok":
            continue
        todo=todo[1:]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for j in range(0,len(todo),100):
                batch=todo[j:j+100]
                results=list(pool.map(work,batch))
                progress()
                if results.count("ok")<len(batch)*.8:
                    break
        todo=[i for i in queue if i not in ok]
    progress()
    if len(ok)!=5000:
        raise RuntimeError("Resume to retry missing rows only")


if __name__=="__main__":
    main()
