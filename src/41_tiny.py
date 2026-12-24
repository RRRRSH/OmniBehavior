"""SenseNova frozen benchmark. First run with 100, then 5000."""
import hashlib, importlib, json, random, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from urllib.error import HTTPError
import numpy as np

base=importlib.import_module("39_flash5000")
p=base.p
folder=base.cache.parent/"tiny5000"
log=folder/"calls.jsonl"


def call(gw,i,ctx,structured,budget):
    r=dict(row=i,ts=time.time(),structured=structured,budget=budget)
    messages=[{"role":"system","content":p.SYSTEM},{"role":"user","content":ctx}]
    try:
        data=p.send(gw,messages,structured,"group/tiny",60,budget)
        if data.get("error"):
            r["status"]="gateway_error"
        else:
            c=data["choices"][0]
            r.update(raw=c["message"].get("content"),model=data.get("model"),
                     finish=c.get("finish_reason"),usage=data.get("usage"))
            if r["finish"]=="length":
                raise ValueError("truncated")
            r["prediction"]=p.parse(r["raw"])
            r["status"]="ok"
    except HTTPError as e:
        r["status"]=f"http_{e.code}"
        r["retry"]=int(e.headers.get("Retry-After","0")) if e.headers.get("Retry-After","0").isdigit() else 0
    except ValueError as e:
        r["status"]=str(e) if type(e)==ValueError else "bad_response"
    except Exception as e:
        r["status"]=type(e).__name__
    r["seconds"]=time.time()-r["ts"]
    return r


def main(n):
    assert n in (100,5000)
    gw=importlib.import_module("08b_cloud_llm_benchmark")
    assert gw.GATEWAY_URL=="http://127.0.0.1:3540/v1/chat/completions"
    folder.mkdir(parents=True,exist_ok=True)
    manifest=np.load(base.out/"sample.npz")
    ids=manifest["ids"]
    queue=np.random.default_rng(2026).permutation(ids).tolist()[:n]
    logs=[json.loads(x) for x in log.read_text(encoding="utf8").splitlines()] if log.exists() else []
    done={r["row"] for r in logs if r["status"]=="ok"}
    bad=Counter(r["row"] for r in logs if r["status"]=="http_400")
    todo=[i for i in queue if i not in done]
    if not todo:
        return
    data,tasks=p.prepare(lambda df:ids)
    uid=data.uid.to_dict()
    have=Counter(uid[i] for i in done)
    total=Counter(uid.values())
    need={u:20-have[u] for u in total if total[u]>=20 and have[u]<20}
    priority={}
    for i in todo:
        u=uid[i]
        if bad[i]>=3:
            priority[i]=100
        elif need.get(u,0)>0:
            priority[i]=20-have[u]
            need[u]-=1
        else:
            priority[i]=30
    todo.sort(key=priority.get)
    print("rows prioritised",sum(v<=20 for v in priority.values()),flush=True)
    assert hashlib.sha256(json.dumps([p.SYSTEM,tasks]).encode()).hexdigest()==str(manifest["sha256"])
    print("verified frozen prompts",len(todo),flush=True)
    start=time.monotonic()
    width=3
    truncated={r["row"] for r in logs if r["status"]=="truncated"}
    active={}
    fail=0
    stopped=False
    structured=True
    attempts=Counter()
    pause=0
    recent=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        while active or (todo and not stopped):
            while todo and not stopped and len(active)<(1 if fail or not recent else width):
                if time.monotonic()<pause:
                    if active:
                        break
                    time.sleep(max(0,pause-time.monotonic()))
                i=todo.pop(0)
                attempts[i]+=1
                active[pool.submit(call,gw,i,tasks[i],structured,2048 if i in truncated else 1024)]=i
            for f in wait(active,return_when=FIRST_COMPLETED).done:
                i=active.pop(f)
                r=f.result()
                s=r["status"]
                with log.open("a",encoding="utf8") as h:
                    h.write(json.dumps(r,ensure_ascii=False)+"\n")
                logs.append(r)
                recent.append(s)
                if s=="ok":
                    done.add(i)
                    fail=0
                elif s=="http_400":
                    bad[i]+=1
                    if bad[i]<3:
                        todo.append(i)
                    if recent[-3:]==["http_400"]*3:
                        stopped=True
                elif s in ("truncated","syntax","range","fields") and attempts[i]<5:
                    fail=0
                    if s=="truncated":
                        truncated.add(i)
                    todo.insert(min(10,len(todo)),i)
                else:
                    if s in ("http_400","http_422") and structured:
                        structured=False
                    else:
                        fail+=1
                    if s in ("http_401","http_402","http_403","http_404") or fail>=3:
                        stopped=True
                    if attempts[i]<5:
                        todo.insert(0,i)
                    pause=time.monotonic()+max(r.get("retry",0),2**attempts[i]+random.random())
                    width=max(1,width-1)
                if len(recent)>=20 and recent[-20:].count("ok")>=17 and len(recent)%20==0:
                    width=min(width+1,5)
                if len(recent)==1 or s!="ok" or len(done)%100==0 or len(done)==10:
                    print(len(done),s,r.get("model"),round(time.monotonic()-start,2),Counter(recent),flush=True)
    print("STOP" if stopped else "FINISHED",len(done),Counter(recent),flush=True)
    if stopped or len(done)<n:
        sys.exit(2)


if __name__=="__main__":
    main(int(sys.argv[1]))
