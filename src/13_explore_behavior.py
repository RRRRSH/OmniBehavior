"""Five descriptive checks. Read raw logs once, cache numeric events locally, never retrain."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/data"
OUT = ROOT / "outputs/eda"
CACHE = ROOT / ".cache/behavior13"
POS = {"like", "comment", "collect", "follow", "download", "share"}
DATES = pd.date_range("2025-09-01", periods=91).strftime("%Y-%m-%d").tolist()
DAY = dict(zip(DATES, range(91)))


def save(name, obj, folder=OUT):
    (folder/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def scan():
    CACHE.mkdir(exist_ok=True, parents=True)
    fields = defaultdict(Counter)
    kinds = Counter()
    users = Counter()
    examples, videos = [], []
    files = sorted((ROOT/"raw_user_data/zh").glob("*.json"))
    assert len(files) == 200
    for f in files:
        u = json.loads(f.read_text(encoding="utf8"))[f.stem]
        events, vv, scenes = [], [], set()
        for ev in u["action_history"]:
            stamp = ev.get("timestamp") or ""
            if stamp[:10] not in DAY:
                continue
            day = DAY[stamp[:10]]
            scene = ev["type"]
            scenes.add(scene)
            kinds[scene] += 1
            ctx = ev.get("context") or {}
            acts = [a for a in ev.get("action") or [] if isinstance(a, dict)]
            names = set(a.get("type") for a in acts)
            fields[scene].update("context."+k for k,v in ctx.items() if v is not None and v != "")
            fields[scene].update({"action."+str(a["type"]) for a in acts if a.get("type")})
            fields[scene].update({"action."+str(a.get("type"))+"."+k for a in acts for k,v in a.items() if k!="type" and v is not None})
            if len(stamp)<19:
                fields[scene]["date_only"]+=1
                if scene!="视频浏览":
                    continue
                raise ValueError("video missing intraday timestamp")
            hh,mm,ss = map(int,stamp[11:19].split(":"))
            ts = ((day*24+hh)*60+mm)*60+ss
            detail = ""
            if scene=="视频浏览":
                watch = [a["play_duration"] for a in acts if a.get("type")=="watch" and isinstance(a.get("play_duration"),(float,int)) and a["play_duration"]>=0]
                play = watch[-1] if watch else 0
                dur = ctx.get("duration")
                dur = dur if isinstance(dur,(float,int)) and dur>0 else 0
                eng = int(bool(names & POS))
                vv.append((ts,day,eng,int(play>=10),play,dur,int(bool(watch))))
                detail = f"播放 {play:g} 秒"+("，有互动" if eng else "") if watch else "无有效播放秒数"
            events.append((ts,scene,detail))
        users.update(scenes)
        events.sort(key=lambda x:x[0])
        for j,(_,scene,_) in enumerate(events):
            if scene=="搜索行为" and j>=2 and j+3<len(events):
                win=events[j-2:j+4]
                if win[-1][0]-win[0][0]<=900 and win[-1][1]=="视频浏览" and win[0][1]=="视频浏览" and len({a for a,_,_ in win})==6:
                    examples.append([(a-win[0][0],b,c) for a,b,c in win])
                    break
        if vv:
            a=pd.DataFrame(vv,columns=["ts","day","eng","deep","play","dur","watch"])
            a["uid"]=f.stem
            a["idx"]=np.arange(len(a))-(a.day<14).sum()
            videos.append(a.sort_values("ts",kind="stable"))
        if len(videos)%40==0:
            print(f.name,flush=True)
    v=pd.concat(videos,ignore_index=True)
    assert kinds==json.loads((ROOT/"outputs/results/audit_summary.json").read_text("utf8"))["scene_counts_91d"]
    v.to_parquet(CACHE/"videos.parquet",index=False)
    save("schema.json",dict(events=kinds,users=users,fields=fields,example=examples[0]),CACHE)


def interval(x):
    x=np.asarray(x,float)
    assert len(x) and np.isfinite(x).all()
    boot=np.random.default_rng(42).choice(x,(3000,len(x))).mean(axis=1)
    return dict(n_users=len(x),mean=float(x.mean()),lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975)))


def by_group(frame, group, y, min_n):
    # Same users at every point, including the endpoint difference.
    tab=frame.groupby(["uid",group],observed=True)[y].agg(["size","mean"]).unstack()
    keep=tab["size"].fillna(0).min(axis=1)>=min_n
    a=tab["mean"].loc[keep]
    summary=frame.groupby(group,observed=True)[y].agg(["size","mean"])
    return dict(labels=list(map(str,a.columns)),n=len(frame),users=frame.uid.nunique(),
                per_bin=summary["size"].tolist(),pooled=summary["mean"].tolist(),
                matched_n=int(tab["size"].loc[keep].sum().sum()),
                matched=a.mean().tolist(),diff=interval(a.iloc[:,-1]-a.iloc[:,0]))


def recent(v):
    a=v.copy()
    # Computed on full timelines, before restricting current video dates.
    g=a.groupby("uid",sort=False)
    for k in ("deep","eng"):
        c=g[k].cumsum()-a[k]
        a[k+"_count"]=c-c.groupby(a.uid).shift(10)
    a["gap"]=g.ts.diff()
    a=a[(a.day>=14)&(a.day<=55)&a.deep_count.notna()].copy()
    a["d"]=pd.cut(a.deep_count,[-1,1,3,5,7,10],labels=["0–1","2–3","4–5","6–7","8–10"])
    a["e"]=pd.cut(a.eng_count,[-1,0,1,10],labels=["0","1","2–10"])
    return {k:{y:by_group(sub,group,y,10) for group,y in [("d","deep"),("e","eng")]}
            for k,sub in [("train",a),("gap_1_1800s",a[a.gap.between(1,1800)])]}


def history(v,t):
    # Raw rates, no smoothing. Every eligible user-day counts once.
    dd=v.groupby(["uid","day"]).deep.agg(["size","sum"])
    def matrix(key):
        return dd[key].unstack(fill_value=0).reindex(columns=range(91),fill_value=0)
    def counts(k,end):
        return {p:matrix(p).T.shift(end).rolling(k).sum().T for p in ["size","sum"]}
    day=pd.DataFrame()
    for name,k,end in [("short",3,1),("long",25,4),("today",1,0)]:
        c=counts(k,end)
        day[name]=(c["sum"]/c["size"]).stack()
        day[name+"_n"]=c["size"].stack()
    day=day.reset_index()
    day=day[(day.day.between(28,55))&(day.today_n>=10)&(day.short_n>=30)&(day.long_n>=100)].copy()
    day["delta"]=day.short-day.long
    day["future_delta"]=day.today-day.long
    day["gap"]=day.delta.abs()
    day["avg"]=(day.short+day.long)/2
    for k in ["short","long","avg"]:
        day[k+"_err"]=(day[k]-day.today).abs()
    u=day.groupby("uid").mean(numeric_only=True)
    out=dict(days=len(day),users=len(u),median_gap=float(day.gap.median()),p75=float(day.gap.quantile(.75)),
             gap10=float((day.gap>=.10).mean()),mae={k:float(u[k+"_err"].mean()) for k in ["short","long","avg"]},
             avg_minus_long=interval(u.avg_err-u.long_err),avg_minus_short=interval(u.avg_err-u.short_err),
             short_minus_long=interval(u.short_err-u.long_err))
    x=t[t.day_idx.between(28,55)&(t.sem_has_lg_comb>0)&(t.sem_has_sh_comb>0)].drop_duplicates(["uid","day_idx"])
    out["semantic_days"]=len(x)
    out["cosine_quartiles"]=(1-x.sem_drift_sh_lg).quantile([.25,.5,.75]).tolist()
    # Conditional randomization: same user's 28-day labels, same two window sizes.
    ns=day.short_n.to_numpy(int)
    nl=day.long_n.to_numpy(int)
    hits=np.rint(ns*day.short+nl*day.long).to_numpy(int)
    draw=np.random.default_rng(9).hypergeometric(hits,ns+nl-hits,ns,size=(300,len(ns)))
    null_gap=np.abs(draw/ns-(hits-draw)/nl)
    out["random_split_median"]=float(np.median(null_gap))
    out["random_split_gap10"]=float((null_gap>=.10).mean())
    out["bins"]=[]
    for label,b in day.groupby(pd.cut(day.delta,[-2,-.10,-.05,.05,.10,2]),observed=True):
        out["bins"].append([str(label),len(b),float(b.delta.mean()),float(b.future_delta.mean())])
    return out


def semantic(t):
    a=t[t.day_idx.between(28,55)&(t.sem_has_video_vec>0)&(t.sem_has_sh_comb>0)&(t.sem_has_lg_comb>0)&(t.sem_has_cross>0)].copy()
    a["duration_group"]=pd.cut(a.duration,[0,10,30,90,np.inf],right=False,labels=False)
    def curves(x):
        result={}
        x=x.groupby("uid").filter(lambda b:len(b)>=100).copy()
        for k in ["sh_comb","lg_comb","cross"]:
            pct=x.groupby("uid")["sem_sim_"+k].rank(method="average",pct=True)
            x["bin"]=np.ceil(pct*5).astype(int)
            result[k]={y:by_group(x,"bin",y,10) for y in ["eng","deep"]}
        return result
    conditioned={}
    x=a[a.duration>0].copy()
    for k in ["sh_comb","lg_comb","cross"]:
        groups=["uid","duration_group"]
        pct=x.groupby(groups)["sem_sim_"+k].rank(method="average",pct=True)
        x["bin"]=np.ceil(pct*5).astype(int)
        z=x.groupby(groups+["bin"]).deep.agg(["mean","size"]).unstack()
        z=z[z["size"].fillna(0).min(axis=1)>=10]
        conditioned[k]=interval((z["mean"][5]-z["mean"][1]).groupby(level=0).mean())
    return {"common":curves(a),"no_near_repeat":curves(a[~a.repeat]),"within_duration":conditioned}


def targets(v):
    n=len(v)
    a=v[v.dur>0].copy()
    a["ratio"]=(a.play/a.dur.clip(lower=1)).clip(upper=2)/2
    a["finish"]=(a.play>=a.dur)
    a["bucket"]=pd.cut(a.dur,[0,10,30,90,np.inf],right=False,labels=["<10","10–<30","30–<90","≥90"])
    def summary(x):
        return dict(n=len(x),users=x.uid.nunique(),eng=float(x.eng.mean()),deep=float(x.deep.mean()),
                    finish=float(x.finish.mean()),median_ratio=float(x.ratio.median()),mean_ratio=float(x.ratio.mean()))
    return dict(n=n,users=v.uid.nunique(),missing_watch=int((v.watch==0).sum()),duration_valid=len(a),
                joint=pd.crosstab(v.eng,v.deep).values.tolist(),
                deep_without_eng=float(1-v[v.deep==1].eng.mean()),eng_without_deep=float(1-v[v.eng==1].deep.mean()),
                deep_low_ratio=int(((a.deep==1)&(a.ratio<.125)).sum()),
                finish_not_deep=int(((a.finish)&(a.deep==0)).sum()),
                buckets={str(k):summary(b) for k,b in a.groupby("bucket",observed=True)},
                by_task={f"{e}{d}":summary(b) for (e,d),b in a.groupby(["eng","deep"])})


def analyze():
    v=pd.read_parquet(CACHE/"videos.parquet")
    t=pd.read_parquet(DATA/"dataset_tabular.parquet",columns=["uid","day_idx","vid_seq_idx","text_id","duration","y_engage","y_deep10"])
    a=v[v.day>=14].set_index(["uid","idx"])
    check=a.loc[pd.MultiIndex.from_arrays([t.uid,t.vid_seq_idx])]
    for col,col2 in [("day","day_idx"),("eng","y_engage"),("deep","y_deep10")]:
        assert np.array_equal(check[col].values,t[col2].values)
    t=t.rename(columns={"y_engage":"eng","y_deep10":"deep"})
    cols=["sem_has_video_vec","sem_drift_sh_lg"]+[f"sem_{k}_{m}" for k in ["has","sim"] for m in ["sh_comb","lg_comb","cross"]]
    sem=pd.read_parquet(DATA/"text_features.parquet",columns=cols)
    rt=pd.read_parquet(DATA/"realtime_features.parquet",columns=["rt_sem_sim_last_eng","rt_sem_max_r5_pos","rt_sem_has_last_eng","rt_sem_has_r5_pos"])
    assert len(sem)==len(t)==len(rt)
    t=pd.concat([t,sem],axis=1)
    t["repeat"]=((rt.rt_sem_sim_last_eng>=.999)&(rt.rt_sem_has_last_eng>0))|((rt.rt_sem_max_r5_pos>=.999)&(rt.rt_sem_has_r5_pos>0))
    out=dict(schema=json.loads((CACHE/"schema.json").read_text("utf8")),recent=recent(v),history=history(v,t),
             semantic=semantic(t),targets=targets(v),train_targets=targets(v[v.day.between(14,55)]))
    save("analysis.json",out)
    print("Validated",len(t),"sampled rows and",len(v),"video events.")

if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    if "--reuse" not in sys.argv:
        scan()
    analyze()
    from eda_view import render
    render()

