"""Fit the tabular baselines with no test tuning."""
import importlib
import json
import numpy as np
import sklearn
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import xgboost as xgb
import utils_eval as u

v=importlib.import_module("17_validation")
b=importlib.import_module("14_traditional_baselines")
out=u.OUT_RES/"formal151"
cols=json.loads((u.OUT_RES/"tree151/features.json").read_text())["kept"]
assert len(set(cols))==151
df,_=v.data()
tv=df[df.split!="test"]
te=df[df.split=="test"]
assert tv.day_idx.max()<te.day_idx.min()
x=tv[cols].to_numpy(dtype="f")
xt=te[cols].to_numpy(dtype="f")
tree_cfg=dict(min_samples_leaf=20,random_state=42)
xgb_cfg=dict(n_estimators=500,max_depth=6,learning_rate=.05,tree_method="hist",
             subsample=.8,colsample_bytree=.8,reg_lambda=3,n_jobs=5,random_state=42)
b.RF.update(n_jobs=5)
v.dump(out/"baselines.json",dict(sklearn=sklearn.__version__,xgb=xgb.__version__,
                                tree=tree_cfg,forest=b.RF,boost=xgb_cfg,columns=cols))


def save(name,p):
    p=np.clip(np.asarray(p,dtype=float),0,1)
    assert p.shape==(3,len(te)) and np.isfinite(p).all()
    tmp=out/f"{name}.tmp.npz"
    np.savez(tmp,test_ids=te.index.values,pred=p)
    tmp.replace(out/f"{name}.npz")
    print("saved",name)


save("global",[np.full(len(te),tv.loc[tv[col]>=0,col].mean()) for col in v.Y])
save("history",te[["lg_vid_eng_rate","lg_vid_deep10_rate","lg_vid_rel_mean"]].values.T)
for name in ["tree","linear","forest","xgb"]:
    if (out/f"{name}.npz").exists():
        continue
    print("training",name)
    if name in ("linear","forest"):
        save(name,b.conventional(tv,te,cols,name=="forest"))
        continue
    preds=[]
    for j,col in enumerate(v.Y):
        y=tv[col].to_numpy()
        ok=y>=0
        if name=="tree":
            model=(DecisionTreeClassifier if j<2 else DecisionTreeRegressor)(**tree_cfg)
        else:
            model=xgb.XGBClassifier(**xgb_cfg) if j<2 else xgb.XGBRegressor(
                objective="reg:absoluteerror",**xgb_cfg)
        model.fit(x[ok],y[ok])
        preds.append(model.predict_proba(xt)[:,1] if j<2 else model.predict(xt))
        print(name,col,"done")
    save(name,preds)
