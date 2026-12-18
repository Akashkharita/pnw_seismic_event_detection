import sys; sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/source")
import numpy as np, pandas as pd
from multiprocessing import Pool
from forward_impacts import clipped
W="/data/wsd01/ak287/source/epoch"; I3=f"{W}/full_net/wave3c"
def f(i):
    out=[]
    for k,v in np.load(f"{I3}/{i}.npz",allow_pickle=True)["sites"][0].items():
        x=v["data"].astype(float); n=int(v["fs"]*60); seg=x[:, max(0,n-30*int(v["fs"])): n+200*int(v["fs"])]
        out.append(dict(id=i,sta=k,is_clip=bool(clipped(seg - seg.mean(1,keepdims=True)))))
    return out
if __name__=="__main__":
    V=pd.read_csv(f"{W}/audit/su3d/pn_wide_events.csv")
    with Pool(16) as p: D=pd.DataFrame([x for y in p.map(f, list(V.id), chunksize=8) for x in y])
    D.to_parquet(f"{W}/audit/su3d/glitch.parquet",index=False)
    S=pd.read_parquet(f"{W}/audit/su3d/pn_wide_stations.parquet").merge(D,on=["id","sta"]).merge(V[["id","c"]],on="id")
    print(S.groupby("sta").is_clip.agg(["mean","size"]).round(3).sort_values("mean",ascending=False).head(10))
    print(S.groupby("c").is_clip.mean().round(3))
    ev=S.groupby("id").agg(anyclip=("is_clip","max"),c=("c","first")); print(ev.groupby("c").anyclip.mean().round(3))
    g=S[S.snr_db>=15]; print("p_wide median clip vs clean:", g.groupby("is_clip").p_wide.median().round(3).to_dict())
    clean=g[~g.is_clip].groupby("id").p_wide.median().rename("p_clean").reset_index().merge(V[["id","c","p_wide"]],on="id")
    print(clean.groupby("c")[["p_wide","p_clean"]].median().round(3))
    from sklearn.metrics import roc_auc_score
    for a,b in (("fall","avalanche"),("quake","avalanche"),("quake","fall")):
        d=clean[clean.c.isin([a,b])]; print(a,b,"AUC clean-only P (a higher):",round(roc_auc_score((d.c==a).astype(int),d.p_clean),3), len(d))
    s=clean[clean.c=="su sample"]; print("su P<0.1 clean-only:",round((s.p_clean<0.1).mean(),3))
