import numpy as np, pandas as pd, os
O="/data/wsd01/ak287/subtype/infra_scan/fstat"
E=pd.read_csv(f"{O}/events.csv").set_index("id"); S=pd.read_parquet(f"{O}/sites.parquet")
S=S[S.any_0 & S.fstat.notna()]
out=[]
for i,g in S.groupby("id"):
    if len(g)<2: continue
    z=np.load(f"{O}/wave/{i}.npz",allow_pickle=True)["sites"].item()
    lat0,lon0=E.loc[i,"lat"],E.loc[i,"lon"]; kx=111.2*np.cos(np.radians(46.85)); ky=111.2
    A=[];b=[]
    for r in g.itertuples():
        la,lo=z[r.sta]["lat"],z[r.sta]["lon"]; x,y=(lo+121.76)*kx,(la-46.85)*ky
        th=np.radians(r.baz_det); ux,uy=np.sin(th),np.cos(th)   # bearing east-of-north
        # line through (x,y) along (ux,uy): normal n=(uy,-ux); n.p = n.(x,y)
        A.append([uy,-ux]); b.append(uy*x-ux*y)
    A=np.array(A); b=np.array(b)
    if abs(np.linalg.det(A.T@A))<1e-3: continue
    p=np.linalg.lstsq(A,b,rcond=None)[0]
    tx,ty=(lon0+121.76)*kx,(lat0-46.85)*ky
    out.append(dict(id=i,cls=E.loc[i,"cls"],n=len(g),err=float(np.hypot(p[0]-tx,p[1]-ty)),
                    good=int(g.det_0.sum())))
R=pd.DataFrame(out)
R["grp"]=R.cls.replace({"rockfall":"rock/ice","ice fall":"rock/ice"})
for (k,c),g in R.groupby([R.grp, R.good>=2]):
    print(k, "both-arrays-right-dir" if c else "any", len(g), "median err km", round(g.err.median(),1), "p75", round(g.err.quantile(.75),1))
print(R[R.grp=="rock/ice"][["id","n","good","err"]].round(1).to_string())
