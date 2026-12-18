import sys, glob, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/home/ak287/pnw_seismic_event_detection/src/stations'); import coherence as C
E=pd.concat([pd.read_parquet(f) for f in glob.glob(f'{C.W}/env_events/[12]*.parquet')])
P=pd.read_parquet('/data/wsd01/ak287/subtype/aval_score/events.parquet')[['id','p_aval','ex','g']]
c=C.catalog().set_index('id'); X=P.merge(E,on='id').join(c[['onset_utc','tier','M']],on='id')
sel=X[(X.p_aval>0.5)&X.multi].sample(12,random_state=1)
fig,ax=plt.subplots(3,4,figsize=(20,13))
for n,(a,(i,r)) in enumerate(zip(ax.flat,sel.iterrows())):
    day=r.onset_utc[:10]; z=np.load(f'{C.LOC}/{day}/env.npz'); y0=day[:4]
    s=pd.read_parquet(f'{C.W}/env/{y0}.parquet',filters=[('id','==',r.id)]).set_index('sta')
    ks=sorted([k for k in z.files if k.startswith(r.id+'|')], key=lambda k: s.d_km.get(k.split('|')[1],0))
    for j,k in enumerate(ks):
        _,ns,off,_=k.split('|'); y=z[k].astype(float); t=float(off)+np.arange(len(y))/5
        mv=s.d_km.get(ns,0)/C.V; nn=np.percentile(y,10); yy=(y-nn)/(y.max()-nn)
        a.plot(t-mv, j+0.9*yy, 'k', lw=0.8); a.text(-15, j+0.1, ns.split('.')[1], fontsize=7)
    a.set_title(f"#{n+1} {r.id} {r.onset_utc[:16]} {r.tier} M{r.M} P={r.p_aval:.2f} {r.g} 2nd@{r.multi_dt:+.0f}s on {int(r.multi_n)} sta",fontsize=8)
    a.set_xlim(-20,190); a.set_yticks([]); a.set_xlabel('s after onset (moveout removed)',fontsize=7)
plt.tight_layout(); out='/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/coh/high_p_multi.png'; plt.savefig(out,dpi=80); print(out)
sel[['id','onset_utc','p_aval','multi_dt','multi_n']].to_csv(out.replace('.png','.csv'),index=False)
