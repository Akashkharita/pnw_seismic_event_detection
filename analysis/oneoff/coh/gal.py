import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/home/ak287/pnw_seismic_event_detection/src/stations'); import coherence as C
E=pd.read_parquet(f'{C.W}/env_events/test.parquet'); S=pd.read_parquet(f'{C.W}/env/test.parquet')
c=C.catalog().set_index('id'); E=E.join(c[['onset_utc','tier','label','M']],on='id')
what=sys.argv[1]; seed=int(sys.argv[2]) if len(sys.argv)>2 else 0
sel={'multi':E[E.multi],'off':E[E.n_off>0],'odd':E[E.n_odd>0],'clean':E[(~E.multi)&(E.n_off==0)&(E.n_odd==0)]}[what]
sel=sel[sel.label=='su'].sample(min(12,len(sel)),random_state=seed)
fig,ax=plt.subplots(3,4,figsize=(20,13))
for a,(i,r) in zip(ax.flat,sel.iterrows()):
    day=r.onset_utc[:10]; z=np.load(f'{C.LOC}/{day}/env.npz'); s=S[S.id==r.id].set_index('sta')
    ks=sorted([k for k in z.files if k.startswith(r.id+'|')], key=lambda k: s.d_km.get(k.split('|')[1],0))
    for j,k in enumerate(ks):
        _,ns,off,_=k.split('|'); y=z[k].astype(float); t=float(off)+np.arange(len(y))/5
        mv=s.d_km.get(ns,0)/C.V; n=np.percentile(y,10); yy=(y-n)/(y.max()-n)
        col='r' if s.off.get(ns,False) else ('m' if s.odd.get(ns,False) else 'k')
        a.plot(t-mv, j+0.9*yy, col, lw=0.8); a.text(-15, j+0.1, f"{ns.split('.')[1]} {s.d_km.get(ns,0):.0f}km c{s['corr_lag'].get(ns,np.nan):.2f} L{s['lag'].get(ns,np.nan):.0f}", fontsize=7, color=col)
        if ns in s.index: a.plot([s.r_on[ns]], [j], 'b|', ms=10)
    a.axvline(r.T0,color='b',lw=0.5)
    if r.multi: a.axvline(r.T0 + 0,color='b',lw=0); 
    a.set_title(f"{r.id} {r.onset_utc[:16]} {r.tier} M{r.M} multi={r.multi}({r.multi_dt}) off{r.n_off} odd{r.n_odd}",fontsize=8)
    a.set_xlim(-20,190); a.set_yticks([])
plt.tight_layout(); out=f'/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/coh/gal_{what}{seed}.png'; plt.savefig(out,dpi=70); print(out)
