# Merge rule against ghost groups (see ghost_count.py). Base = the new association: peak key, W60, one vote per
# station, sum_prob x detection-SNR weight (phase3 best: signal s[-30,+30] around the peak, noise [ts-200, ts-20]).
# Rule: walk the groups in time order; merge group g into the next group h when they share >= k stations (after one
# vote per station) and h's median peak is <= D s after g's. A group absorbs at most one predecessor and a group that
# absorbed cannot itself be merged forward (no chaining). Origin-free, so it can run on the whole catalog.
# Grid chosen on 2010-17, reported on 2018-22: macro-F1, ghost estimate (same envelope test and background
# calibration as ghost_count.py) and how many "real-like" groups get merged away. amploc env.
# Outputs: phase3/merge_results.csv, phase3/merge_summary.json
# merge_energy.py variant: merge g into h only if g also has no energy of its own, i.e. fewer than 3 of g's stations
# reach 3x noise between g's first peak - 20 s and h's onset at that station. Origin-free: noise is the median 1 s
# RMS in [g.lo-200, g.lo-20] and h's onset is searched in [h.lo-30, h.hi+30]. The selected merges are the ones the
# ghost test calls ghosts, so the ghost estimate falls by construction; F1 and real-before are the honest checks.
# Outputs: phase3/merge_energy_results.csv, phase3/merge_energy_summary.json
import sys
sys.path.insert(0,'data/label_rules'); from phase3_env_utils import snr_win
src=open('data/label_rules/ghost_count.py').read()
exec(src[:src.index("rows=[]")])                        # ev, E, y, tr/te, D, assoc, ENV, ratio, own_energy
SNRC=(-200,-20),(-30,30)
for i,d in enumerate(D):
    e=ENV.get(ev[i]['lid'])
    d['dsnr']=[snr_win(e['ms'][r.sta],e['t0_bin'],(r.ts+SNRC[0][0],r.ts+SNRC[0][1]),(r.tp+SNRC[1][0],r.tp+SNRC[1][1]))
               if e is not None and r.sta in e['ms'] else np.nan for r in d.itertuples()] if len(d) else []

def summ(m):
    w=np.clip(np.log10(np.maximum(m.dsnr.fillna(3).values,1)),0,1)
    s=np.array([(m.mx.values*w)[m.cls.values==c].sum() for c in CL])
    return dict(n=len(m),stas=list(m.sta),label=CL[int(s.argmax())],tp_med=float(m.tp.median()),
                lo=float(m.tp.min()),hi=float(m.tp.max()),hits=int(((m.tp>=-30)&(m.tp<=120)).sum()))

def quiet(e,g,h):
    """True if fewer than 3 of g's stations show their own energy before h arrives (origin-free)."""
    if e is None: return False
    n=0
    for st in g.sta.unique():
        if st not in e['ms']: continue
        r=np.sqrt(e['ms'][st].astype(float)); t=np.arange(e['t0_bin'],e['t0_bin']+len(r))
        nz=np.nanmedian(r[(t>=g.tp.min()-200)&(t<g.tp.min()-20)]) if ((t>=g.tp.min()-200)&(t<g.tp.min()-20)).any() else np.nan
        if not nz>0: continue
        q=r/nz; on=np.where((t>=h.tp.min()-30)&(t<=h.tp.max()+30)&(q>=3))[0]; end=t[on[0]] if len(on) else g.tp.max()+30
        w=(t>=g.tp.min()-20)&(t<end)
        if w.any() and np.nanmax(q[w])>=3: n+=1
    return n<3

def run(d,k=None,Dm=None,e=None):
    """Groups after the optional merge; returns (all >=3-station groups, the event, n merges)."""
    if not len(d): return [],None,0
    a=assoc(d.copy(),'tp',60); nm=0
    if k:
        cids=sorted(a.cid.unique()); win=lambda c:a[a.cid==c].sort_values('mx',ascending=False).drop_duplicates('sta')
        absorbed=set()
        for c0,c1 in zip(cids[:-1],cids[1:]):
            if c0 in absorbed: continue                      # c0 already took a predecessor: do not move it forward
            g,h=win(c0),win(c1)
            if len(set(g.sta)&set(h.sta))>=k and h.tp.median()-g.tp.median()<=Dm and quiet(e,g,h):
                a.loc[a.cid==c0,'cid']=c1; absorbed.add(c1); nm+=1
    a=a.sort_values('mx',ascending=False).drop_duplicates(['cid','sta'])
    G=[summ(m) for _,m in a.groupby('cid') if m.sta.nunique()>=3]
    best=None
    for g in G:
        if g['hits']>0 and (best is None or (g['hits'],g['n'])>(best['hits'],best['n'])): best=g
    return G,best,nm

def evaluate(k,Dm,idx):
    lab=np.array(['none']*len(D),dtype=object); jb=[]; ctrl=[]; merges=0; nev=0
    for i in idx:
        e=ENV.get(ev[i]['lid']); G,best,nm=run(D[i],k,Dm,e); merges+=nm; nev+=len(G)
        if best: lab[i]=best['label']
        for g in G:
            if g is best: continue
            if best and g['tp_med']<best['tp_med'] and best['tp_med']-g['tp_med']<=100:
                o,m=own_energy(e,g)
                if m>=3: jb.append(o)
            elif -340<=g['tp_med']<-140 and g['hi']+30<=-60:
                o,m=own_energy(e,g)
                if m>=3: ctrl.append(o)
    jb,ctrl=np.array(jb),np.array(ctrl); n=len(idx)
    f=(jb<3).mean() if len(jb) else 0; b=(ctrl<3).mean() if len(ctrl) else 0; g=max(0,(f-b)/(1-b)) if b<1 else 0
    yy=y[idx]; pp=lab[idx]
    f1=np.mean([2*((pp==c)&(yy==c)).sum()/max((pp==c).sum()+(yy==c).sum(),1) for c in CL])
    byc={c:round(float(((pp==c)&(yy==c)).sum()/max((yy==c).sum(),1)),4) for c in CL}
    return dict(k=k or 0,D=Dm or 0,f1=float(f1),recall=byc,ghosts_per100=100*len(jb)*g/n,real_before_per100=100*((jb>=3).sum())/n,
                just_before_per100=100*len(jb)/n,ghost_frac=float(f),bg_no_energy=float(b),groups_per_event=nev/n,merges_per100=100*merges/n),lab

TR=np.where(tr)[0]; TE=np.where(te)[0]
grid=[(None,None)]+[(k,Dm) for k in (1,2) for Dm in (30,45,60,90)]
rows=[]; labs={}
for k,Dm in grid:
    for nm,idx in (('train',TR),('test',TE)):
        r,lab=evaluate(k,Dm,idx); r['period']=nm; rows.append(r); labs[(k or 0,Dm or 0,nm)]=lab
        print(f"{nm:5s} k={r['k']} D={r['D']:>2}  F1 {r['f1']:.4f}  ghosts/100 {r['ghosts_per100']:.2f}  real-before/100 {r['real_before_per100']:.2f}"
              f"  merges/100 {r['merges_per100']:.1f}  groups/ev {r['groups_per_event']:.2f}",flush=True)
M=pd.DataFrame(rows); M.to_csv('data/label_rules/phase3/merge_energy_results.csv',index=False)
# choose on train: biggest ghost cut among rules that keep >= 90% of the real-before groups and lose <= 0.002 F1
t=M[M.period=='train'].set_index(['k','D']); r0=t.loc[(0,0),'real_before_per100']; f0=t.loc[(0,0),'f1']
ok=t[(t.index.get_level_values(0)>0)&(t.real_before_per100>=0.9*r0)&(t.f1>=f0-0.002)]
pick=(ok if len(ok) else t[t.index.get_level_values(0)>0]).ghosts_per100.idxmin(); print('chosen on train:',pick,flush=True)
base,new=labs[(0,0,'test')],labs[(pick[0],pick[1],'test')]
def f1(pp,yy): return np.mean([2*((pp==c)&(yy==c)).sum()/max((pp==c).sum()+(yy==c).sum(),1) for c in CL])
dd=[]
for _ in range(1000):
    i=rng.choice(TE,len(TE)); dd.append(f1(new[i],y[i])-f1(base[i],y[i]))
ci=[float(np.percentile(dd,2.5)),float(np.percentile(dd,97.5))]; print('test dF1 (chosen merge - no merge) CI',np.round(ci,4))
print(pd.crosstab(y[TE],new[TE],rownames=['pnsn'],colnames=['merge']))
te_=M[M.period=='test'].set_index(['k','D'])
json.dump(dict(pick=list(map(int,pick)),dF1_ci=ci,test=te_.reset_index().to_dict('records'),
               train=t.reset_index().to_dict('records')),open('data/label_rules/phase3/merge_energy_summary.json','w'),indent=1,default=float)
