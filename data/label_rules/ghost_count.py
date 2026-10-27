# Ghost groups: does an association make extra >=3-station "events" next to a real PNSN event?
# On blast uw 30148 the peak-key W60 association split one blast into a fake su group (Group A) plus the real px group
# (dashboard/association #ghost). Here, over all Phase 2 events (curves on [-350, +250] s), count extra event groups
# around the PNSN origin and compare with the background rate far before it, for production (start W120) and the new
# association (peak W60). The PNSN origin is used only for scoring, as in phase2_assoc_blind.py.
#   near zone   : median winner peak in [-100, +200] s  (300 s), excluding "the" event
#   control zone: median winner peak in [-340, -140) s  (200 s), same stations and same day; scaled x1.5
# The near-vs-control rate comparison is confounded (the event's own window shadows the time around it, and groups are
# frequent everywhere, ~1 per 300 s), so the main test is physical, on groups just before the event
# (median peak within 100 s before the event's):
#   own-energy stations = stations of the group whose 1 s envelope reaches >=3x pre-event noise (median RMS in
#   [-400, -150)) in [group lo - 20, onset), onset = first time >= -10 s that station reaches 3x (the event's arrival);
#   no onset -> [group lo - 20, group hi + 30]. A group with <3 own-energy stations is "ghost-like": the ground only
#   moved when the event itself arrived. Chance rate: the same 3x test on random 50 s windows in [-330, -180).
# amploc env. Outputs: phase3/ghost_groups.csv, phase3/ghost_summary.json
import json, glob, pickle
src=open('data/label_rules/phase2_assoc_blind.py').read()
exec(src[:src.index("results=[];cache={}")])          # ev, E, y, tr/te, D, assoc
ENV={}
for f in glob.glob('data/label_rules/phase3/env/*.pkl'):
    e=pickle.load(open(f,'rb')); ENV[e['lid']]=e

def groups(d,key,W):
    """All >=3-station groups after one-vote-per-station, plus which one is 'the' event (phase2 rule)."""
    if not len(d): return [],None
    a=assoc(d.copy(),key,W).sort_values('mx',ascending=False).drop_duplicates(['cid','sta'])
    G=[]
    for cid,m in a.groupby('cid'):
        if m.sta.nunique()<3: continue
        s=np.array([m.mx.values[m.cls.values==c].sum() for c in CL])
        G.append(dict(cid=cid,n=len(m),label=CL[int(s.argmax())],tp_med=float(m.tp.median()),
                      lo=float(m[key].min()),hi=float(m[key].max()),hits=int(((m.tp>=-30)&(m.tp<=120)).sum()),stas=list(m.sta)))
    best=None
    for g in G:
        if g['hits']>0 and (best is None or (g['hits'],g['n'])>(best['hits'],best['n'])): best=g
    return G,best

def ratio(e,s):
    r=np.sqrt(e['ms'][s].astype(float)); t=np.arange(e['t0_bin'],e['t0_bin']+len(r)); n=np.nanmedian(r[(t>=-400)&(t<-150)])
    return (t,r/n) if n>0 else (t,None)
def own_energy(e,g):
    if e is None: return np.nan,np.nan
    k=m=0
    for s in g['stas']:
        if s not in e['ms']: continue
        t,q=ratio(e,s)
        if q is None: continue
        on=np.where((t>=-10)&(t<=150)&(q>=3))[0]; end=t[on[0]] if len(on) else g['hi']+30
        w=(t>=g['lo']-20)&(t<end)
        if not w.any() or np.isnan(q[w]).all(): continue
        m+=1; k+=int(np.nanmax(q[w])>=3)
    return k,m

rows=[]
for i,d in enumerate(D):
    e=ENV.get(ev[i]['lid'])
    for mode,(key,W) in {'start W120':('ts',120),'peak W60':('tp',60)}.items():
        G,best=groups(d,key,W)
        if best: best['stas_set']=set(best['stas'])
        for g in G:
            zone='near' if -100<=g['tp_med']<=200 else 'control' if -340<=g['tp_med']<-140 else 'other'
            side='' if g is best else ('before' if best and g['tp_med']<best['tp_med'] else 'after')
            just=bool(best) and g is not best and side=='before' and best['tp_med']-g['tp_med']<=100
            k,m=own_energy(e,g) if just else (np.nan,np.nan)
            rows.append(dict(lid=ev[i]['lid'],pnsn=y[i],year=E.t.iloc[i].year,mode=mode,is_event=g is best,zone=zone,side=side,
                             n=g['n'],label=g['label'],tp_med=g['tp_med'],lo=g['lo'],best_label=best['label'] if best else 'none',
                             just_before=just,own=k,own_tested=m,shared=len(set(g['stas'])&best['stas_set']) if best else 0,
                             best_tp=best['tp_med'] if best else np.nan,has_env=e is not None))
R=pd.DataFrame(rows); R.to_csv('data/label_rules/phase3/ghost_groups.csv',index=False)
N=len(D); print('events',N,'with envelopes',sum(ev[i]['lid'] in ENV for i in range(N)))

S={}
for mode in ['start W120','peak W60']:
    m=R[R['mode']==mode]; x=m[~m.is_event]
    near=x[x.zone=='near']; ctrl=x[x.zone=='control']
    exp_=len(ctrl)*1.5
    out=dict(n_events=N,near=len(near),control=len(ctrl),expected_near=exp_,excess=len(near)-exp_,
             near_per100=100*len(near)/N,expected_per100=100*exp_/N,excess_per100=100*(len(near)-exp_)/N,
             before=int((near.side=='before').sum()),after=int((near.side=='after').sum()),
             near_label=near.label.value_counts().to_dict())
    jb=x[x.just_before&(x.own_tested>=3)]; gl=jb[jb.own<3]
    out.update(just_before=int(x.just_before.sum()),just_before_tested=len(jb),ghost_like=len(gl),real_like=int((jb.own>=3).sum()),
               ghost_per100=100*len(gl)/N,ghost_label=gl.label.value_counts().to_dict(),
               ghost_by_class={c:round(100*(gl.pnsn==c).sum()/(y==c).sum(),2) for c in CL},
               just_before_by_class={c:round(100*((x.just_before)&(x.pnsn==c)).sum()/(y==c).sum(),2) for c in CL},
               ghost_shared_med=float(gl.shared.median()) if len(gl) else None, ghost_n_med=float(gl.n.median()) if len(gl) else None)
    b=jb
    # per PNSN class: fraction of events with >=1 extra near group
    per={}
    for c in CL:
        lids=set(E.lid[y==c]); has=set(near.lid)
        per[c]=dict(n=len(lids),frac_with_extra=round(len(lids&has)/len(lids),4),
                    extra_per100=round(100*(near.pnsn==c).sum()/len(lids),2),
                    expected_per100=round(100*1.5*(ctrl.pnsn==c).sum()/len(lids),2))
    out['by_class']=per
    # time before/after "the" event, for the histogram
    bm=m[m.is_event].set_index('lid').tp_med
    out['dt_hist']=np.histogram((near.tp_med-near.lid.map(bm)).dropna(),bins=np.arange(-300,301,20))[0].tolist()
    S[mode]=out
    print(f"\n== {mode} ==")
    print(f"extra near groups: {len(near)} ({out['near_per100']:.1f} per 100 events); background expectation {exp_:.0f} "
          f"({out['expected_per100']:.1f}); excess {out['excess']:.0f} ({out['excess_per100']:.1f} per 100)")
    print('  before/after the event:',out['before'],out['after'],' labels:',out['near_label'])
    print(f"  just-before groups: {out['just_before']} ({100*out['just_before']/N:.1f}/100 ev); testable {len(jb)}: ghost-like {len(gl)} "
          f"({out['ghost_per100']:.1f}/100 ev), real-like {out['real_like']}; ghost labels {out['ghost_label']}; by PNSN class /100: {out['ghost_by_class']}")
    print(f"  ghost-like: median stations {out['ghost_n_med']}, median shared with event {out['ghost_shared_med']}")
    for c,v in per.items(): print('  ',c,v)
S['dt_bins']=list(range(-300,301,20))
# chance: how often a quiet 50 s window reaches 3x at one station
hit=tot=0
for e in ENV.values():
    for s_,ms in e['ms'].items():
        t,q=ratio(e,s_)
        if q is None: continue
        for a in (-330,-280,-230):
            w=(t>=a)&(t<a+50)
            if np.isnan(q[w]).all(): continue
            tot+=1; hit+=int(np.nanmax(q[w])>=3)
S['chance_station']=hit/tot; print('chance: a quiet 50 s window reaches 3x at one station',round(hit/tot,3),'of',tot)
json.dump(S,open('data/label_rules/phase3/ghost_summary.json','w'),indent=1)

# Calibration: the same own-energy test on background groups far before the event (control zone, no event arrival
# inside their window). If those also often lack energy, "ghost-like" partly means "too weak for the 3x envelope test".
C=[]
for i,d in enumerate(D):
    e=ENV.get(ev[i]['lid'])
    for mode,(key,W) in {'start W120':('ts',120),'peak W60':('tp',60)}.items():
        G,best=groups(d,key,W)
        for g in G:
            if g is best or not (-340<=g['tp_med']<-140) or g['hi']+30>-60: continue   # window must end well before the origin
            k,m=own_energy(e,g)
            if m>=3: C.append(dict(mode=mode,own=k,n=g['n'],label=g['label']))
C=pd.DataFrame(C)
for mode,m in C.groupby('mode'):
    f=float((m.own<3).mean()); S[mode]['control_tested']=len(m); S[mode]['control_no_energy']=f
    print(f'{mode}: control groups tested {len(m)}, without own energy (<3 stations at 3x) {f:.3f}')
json.dump(S,open('data/label_rules/phase3/ghost_summary.json','w'),indent=1)

# Dashboard export: background-corrected ghost estimate g=(f-b)/(1-b) per method and PNSN class, plus the time profile
# of all extra groups relative to the event (per 100 events per 20 s bin).
NC={c:int((y==c).sum()) for c in CL}
for mode in ['start W120','peak W60']:
    s=S[mode]; b=s['control_no_energy']; x=R[(R['mode']==mode)&R.just_before&(R.own_tested>=3)]
    def est(xx,n):
        if not len(xx): return 0.0
        f=float((xx.own<3).mean()); return round(100*len(xx)*max(0.0,(f-b)/(1-b))/n,2)
    s['est_per100']=est(x,N); s['est_by_class']={c:est(x[x.pnsn==c],NC[c]) for c in CL}
    s['just_before_per100']=round(100*len(x)/N,2); s['ghost_like_frac']=round(float((x.own<3).mean()),4)
    m=R[R['mode']==mode]; bt=m[m.is_event].set_index('lid').tp_med; nb=m[~m.is_event]
    dt=(nb.tp_med-nb.lid.map(bt)).dropna()
    s['dt_all_per100']=[round(100*v/N,2) for v in np.histogram(dt,bins=np.arange(-300,301,20))[0]]
S['n_by_class']=NC
json.dump(S,open('data/label_rules/phase3/ghost_summary.json','w'),indent=1)
print({m:(S[m]['est_per100'],S[m]['est_by_class']) for m in ['start W120','peak W60']})
