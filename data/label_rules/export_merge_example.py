# Export for the "Fix 1: station-overlap merge" dashboard section (dashboard/association): the overlap-only merge
# (merge_rule.py) and the merge + energy check (merge_energy.py) replayed on blast uw 30148 for every (k, D) of the
# grid, the per-station energy check of its pre-blast group, and the catalog summaries of both scripts.
# amploc env, run from the repo root. Output: data/label_rules/merge_example.json
src=open('data/label_rules/merge_energy.py').read()
exec(src[:src.index("def evaluate")])                   # ev, D, ENV, assoc, run, quiet (merge_energy.py)
LID=30148
i=[j for j,x in enumerate(ev) if x['lid']==LID][0]; e=ENV.get(LID); d=D[i]
a=assoc(d.copy(),'tp',60); win=lambda c:a[a.cid==c].sort_values('mx',ascending=False).drop_duplicates('sta')
cids=sorted(a.cid.unique())
w8=lambda s:float(np.clip(np.log10(max(s if s==s else 3,1)),0,1))
grp=lambda m:dict(stas=sorted(m.sta),med=float(m.tp.median()),
                  votes=[dict(sta=r.sta,cls=r.cls,tp=round(float(r.tp)),mx=round(float(r.mx),3),w=round(w8(r.dsnr),3)) for r in m.itertuples()])
pairs=[dict(g=int(c0),h=int(c1),share=sorted(set(win(c0).sta)&set(win(c1).sta)),dmed=float(win(c1).tp.median()-win(c0).tp.median()),
            quiet=bool(quiet(e,win(c0),win(c1)))) for c0,c1 in zip(cids[:-1],cids[1:])]
q0=quiet; out={}
for k in (1,2,3):
    for Dm in (30,45,60,90):
        for nm in ('overlap','energy'):
            if nm=='overlap': quiet=lambda *_:True
            G,b,n=run(d,k,Dm,e); quiet=q0
            out[f'{nm}_{k}_{Dm}']=dict(merges=n,events=[dict(label=g['label'],n=g['n'],med=g['tp_med']) for g in G],best=b and b['label'])
# the merged group of the auto-picked overlap rule (k=2, D=90), one vote per station
m=a.copy(); m.loc[m.cid==1,'cid']=2; m=m[m.cid==2].sort_values('mx',ascending=False).drop_duplicates('sta')
# per-station energy check of group 1 against group 2 (same arithmetic as quiet())
g,h=win(1),win(2); en=[]
for st in g.sta.unique():
    r=np.sqrt(e['ms'][st].astype(float)); t=np.arange(e['t0_bin'],e['t0_bin']+len(r))
    nz=np.nanmedian(r[(t>=g.tp.min()-200)&(t<g.tp.min()-20)]); q=r/nz
    on=np.where((t>=h.tp.min()-30)&(t<=h.tp.max()+30)&(q>=3))[0]; end=t[on[0]] if len(on) else g.tp.max()+30
    w=(t>=g.tp.min()-20)&(t<end); j=int(np.nanargmax(np.where(w,q,-1)))
    en.append(dict(sta=st,lo=float(g.tp.min()-20),end=float(end),onset_found=bool(len(on)),q=round(float(q[j]),1),at=float(t[j])))
keep=['k','D','f1','ghosts_per100','real_before_per100','merges_per100','groups_per_event']
summ=lambda f:{p:[{c:r[c] for c in keep} for r in json.load(open(f))[p]] for p in ('test','train')}|{x:json.load(open(f))[x] for x in ('pick','dF1_ci')}
json.dump(dict(lid=LID,groups={int(c):grp(win(c)) for c in cids},pairs=pairs,runs=out,merged=grp(m),energy=en,
               overlap=summ('data/label_rules/phase3/merge_summary.json'),withenergy=summ('data/label_rules/phase3/merge_energy_summary.json')),
          open('data/label_rules/merge_example.json','w'),default=float)
print(json.dumps(pairs)); print({k:(v['merges'],v['best'],[x['label'] for x in v['events']]) for k,v in out.items()})
