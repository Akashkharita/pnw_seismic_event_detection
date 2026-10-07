# Step 1: origin-blind association. Simulate production association (gen_com_events_v3: anchor on earliest detection,
# window [anchor-20, anchor+W], one detection per station = strongest, >=3 stations) on the full 700 s re-run window,
# keyed on detection START (production) or detection PEAK. The PNSN origin is used only to pick which cluster is
# "the" event for scoring: the >=3-station cluster with the most members peaking in [t0-30, t0+120].
# Label = sum_prob over the cluster; optional SNR weight. Choose W on 2010-17, report 2018-22. amploc env.
src=open('data/label_rules/phase2_analyze.py').read()
exec(src[:src.index("BASE=dict(")])          # loads ev, E, y, tr/te, smooth, detect, metrics
def dets(e):
    out=[]
    for r in e['recs']:
        t=r['t']
        for c in CL:
            for st,en,mx,mi in detect(r[c+'_s'],.15,.15,.5):
                out.append((r['sta'],c,t[st],t[mi],mx,r['snr']))
    return pd.DataFrame(out,columns=['sta','cls','ts','tp','mx','snr'])
D=[dets(e) for e in ev]

def assoc(d,key,W,gap=20):
    d=d.sort_values(key).reset_index(drop=True); k=d[key].values; lab=np.full(len(d),-1); cid=0; i=0
    while i<len(d):
        lo,hi=k[i]-gap,k[i]+W+gap; j0,j1=np.searchsorted(k,lo),np.searchsorted(k,hi,side='right')
        lab[j0:j1]=np.where(lab[j0:j1]==-1,cid,lab[j0:j1]); cid+=1; i=j1
    d['cid']=lab; return d

def label(d,key,W,snr_w=None):
    if not len(d): return 'none',0.,0
    a=assoc(d,key,W); a=a.sort_values('mx',ascending=False).drop_duplicates(['cid','sta'])
    n=a.groupby('cid').sta.nunique(); ok=n[n>=3].index
    if not len(ok): return 'none',0.,0
    hit=a[a.cid.isin(ok)&(a.tp>=-30)&(a.tp<=120)].groupby('cid').size()
    if not len(hit): return 'none',0.,0
    c=hit.reindex(ok).fillna(0); best=c[c==c.max()].index; best=n.loc[best].idxmax()
    m=a[a.cid==best]; w=np.ones(len(m))
    if snr_w: s=m.snr.fillna(10**0.5*0+3).values; w=np.clip(np.log10(np.maximum(s,1))/np.log10(snr_w),0,1)
    s=np.array([(m.mx.values*w)[m.cls.values==cc].sum() for cc in CL]); ss=np.sort(s); k=len(m)
    return CL[int(s.argmax())],(ss[-1]-ss[-2])/np.sqrt(k),k

results=[];cache={}
def ev_cfg(name,key,W,snr_w=None):
    out=[label(d,key,W,snr_w) for d in D]
    lab=np.array([o[0] for o in out]); sc=np.array([o[1] for o in out]); n=np.array([o[2] for o in out]); cache[name]=lab
    for p,m in [('train',tr),('test',te)]: results.append(dict(name=name,period=p,**metrics(m,lab,sc,n)))
    r=metrics(te,lab,sc,n); print(f"{name:26s}",{k:round(v,3) for k,v in r.items() if k in('macro_f1','acc','px>su','eq>su','su>px','cover3')},flush=True)

for W in [60,90,120]:
    ev_cfg(f'start W{W}','ts',W); ev_cfg(f'peak W{W}','tp',W)
R=pd.DataFrame(results); trn=R[R.period=='train'].set_index('name').macro_f1
bs=trn.filter(like='start').idxmax(); bp=trn.filter(like='peak').idxmax(); print('chosen on train:',bs,bp)
Wp=int(bp.split('W')[1]); ev_cfg(f'peak W{Wp} +snr_w10','tp',Wp,10)
Ws=int(bs.split('W')[1]); ev_cfg(f'start W{Ws} +snr_w10','ts',Ws,10)
base=cache['start W120']; idx=np.where(te)[0]
for nm in [bp,f'peak W{Wp} +snr_w10',f'start W{Ws} +snr_w10']:
    lab=cache[nm]; d=[]
    for _ in range(500):
        i=rng.choice(idx,len(idx)); yy=y[i]
        f=lambda pp: np.mean([2*((pp==c)&(yy==c)).sum()/max((pp==c).sum()+(yy==c).sum(),1) for c in CL]); d.append(f(lab[i])-f(base[i]))
    print(f'{nm:26s} vs production(start W120): dF1 CI [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]')
for nm in ['start W120',f'peak W{Wp} +snr_w10']: print(nm); print(pd.crosstab(y[te],cache[nm][te],rownames=['pnsn'],colnames=['model']))
R=pd.DataFrame(results); R.to_csv('data/label_rules/phase2/results_assoc_blind.csv',index=False)
