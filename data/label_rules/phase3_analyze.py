# Phase 3: origin-blind SNR. Repeat the Phase 2 origin-blind association (peak key, W60) but measure each detection's
# SNR from its own timing instead of from windows around the PNSN origin:
#   signal = max 5 s RMS in [tp+s0, tp+s1], noise = median 5 s RMS in [ts+n0, ts+n1]   (ts/tp = detection start/peak)
# from the 1 s envelopes in phase3/env. Windows (and an optional low-SNR drop) are chosen on 2010-17 and reported on
# 2018-22, with seen/unseen-in-training splits. amploc env.
import sys, glob, os, pickle
sys.path.insert(0,'data/label_rules'); from phase3_env_utils import snr_win
src=open('data/label_rules/phase2_assoc_blind.py').read()
exec(src[:src.index("results=[];cache={}")])          # ev, E, y, tr/te, D (detections with origin SNR), assoc, metrics

ENV={}
for f in glob.glob('data/label_rules/phase3/env/*.pkl'):
    e=pickle.load(open(f,'rb')); ENV[e['lid']]=e
have=np.array([e['lid'] in ENV for e in ev]); print('events with envelopes',have.sum(),'of',len(ev),flush=True)

SIG={'s[-60,+50]':(-60,50),'s[-50,+50]':(-50,50),'s[-30,+30]':(-30,30)}
NOI={'n[ts-200,ts-20]':(-200,-20),'n[ts-150,ts+20]':(-150,20),'n[ts-250,ts-50]':(-250,-50)}
def add_snr(i):
    d=D[i]; e=ENV.get(ev[i]['lid'])
    for sk,(s0,s1) in SIG.items():
        for nk,(n0,n1) in NOI.items():
            col=f'{sk} {nk}'
            if e is None or not len(d): d[col]=np.nan; continue
            d[col]=[snr_win(e['ms'][r.sta],e['t0_bin'],(r.ts+n0,r.ts+n1),(r.tp+s0,r.tp+s1)) if r.sta in e['ms'] else np.nan for r in d.itertuples()]
for i in range(len(D)): add_snr(i)
COLS=[f'{s} {n}' for s in SIG for n in NOI]

def label2(d,key,W,col=None,snr_w=10,drop=None):
    if not len(d): return 'none',0.,0
    a=assoc(d,key,W)
    if drop and col: a=a[~(a[col]<drop)]                       # NaN SNR is kept
    a=a.sort_values('mx',ascending=False).drop_duplicates(['cid','sta'])
    n=a.groupby('cid').sta.nunique(); ok=n[n>=3].index
    if not len(ok): return 'none',0.,0
    hit=a[a.cid.isin(ok)&(a.tp>=-30)&(a.tp<=120)].groupby('cid').size()
    if not len(hit): return 'none',0.,0
    c=hit.reindex(ok).fillna(0); best=c[c==c.max()].index; best=n.loc[best].idxmax()
    m=a[a.cid==best]; w=np.ones(len(m))
    if col: s=m[col].fillna(3).values; w=np.clip(np.log10(np.maximum(s,1))/np.log10(snr_w),0,1)
    s=np.array([(m.mx.values*w)[m.cls.values==cc].sum() for cc in CL]); ss=np.sort(s); k=len(m)
    return CL[int(s.argmax())],(ss[-1]-ss[-2])/np.sqrt(k),k

SEEN=pd.read_csv('data/label_rules/phase2/training_overlap.csv').set_index('lid').seen
unseen=~E.lid.map(SEEN).fillna(False).astype(bool).values
results=[];cache={}
def run(name,**kw):
    out=[label2(d.copy(),'tp',60,**kw) for d in D]
    lab=np.array([o[0] for o in out]); sc=np.array([o[1] for o in out]); n=np.array([o[2] for o in out]); cache[name]=lab
    for p,m in [('train',tr&have),('test',te&have),('test unseen',te&have&unseen)]:
        results.append(dict(name=name,period=p,**metrics(m,lab,sc,n)))
    r=metrics(te&have,lab,sc,n); print(f"{name:42s}",{k:round(v,3) for k,v in r.items() if k in('macro_f1','acc','px>su','eq>su','su>px')},flush=True)

run('peak W60 (no SNR)')
run('peak W60 + origin SNR',col='snr')
for c in COLS: run(f'peak W60 + {c}',col=c)
R=pd.DataFrame(results); trn=R[R.period=='train'].set_index('name').macro_f1
bestc=trn.filter(like='peak W60 + s[').idxmax().replace('peak W60 + ',''); print('chosen on train:',bestc,flush=True)
for thr in [1.5,2.0]: run(f'peak W60 + {bestc} drop<{thr}',col=bestc,drop=thr)
R=pd.DataFrame(results); trn=R[R.period=='train'].set_index('name').macro_f1
final=trn.filter(like=bestc).idxmax(); print('final config (train):',final,flush=True)

# production baseline on the same events, and bootstrap CIs on test
def prod(d):
    o=label(d,'ts',120); return o[0]
base=np.array([prod(d) for d in D]); idx=np.where(te&have)[0]
def f1(pp,yy): return np.mean([2*((pp==c)&(yy==c)).sum()/max((pp==c).sum()+(yy==c).sum(),1) for c in CL])
print('production (start W120) test F1',round(f1(base[idx],y[idx]),3),' unseen',round(f1(base[te&have&unseen],y[te&have&unseen]),3))
for nm in ['peak W60 (no SNR)','peak W60 + origin SNR',final]:
    lab=cache[nm]; d1=[];d2=[]
    for _ in range(1000):
        i=rng.choice(idx,len(idx)); d1.append(f1(lab[i],y[i])-f1(base[i],y[i]))
        if nm!=final: d2.append(f1(cache[final][i],y[i])-f1(lab[i],y[i]))
    msg=f'{nm:42s} vs production: dF1 CI [{np.percentile(d1,2.5):+.4f}, {np.percentile(d1,97.5):+.4f}]'
    if d2: msg+=f' | final minus this: [{np.percentile(d2,2.5):+.4f}, {np.percentile(d2,97.5):+.4f}]'
    print(msg)
for nm in ['peak W60 + origin SNR',final]: print(nm); print(pd.crosstab(y[te&have],cache[nm][te&have],rownames=['pnsn'],colnames=['model']))
# how similar are the two SNRs?
allD=pd.concat([d.assign(i=i) for i,d in enumerate(D) if len(d) and have[i]])
ok=allD[['snr',bestc]].dropna(); ok=ok[(ok.snr>0)&(ok[bestc]>0)]
print('log10 SNR corr (origin vs detection):',round(np.corrcoef(np.log10(ok.snr),np.log10(ok[bestc]))[0,1],3),'n',len(ok),
      '| NaN detection SNR share',round(allD[bestc].isna().mean(),3))
R.to_csv('data/label_rules/phase3/results.csv',index=False)
