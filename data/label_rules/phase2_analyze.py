# Phase 2 analysis: test detection thresholds, SNR filtering, adaptive (background-relative) thresholds,
# peak-time association, splitting long detections and window-max labelling on re-run QuakeXNet curves.
# Every variant ends in the same place: per-station, per-class value -> sum_prob label + score = gap/sqrt(n).
# Hyper-parameters are chosen on 2010-2017 and reported on 2018-2022. Run with the amploc env.
import glob, pickle, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
CL=['eq','px','su']; rng=np.random.default_rng(0)
ev=[pickle.load(open(f,'rb')) for f in sorted(glob.glob('data/label_rules/phase2/ev/*.pkl'))]
ev=[e for e in ev if e['recs']]
E=pd.DataFrame([dict(lid=e['lid'],etype=e['etype'],t=pd.Timestamp(e['t'])) for e in ev])
tr=(E.t.dt.year<=2017).values; te=~tr
print('events',len(E),E.etype.value_counts().to_dict(),'train',tr.sum(),'test',te.sum())

def smooth(x,w=5):
    p=w//2; return np.convolve(np.pad(x,(p,p),mode='edge'),np.ones(w)/w,mode='valid')
for e in ev:
    for r in e['recs']:
        for c in CL: r[c+'_s']=smooth(r[c].astype(float))
        r['bg']={c:float(np.median(r[c+'_s'][(r['t']>=-350)&(r['t']<=-100)])) if ((r['t']>=-350)&(r['t']<=-100)).any() else 0.0 for c in CL}

def detect(s,enter,exit_,peak,split=None):
    """Same logic as src/detect.py; optional split of a detection when it dips `split` below its running peak and recovers."""
    out=[];inside=False
    for i,v in enumerate(s):
        if not inside and v>=enter: st,mx,mi,inside=i,v,i,True
        elif inside:
            if v>mx: mx,mi=v,i
            if v<exit_ or (split and mx-v>=split and i+1<len(s) and s[i+1]>v):
                if mx>=peak: out.append((st,i,mx,mi))
                inside=False
                if v>=enter and v>=exit_: st,mx,mi,inside=i,v,i,True
    if inside and mx>=peak: out.append((st,len(s)-1,mx,mi))
    return out

def values(e,cfg):
    """per station dict {class: value} for one event under config cfg."""
    per={}
    for r in e['recs']:
        if cfg.get('snr_min') and not (r['snr']>=cfg['snr_min']): continue
        t=r['t']; d={}
        if cfg['mode']=='winmax':
            m=(t>=cfg['lo'])&(t<=cfg['hi'])
            if not m.any(): continue
            for c in CL:
                v=r[c+'_s'][m].max()-(r['bg'][c] if cfg.get('excess') else 0)
                if v>=cfg['peak']: d[c]=v
        else:
            for c in CL:
                s=r[c+'_s']; en=r['bg'][c]+cfg['adapt'] if cfg.get('adapt') is not None else cfg['enter']
                pk=max(cfg['peak'],en)
                for st,en_i,mx,mi in detect(s,en,en,pk,cfg.get('split')):
                    tt=t[mi] if cfg['assoc']=='peak' else t[st]
                    dur=t[en_i]-t[st]
                    if cfg['lo']<=tt<=cfg['hi'] and dur<=cfg.get('maxdur',400): d[c]=max(d.get(c,0),mx)
        if d:
            w=1.0
            if cfg.get('snr_w'): w=float(np.clip(np.log10(max(r['snr'],1))/np.log10(cfg['snr_w']),0,1)) if r['snr']==r['snr'] else 0.5
            per[r['sta']]={c:v*w for c,v in d.items()}
    return per

def run(cfg):
    lab=[];score=[];n=[]
    for e in ev:
        per=values(e,cfg); s=np.zeros(3)
        for v in per.values(): s+=[v.get(c,0) for c in CL]
        k=len(per); ss=np.sort(s)
        lab.append(CL[int(s.argmax())] if k else 'none'); n.append(k); score.append((ss[-1]-ss[-2])/np.sqrt(k) if k else 0)
    return np.array(lab),np.array(score),np.array(n)

y=E.etype.values
def metrics(m,lab,score,n):
    yy,pp=y[m],lab[m]; r={}
    for c in CL:
        tp=((pp==c)&(yy==c)).sum(); pr=tp/max((pp==c).sum(),1); rc=tp/max((yy==c).sum(),1); r[c+'_f1']=2*pr*rc/max(pr+rc,1e-9)
    r['macro_f1']=np.mean([r[c+'_f1'] for c in CL]); r['acc']=(pp==yy).mean(); r['cover3']=(n[m]>=3).mean()
    for a,b in [('su','px'),('px','su'),('eq','su'),('eq','px'),('su','eq')]: r[f'{a}>{b}']=((yy==a)&(pp==b)).sum()/max((yy==a).sum(),1)
    err=pp!=yy; r['auroc']=roc_auc_score(err,-score[m]) if 0<err.sum()<len(err) else np.nan
    return r

BASE=dict(mode='det',enter=.15,peak=.5,assoc='start',lo=-65,hi=15)
results=[]; cache={}
def evaluate(name,family,cfg):
    lab,score,n=run(cfg); cache[name]=(lab,score,n)
    for period,m in [('train',tr),('test',te)]:
        results.append(dict(name=name,family=family,period=period,cfg=json.dumps(cfg),**metrics(m,lab,score,n)))
    print(name,{k:round(v,3) for k,v in metrics(te,lab,score,n).items() if k in('macro_f1','acc','su>px','px>su','eq>su','cover3','auroc')},flush=True)

evaluate('baseline','baseline',BASE)
# station-level accuracy vs SNR (baseline detections): what does a single station get right?
srows=[]
for e in ev:
    for r in e['recs']:
        d=values(dict(recs=[r]),BASE)
        if d:
            v=list(d.values())[0]; srows.append(dict(etype=e['etype'],sta=r['sta'],snr=r['snr'],top=max(v,key=v.get),
                                                    bg_su=r['bg']['su'],bg_px=r['bg']['px'],bg_eq=r['bg']['eq']))
SR=pd.DataFrame(srows); SR['ok']=SR.top==SR.etype
SR['snr_bin']=pd.cut(SR.snr,[0,1.5,2,3,5,10,20,50,1e9])
print(SR.groupby('snr_bin',observed=True).agg(n=('ok','size'),acc=('ok','mean')).round(3))
SR.to_pickle('data/label_rules/phase2/station_level.pkl')

for s in [1.5,2,3,5,10]: evaluate(f'snr>={s}','snr_filter',dict(BASE,snr_min=s))
for s in [5,10,30]: evaluate(f'snr_weight@{s}','snr_weight',dict(BASE,snr_w=s))
for en in [.15,.25,.35,.5]:
    for pk in [.5,.6,.7,.8]:
        if pk>=en: evaluate(f'thr enter{en}/peak{pk}','thresholds',dict(BASE,enter=en,peak=pk))
for a in [.1,.2,.3,.4]:
    for pk in [.5,.6]: evaluate(f'adaptive bg+{a}/peak{pk}','adaptive',dict(BASE,adapt=a,peak=pk))
for lo,hi in [(-40,40),(-40,80),(-60,60),(-20,60)]: evaluate(f'peak-time [{lo},{hi}]','peak_assoc',dict(BASE,assoc='peak',lo=lo,hi=hi))
for sp in [.15,.25,.35]: evaluate(f'split dip{sp}','split',dict(BASE,split=sp))
for lo,hi in [(-60,40),(-60,60),(-40,80)]:
    for pk in [.5,.6]:
        evaluate(f'winmax [{lo},{hi}] peak{pk}','winmax',dict(mode='winmax',lo=lo,hi=hi,peak=pk))
        evaluate(f'winmax-excess [{lo},{hi}] min{pk-0.2:.1f}','winmax',dict(mode='winmax',lo=lo,hi=hi,peak=pk-0.2,excess=True))
R=pd.DataFrame(results); R.to_csv('data/label_rules/phase2/results_single.csv',index=False)

# best of each family on TRAIN, then report its TEST score with a bootstrap CI against the baseline
best=R[R.period=='train'].sort_values('macro_f1',ascending=False).groupby('family').head(1)
b0=cache['baseline'][0]; idx=np.where(te)[0]; rows=[]
for nm in best.name:
    lab=cache[nm][0]; d=[]
    for _ in range(300):
        i=rng.choice(idx,len(idx)); yy=y[i]
        def f(pp): return np.mean([2*((pp==c)&(yy==c)).sum()/max((pp==c).sum()+(yy==c).sum(),1) for c in CL])
        d.append(f(lab[i])-f(b0[i]))
    t=R[(R.name==nm)&(R.period=='test')].iloc[0].to_dict(); t['dF1_lo'],t['dF1_hi']=np.percentile(d,[2.5,97.5]); rows.append(t)
B=pd.DataFrame(rows); pd.set_option('display.width',250)
print(B[['family','name','macro_f1','acc','su>px','px>su','eq>su','cover3','auroc','dF1_lo','dF1_hi']].round(4).to_string())
B.to_csv('data/label_rules/phase2/results_best.csv',index=False)
pickle.dump({k:v for k,v in cache.items() if k in set(best.name)|{'baseline'}},open('data/label_rules/phase2/best_labels.pkl','wb'))
E.to_pickle('data/label_rules/phase2/events.pkl')
