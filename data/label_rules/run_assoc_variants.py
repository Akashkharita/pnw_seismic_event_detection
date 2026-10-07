# Phase 1: does the association rule lose the right class at noisy stations (the FMW case)?
# Uses the existing raw per-station detections only. For each PNSN-labelled event (origin t0), a detection joins
# the event under one of these rules, and the event label is sum_prob over per-station per-class max probability.
#   start      : starts in [t0-65, t0+15] and lasts <= 400 s           (the rule behind all earlier results)
#   start_any  : starts in [t0-65, t0+15], any duration
#   overlap    : interval overlaps [t0-65, t0+15], lasts <= 400 s
#   overlap_1h : overlaps, lasts <= 3600 s
#   overlap_any: overlaps, any duration
#   overlap_mean: overlap_any, but detections longer than 400 s contribute their mean_prob, not max_prob
#                 (a long run's max may come from a different event)
# Same event set for every rule (>= 3 stations under `start`), split 2010-18 / 2019-26.
import numpy as np, pandas as pd, json, sys
sys.path.insert(0,'data/label_rules'); from rules import CL
from sklearn.metrics import roc_auc_score
L=pd.read_pickle('data/label_rules/pnsn_labels.pkl')
keep=((L.etype=='eq')&(L.dist<=75))|((L.etype=='px')&L.dist.between(10,100))|((L.etype=='su')&(L.dist<=20))
L=L[keep].reset_index(drop=True)
LO,HI=-65,15
rows=[]; dur_stats=[]
for y in range(2010,2027):
    R=pd.read_pickle(f'data/label_rules/raw_{y}.pkl'); R=R[R['class'].astype(str).isin(CL)]
    R['station']=R.station.astype(str); R['class']=R['class'].astype(str)
    R['s']=R.start_time.values.astype('int64')/1e9; R['e']=R.end_time.values.astype('int64')/1e9; R['dur']=R.e-R.s
    Ly=L[L.t.dt.year==y]; t0=Ly.t.values.astype('int64')/1e9; lids=Ly.lid.values
    for (sta,cls),G in R.groupby(['station','class'],sort=False):
        G=G.sort_values('s'); s=G.s.values; e=G.e.values
        a=np.searchsorted(s,t0+LO); b=np.searchsorted(s,t0+HI,side='right')
        for k in np.where(b>a)[0]:                              # starts inside the window
            for j in range(a[k],b[k]): rows.append((lids[k],sta,cls,j,True,G.index[j]))
        p=a-1; ok=(p>=0)                                         # one earlier detection that may still be running
        ok[ok]=e[p[ok]]>=t0[ok]+LO
        for k in np.where(ok)[0]: rows.append((lids[k],sta,cls,p[k],False,G.index[p[k]]))
    D=pd.DataFrame(rows[-0:] if False else rows,columns=['lid','station','class','j','starts_in','ridx'])
    print(y,len(rows),flush=True)
    # attach detection values for this year's rows
    sub=D[D.lid.isin(lids)]
    v=R.loc[sub.ridx,['max_prob','mean_prob','dur','s']].reset_index(drop=True)
    sub=pd.concat([sub.reset_index(drop=True),v],axis=1); sub['t0']=sub.lid.map(dict(zip(lids,t0)))
    dur_stats.append(sub); rows=[]
A=pd.concat(dur_stats,ignore_index=True); A['dt_start']=A.s-A.t0
A.to_pickle('data/label_rules/assoc_candidates.pkl')
print('candidate detections',len(A)); print(A.groupby('starts_in').dur.describe(percentiles=[.5,.9,.99]).round(0))

RULES={'start':lambda d:d.starts_in&(d.dur<=400),'start_any':lambda d:d.starts_in,
       'overlap':lambda d:d.dur<=400,'overlap_1h':lambda d:d.dur<=3600,'overlap_any':lambda d:d.dur>0,'overlap_mean':lambda d:d.dur>0}
base=A[RULES['start'](A)].groupby('lid').station.nunique(); ev=base[base>=3].index
K=L[L.lid.isin(ev)].set_index('lid'); y=K.etype; tr=(K.t.dt.year<=2018).values; te=~tr
def label(sub,valcol):
    P=sub.groupby(['lid','station','class'])[valcol].max().unstack('class').reindex(columns=CL).fillna(0)
    n=P.groupby(level=0).size(); S=P.groupby(level=0).sum().reindex(K.index).fillna(0); nn=n.reindex(K.index).fillna(0)
    top=P.values.argmax(1); V=pd.DataFrame(np.eye(3)[top]*(P.values.max(1,keepdims=True)>0),index=P.index,columns=CL).groupby(level=0).sum().reindex(K.index).fillna(0)
    ss=np.sort(S.values,1); score=(ss[:,-1]-ss[:,-2])/np.sqrt(np.maximum(nn.values,1))
    return pd.Series(np.array(CL)[S.values.argmax(1)],index=K.index),pd.Series(np.array(CL)[(V.values+1e-6*S.values).argmax(1)],index=K.index),score,nn,P
def metrics(yy,pp):
    r={}
    for c in CL:
        tp=((pp==c)&(yy==c)).sum(); pr=tp/max((pp==c).sum(),1); rc=tp/max((yy==c).sum(),1); r[c+'_f1']=2*pr*rc/max(pr+rc,1e-9)
    r['macro_f1']=np.mean([r[c+'_f1'] for c in CL]); r['acc']=(pp==yy).mean()
    for a,b in [('su','px'),('px','su'),('eq','su'),('eq','px')]: r[f'{a}>{b}']=((yy==a)&(pp==b)).sum()/max((yy==a).sum(),1)
    return r
out=[]; per={}
rng=np.random.default_rng(0)
for k,f in RULES.items():
    sub=A[f(A)].copy()
    if k=='overlap_mean': sub['val']=np.where(sub.dur>400,sub.mean_prob,sub.max_prob)
    else: sub['val']=sub.max_prob
    lab,vote,score,nn,P=label(sub,'val'); per[k]=(lab,P)
    for period,m in [('test',te),('all',np.ones_like(te))]:
        r=dict(rule=k,period=period,**metrics(y[m],lab[m]),vote_macro_f1=metrics(y[m],vote[m])['macro_f1'],mean_sta=nn[m].mean(),
               auroc=roc_auc_score((lab!=y)[m],-score[m]))
        if period=='test':
            b0=per['start'][0]; idx=np.where(te)[0]; d=[]
            for _ in range(300):
                i=rng.choice(idx,len(idx)); d.append(metrics(y.iloc[i],lab.iloc[i])['macro_f1']-metrics(y.iloc[i],b0.iloc[i])['macro_f1'])
            r['dF1_lo'],r['dF1_hi']=np.percentile(d,[2.5,97.5])
        out.append(r)
T=pd.DataFrame(out); pd.set_option('display.width',250); print(T.round(4).to_string())
T.to_csv('data/label_rules/assoc_variants.csv',index=False)
# how often does a station gain a class only through a long, early-starting detection (FMW case)?
P0=per['start'][1]; P3=per['overlap_any'][1]
j=P3.join(P0,rsuffix='_0',how='left').fillna(0)
top3=np.array(CL)[j[CL].values.argmax(1)]; top0=np.where(j[[c+'_0' for c in CL]].values.max(1)>0,np.array(CL)[j[[c+'_0' for c in CL]].values.argmax(1)],'none')
j['top0']=top0; j['top3']=top3; j['truth']=y.reindex(j.index.get_level_values(0)).values
ch=j[j.top0!=j.top3]
print('station-votes changed by overlap_any:',len(ch),'of',len(j),'| new vote = truth',(ch.top3==ch.truth).mean().round(3),'| old vote = truth',(ch.top0==ch.truth).mean().round(3))
print(pd.crosstab(ch.top0,ch.top3))
sta_rank=ch.groupby(level=1).size().sort_values(ascending=False).head(12); print('stations most affected'); print(sta_rank)
json.dump(dict(changed=int(len(ch)),total=int(len(j)),new_right=float((ch.top3==ch.truth).mean()),old_right=float((ch.top0==ch.truth).mean()),
               swaps={f'{a}->{b}':int(n) for (a,b),n in pd.crosstab(ch.top0,ch.top3).stack().items() if n>0},
               stations=sta_rank.to_dict()),open('data/label_rules/assoc_changes.json','w'),default=int)
