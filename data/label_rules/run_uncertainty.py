# Systematic test of location-free uncertainty measures for the sum_prob event label.
# (1) performance vs number of detecting stations, (2) which confidence score best ranks errors,
# (3) list of confident-but-wrong events for manual review (PNSN label may be the wrong one).
# Same labelled set as run_rules.py; combos are fit on 2010-18 and everything is scored on 2019-26.
import numpy as np, pandas as pd, json, sys
sys.path.insert(0,'data/label_rules'); from rules import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng=np.random.default_rng(0)
L=pd.read_pickle('data/label_rules/pnsn_labels.pkl'); S=pd.read_pickle('data/label_rules/labeled_station_scores.pkl')
n=S.groupby('lid').station.nunique(); L['n']=L.lid.map(n).fillna(0)
keep=((L.etype=='eq')&(L.dist<=75))|((L.etype=='px')&L.dist.between(10,100))|((L.etype=='su')&(L.dist<=20))
K=L[keep&(L.n>=3)].reset_index(drop=True)
A=to_arrays(S[['lid','station','class','maxp','auc','meanp']],K.lid.values)
y=K.etype.values; tr=(K.t.dt.year<=2018).values; te=~tr
p=A['maxp']; fired=(p>0).any(2); nsta=fired.sum(1); nn=np.maximum(nsta,1)
s=p.sum(1); order=np.argsort(-s,1); top,sec=order[:,0],order[:,1]; ev=np.arange(len(K))
pred=CL[top]; ok=pred==y; err=~ok
print('n',len(K),'acc all',ok.mean().round(4),'test',ok[te].mean().round(4))

# ---------- (1) performance vs station count (all years: sum_prob has nothing fitted)
bins=[3,4,5,6,7,8,9,10,12,15,20,32]; labs=['3','4','5','6','7','8','9','10-11','12-14','15-19','20+']
nb=pd.cut(nsta,bins,right=False,labels=labs)
def f1s(yy,pp):
    return {c:2*((pp==c)&(yy==c)).sum()/max((pp==c).sum()+(yy==c).sum(),1) for c in CL}
perf=[]
for b in labs:
    m=(nb==b)
    for period,pm in [('all',np.ones_like(te)),('test',te)]:
        mm=m&pm; yy,pp=y[mm],pred[mm]
        boot=[ (yy[i]==pp[i]).mean() for i in (rng.integers(0,len(yy),len(yy)) for _ in range(300))]
        r=dict(bin=b,period=period,n=int(mm.sum()),acc=(yy==pp).mean(),acc_lo=np.percentile(boot,2.5),acc_hi=np.percentile(boot,97.5),
               macro_f1=np.mean(list(f1s(yy,pp).values())))
        for c in CL:
            r[f'n_{c}']=int((yy==c).sum()); r[f'rec_{c}']=((pp==c)&(yy==c)).sum()/max((yy==c).sum(),1)
        for a,bb in [('eq','su'),('su','px'),('px','su'),('su','eq'),('eq','px')]:
            r[f'{a}>{bb}']=((yy==a)&(pp==bb)).sum()/max((yy==a).sum(),1)
        perf.append(r)
PF=pd.DataFrame(perf); pd.set_option('display.width',250); print(PF[PF.period=='all'].round(3).to_string())
PF.to_csv('data/label_rules/perf_by_nsta.csv',index=False)

# ---------- (2) candidate confidence scores (higher = more confident)
def gap(x): xs=np.sort(x,1); return xs[:,-1]-xs[:,-2]
mx=p.max(1)                                              # per-class max over stations
d=np.where(fired,p[ev,:,top]-p[ev,:,sec],np.nan)         # per-station support: label class minus runner-up class
dm=np.nanmean(d,1); dsd=np.nanstd(d,1)
v=votes(A); vs=np.sort(v,1)
from scipy.stats import binom
q=s/np.maximum(s.sum(1,keepdims=True),1e-9)
# Poisson bootstrap over stations: share of resamples that keep the label
B=200; keepn=np.zeros(len(K))
for _ in range(B):
    w=rng.poisson(1.0,size=p.shape[:2])
    keepn+=((w[...,None]*p).sum(1).argmax(1)==top)
C=pd.DataFrame(dict(
  n_stations=nsta.astype(float),
  maxp_gap=gap(mx),                                       # max prob of top-2 classes over stations, difference
  top_maxp=mx.max(1),
  vote_margin=(vs[:,-1]-vs[:,-2])/nn,
  vote_signtest=-np.log10(np.maximum(binom.sf(vs[:,-1]-1,vs[:,-1]+vs[:,-2],0.5),1e-300)),
  prob_share=q.max(1),
  neg_entropy=(q*np.log(np.maximum(q,1e-12))).sum(1),
  prob_margin=(s[ev,top]-s[ev,sec])/nn,                   # = mean per-station support
  margin_x_sqrtn=(s[ev,top]-s[ev,sec])/np.sqrt(nn),       # margin scaled like a standard error
  support_t=dm*np.sqrt(nn)/(dsd+0.05),                    # t-statistic of per-station support
  bootstrap_keep=keepn/B))
for k in ['n_stations','vote_margin','vote_signtest','bootstrap_keep']: C[k]=C[k]+1e-6*C.prob_margin   # break ties
lr_feats={'logit[n,maxp_gap]':['n_stations','maxp_gap'],'logit[n,prob_margin]':['n_stations','prob_margin'],
          'logit[all]':['n_stations','maxp_gap','top_maxp','vote_margin','prob_share','prob_margin','support_t','bootstrap_keep']}
for k,cols in lr_feats.items():
    X=C[cols].values.copy(); X[:,0]=np.log(X[:,0])
    m=LogisticRegression(max_iter=3000).fit(X[tr],ok[tr]); C[k]=m.predict_proba(X)[:,1]

w_bal=pd.Series(y).map(1/pd.Series(y).value_counts()).values      # class-balanced weights
def aurc(c,e,w=None):
    o=np.argsort(-c,kind='stable'); e=e[o]; w=np.ones_like(e,float) if w is None else w[o]
    return float((np.cumsum(e*w)/np.cumsum(w)).mean())
def scorecard(c,m):
    e=err[m]; r=dict(auroc=roc_auc_score(e,-c[m]),auroc_bal=roc_auc_score(e,-c[m],sample_weight=w_bal[m]),
        aurc=aurc(c[m],e),aurc_bal=aurc(c[m],e,w_bal[m]))
    t=np.quantile(c[m],0.10); f=c[m]<=t; r['caught@10%']=(f&e).sum()/e.sum()
    return r
rows=[]
for k in C.columns:
    c=C[k].values; r=dict(score=k,**scorecard(c,te))
    r['auroc_train']=roc_auc_score(err[tr],-c[tr])
    # does it still rank errors once station count is held fixed?
    a=[roc_auc_score(err[te&(nb==b)],-c[te&(nb==b)]) for b in labs if err[te&(nb==b)].sum()>=10 and (~err[te&(nb==b)]).sum()>=10]
    r['auroc_within_nsta']=np.mean(a)
    bs=[]
    idx=np.where(te)[0]
    for _ in range(200):
        i=rng.choice(idx,len(idx)); bs.append(roc_auc_score(err[i],-c[i]))
    r['auroc_lo'],r['auroc_hi']=np.percentile(bs,[2.5,97.5]); rows.append(r)
oracle=dict(score='oracle',aurc=aurc(-err[te].astype(float),err[te]),aurc_bal=aurc(-err[te].astype(float),err[te],w_bal[te]))
R=pd.DataFrame(rows+[oracle]).set_index('score').sort_values('auroc_bal',ascending=False)
print(R.round(4).to_string()); R.to_csv('data/label_rules/uncertainty_scores.csv')

# risk-coverage curves for the plot
curves={}
for k in ['n_stations','maxp_gap','prob_margin','support_t','bootstrap_keep','logit[n,prob_margin]','logit[all]']:
    c=C[k].values[te]; o=np.argsort(-c,kind='stable'); e=err[te][o]; risk=np.cumsum(e)/np.arange(1,len(e)+1)
    cov=np.arange(1,len(e)+1)/len(e); keep_i=np.linspace(len(e)*0.05,len(e)-1,60).astype(int)
    curves[k]=[[round(cov[i],4),round(risk[i],4)] for i in keep_i]
# error rate vs n_stations and margin (2D grid, all years) for the heat map
mb=pd.cut(C.prob_margin,[-1,0.1,0.2,0.3,0.4,0.5,0.6,1.01],labels=['<0.1','0.1-0.2','0.2-0.3','0.3-0.4','0.4-0.5','0.5-0.6','>=0.6'])
nb2=pd.cut(nsta,[3,5,7,9,12,16,32],right=False,labels=['3-4','5-6','7-8','9-11','12-15','16+'])
grid=pd.DataFrame(dict(nb=nb2,mb=mb,e=err)).groupby(['nb','mb'],observed=False).e.agg(['mean','size']).reset_index()
json.dump(dict(curves=curves,grid=grid.astype({'nb':str,'mb':str}).to_dict('records')),open('data/label_rules/uncertainty_plotdata.json','w'),default=float)
pd.concat([K[['lid','evid','etype','t']],C],axis=1).assign(pred=pred,test=te).to_pickle('data/label_rules/uncertainty_scores.pkl')
