import glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
W='/data/wsd01/ak287/coherence'
days=open(f'{W}/val_days.txt').read().split(',')
P=pd.concat([pd.read_csv(f'{W}/ps/{d}.csv') for d in days if __import__('os').path.exists(f'{W}/ps/{d}.csv')])
c=pd.read_csv('/data/wsd01/ak287/catalog_v3/catalog_v3.csv',usecols=['event_id','onset_utc','tier','label','M','n_sta']); c['id']='v2_'+c.event_id.astype(str)
c['tc']=pd.to_datetime(c.onset_utc,utc=True).astype('int64')/1e9
m=pd.read_csv(f'/data/wsd01/ak287/validate/v3_pnsn_matches.csv'); m=m[m.v3_label!='missed'].copy(); m['tc']=(m.exp+m.v3_dt).round(2)
c['tcr']=c.tc.round(2); m=m.merge(c[['tcr','id','tier','M']].rename(columns={'tcr':'tc'}),on='tc',how='inner')
print('matched',len(m), m.etype.value_counts().to_dict())
P['has']=P.s_max.notna()
ag=P.groupby('id').agg(n=('sta','size'),n3c=('three_comp','sum'),s_med=('s_max','median'),s_max=('s_max','max'),ps_med=('ps','median'),
   n_s3=('s_max',lambda x:(x>=0.3).sum()),n_s5=('s_max',lambda x:(x>=0.5).sum()),sp_med=('sp_s','median')).reset_index()
X=m.merge(ag,on='id'); print('with ps',len(X), X.etype.value_counts().to_dict())
for g,d in [('all',X),('eq<=22 vs su',X[(X.etype=='su')|((X.etype=='eq')&(X.dist<=22))])]:
    d=d[d.etype.isin(['eq','su'])]; y=(d.etype=='eq').astype(int)
    print(g, {f:round(roc_auc_score(y,d[f].fillna(0)),3) for f in ['s_med','s_max','ps_med','n_s3','n_s5']})
d=X[X.etype.isin(['eq','su'])&((X.etype=='su')|(X.dist<=22))]
for thr in [0.2,0.3,0.4,0.5]:
    q=(d.s_med>=thr)
    print(thr,'PNSN eq flagged',round(q[d.etype=='eq'].mean(),3),'PNSN su flagged',round(q[d.etype=='su'].mean(),3),
          '| eq labelled su by v3:',int(((d.etype=='eq')&(d.v3_label=='su')).sum()),'flagged',round(q[(d.etype=='eq')&(d.v3_label=='su')].mean(),3))
print(d.groupby('etype')[['s_med','sp_med','n','n3c']].median())
print('--- robustness')
P['yr']=P.id.map(dict(zip(c.id,c.onset_utc.str[:4]))).astype(int)
print(P.groupby('sta').three_comp.mean().round(2).to_dict())
print(P.groupby(['sta',P.yr//5*5]).three_comp.mean().unstack().round(2))
d=d.copy(); d['era']=np.where(d.year>=2020,'2020+','2010-19')
for k,g in d.groupby('era'):
    y=(g.etype=='eq').astype(int); print(k,len(g),'AUC s_max',round(roc_auc_score(y,g.s_max.fillna(0)),3))
for k,g in d.groupby('tier'):
    y=(g.etype=='eq').astype(int)
    if y.nunique()>1: print('tier',k,len(g),'AUC s_max',round(roc_auc_score(y,g.s_max.fillna(0)),3))
# 3C only per station
Q=P[P.three_comp].groupby('id').s_max.max().rename('s3').reset_index(); g=d.merge(Q,on='id'); y=(g.etype=='eq').astype(int)
print('3C-only stations',len(g),'AUC',round(roc_auc_score(y,g.s3.fillna(0)),3))
Q=P[~P.three_comp].groupby('id').s_max.max().rename('s1').reset_index(); g=d.merge(Q,on='id'); y=(g.etype=='eq').astype(int)
print('Z-only stations',len(g),'AUC',round(roc_auc_score(y,g.s1.fillna(0)),3))
for thr in [0.5,0.6,0.7,0.8]:
    q=d.s_max>=thr; print('s_max>=',thr,'eq',round(q[d.etype=='eq'].mean(),3),'su',round(q[d.etype=='su'].mean(),3),'eq-as-su',round(q[(d.etype=='eq')&(d.v3_label=='su')].mean(),3))
