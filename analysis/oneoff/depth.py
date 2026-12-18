import pandas as pd, numpy as np, sys
sys.path.insert(0,'src/retrain')
from strength_diag import EN, MATCH, CL, Q, AMP, PICK
X=pd.read_pickle(EN+'/strength_diag_feats.pkl'); C=X['C'].reset_index(drop=True)
P=pd.read_csv(MATCH)[['evid','t']]
t0=pd.to_datetime(C.evid.map(P.set_index('evid').t),utc=True,format='ISO8601'); dt=(pd.to_datetime(C.tref,utc=True,format='ISO8601')-t0).dt.total_seconds()
tp=np.where(C.etype=='su',0,np.hypot(C.dist.fillna(0),8)/6); C=C[(dt>=tp-8)&(dt<=tp+12)&(C.dist<=10)&(C.etype=='eq')].copy()
clf=pd.read_pickle('/data/wsd01/ak287/live/model.pkl'); C['pred']=np.array(CL)[clf.predict(C[Q+AMP+PICK])]
D=pd.read_csv('data/label_rules/pnsn_eq_100km.csv')[['id','depth','depthError','nst','magType']].rename(columns={'id':'evid'})
C=C.merge(D,on='evid',how='left')
C['dbin']=pd.cut(C.depth,[-5,-1.5,0,1,2,4,8,30])
print(C.depth.isna().mean())
print(C.groupby('pred').depth.describe().round(2))
print(C.groupby('dbin',observed=True).pred.apply(lambda p: f"su {(p=='su').mean():.2f} n={len(p)}"))
M=pd.read_csv('data/label_rules/mislabel_candidates.csv')
print('in mislabel list:', C.groupby('pred').evid.apply(lambda e: e.isin(M.evid).mean()).round(3).to_dict())
print(C.groupby('pred').magType.value_counts(normalize=True).round(2))
