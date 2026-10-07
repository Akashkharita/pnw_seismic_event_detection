# Group E: near-summit px+su vote ties that relabel_ties.py turned into su.
import pandas as pd, numpy as np
OLD='/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/64112375-669e-437e-92a2-931effe0f53a/scratchpad/'
SP='/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/c560f49b-55e3-4adc-8ccc-d99910dd6b87/scratchpad/wf2/'
DATA='/home/ak287/pnw_seismic_event_detection/data/'
D=pd.read_pickle(OLD+'D.pkl').drop(columns=['tie'])
L=pd.read_csv(DATA+'catalog_output/enveloc_located_all_relabeled.csv',usecols=['event_id','final_class','tie','tie_with'])
D=D.drop(columns=['tie_with']).merge(L,on='event_id')
D['tu']=pd.to_datetime(D.rounded_start,utc=True,format='ISO8601')
P=pd.read_csv(DATA+'px_su_2010_to_22_APR_2026.csv').drop_duplicates('evid')
pt=np.sort(pd.to_datetime(P.orig_time_true,format='ISO8601').dt.tz_localize('UTC').values.astype('int64'))
dt=D.tu.values.astype('int64'); i=np.searchsorted(pt,dt)
near=np.minimum(np.abs(dt-pt[np.clip(i-1,0,len(pt)-1)]),np.abs(dt-pt[np.clip(i,0,len(pt)-1)]))
base=D[(D.tu.dt.year.between(2015,2022))&(near>=180e9)&(D.dist_from_summit_km<=5)]
E=base[(base.most_common_class=='px')&(base.tie_with=='px+su')&(base.final_class=='su')]
print('E pool',len(E)); print(E.num_stations.value_counts().sort_index().to_dict())
s=E.sample(45,random_state=42)
pd.DataFrame(dict(group='E',t=s.tu,start=s.tu-pd.Timedelta(seconds=10),id=s.event_id,nsta=s.num_stations,dist=s.dist_from_summit_km)).to_csv(SP+'selection.csv',index=False)
