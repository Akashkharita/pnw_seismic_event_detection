import sys; sys.path.insert(0,'src/trends')
import pandas as pd, numpy as np
from multiprocessing import Pool
from sensitivity import dets
st=pd.read_csv('data/catalog_v2/events.csv',usecols=['event_id','stations','t','t_first','t_last','n_sta']); st['id']='v2_'+st.event_id.astype(str)
s=st.stations.fillna('').str.split(','); st['R']=s.map(lambda x:'UW.RCS' in x); st['L']=s.map(lambda x:'UW.LO2' in x)
for c in ['t','t_first','t_last']: st[c]=pd.to_datetime(st[c],utc=True,format='ISO8601').astype('int64')/1e9
st['year']=pd.to_datetime(st.t,unit='s').dt.year; st['day']=pd.to_datetime(st.t,unit='s').dt.strftime('%Y-%m-%d')
lab=pd.read_pickle('/data/wsd01/ak287/final/labels.pkl')[['id','label']]
A=pd.read_parquet('/data/wsd01/ak287/trends/amps.parquet'); A['station']=A.station.astype(str)
a=A[A.station=='UW.LO2'][['id','amp']]; a['la']=np.log10(a.amp.astype(float))
X=st[st.R].merge(a,on='id').merge(lab,on='id'); X=X[X.la.between(-6.4,-5.0)&X.label.isin(['su','eq'])]
X=X.groupby('year',group_keys=False).apply(lambda g:g.sample(min(400,len(g)),random_state=0))
days=sorted(X.day.unique())
with Pool(16) as p: D={d:t for ns,d,t in p.imap_unordered(dets,[('UW.LO2',d) for d in days],chunksize=10)}
def raw(r,off=0):
    t=D.get(r.day,np.empty(0)); return bool(((t>=r.t_first+off-30)&(t<=r.t_last+off+90)).any())
X['raw']=[raw(r) for r in X.itertuples()]; X['raw_ctl']=[raw(r,-900) for r in X.itertuples()]
X['dt_first']=X.t-X.t_first; X['span']=X.t_last-X.t_first
g=X.groupby('year')
print(pd.DataFrame({'n':g.size(),'attached':g.L.mean(),'raw near':g.raw.mean(),'raw chance':g.raw_ctl.mean(),
 'raw but not attached':g.apply(lambda h:(h.raw&~h.L).mean()),'n_sta':g.n_sta.median(),'span_s':g.span.median()}).round(2).to_string())
