import pandas as pd, numpy as np, time
t=time.time()
A=pd.read_parquet('/data/wsd01/ak287/trends/amps.parquet',columns=['id','station','snr_db']); A['station']=A.station.astype(str)
lab=pd.read_pickle('/data/wsd01/ak287/final/labels.pkl')[['id','day']]
W=A.pivot_table(index='id',columns='station',values='snr_db',aggfunc='first')
W=W.join(lab.set_index('id').day,how='inner'); day=W.pop('day')
S=pd.read_csv('data/trends/stations.csv'); S['ns']=S.net+'.'+S.sta; S=S.set_index('ns').loc[[c for c in W.columns if c in set(S.net+'.'+S.sta)]]
W=W[S.index]
xy=np.c_[(S.lon-S.lon.mean())*76.1,(S.lat-S.lat.mean())*111.2]
D=np.hypot(*(xy[:,None,:]-xy[None,:,:]).transpose(2,0,1)); np.fill_diagonal(D,np.inf)
nb={s:list(S.index[np.argsort(D[i])[:3]]) for i,s in enumerate(S.index)}
print('matrix',W.shape, round(time.time()-t),'s')
rows=[]
V=W.to_numpy(np.float32); col={s:i for i,s in enumerate(W.columns)}
for s in S.index:
    i=col[s]; j=[col[n] for n in nb[s]]
    ref=np.nanmax(V[:,j],axis=1) if True else None
    has=~np.isnan(V[:,i]); r=has&(ref>=25)
    h=r&(V[:,i]>=12)
    g=pd.DataFrame({'day':day.values[r],'heard':h[r]}).groupby('day').heard.agg(['size','sum'])
    g['station']=s; rows.append(g.reset_index())
H=pd.concat(rows); H.to_parquet('/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/hearing_daily.parquet')
import json; json.dump(nb,open('/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/neighbours.json','w'))
print('done',round(time.time()-t),'s', len(H))
