import pandas as pd, numpy as np
SP='/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/64112375-669e-437e-92a2-931effe0f53a/scratchpad/'
DATA='/home/ak287/pnw_seismic_event_detection/data/'
rng=np.random.default_rng(42)
D=pd.read_pickle(SP+'D.pkl')
D['tu']=pd.to_datetime(D.rounded_start,utc=True,format='ISO8601')
RL,RO=46.8529,-121.7604
def hav(a,b,c,d):
    a,b,c,d=map(np.radians,[a,b,c,d]); return 6371*2*np.arcsin(np.sqrt(np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2))
P=pd.read_csv(DATA+'px_su_2010_to_22_APR_2026.csv').drop_duplicates('evid'); P=P[P.lat!=0].copy()
P['dist']=hav(P.lat,P.lon,RL,RO)
P['tu']=pd.to_datetime(P.orig_time_true,format='ISO8601').dt.tz_localize('UTC')
yr=lambda t:(t.dt.year>=2015)&(t.dt.year<=2022)
# PNSN-unmatched located events
pt=np.sort(P.tu.values.astype('int64'))
dt=D.tu.values.astype('int64'); i=np.searchsorted(pt,dt)
near=np.minimum(np.abs(dt-pt[np.clip(i-1,0,len(pt)-1)]),np.abs(dt-pt[np.clip(i,0,len(pt)-1)]))
D['pnsn_match']=near<180e9
base=D[yr(D.tu)&(~D.pnsn_match)&(D.dist_from_summit_km<=5)]
A=base[(base.most_common_class=='px')&(base.frac_px>=0.67)]
Dsu=base[(base.most_common_class=='su')&(base.frac_su>=0.67)]
# size-match D to A on num_stations
Dsu=Dsu[Dsu.num_stations.isin(A.num_stations.unique())]
w=A.num_stations.value_counts(normalize=True); Dsu=Dsu.assign(w=Dsu.num_stations.map(w)/Dsu.num_stations.map(Dsu.num_stations.value_counts()))
B=P[(P.etype=='px')&(P.dist<=50)&yr(P.tu)]
C=P[(P.etype=='su')&(P.dist<=10)&yr(P.tu)]
N=45
out=[]
for g,df,t0,lead in [('A',A,'tu',10),('B',B,'tu',30),('C',C,'tu',30),('D',Dsu,'tu',10)]:
    s=df.sample(min(N,len(df)),random_state=42,weights=df.w if 'w' in df else None)
    for _,r in s.iterrows():
        out.append(dict(group=g,t=r[t0],start=r[t0]-pd.Timedelta(seconds=lead),
            id=r.get('event_id',r.get('evid')),nsta=r.get('num_stations',np.nan),dist=r.get('dist_from_summit_km',r.get('dist'))))
    print(g,len(df))
pd.DataFrame(out).to_csv(SP+'wf/selection.csv',index=False)
