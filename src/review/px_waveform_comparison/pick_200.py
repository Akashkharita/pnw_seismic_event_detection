# Groups A-E at N=200 (A-D as in pick_events.py, E as in pick_E.py). Uses final_class from relabel_ties.py.
import pandas as pd, numpy as np
OLD='/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/64112375-669e-437e-92a2-931effe0f53a/scratchpad/'
SP='/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/c560f49b-55e3-4adc-8ccc-d99910dd6b87/scratchpad/wf3/'
DATA='/home/ak287/pnw_seismic_event_detection/data/'
N=200
RL,RO=46.8529,-121.7604
def hav(a,b,c,d):
    a,b,c,d=map(np.radians,[a,b,c,d]); return 6371*2*np.arcsin(np.sqrt(np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2))
D=pd.read_pickle(OLD+'D.pkl').drop(columns=['tie','tie_with'])
L=pd.read_csv(DATA+'catalog_output/enveloc_located_all_relabeled.csv',usecols=['event_id','final_class','tie','tie_with'])
D=D.merge(L,on='event_id',validate='1:1')
D['tu']=pd.to_datetime(D.rounded_start,utc=True,format='ISO8601')
P=pd.read_csv(DATA+'px_su_2010_to_22_APR_2026.csv').drop_duplicates('evid'); P=P[P.lat!=0].copy()
P['dist']=hav(P.lat,P.lon,RL,RO)
P['tu']=pd.to_datetime(P.orig_time_true,format='ISO8601').dt.tz_localize('UTC')
yr=lambda t:(t.dt.year>=2015)&(t.dt.year<=2022)
pt=np.sort(P.tu.values.astype('int64'))
dt=D.tu.values.astype('int64'); i=np.searchsorted(pt,dt)
near=np.minimum(np.abs(dt-pt[np.clip(i-1,0,len(pt)-1)]),np.abs(dt-pt[np.clip(i,0,len(pt)-1)]))
D['pnsn_match']=near<180e9
base=D[yr(D.tu)&(~D.pnsn_match)&(D.dist_from_summit_km<=5)]
A=base[(base.most_common_class=='px')&(base.frac_px>=0.67)]
Dsu=base[(base.most_common_class=='su')&(base.frac_su>=0.67)]
Dsu=Dsu[Dsu.num_stations.isin(A.num_stations.unique())]
w=A.num_stations.value_counts(normalize=True); Dsu=Dsu.assign(w=Dsu.num_stations.map(w)/Dsu.num_stations.map(Dsu.num_stations.value_counts()))
E=base[(base.most_common_class=='px')&(base.tie_with=='px+su')&(base.final_class=='su')]
B=P[(P.etype=='px')&(P.dist<=50)&yr(P.tu)]
C=P[(P.etype=='su')&(P.dist<=10)&yr(P.tu)]
out=[]
for g,df,lead in [('A',A,10),('B',B,30),('C',C,30),('D',Dsu,10),('E',E,10)]:
    s=df.sample(min(N,len(df)),random_state=7,weights=df.w if 'w' in df else None)
    for _,r in s.iterrows():
        out.append(dict(group=g,t=r.tu,start=r.tu-pd.Timedelta(seconds=lead),
            id=r.get('event_id',r.get('evid')),nsta=r.get('num_stations',np.nan),dist=r.get('dist_from_summit_km',r.get('dist'))))
    print(g,'pool',len(df),'sampled',len(s))
pd.DataFrame(out).to_csv(SP+'selection.csv',index=False)
# full near-summit populations for the season / time-of-day check
pd.concat([A.assign(group='A'),Dsu.drop(columns='w').assign(group='D'),E.assign(group='E'),
           base[base.final_class=='su'].assign(group='SU_all')])[['group','event_id','tu','num_stations','dist_from_summit_km']].to_csv(SP+'populations.csv',index=False)
B.assign(group='B')[['group','evid','tu','dist']].to_csv(SP+'populations_B.csv',index=False)
