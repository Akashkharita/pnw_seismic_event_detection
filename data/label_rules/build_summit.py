# Per-station class scores for located catalog events within 5 km of the summit (all years).
# Detections at the event's own stations starting within [rounded_start-1, rounded_start+121] s
# (anchor-cluster window in gen_com_events_v3: anchor-20 .. anchor+100+20, anchor = rounded_start).
import pandas as pd, numpy as np, ast
E=pd.read_csv('data/catalog_output/enveloc_located_all_relabeled.csv',usecols=['event_id','rounded_start','num_stations','dist_from_summit_km','most_common_class','final_class','tie'])
M=pd.read_csv('data/master_catalog_relabeled.csv',usecols=['event_id','stations'])
E=E[E.dist_from_summit_km<=5].merge(M,on='event_id')
E['t']=pd.to_datetime(E.rounded_start,utc=True,format='ISO8601')
rows=[]
for y,Ey in E.groupby(E.t.dt.year):
    R=pd.read_pickle(f'data/label_rules/raw_{y}.pkl'); R=R[(R.end_time-R.start_time).dt.total_seconds()<=400]
    R['station']=R.station.astype(str); R['class']=R['class'].astype(str)
    for sta,Rs in R.groupby('station'):
        Rs=Rs.sort_values('start_time'); rs=Rs.start_time.values.astype('int64')/1e9
        Es=Ey[Ey.stations.str.contains(f"'{sta}'")]
        for eid,t in zip(Es.event_id,Es.t.values.astype('int64')/1e9):
            a=np.searchsorted(rs,t-1); b=np.searchsorted(rs,t+121,side='right')
            if b>a: rows.append(Rs.iloc[a:b].assign(event_id=eid))
    print(y,len(Ey),flush=True)
D=pd.concat(rows,ignore_index=True)
S=D.groupby(['event_id','station','class']).agg(maxp=('max_prob','max'),auc=('auc','max'),meanp=('mean_prob','max')).reset_index()
S.to_pickle('data/label_rules/summit_station_scores.pkl'); E.drop(columns='stations').to_pickle('data/label_rules/summit_events.pkl')
