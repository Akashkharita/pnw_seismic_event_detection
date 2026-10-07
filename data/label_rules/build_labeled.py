# For every PNSN-labelled event, collect per-station, per-class QuakeXNet scores from raw detections.
# A detection belongs to the event if it starts within [t0-65 s, t0+15 s] (where detection starts pile up
# relative to PNSN origin times, checked for eq/su/px at 0-75 km) and lasts <= 400 s (longer segments are continuous noise/wind runs, not events).
# A control copy is built at t0-400 s to measure how often unrelated detections fill the window.
import pandas as pd, numpy as np
L=pd.read_pickle('data/label_rules/pnsn_labels.pkl').reset_index(drop=True)
L['lid']=np.arange(len(L))
def collect(shift):
    rows=[]
    for y in range(2010,2027):
        R=pd.read_pickle(f'data/label_rules/raw_{y}.pkl')
        R=R[(R.end_time-R.start_time).dt.total_seconds()<=400]
        R=R.sort_values('start_time'); rs=R.start_time.values.astype('int64')/1e9; re=R.end_time.values.astype('int64')/1e9
        Ly=L[L.t.dt.year==y]
        for lid,t in zip(Ly.lid,Ly.t.values.astype('int64')/1e9+shift):
            a=np.searchsorted(rs,t-65); b=np.searchsorted(rs,t+15,side='right')
            idx=np.arange(a,b)
            if len(idx): rows.append(R.iloc[idx].assign(lid=lid))
        print(shift,y,flush=True)
    D=pd.concat(rows,ignore_index=True)
    D['station']=D.station.astype(str); D['class']=D['class'].astype(str)
    S=D.groupby(['lid','station','class']).agg(maxp=('max_prob','max'),auc=('auc','max'),meanp=('mean_prob','max')).reset_index()
    return S
collect(0).to_pickle('data/label_rules/labeled_station_scores.pkl')
collect(-400).to_pickle('data/label_rules/control_station_scores.pkl')
L.to_pickle('data/label_rules/pnsn_labels.pkl')
