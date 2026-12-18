import glob, os, numpy as np, pandas as pd
L=[]
for f in sorted(glob.glob('/data/wsd01/ak287/lon_hh/detections/20*/UW.LON_*_events.csv')):
    x=pd.read_csv(f,usecols=['class','peak_time','snr'])
    if len(x): L.append(x)
L=pd.concat(L); L['tp']=pd.to_datetime(L.peak_time,utc=True,format='ISO8601').astype('int64')/1e9
L=L[L['class']!='noise'] if 'noise' in set(L['class']) else L
print('LON HH detections:',len(L), L['class'].value_counts().to_dict())
ev=pd.read_csv('data/catalog_v2/events.csv',usecols=['event_id','t','stations'])
ev['tt']=pd.to_datetime(ev.t,utc=True,format='ISO8601').astype('int64')/1e9
ev=ev[ev.tt>=L.tp.min()-3600].sort_values('tt'); te=ev.tt.to_numpy()
D=pd.concat([pd.read_pickle(f'data/catalog_v2_nomerge/dets_{y}.pkl') for y in range(2019,2026)])
D=D[(D.sta!='UW.LON')&(D.tp>=L.tp.min()-3600)].sort_values('tp'); td=D.tp.to_numpy(); sd=D.sta.to_numpy()
def classify(tp):
    i=np.searchsorted(te,tp-60); j=np.searchsorted(te,tp+60)
    if j>i: return 'joins an existing event'
    a=np.searchsorted(td,tp-30); b=np.searchsorted(td,tp+30)
    n=len(set(sd[a:b]))
    return 'would make a new event' if n>=2 else 'stays unassociated'
for lab,off in [('LON',0),('chance (LON times +600 s)',600)]:
    c=pd.Series([classify(t+off) for t in L.tp.to_numpy()]).value_counts()
    print(lab, c.to_dict())
print('catalog events since 2019-06-20:',len(ev[ev.tt>=L.tp.min()]))
