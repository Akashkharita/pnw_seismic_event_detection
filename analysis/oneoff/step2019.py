import sys, os, glob; sys.path.insert(0,'src/trends')
import pandas as pd, numpy as np
from multiprocessing import Pool
import pair_trend as PT
from old_labels import sum_prob
Q=pd.read_parquet(PT.CACHE); n=Q.groupby('id').station.nunique(); Q=Q[Q.id.isin(n[n==2].index)]
L=sum_prob(Q).reset_index().rename(columns={'index':'id'})
st=pd.read_csv('data/catalog_v2/events.csv',usecols=['event_id','stations','n_sta']); st['id']='v2_'+st.event_id.astype(str)
st=st[st.stations.fillna('').map(lambda x:{'UW.RCS','UW.LO2'}<=set(x.split(',')))]
E=pd.read_parquet('/data/wsd01/ak287/trends/sizes.parquet')[['id','day']].merge(st,on='id').merge(L[['id','label']],on='id')
A=pd.read_parquet('/data/wsd01/ak287/trends/amps.parquet',columns=['id','station','amp']); A=A[A.station.astype(str)=='UW.LO2']
E=E.merge(A.assign(la=np.log10(A.amp.astype(float)))[['id','la']],on='id'); E['year']=pd.to_datetime(E.day).dt.year
sd=pd.read_csv('data/trends/station_days.csv',parse_dates=['day']); sd['ns']=sd.net+'.'+sd.sta
sd.loc[(sd.ns=='UW.LO2')&(sd.day>='2013-02-16')&(sd.day<'2013-08-05'),'usable']=False
u=sd[sd.usable&sd.ns.isin(PT.PAIR)].groupby('day').ns.nunique(); days=set(u[u==2].index.strftime('%Y-%m-%d'))
E=E[E.day.isin(days)&(E.la>=-7.22)]
nd=pd.Series([d[:4] for d in days]).astype(int).value_counts().sort_index()
E['others']=E.stations.map(lambda x: sorted(set(x.split(','))-{'UW.RCS','UW.LO2'}))
E['only_lon']=E.others.map(lambda o: o==['UW.LON'])
E['lon']=E.others.map(lambda o: 'UW.LON' in o)
g=E.groupby('year')
T=pd.DataFrame({'days':nd,'all/d':g.size()/nd,'su/d':g.apply(lambda h:(h.label=='su').sum())/nd,'eq/d':g.apply(lambda h:(h.label=='eq').sum())/nd,
 'px/d':g.apply(lambda h:(h.label=='px').sum())/nd,'su_n3/d':g.apply(lambda h:((h.label=='su')&(h.n_sta==3)).sum())/nd,
 'su_onlyLON/d':g.apply(lambda h:((h.label=='su')&h.only_lon).sum())/nd,'su_withLON/d':g.apply(lambda h:((h.label=='su')&h.lon).sum())/nd,
 'su_nsta_med':g.apply(lambda h:h.n_sta[h.label=='su'].median())}).round(2)
print(T.to_string())
# third stations of su events, share per year (top)
X=E[E.label=='su'].explode('others'); ct=pd.crosstab(X.year,X.others)
top=ct.sum().sort_values(ascending=False).index[:10]; print((ct[top].div(E[E.label=='su'].groupby('year').size(),axis=0)).round(2).to_string())
