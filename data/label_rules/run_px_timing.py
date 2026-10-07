# Do px events follow blasting hours (weekday 08-17 Pacific)? Split by how unanimous the px vote is,
# by station count and by distance from the summit. Also: does the location-free flag catch summit px?
import numpy as np, pandas as pd, json, sys
sys.path.insert(0,'data/label_rules'); from rules import *
M=pd.read_csv('data/master_catalog_relabeled.csv',usecols=['event_id','rounded_start','num_stations','frac_px','final_class'])
E=pd.read_csv('data/catalog_output/enveloc_located_all_relabeled.csv',usecols=['event_id','dist_from_summit_km'])
M=M.merge(E,on='event_id',how='left')
t=pd.to_datetime(M.rounded_start,utc=True,format='ISO8601').dt.tz_convert('US/Pacific')
M['work']=((t.dt.dayofweek<5)&t.dt.hour.between(8,16)).values
M['month']=t.dt.month.values
X=M[(M.final_class=='px')&(M.num_stations>=3)].copy()
X['vote']=pd.cut(X.frac_px,[0,0.499,0.999,1.0],labels=['<50%','50-99%','100%'])
X['nsta']=pd.cut(X.num_stations,[2,4,6,8,1000],labels=['3-4','5-6','7-8','9+'])
X['dist']=pd.cut(X.dist_from_summit_km,[-1,5,20,50,1e4],labels=['<=5 km','5-20 km','20-50 km','>50 km']).cat.add_categories('not located').fillna('not located')
def tab(g): return pd.Series(dict(n=len(g),work=g.work.mean()))
out={}
out['by_vote']=X.groupby('vote',observed=True).apply(tab)
out['by_vote_nsta']=X.groupby(['vote','nsta'],observed=True).apply(tab)
out['by_vote_dist']=X.groupby(['vote','dist'],observed=True).apply(tab)
for k,v in out.items(): print(k); print(v.round(3).to_string())
# all-catalog baseline (every class) for comparison
print('all events work share',M.work.mean().round(3),' su',M[M.final_class=='su'].work.mean().round(3),' eq',M[M.final_class=='eq'].work.mean().round(3))

# summit events: does the prob_margin flag catch the px?
S=pd.read_pickle('data/label_rules/summit_station_scores.pkl'); SE=pd.read_pickle('data/label_rules/summit_events.pkl')
A=to_arrays(S[['event_id','station','class','maxp','auc','meanp']],SE.event_id.values)
p=A['maxp']; nsta=(p>0).any(2).sum(1); ok=nsta>=3
s=p.sum(1); ss=np.sort(s,1)[:,::-1]; margin=(ss[:,0]-ss[:,1])/np.maximum(nsta,1)
lab=RULES['sum_prob'](A); lab_v=RULES['vote_maxprob'](A)
summit={}
for thr in [0.1,0.2,0.3]:
    f=margin<thr
    summit[thr]={c:float(f[ok&(lab==c)].mean()) for c in CL}
summit['n']={c:int((ok&(lab==c)).sum()) for c in CL}
summit['px_share_sum']=float((lab[ok]=='px').mean()); summit['px_share_vote']=float((lab_v[ok]=='px').mean())
summit['px_share_after_flag_0.2']=float(((lab=='px')&(margin>=0.2))[ok].mean())
print(json.dumps(summit,indent=1))
json.dump(dict({k:v.reset_index().to_dict('records') for k,v in out.items()},summit=summit,
               base=dict(all=float(M.work.mean()),su=float(M[M.final_class=='su'].work.mean()),eq=float(M[M.final_class=='eq'].work.mean()))),
          open('data/label_rules/px_timing.json','w'),default=str)
