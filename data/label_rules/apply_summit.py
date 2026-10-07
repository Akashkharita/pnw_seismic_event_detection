import numpy as np, pandas as pd, pickle, sys
sys.path.insert(0,'data/label_rules'); from rules import *
E=pd.read_pickle('data/label_rules/summit_events.pkl'); S=pd.read_pickle('data/label_rules/summit_station_scores.pkl')
A=to_arrays(S[['event_id','station','class','maxp','auc','meanp']],E.event_id.values)
ok=(A['maxp'].max(2)>0).sum(1)>=3; print('events',len(E),'with >=3 scored stations',ok.sum())
T=pickle.load(open('data/label_rules/tuned.pkl','rb')); b=T['biases']
v=votes(A); nn=np.maximum((A['maxp']>0).any(2).sum(1,keepdims=True),1)
P={k:f(A) for k,f in RULES.items()}
P['vote_frac+bias']=CL[(v/np.maximum(v.sum(1,keepdims=True),1)+1e-6*A['maxp'].max(1)+np.array([0,b['vote_frac+bias'][1],b['vote_frac+bias'][2]])).argmax(1)]
P['sum_prob+bias']=CL[(A['maxp'].sum(1)/nn+np.array([0,b['sum_prob+bias'][1],b['sum_prob+bias'][2]])).argmax(1)]
P['log_prob+bias']=CL[(np.log(np.maximum(A['maxp'],0.05)).sum(1)/nn+np.array([0,b['log_prob+bias'][1],b['log_prob+bias'][2]])).argmax(1)]
P['logistic']=T['lr'].predict(features(A))
E=E[ok].reset_index(drop=True); P={k:p[ok] for k,p in P.items()}
print('sanity: vote_alpha==most_common_class',(P['vote_alpha']==E.most_common_class).mean().round(3),' vote_maxprob==final_class',(P['vote_maxprob']==E.final_class).mean().round(3))
loc=E.t.dt.tz_convert('US/Pacific'); work=((loc.dt.dayofweek<5)&loc.dt.hour.between(8,16)).values
nb=pd.cut(E.num_stations,[2,4,6,8,100],labels=['3-4','5-6','7-8','9+'])
rows=[]
for k,p in P.items():
    r=dict(rule=k,n_px=int((p=='px').sum()),px_share=(p=='px').mean(),su_share=(p=='su').mean(),eq_share=(p=='eq').mean(),
           px_workhour=work[p=='px'].mean())
    for g in nb.cat.categories: r['px_'+g]=(p[nb==g]=='px').mean()
    rows.append(r)
R=pd.DataFrame(rows).set_index('rule'); pd.set_option('display.width',250); print(R.round(3).to_string())
print('station-count bins:',nb.value_counts().sort_index().to_dict())
R.to_csv('data/label_rules/rule_summit_px.csv')
