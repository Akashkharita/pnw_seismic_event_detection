# Location-free "uncertain" flag for event labels, plus a closer look at sum_prob vs the current rule.
# Same labelled set and 2010-18 / 2019-26 split as run_rules.py. All confidence scores use only
# per-station QuakeXNet scores (no location), so the flag can travel to any network.
import numpy as np, pandas as pd, json, sys
sys.path.insert(0,'data/label_rules'); from rules import *
from sklearn.linear_model import LogisticRegression
L=pd.read_pickle('data/label_rules/pnsn_labels.pkl'); S=pd.read_pickle('data/label_rules/labeled_station_scores.pkl')
n=S.groupby('lid').station.nunique(); L['n']=L.lid.map(n).fillna(0)
keep=((L.etype=='eq')&(L.dist<=75))|((L.etype=='px')&L.dist.between(10,100))|((L.etype=='su')&(L.dist<=20))
K=L[keep&(L.n>=3)].reset_index(drop=True)
A=to_arrays(S[['lid','station','class','maxp','auc','meanp']],K.lid.values)
y=K.etype.values; tr=(K.t.dt.year<=2018).values; te=~tr

def conf_feats(A):
    """Per-event confidence scores from station scores only."""
    p=A['maxp']; nsta=(p>0).any(2).sum(1); nn=np.maximum(nsta,1)
    v=votes(A); vs=np.sort(v,1)[:,::-1]; s=p.sum(1); ss=np.sort(s,1)[:,::-1]
    return pd.DataFrame(dict(nsta=nsta,
        vote_margin=(vs[:,0]-vs[:,1])/nn,          # top vote share minus runner-up share
        prob_margin=(ss[:,0]-ss[:,1])/nn,          # sum_prob gap, per station
        prob_share=ss[:,0]/np.maximum(s.sum(1),1e-9),
        top_mean=ss[:,0]/nn))
F=conf_feats(A)
P={'vote_maxprob':RULES['vote_maxprob'](A),'sum_prob':RULES['sum_prob'](A)}

# ---- 1. sum_prob vs vote_maxprob: where do they disagree, and who is right?
d=P['vote_maxprob']!=P['sum_prob']
dis=dict(n_disagree_test=int((d&te).sum()),n_test=int(te.sum()),
    vote_right=int(((P['vote_maxprob']==y)&d&te).sum()),sum_right=int(((P['sum_prob']==y)&d&te).sum()),
    neither=int(((P['vote_maxprob']!=y)&(P['sum_prob']!=y)&d&te).sum()),
    nsta_disagree_median=float(np.median(F.nsta[d&te])),nsta_all_median=float(np.median(F.nsta[te])),
    swaps=pd.crosstab(P['vote_maxprob'][d&te],P['sum_prob'][d&te]).stack().loc[lambda s:s>0].to_dict())
dis['swaps']={f'{a}->{b}':int(c) for (a,b),c in dis['swaps'].items()}
# station-count sensitivity: sum_prob adds a second class's probability when a station fires twice
p=A['maxp']; multi=((p>0).sum(2)>=2).sum(1)/np.maximum(F.nsta,1)
dis['share_stations_firing_2plus_classes']=float(multi[te].mean())
dis['share_stations_firing_2plus_classes_disagree']=float(multi[d&te].mean())
print(json.dumps(dis,indent=1))

# ---- 2. uncertain flag: risk-coverage per confidence score, for both rules
lr=LogisticRegression(max_iter=2000)
Xc=np.column_stack([np.log(F.nsta),F.vote_margin,F.prob_margin,F.prob_share,F.top_mean])
out={}; curves={}
for rule,pred in P.items():
    ok=(pred==y)
    lr.fit(Xc[tr],ok[tr]); comb=lr.predict_proba(Xc)[:,1]
    scores=dict(nsta=F.nsta.values+1e-3*F.prob_share.values,vote_margin=F.vote_margin.values+1e-3*F.prob_share.values,
                prob_margin=F.prob_margin.values,prob_share=F.prob_share.values,combined=comb)
    res={}
    for k,c in scores.items():
        o=np.argsort(-c[te]); e=~ok[te][o]; cov=np.arange(1,len(o)+1)/len(o); risk=np.cumsum(e)/np.arange(1,len(o)+1)
        res[k]=dict(aurc=float(risk.mean()))
        curves[(rule,k)]=(cov[::50].round(4).tolist(),risk[::50].round(4).tolist())
    out[rule]=res
print(pd.DataFrame({r:{k:v['aurc'] for k,v in d_.items()} for r,d_ in out.items()}).round(4))
# oracle AURC for reference
for rule,pred in P.items():
    e=np.sort(~(pred==y)[te]); r=np.cumsum(e)/np.arange(1,len(e)+1); out[rule]['oracle']=dict(aurc=float(r.mean()))

# ---- 3. a simple, readable flag: uncertain if prob_share < t. Pick t on train, report on test.
def flag_stats(pred,flag,m):
    yy=y[m]; pp=pred[m]; f=flag[m]; err=pp!=yy
    r=dict(flag_rate=f.mean(),err_caught=(f&err).sum()/max(err.sum(),1),acc_all=1-err.mean(),acc_kept=1-err[~f].mean(),
           acc_flagged=1-err[f].mean())
    for c in CL: r[f'flag_{c}']=f[yy==c].mean()                # share of true class flagged
    for a,b in [('eq','su'),('px','su'),('su','px'),('su','eq')]:   # share of each error type caught
        m2=(yy==a)&(pp==b); r[f'caught_{a}->{b}']=f[m2].mean() if m2.any() else np.nan
    kept=~f; r['macroF1_kept']=np.mean([2*((pp==c)&(yy==c)&kept).sum()/max(((pp==c)&kept).sum()+((yy==c)&kept).sum(),1) for c in CL])
    return r
grid=[]
for rule,pred in P.items():
    for t in np.round(np.arange(0.40,0.86,0.05),2):
        f=F.prob_share.values<t
        a=flag_stats(pred,f,tr); b=flag_stats(pred,f,te)
        grid.append(dict(rule=rule,t=t,**{'tr_'+k:v for k,v in a.items() if k in('flag_rate','err_caught')},**b))
G=pd.DataFrame(grid); pd.set_option('display.width',250); print(G.round(3).to_string())
G.to_csv('data/label_rules/flag_grid.csv',index=False)

# by station count: flag rate and error rate per bin (test, sum_prob, t chosen below)
nb=pd.cut(F.nsta,[2,4,6,8,100],labels=['3-4','5-6','7-8','9+']).values
json.dump(dict(disagree=dis,aurc=out,curves={f'{r}|{k}':v for (r,k),v in curves.items()},
               nbins={str(b):dict(n=int(((nb==b)&te).sum()),
                     err_sum=float((P['sum_prob'][(nb==b)&te]!=y[(nb==b)&te]).mean()),
                     err_vote=float((P['vote_maxprob'][(nb==b)&te]!=y[(nb==b)&te]).mean())) for b in ['3-4','5-6','7-8','9+']}),
          open('data/label_rules/confidence_results.json','w'),default=float)
import pickle; pickle.dump(dict(F=F,y=y,te=te,P=P),open('data/label_rules/confidence_feats.pkl','wb'))
