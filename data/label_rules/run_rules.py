import numpy as np, pandas as pd, json, sys
sys.path.insert(0,'data/label_rules'); from rules import *
from sklearn.linear_model import LogisticRegression
rng=np.random.default_rng(0)
L=pd.read_pickle('data/label_rules/pnsn_labels.pkl'); S=pd.read_pickle('data/label_rules/labeled_station_scores.pkl')
n=S.groupby('lid').station.nunique(); L['n']=L.lid.map(n).fillna(0)
keep=((L.etype=='eq')&(L.dist<=75))|((L.etype=='px')&L.dist.between(10,100))|((L.etype=='su')&(L.dist<=20))
K=L[keep&(L.n>=3)].reset_index(drop=True)
A=to_arrays(S[['lid','station','class','maxp','auc','meanp']],K.lid.values)
y=K.etype.values; tr=(K.t.dt.year<=2018).values; te=~tr
print('train',pd.Series(y[tr]).value_counts().to_dict(),'test',pd.Series(y[te]).value_counts().to_dict())

def sub(A,m): return {k:v[m] for k,v in A.items()}
def metrics(y,p):
    r={}
    for c in CL:
        tp=((p==c)&(y==c)).sum(); r[c+'_rec']=tp/max((y==c).sum(),1); r[c+'_prec']=tp/max((p==c).sum(),1)
        r[c+'_f1']=2*r[c+'_prec']*r[c+'_rec']/max(r[c+'_prec']+r[c+'_rec'],1e-9)
    r['macro_f1']=np.mean([r[c+'_f1'] for c in CL])
    r['px_on_su']=((p=='px')&(y=='su')).sum()/(y=='su').sum()   # true su called px
    r['su_on_px']=((p=='su')&(y=='px')).sum()/(y=='px').sum()   # true blasts called su
    r['eq_on_su']=((p=='eq')&(y=='su')).sum()/(y=='su').sum()
    return r

preds={}
for k,f in RULES.items(): preds[k]=f(A)
# tuned rules: per-class additive bias on a base score, grid-searched on train for macro F1
def tune(base, grid):
    best=None
    for bp in grid:
        for bs in grid:
            p=CL[(base[tr]+np.array([0,bp,bs])).argmax(1)]
            f=metrics(y[tr],p)['macro_f1']
            if best is None or f>best[0]: best=(f,bp,bs)
    return best
base_v=votes(A)/np.maximum(votes(A).sum(1,keepdims=True),1)+1e-6*A['maxp'].max(1)
bv=tune(base_v,np.round(np.arange(-0.5,0.51,0.025),3)); preds['vote_frac+bias']=CL[(base_v+np.array([0,bv[1],bv[2]])).argmax(1)]
nn=np.maximum((A['maxp']>0).any(2).sum(1,keepdims=True),1); base_s=A['maxp'].sum(1)/nn
bs_=tune(base_s,np.round(np.arange(-0.5,0.51,0.025),3)); preds['sum_prob+bias']=CL[(base_s+np.array([0,bs_[1],bs_[2]])).argmax(1)]
base_l=np.log(np.maximum(A['maxp'],0.05)).sum(1)/nn
bl=tune(base_l,np.round(np.arange(-1.5,1.51,0.05),3)); preds['log_prob+bias']=CL[(base_l+np.array([0,bl[1],bl[2]])).argmax(1)]
X=features(A); lr=LogisticRegression(max_iter=2000,class_weight='balanced').fit(X[tr],y[tr]); preds['logistic']=lr.predict(X)
biases={'vote_frac+bias':bv,'sum_prob+bias':bs_,'log_prob+bias':bl}
print('biases (macroF1_train, b_px, b_su):',biases)

rows=[]
for k,p in preds.items():
    m=metrics(y[te],p[te]); m['rule']=k
    # bootstrap CI of macro F1 difference vs current rule
    d=[]; idx=np.where(te)[0]
    for _ in range(300):
        b=rng.choice(idx,len(idx)); d.append(metrics(y[b],p[b])['macro_f1']-metrics(y[b],preds['vote_maxprob'][b])['macro_f1'])
    m['dF1_lo'],m['dF1_hi']=np.percentile(d,[2.5,97.5]); rows.append(m)
T=pd.DataFrame(rows).set_index('rule').sort_values('macro_f1',ascending=False)
pd.set_option('display.width',250); print(T.round(3).to_string())
T.to_csv('data/label_rules/rule_scores_test.csv')
cm={k:pd.crosstab(pd.Series(y[te],name='true'),pd.Series(p[te],name='pred')).reindex(index=CL,columns=CL,fill_value=0).values.tolist() for k,p in preds.items()}
json.dump(dict(cm=cm,biases={k:list(map(float,v)) for k,v in biases.items()},n_train=int(tr.sum()),n_test=int(te.sum()),
  lr_coef=lr.coef_.tolist(),lr_classes=lr.classes_.tolist()),open('data/label_rules/rule_results.json','w'))
import pickle; pickle.dump(dict(lr=lr,biases=biases),open('data/label_rules/tuned.pkl','wb'))
