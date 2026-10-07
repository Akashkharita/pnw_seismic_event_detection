# Continuous uncertainty and mislabel score.
# score  = (top class summed prob - runner-up summed prob) / sqrt(n_stations)        [run_uncertainty.py]
# P(correct) = logistic(a + b*score), fit on 2010-18 PNSN-labelled events (smooth, monotone, no hard cut)
# uncertainty = 1 - P(correct)
# mislabel score (only where the model disagrees with the catalog label) = P(correct) of the model label,
#   i.e. how likely it is that the catalog label, not the model, is wrong.
import pandas as pd, numpy as np, json
from sklearn.linear_model import LogisticRegression
U=pd.read_pickle('data/label_rules/uncertainty_scores.pkl')
err=(U.pred!=U.etype).values; c=U.margin_x_sqrtn.values; tr=~U.test.values; te=U.test.values
lr=LogisticRegression(C=1e6).fit(c[tr,None],~err[tr]); a,b=float(lr.intercept_[0]),float(lr.coef_[0,0])
U['p_correct']=1/(1+np.exp(-(a+b*c))); U['uncertainty']=1-U.p_correct
rel=[]
for lo,hi in [(0,.5),(.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,.95),(.95,.98),(.98,1.01)]:
    m=te&(U.p_correct>=lo)&(U.p_correct<hi)
    if m.sum(): rel.append([f'{lo:.2f}-{min(hi,1):.2f}',int(m.sum()),round(float(U.p_correct[m].mean()),3),round(float(1-err[m].mean()),3)])
ece=sum(r[1]*abs(r[2]-r[3]) for r in rel)/sum(r[1] for r in rel)
print('a,b',a,b,'ECE test',round(ece,4)); [print(r) for r in rel]
# uncertainty distribution, train vs test, and by station count
print(U.groupby(pd.cut(U.n_stations,[3,5,9,15,40],right=False),observed=True).uncertainty.describe().round(3))
U['mislabel_score']=np.where(err,U.p_correct,np.nan)
print('disagreements',err.sum()); print(pd.Series(U.mislabel_score[err]).describe().round(3))
print('mislabel>=0.9',(U.mislabel_score>=0.9).sum(),' >=0.8',(U.mislabel_score>=0.8).sum())
U.to_pickle('data/label_rules/uncertainty_scores.pkl')
json.dump(dict(a=a,b=b,ece=ece,rel=rel),open('data/label_rules/calibration.json','w'))
