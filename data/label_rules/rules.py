# Event-label aggregation rules: turn per-station QuakeXNet scores into one event label.
# Input arrays have shape (events, stations, 3) for classes CL; 0 = class did not fire at that station.
import numpy as np, pandas as pd
CL=np.array(['eq','px','su'])

def to_arrays(S, ids):
    """S: rows (id, station, class, maxp, auc, meanp) -> dict of (len(ids), nsta, 3) arrays."""
    S=S[S['class'].isin(CL)]
    st=sorted(S.station.unique()); si={s:i for i,s in enumerate(st)}; ii={k:i for i,k in enumerate(ids)}
    S=S[S.iloc[:,0].isin(ii)]
    e=S.iloc[:,0].map(ii).values; s=S.station.map(si).values; c=pd.Categorical(S['class'],CL).codes
    out={}
    for f in ['maxp','auc','meanp']:
        a=np.zeros((len(ids),len(st),3)); a[e,s,c]=S[f].values; out[f]=a
    return out

def votes(A):
    p=A['maxp']; fired=p.max(2)>0
    win=np.where(fired[...,None],(p==p.max(2,keepdims=True)),False)
    return win.sum(1).astype(float)   # (events,3) vote counts

def label_from(score, prefer=None):
    """argmax; prefer: secondary score used to break exact ties."""
    if prefer is not None: score=score+1e-6*prefer/ (np.abs(prefer).max()+1e-12)
    return CL[score.argmax(1)]

RULES={
 # old: majority vote, ties alphabetical (eq<px<su)
 'vote_alpha':  lambda A: CL[(votes(A)-1e-6*np.arange(3)).argmax(1)],
 # current final_class: majority vote, ties -> highest single-station max_prob
 'vote_maxprob':lambda A: label_from(votes(A), A['maxp'].max(1)),
 # votes weighted by the winning station probability
 'vote_weighted':lambda A: label_from(votes(A)*0+ (A['maxp']*(A['maxp']==A['maxp'].max(2,keepdims=True))*(A['maxp']>0)).sum(1)),
 # sum of max_prob over all stations, every class that fired counts (soft vote)
 'sum_prob':    lambda A: label_from(A['maxp'].sum(1)),
 # mean over stations, same as sum_prob up to a constant -> identical ranking; kept as max-of-max instead
 'max_prob':    lambda A: label_from(A['maxp'].max(1)),
 'sum_meanprob':lambda A: label_from(A['meanp'].sum(1)),
 'sum_auc':     lambda A: label_from(A['auc'].sum(1)),
 # naive-Bayes style: sum of log prob, class that did not fire gets floor eps
 'log_prob':    lambda A: label_from(np.log(np.maximum(A['maxp'],0.05)).sum(1)),
}

def features(A):
    v=votes(A); n=np.maximum(v.sum(1,keepdims=True),1)
    return np.hstack([v/n, A['maxp'].sum(1)/n, A['maxp'].max(1), np.log(A['maxp'].sum(1)+1e-3), np.log(n)])
