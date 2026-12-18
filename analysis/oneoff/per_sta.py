import sys; sys.path.insert(0,'src/trends'); sys.path.insert(0,'src/retrain')
import pandas as pd, numpy as np
from drift_review import events
from pair_trend import CACHE
E,cut=events()
Q=pd.read_parquet(CACHE); Q=Q[Q.id.isin(set(E.id))].merge(E[['id','year']],on='id')
Q['top']=np.array(['eq','px','su'])[Q[['p_eq','p_px','p_su']].to_numpy().argmax(1)]
for s,g in Q.groupby('station'):
    print(s, 'share su by own vote:', ' '.join(f"{y%100}:{v:.2f}" for y,v in g.groupby('year').top.apply(lambda x:(x=='su').mean()).items()))
    print(s, 'median p_su:         ', ' '.join(f"{y%100}:{v:.2f}" for y,v in g.groupby('year').p_su.median().items()))
    print(s, 'share px by own vote:', ' '.join(f"{y%100}:{v:.2f}" for y,v in g.groupby('year').top.apply(lambda x:(x=='px').mean()).items()))
