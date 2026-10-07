# Season and time-of-day of near-summit groups (full pools, not the waveform sample).
# Small su (D) is the control: same place, same size, same station uptime, so A/D and E/D ratios
# cancel detection-efficiency effects (winter outages, daytime noise).
import pandas as pd, numpy as np
from scipy.stats import chi2_contingency
SP='/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/c560f49b-55e3-4adc-8ccc-d99910dd6b87/scratchpad/wf3/'
X=pd.read_csv(SP+'populations.csv'); B=pd.read_csv(SP+'populations_B.csv')
X=pd.concat([X,B.rename(columns={'evid':'event_id','dist':'dist_from_summit_km'})])
X['loc']=pd.to_datetime(X.tu,utc=True,format='ISO8601').dt.tz_convert('America/Los_Angeles')
X['month']=X['loc'].dt.month; X['hour']=X['loc'].dt.hour; X['year']=X['loc'].dt.year
X['work']=X.hour.between(8,16)&(X['loc'].dt.dayofweek<5)
season={12:'DJF',1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON'}
X['season']=X.month.map(season)
X['hbin']=pd.cut(X.hour,[0,4,8,12,16,20,24],right=False,labels=['00-04','04-08','08-12','12-16','16-20','20-24'])
G=['A','E','D','SU_all','B']
pd.set_option('display.width',200)
print('n:',X.group.value_counts().reindex(G).to_dict())
print('\nweekday 08-17 share (uniform .268):',X.groupby('group').work.mean().reindex(G).round(3).to_dict())
for col,order in [('season',['DJF','MAM','JJA','SON']),('hbin',None),('month',range(1,13))]:
    T=pd.crosstab(X.group,X[col],normalize='index').reindex(G)
    if order is not None: T=T[list(order)]
    print(f'\n--- share by {col} ---'); print(T.round(3).to_string())
    for g in ['A','E']:
        R=(T.loc[g]/T.loc['D']).round(2); print(f'{g}/D ratio:',R.to_dict())
for g in ['A','E']:
    for col in ['season','hbin']:
        c=pd.crosstab(X[X.group.isin([g,'D'])].group,X[X.group.isin([g,'D'])][col])
        print(f'chi2 {g} vs D on {col}: p=%.2g'%chi2_contingency(c)[1])
c=pd.crosstab(X[X.group.isin(['A','E'])].group,X[X.group.isin(['A','E'])].season); print('chi2 A vs E season: p=%.2g'%chi2_contingency(c)[1])
c=pd.crosstab(X[X.group.isin(['A','E'])].group,X[X.group.isin(['A','E'])].hbin); print('chi2 A vs E hour: p=%.2g'%chi2_contingency(c)[1])
print('\nper-year counts:'); print(pd.crosstab(X.group,X.year).reindex(G).to_string())
X.to_pickle(SP+'season_X.pkl')
