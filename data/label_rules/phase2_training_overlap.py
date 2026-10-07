# Step 2: which Phase 2 sample events were in QuakeXNet v3 training/test (approximate saved split, see
# PNW_Seismic_Event_Classification/data/common_*_data_id.npy). eq/px match by uw evid; su match by time to the
# PNW-ML exotic set (PNSN internal ids), nearest trace_start within 60 s. Then re-score Phase 2 baseline and best
# variant on events NOT seen in training. amploc env.
import numpy as np, pandas as pd, json, re, pickle
P='/home/ak287/PNW_Seismic_Event_Classification/'
L=lambda f: np.load(f,allow_pickle=True)
def ev(a): return {str(x).split('_')[0] for x in a if '_noise_' not in str(x)}
tr=L(P+'data/common_train_data_id.npy'); te=L(P+'data/common_test_data_id.npy')
pools=np.concatenate([L(P+f'deep_learning/notebooks/id_{c}.npy') for c in ['eq','exp','su']])
add=pd.read_csv(P+'data/additional_surface_events_good_snr.csv')
TR=ev(tr)|ev(json.load(open(P+'data/new_curated_surface_event_ids.json')))|set(add.event_id.astype(str)); TE=ev(te); POOL=ev(pools)|TR|TE
X=pd.read_csv(P+'data/pnw_ml/exotic_metadata.csv',usecols=['event_id','source_type','trace_start_time'])
X=X[X.source_type=='surface event']; XT=pd.to_datetime(X.trace_start_time,utc=True).groupby(X.event_id).min().sort_values()
S=pd.read_csv('data/label_rules/phase2/sample.csv'); S['t']=pd.to_datetime(S.t,utc=True,format='mixed')
S['uw']=S.evid.astype(str).map(lambda e:'uw'+re.sub(r'\D','',e))
m=pd.merge_asof(S.sort_values('t'),XT.rename('ts').reset_index().rename(columns={'event_id':'pnsn'}),left_on='t',right_on='ts',
                direction='nearest',tolerance=pd.Timedelta('60s')).set_index('lid').reindex(S.lid)
S['pnsn']=np.where(S.etype=='su',m.pnsn.values,None)
fl=lambda ids: S.uw.isin(ids)|S.pnsn.isin(ids)
S['in_train']=fl(TR); S['in_test']=fl(TE); S['in_pool']=fl(POOL); S['seen']=S.in_train|S.in_test
S['period']=np.where(S.t.dt.year<=2017,'2010-17','2018-22')
pd.set_option('display.width',200)
print(S.groupby(['period','etype'])[['in_train','in_test','in_pool']].mean().round(3))
S.drop(columns='uw').to_csv('data/label_rules/phase2/training_overlap.csv',index=False)

# re-score on unseen events: Phase 2 analysis labels (origin-aware) + origin-blind labels
src=open('data/label_rules/phase2_analyze.py').read(); exec(src[:src.index("evaluate('baseline'")])
unseen=E.lid.map(S.set_index('lid').seen).fillna(False).values==False
cfgs={'baseline':BASE,'peak[-20,60]+snr_w10':dict(BASE,assoc='peak',lo=-20,hi=60,snr_w=10)}
for nm,c in cfgs.items():
    lab,sc,n=run(c)
    for sub,mk in [('all test',te),('test seen',te&~unseen),('test unseen',te&unseen)]:
        r=metrics(mk,lab,sc,n); print(f'{nm:22s} {sub:12s} n={mk.sum():4d} acc={r["acc"]:.3f} F1={r["macro_f1"]:.3f} px>su={r["px>su"]:.3f} eq>su={r["eq>su"]:.3f} su>px={r["su>px"]:.3f}')
for c in CL:
    for sub,mk in [('seen',te&~unseen),('unseen',te&unseen)]:
        mm=mk&(y==c); lab,_,_=run(BASE) if c=='eq' else (lab,0,0)
