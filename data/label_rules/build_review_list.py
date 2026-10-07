# (a) calibrate the winning score (margin_x_sqrtn) to P(label correct) with isotonic regression fit on 2010-18,
#     check reliability on 2019-26; (b) write the confident-but-wrong review list (all years).
import pandas as pd, numpy as np, json
from sklearn.isotonic import IsotonicRegression
U=pd.read_pickle('data/label_rules/uncertainty_scores.pkl'); L=pd.read_pickle('data/label_rules/pnsn_labels.pkl')
S=pd.read_pickle('data/label_rules/labeled_station_scores.pkl')
U=U.merge(L[['lid','lat','lon','mag','dist']],on='lid')
Q=pd.read_csv('data/label_rules/pnsn_eq_100km.csv',usecols=['id','depth','magType']).rename(columns={'id':'evid'})
U=U.merge(Q,on='evid',how='left')
err=(U.pred!=U.etype).values; c=U.margin_x_sqrtn.values; tr=~U.test.values; te=U.test.values
iso=IsotonicRegression(out_of_bounds='clip',y_min=0,y_max=1).fit(c[tr],~err[tr]); U['p_correct']=iso.predict(c)
rel=[]
for lo,hi in [(0,.6),(.6,.7),(.7,.8),(.8,.9),(.9,.95),(.95,1.01)]:
    m=te&(U.p_correct>=lo)&(U.p_correct<hi)
    if m.sum(): rel.append(dict(bin=f'{lo:.2f}-{min(hi,1):.2f}',n=int(m.sum()),pred=float(U.p_correct[m].mean()),obs=float(1-err[m].mean())))
R=pd.DataFrame(rel); print(R.round(3)); ece=float((R.n*(R.pred-R.obs).abs()).sum()/R.n.sum()); print('ECE test',round(ece,4))
# score thresholds that match P(correct) levels, for the write-up
xs=np.linspace(0,5,501); pc=iso.predict(xs); thr={str(q):float(xs[np.argmax(pc>=q)]) for q in [0.7,0.8,0.9,0.95]}; print('score for P(correct)>=',thr)
# confident-but-wrong: more confident than 75% of correctly labelled events
cut=float(np.quantile(c[~err],0.25)); U['cw']=err&(c>=cut)
U['tier']=np.where(c>=np.quantile(c[~err],0.5),'very confident','confident')
t=U.t.dt.tz_convert('US/Pacific'); U['local_time']=t.dt.strftime('%Y-%m-%d %H:%M %a'); U['workhour']=((t.dt.dayofweek<5)&t.dt.hour.between(8,16)).values
sta=S[S.lid.isin(U.lid[U.cw])].sort_values('maxp',ascending=False).groupby('lid').apply(
    lambda g:' '.join(f"{r.station}:{r['class']}{r.maxp:.2f}" for _,r in g.drop_duplicates('station').iterrows()))
W=U[U.cw].copy(); W['stations']=W.lid.map(sta)
W['evid']=W.evid.astype(str).map(lambda e:e if e.startswith('uw') else 'uw'+e)
W['url']='https://earthquake.usgs.gov/earthquakes/eventpage/'+W.evid
hint={('eq','su'):'eq->su',('eq','px'):'eq->px',('px','su'):'px->su',('su','px'):'su->px',('px','eq'):'px->eq',('su','eq'):'su->eq'}
W['error']=[hint[(a,b)] for a,b in zip(W.etype,W.pred)]
def why(r):
    if r.error=='eq->su' and r.depth<=-1.5: return 'PNSN eq located >1.5 km above sea level (upper edifice / ice): model may be right'
    if r.error=='eq->px' and r.workhour: return 'weekday work-hour timing: possible unlabelled blast'
    if r.error=='px->su': return 'PNSN blast; blasting hours support PNSN' if r.workhour else 'PNSN blast outside work hours: check'
    if r.error=='su->px': return 'off-hours, near summit: PNSN su likely right' if not r.workhour else 'work-hour su called px: check'
    return ''
W['hint']=W.apply(why,axis=1)
cols=['error','tier','hint','evid','url','local_time','workhour','dist','depth','mag','magType','lat','lon','n_stations','margin_x_sqrtn','p_correct','stations']
W=W.sort_values(['error','margin_x_sqrtn'],ascending=[True,False])[cols]
W.round(3).to_csv('data/label_rules/confident_wrong_review.csv',index=False)
print(len(W)); print(W.groupby(['error','hint']).size())
U.drop(columns=['cw']).to_pickle('data/label_rules/uncertainty_scores.pkl')
json.dump(dict(reliability=rel,ece=ece,thr=thr,cut=cut,summary=W.groupby(['error','hint']).size().reset_index().values.tolist(),
  sample=W.head(400).drop(columns=['stations']).round(3).astype(str).to_dict('records')),open('data/label_rules/review_summary.json','w'),default=float)
