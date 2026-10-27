# Data for the "Kahani" timeline in dashboard/association (one figure per step). amploc env, run from the repo root.
# Inputs: located catalog (data/catalog_output/enveloc_located_all_relabeled.csv), the px waveform review
# (data/px_review/wave_*.pkl, season_X.pkl; metrics recomputed as in src/review/px_waveform_comparison/plot_200.py),
# label-rule outputs (rule_scores_test.csv, rule_summit_px.csv, assoc_variants.csv, phase2/*.csv, phase3/results.csv),
# the GPU run log (data/detection_gpu/run_log.csv) and the atlas basemap (dashboard/web/basemap_*.jpg).
# Outputs: data/label_rules/story.json, dashboard/association/story_basemap_{light,dark}.jpg
import json, pickle, math, numpy as np, pandas as pd
from scipy.signal import hilbert
from scipy.stats import mannwhitneyu
from PIL import Image
OUT={}
SLAT,SLON=46.85194,-121.76009; KX=111.32*math.cos(math.radians(SLAT)); KY=110.57; R=25

# --- step 1/3: px share on a 1 km grid around the summit, before (most_common_class) and after (final_class) the tie fix
d=pd.read_csv('data/catalog_output/enveloc_located_all_relabeled.csv',usecols=['enveloc_latitude','enveloc_longitude','dist_from_summit_km','most_common_class','final_class'])
d['x']=(d.enveloc_longitude-SLON)*KX; d['y']=(d.enveloc_latitude-SLAT)*KY
w=d[(d.x.abs()<R)&(d.y.abs()<R)].copy(); w['gx']=np.floor(w.x).astype(int); w['gy']=np.floor(w.y).astype(int)
g=w.groupby(['gx','gy']).agg(n=('x','size'),p0=('most_common_class',lambda s:(s=='px').sum()),p1=('final_class',lambda s:(s=='px').sum())).reset_index()
OUT['grid']=g[g.n>=5].values.tolist()
b=np.arange(0,31,1); d['db']=pd.cut(d.dist_from_summit_km,b,right=False,labels=b[:-1])
c=d.groupby('db',observed=True).agg(n=('x','size'),p0=('most_common_class',lambda s:(s=='px').mean()),p1=('final_class',lambda s:(s=='px').mean()))
OUT['dist']=[[int(k),int(r.n),round(r.p0,4),round(r.p1,4)] for k,r in c.iterrows()]
n5=d[d.dist_from_summit_km<=5]
OUT['n']=dict(all=len(d),px0=int((d.most_common_class=='px').sum()),px1=int((d.final_class=='px').sum()),
              in5=len(n5),in5px0=int((n5.most_common_class=='px').sum()),in5px1=int((n5.final_class=='px').sum()))
# basemap crop: +-R km around the summit from the z11 atlas basemap (x0=327, y0=718 tiles)
Z,X0,Y0=11,327,718; WORLD=256*2**Z
mx=lambda lon:(lon+180)/360*WORLD-X0*256
my=lambda lat:(1-math.log(math.tan(math.radians(lat))+1/math.cos(math.radians(lat)))/math.pi)/2*WORLD-Y0*256
box=(mx(SLON-R/KX),my(SLAT+R/KY),mx(SLON+R/KX),my(SLAT-R/KY))
for nm in ('light','dark'):
    Image.open(f'dashboard/web/basemap_{nm}.jpg').crop(tuple(round(v) for v in box)).resize((640,640),Image.LANCZOS)\
        .save(f'dashboard/association/story_basemap_{nm}.jpg',quality=72,optimize=True,progressive=True)
st=json.load(open('dashboard/web/data.json'))['S']
OUT['sta']=[[s,round((o-SLON)*KX,2),round((a-SLAT)*KY,2)] for s,a,o in zip(st['sta'],st['lat'],st['lon'])
            if abs((o-SLON)*KX)<R and abs((a-SLAT)*KY)<R and s in ('RCM','RCS','OBSR','FMW','STAR','RER','LO2','LON','PARA','MILD','PANH','CLEV','RSU')]

# --- step 2: waveform groups A-E (same metrics as plot_200.py, SNR >= 5)
FS=100; rows=[]
for G in 'ABCDE':
    for wv in pickle.load(open(f'data/px_review/wave_{G}.pkl','rb')):
        x=np.asarray(wv['x'],float); env=np.convolve(np.abs(hilbert(x)),np.ones(FS)/FS,'same')
        p=int(np.argmax(env[:150*FS])); pk=env[p]; noise=np.percentile(env,10); th=max(0.2*pk,2*noise)
        on=p
        while on>0 and env[on]>th: on-=1
        en=p
        while en<len(env)-1 and env[en]>th: en+=1
        seg=x[max(on-FS,0):en+FS]; A=np.abs(np.fft.rfft(seg*np.hanning(len(seg)))); f=np.fft.rfftfreq(len(seg),1/FS)
        fi=np.log10(A[(f>=10)&(f<=20)].mean()/A[(f>=1)&(f<=5)].mean())
        e=np.full(100,np.nan)
        for k in range(100):                                  # 1 s envelope, -20..+80 s around the peak, peak = 1
            i=p+(k-20)*FS
            if 0<=i<len(env): e[k]=env[i]/pk
        rows.append(dict(g=G,sta=wv['sta'],snr=pk/noise,dur=(en-on)/FS,rise=(p-on)/FS,fi=fi,env=e,x=x,p=p))
Rw=pd.DataFrame(rows); Rw=Rw[Rw.snr>=5]
OUT['wf_n']=Rw.groupby('g').size().to_dict()
OUT['wf_env']={G:[[round(float(v),3) for v in np.nanpercentile(np.vstack(s.env),q,axis=0)] for q in (25,50,75)] for G,s in Rw.groupby('g')}
ex={}
for G,s in Rw.groupby('g'):                                   # 4 examples nearest the group's median duration, min/max per 0.2 s
    s=s.iloc[(s.dur-s.dur.median()).abs().argsort()[:4]]; ex[G]=[]
    for r in s.itertuples():
        a=r.x[max(r.p-30*FS,0):r.p+70*FS]; a=a/np.abs(a).max(); a=a[:len(a)//20*20].reshape(-1,20)
        ex[G].append(dict(sta=r.sta,dur=round(r.dur,1),mn=np.round(a.min(1),2).tolist(),mx=np.round(a.max(1),2).tolist()))
OUT['wf_ex']=ex
OUT['wf_m']={m:{G:np.round(s[m].values,3).tolist() for G,s in Rw.groupby('g')} for m in ('dur','rise','fi')}
pairs=[(m,a,b) for m in ('dur','rise','fi') for a,b in [('A','B'),('A','C'),('A','D'),('E','A'),('E','B'),('E','C'),('E','D')]]
ps=np.array([mannwhitneyu(Rw[Rw.g==a][m],Rw[Rw.g==b][m]).pvalue for m,a,b in pairs])
o=np.argsort(ps); adj=np.empty(len(ps)); run=0                # Holm step-down
for r,i in enumerate(o): run=max(run,min(1,(len(ps)-r)*ps[i])); adj[i]=run
OUT['wf_p']=[[m,a,b,float(p),float(q)] for (m,a,b),p,q in zip(pairs,ps,adj)]
s=pd.read_pickle('data/px_review/season_X.pkl')
OUT['month']={G:(t.month.value_counts(normalize=True).reindex(range(1,13),fill_value=0).round(4).tolist()) for G,t in s.groupby('group')}
OUT['work']={G:round(float(t.work.mean()),4) for G,t in s.groupby('group')}
OUT['month_n']=s.group.value_counts().to_dict()

# --- step 4: voting rules (test 2019-26) and summit px work-hour share
r=pd.read_csv('data/label_rules/rule_scores_test.csv'); sp=pd.read_csv('data/label_rules/rule_summit_px.csv').set_index('rule')
OUT['rules']=[dict(rule=x.rule,f1=round(x.macro_f1,4),pxsu=round(x.su_on_px,4),work=round(float(sp.px_workhour.get(x.rule,np.nan)),4),
                   share=round(float(sp.px_share.get(x.rule,np.nan)),4),eq=round(float(sp.eq_share.get(x.rule,np.nan)),4)) for x in r.itertuples()]
# --- step 5: Phase 1 window variants (test)
a=pd.read_csv('data/label_rules/assoc_variants.csv'); a=a[a.period=='test']
OUT['phase1']=[dict(rule=x['rule'],f1=round(x['macro_f1'],4),pxsu=round(x['px>su'],4),eqsu=round(x['eq>su'],4),nsta=round(x['mean_sta'],1)) for _,x in a.iterrows()]
# --- step 6/7: Phase 2 (origin-aware and origin-blind) and Phase 3 (detection SNR), test 2018-22
def rd(f,names=None):
    t=pd.read_csv(f); t=t[t.period=='test']
    return [dict(name=x['name'],f1=round(x['macro_f1'],4),pxsu=round(x['px>su'],4),eqsu=round(x['eq>su'],4),supx=round(x['su>px'],4)) for _,x in t.iterrows() if names is None or x['name'] in names]
OUT['p2_aware']=rd('data/label_rules/phase2/results_best.csv')
OUT['p2_blind']=rd('data/label_rules/phase2/results_assoc_blind.csv')
OUT['p2_combo']=rd('data/label_rules/phase2/results_combo.csv')
p3=pd.read_csv('data/label_rules/phase3/results.csv')
OUT['p3']=[dict(name=x['name'],period=x['period'],f1=round(x['macro_f1'],4),pxsu=round(x['px>su'],4)) for _,x in p3.iterrows() if x['period'].startswith('test')]
# --- step 8: GPU re-run per year
lg=pd.read_csv('data/detection_gpu/run_log.csv',usecols=['tag','status','n']); lg['y']=lg.tag.str[:4].astype(int)
OUT['gpu']=[[int(y),int((t.status=='ok').sum()),int((t.status=='fetch_error').sum()),int((~t.status.isin(['ok','fetch_error'])).sum()),int(t.n.fillna(0).sum())] for y,t in lg.groupby('y')]
json.dump(OUT,open('data/label_rules/story.json','w'),separators=(',',':'),default=float)
print({k:(len(v) if hasattr(v,'__len__') else v) for k,v in OUT.items()}); print(OUT['n']); print(OUT['wf_n'],OUT['work'])
