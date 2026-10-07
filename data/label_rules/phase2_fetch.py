# Phase 2 data: re-run QuakeXNet around a stratified sample of PNSN-labelled events (2010-2022, pnwstore) and keep
# full per-station probability curves plus a waveform SNR, so detection thresholds, association and labelling
# rules can be tested offline. Run with the `surface` env. Resumable: one pickle shard per event.
#   python data/label_rules/phase2_fetch.py [--limit N]
import os, sys, json, argparse, pickle, warnings, numpy as np, pandas as pd, obspy
from concurrent.futures import ThreadPoolExecutor
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
warnings.filterwarnings('ignore')
sys.path.insert(0,'src')
from load_model import load_quakexnet
ap=argparse.ArgumentParser(); ap.add_argument('--limit',type=int,default=None); args=ap.parse_args()
OUT='data/label_rules/phase2'; os.makedirs(OUT+'/ev',exist_ok=True)
EXCL=("DF","HDF","LDF","BDF","EDF","LDO","LKO","LWS","LWD","LRI","LDI","VM","LD")
BOX=dict(minlatitude=46.720263,maxlatitude=47.019890,minlongitude=-122.058695,maxlongitude=-121.490260)
PRE,POST=400,300                    # fetch [t0-PRE, t0+POST]

# ---- sample: all px, 1200 su, 1200 eq from the labelled set (>=3 stations), 2010-2022
smp=OUT+'/sample.csv'
if not os.path.exists(smp):
    U=pd.read_pickle('data/label_rules/uncertainty_scores.pkl'); U=U[U.t.dt.year<=2022]
    rng=np.random.default_rng(42)
    parts=[U[U.etype=='px']]+[U[U.etype==c].sample(min(1200,(U.etype==c).sum()),random_state=42) for c in ['su','eq']]
    S=pd.concat(parts)[['lid','evid','etype','t']].sort_values('t'); S.to_csv(smp,index=False)
S=pd.read_csv(smp,parse_dates=['t'])
if args.limit: S=S.head(args.limit)
print('events',len(S),S.etype.value_counts().to_dict(),flush=True)

# ---- station inventory for the whole period, once
invp=OUT+'/inventory.pkl'
if not os.path.exists(invp):
    inv=Client('IRIS').get_stations(network='*',starttime=UTCDateTime(2010,1,1),endtime=UTCDateTime(2023,1,1),level='channel',**BOX)
    rows=[]
    for net in inv:
        for sta in net:
            for c in sta.channels:
                if c.code.endswith('Z') and not c.code.startswith(EXCL):
                    rows.append(dict(net=net.code,sta=sta.code,chn=c.code,lat=sta.latitude,lon=sta.longitude,
                                     start=c.start_date.timestamp,end=(c.end_date or UTCDateTime(2099,1,1)).timestamp))
    pickle.dump(pd.DataFrame(rows),open(invp,'wb'))
INV=pickle.load(open(invp,'rb'))
def stations_at(t):
    a=INV[(INV.start<=t)&(INV.end>=t)&(INV.net!='SY')].sort_values(['net','sta','chn'])
    return a.drop_duplicates(['net','sta'],keep='first')          # first alphabetical Z channel, as in production

from pnwstore import WaveformClient
pnw=WaveformClient()
fdsn=Client('IRIS')
def fetch(row,t0):
    try:
        st=pnw.get_waveforms(network=row.net,station=row.sta,channel=row.chn[:2]+'*',location='*',starttime=t0-PRE,endtime=t0+POST)
    except Exception: st=obspy.Stream()
    if not len(st):                     # production falls back to IRIS when pnwstore has nothing
        try: st=fdsn.get_waveforms(row.net,row.sta,'*',row.chn[:2]+'*',t0-PRE,t0+POST)
        except Exception: return None
    if not len(st): return None
    pref=["","00","01","--"]; seen={}
    for tr in st:
        c,l=tr.stats.channel,tr.stats.location
        if c not in seen or (pref.index(l) if l in pref else 999)<(pref.index(seen[c]) if seen[c] in pref else 999): seen[c]=l
    st=obspy.Stream([tr for tr in st if tr.stats.location==seen[tr.stats.channel]])
    try:
        for tr in st:
            if tr.stats.sampling_rate!=100: tr.resample(100.0)
        st.sort(); st.merge(method=1,fill_value=0,interpolation_samples=0)
    except Exception: return None
    return st

def snr(st,t0):
    """Z, 1-20 Hz. Noise: median 5 s RMS in [t0-350, t0-80]. Signal: max 5 s RMS in [t0-20, t0+90]."""
    z=st.select(component='Z')
    if not len(z): return np.nan,np.nan
    tr=z[0].copy(); tr.detrend('demean'); tr.taper(0.02)
    try: tr.filter('bandpass',freqmin=1,freqmax=20,corners=4,zerophase=True)
    except Exception: return np.nan,np.nan
    fs=tr.stats.sampling_rate; x=tr.data.astype(float); ts=float(tr.stats.starttime-t0); n=int(5*fs)
    def rms(a,b):
        i,j=int((a-ts)*fs),int((b-ts)*fs); i=max(i,0); seg=x[i:j]
        if len(seg)<n: return np.array([])
        m=len(seg)//n; return np.sqrt((seg[:m*n].reshape(m,n)**2).mean(1))
    nz=rms(-350,-80); sg=rms(-20,90)
    if not len(nz) or not len(sg) or np.median(nz)==0: return np.nan,np.nan
    return float(sg.max()/np.median(nz)),float(np.median(nz))

import torch
model=load_quakexnet(device='cuda' if torch.cuda.is_available() else None)
pool=ThreadPoolExecutor(8)
for k,r in enumerate(S.itertuples()):
    f=f'{OUT}/ev/{r.lid}.pkl'
    if os.path.exists(f): continue
    t0=UTCDateTime(str(r.t).replace(' ','T').split('+')[0]); stas=stations_at(t0.timestamp)
    sts=list(pool.map(lambda row:fetch(row,t0),list(stas.itertuples())))
    recs=[]
    for row,st in zip(stas.itertuples(),sts):
        if st is None or not len(st): continue
        if sum(tr.stats.npts for tr in st)<0.5*(PRE+POST)*100: continue
        try: ann=model.annotate(st,stride=500)
        except Exception as e: print('ann fail',row.sta,e); continue
        P={}
        for c in ['eq','px','no','su']:
            a=ann.select(channel=f'QuakeXNet_{c}')
            if len(a): P[c]=a[0].data.astype(np.float32); P['t']=np.array([float(a[0].stats.starttime-t0)+10*i for i in range(a[0].stats.npts)],dtype=np.float32)
        if 't' not in P: continue
        s,nz=snr(st,t0)
        recs.append(dict(sta=row.sta,net=row.net,chn=row.chn[:2],snr=s,noise=nz,**P))
    pickle.dump(dict(lid=r.lid,etype=r.etype,t=str(r.t),recs=recs),open(f,'wb'))
    if k%25==0: print(k,r.t,r.etype,len(stas),'stations',len(recs),'with data',flush=True)
print('done')
