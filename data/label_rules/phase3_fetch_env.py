# Phase 3 data: re-fetch the Z waveforms behind the Phase 2 events and keep a compact energy envelope, so SNR can be
# measured around each detection (origin-blind) instead of around the PNSN origin. QuakeXNet is not re-run: the
# Phase 2 probability curves in phase2/ev/ are reused. Per station we store the mean square of the 1-20 Hz Z trace
# in 1 s bins over [t0-400, t0+300] (same filter as phase2_fetch.snr). Run with the `surface` env. Resumable.
#   python data/label_rules/phase3_fetch_env.py [--limit N]
import os, sys, glob, argparse, pickle, warnings, numpy as np, obspy
from concurrent.futures import ThreadPoolExecutor
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
warnings.filterwarnings('ignore')
ap=argparse.ArgumentParser(); ap.add_argument('--limit',type=int,default=None); args=ap.parse_args()
IN='data/label_rules/phase2/ev'; OUT='data/label_rules/phase3/env'; os.makedirs(OUT,exist_ok=True)
PRE,POST=400,300
INV=pickle.load(open('data/label_rules/phase2/inventory.pkl','rb'))

from pnwstore import WaveformClient
pnw=WaveformClient(); fdsn=Client('IRIS')
def fetch(net,sta,chn,t0):
    """Same source order and location preference as phase2_fetch.fetch, Z component only."""
    try: st=pnw.get_waveforms(network=net,station=sta,channel=chn+'Z',location='*',starttime=t0-PRE,endtime=t0+POST)
    except Exception: st=obspy.Stream()
    if not len(st):
        try: st=fdsn.get_waveforms(net,sta,'*',chn+'Z',t0-PRE,t0+POST)
        except Exception: return None
    if not len(st): return None
    pref=["","00","01","--"]; best=min({tr.stats.location for tr in st},key=lambda l:pref.index(l) if l in pref else 999)
    st=obspy.Stream([tr for tr in st if tr.stats.location==best])
    try:
        for tr in st:
            if tr.stats.sampling_rate!=100: tr.resample(100.0)
        st.sort(); st.merge(method=1,fill_value=0,interpolation_samples=0)
    except Exception: return None
    return st

def envelope(st,t0):
    tr=st[0].copy(); tr.detrend('demean'); tr.taper(0.02)
    try: tr.filter('bandpass',freqmin=1,freqmax=20,corners=4,zerophase=True)
    except Exception: return None
    fs=tr.stats.sampling_rate; x=tr.data.astype(float)**2; off=float(tr.stats.starttime-t0)
    # bin k covers [-PRE+k, -PRE+k+1) s relative to t0; NaN where there is no data
    ms=np.full(PRE+POST,np.nan,dtype=np.float32)
    for k in range(PRE+POST):
        i,j=int((-PRE+k-off)*fs),int((-PRE+k+1-off)*fs)
        if i>=0 and j<=len(x) and j>i: ms[k]=x[i:j].mean()
    return ms

files=sorted(glob.glob(IN+'/*.pkl'))
if args.limit: files=files[:args.limit]
pool=ThreadPoolExecutor(12)
for k,f in enumerate(files):
    o=f'{OUT}/{os.path.basename(f)}'
    if os.path.exists(o): continue
    e=pickle.load(open(f,'rb')); t0=UTCDateTime(e['t'].replace(' ','T').split('+')[0])
    def one(r):
        st=fetch(r['net'],r['sta'],r['chn'],t0)
        return None if st is None or not len(st) else envelope(st,t0)
    envs=list(pool.map(one,e['recs']))
    out={r['sta']:m for r,m in zip(e['recs'],envs) if m is not None}
    pickle.dump(dict(lid=e['lid'],t0_bin=-PRE,ms=out),open(o,'wb'))
    if k%50==0: print(k,e['t'],e['etype'],len(e['recs']),'recs',len(out),'with env',flush=True)
print('done')
