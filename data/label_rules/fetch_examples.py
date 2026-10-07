# Fetch waveforms for a handful of example events, rerun QuakeXNet on them and save compact traces for the
# pipeline explainer page: Z-trace min/max envelopes, per-class probability curves (raw and smoothed),
# per-station detections, and station coordinates. Run with the `surface` env (torch + seisbench + pnwstore).
import sys, json, numpy as np, pandas as pd, obspy, warnings
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
warnings.filterwarnings('ignore')
sys.path.insert(0,'src')
from load_model import load_quakexnet
from detect import smooth_moving_avg, detect_event_windows

EXCL=("DF","HDF","LDF","BDF","EDF","LDO","LKO","LWS","LWD","LRI","LDI","VM","LD")
BOX=dict(minlatitude=46.720263,maxlatitude=47.019890,minlongitude=-122.058695,maxlongitude=-121.490260)
fdsn=Client('IRIS')
try:
    from pnwstore import WaveformClient; pnw=WaveformClient()
except Exception: pnw=None
model=load_quakexnet(device='cuda' if __import__('torch').cuda.is_available() else None)

def stations_at(t, wanted):
    inv=fdsn.get_stations(network='*',starttime=t-600,endtime=t+600,level='channel',**BOX)
    out={}
    for net in inv:
        for sta in net:
            if sta.code not in wanted or sta.code in out: continue
            zs=sorted(c.code for c in sta.channels if c.code.endswith('Z') and not c.code.startswith(EXCL))
            if zs: out[sta.code]=dict(net=net.code,chn=zs[0][:2],lat=sta.latitude,lon=sta.longitude,elev=sta.elevation)
    return out

def get(net,sta,chn,t1,t2):
    if pnw is not None and t1.year<=2022:
        try:
            st=pnw.get_waveforms(network=net,station=sta,channel=chn+'*',location='*',starttime=t1,endtime=t2)
            if len(st): return st
        except Exception: pass
    return fdsn.get_waveforms(net,sta,'*',chn+'*',t1,t2)

def prep(st):
    # same cleaning as daily_detection_dynamic.py: one location per channel, 100 sps, merge with zero fill
    pref=["","00","01","--"]; seen={}
    for tr in st:
        c,l=tr.stats.channel,tr.stats.location
        if c not in seen or (pref.index(l) if l in pref else 999)<(pref.index(seen[c]) if seen[c] in pref else 999): seen[c]=l
    st=obspy.Stream([tr for tr in st if tr.stats.location==seen[tr.stats.channel]])
    for tr in st:
        if tr.stats.sampling_rate!=100: tr.resample(100.0)
    st.sort(); st.merge(method=1,fill_value=0,interpolation_samples=0); return st

def envelope(st,t0,lo=-60,hi=200,bin_s=0.4):
    z=st.select(component='Z')
    if not len(z): return None
    tr=z[0].copy(); tr.detrend('demean'); tr.taper(0.02); tr.filter('bandpass',freqmin=1,freqmax=20,corners=4,zerophase=True)
    tr.trim(t0+lo,t0+hi,pad=True,fill_value=0); x=tr.data.astype(float); n=int(bin_s*tr.stats.sampling_rate)
    m=len(x)//n; x=x[:m*n].reshape(m,n); s=np.abs(x).max() or 1
    return dict(mn=np.round(x.min(1)/s,3).tolist(),mx=np.round(x.max(1)/s,3).tolist(),t0=lo+float(tr.stats.starttime-(t0+lo)),dt=bin_s)

def run_event(ev):
    t0=UTCDateTime(ev['t'].replace(' ','T').split('+')[0]); t1,t2=t0-200,t0+300
    meta=stations_at(t0,set(ev['stations']))
    out=[]
    for sta in ev['stations']:
        if sta not in meta: print('  no meta',sta); continue
        m=meta[sta]
        try: st=prep(get(m['net'],sta,m['chn'],t1,t2))
        except Exception as e: print('  fail',sta,e); continue
        if not len(st): continue
        env=envelope(st,t0)
        ann=model.annotate(st,stride=500)
        probs={}; dets=[]
        for i,c in enumerate(['eq','px','no','su']):
            tr=ann.select(channel=f'QuakeXNet_{c}')
            if not len(tr): continue
            tr=tr[0]; tt=[float(tr.stats.starttime-t0)+10*k for k in range(tr.stats.npts)]
            probs[c]=np.round(tr.data,3).tolist(); probs['t']=tt
            if c!='no':
                sm=smooth_moving_avg(tr.data); probs[c+'_s']=np.round(sm,3).tolist()
                for d in detect_event_windows(sm):
                    dets.append(dict(cls=c,start=tt[d['start']],end=tt[d['end']],max_prob=round(float(d['max_prob']),3),
                                     mean_prob=round(float(d['mean_prob']),3),auc=round(float(d['area_under_curve']),2)))
        out.append(dict(sta=sta,**m,env=env,probs=probs,dets=dets))
        print('  ',sta,m['net'],m['chn'],len(dets),'dets',flush=True)
    return out

if __name__=='__main__':
    evs=json.load(open('data/label_rules/example_events.json'))
    res=[]
    for ev in evs:
        print(ev['key'],ev['t'],len(ev['stations']),'stations',flush=True)
        ev['traces']=run_event(ev); res.append(ev)
        json.dump(res,open('data/label_rules/example_traces.json','w'))
