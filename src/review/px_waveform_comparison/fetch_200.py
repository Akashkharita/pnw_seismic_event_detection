import pandas as pd, numpy as np, pickle, warnings; warnings.filterwarnings('ignore')
from pnwstore import WaveformClient
from obspy import UTCDateTime
from scipy.signal import hilbert
SP='/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/c560f49b-55e3-4adc-8ccc-d99910dd6b87/scratchpad/wf3/'
import sys; G=sys.argv[1]
S=pd.read_csv(SP+'selection.csv',parse_dates=['t','start']); S=S[S.group==G].reset_index(drop=True)
c=WaveformClient(); FS=100; WIN=180
res=[]
for k,r in S.iterrows():
    t0=UTCDateTime(pd.Timestamp(r.start).strftime("%Y-%m-%dT%H:%M:%S.%f"))
    for sta in ['RCM','STAR','RCS']:
        try:
            st=c.get_waveforms(network="UW",station=sta,channel="EHZ",location="*",starttime=t0-20,endtime=t0+WIN+20)
            if not st: continue
            st.merge(fill_value=0); tr=st[0]
            if tr.stats.sampling_rate!=FS: tr.resample(FS)
            tr.detrend('demean'); tr.taper(0.05); tr.filter('bandpass',freqmin=1,freqmax=20,corners=4,zerophase=True)
            tr.trim(t0,t0+WIN,pad=True,fill_value=0)
            x=tr.data.astype(float)
            if len(x)<WIN*FS*0.98 or np.mean(x==0)>0.05: continue
            res.append(dict(**r.to_dict(),sta=sta,x=x[:WIN*FS])); break
        except Exception as e: pass
    if k%20==0: print(k,len(res),flush=True)
pickle.dump(res,open(SP+f'wave_{G}.pkl','wb')); print('done',len(res))
