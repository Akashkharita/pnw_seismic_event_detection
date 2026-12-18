import sys; sys.path.insert(0,'/home/ak287/pnw_seismic_event_detection/src/subtype')
import das_check as D, pandas as pd, numpy as np
from scipy.signal import sosfiltfilt
E=pd.read_csv('/data/wsd01/ak287/subtype/das_check/events.csv'); E['t']=pd.to_datetime(E.t,utc=True,format='mixed')
for g in ['heard su','silent su','quake M>=1','random']:
    v=E[(E.group==g)&E.visible].sort_values('coh',ascending=False).head(6)
    for r in v.itertuples():
        tt,x=D.read(r.t,-60,120); y=np.abs(sosfiltfilt(D.SOS_HF,x[:,1:]-x[:,1:].mean(0),axis=0))
        e=np.apply_along_axis(lambda q: np.convolve(q,np.ones(20)/20,'same'),0,y); n=(tt>=-60)&(tt<-5); e=e/np.median(e[n],0); m=np.median(e,1)
        base=np.median(m[n]); w=(tt>=-5)&(tt<60); pk=m[w].max(); half=base+(pk-base)/2
        dur=((m>half)&(tt>=-5)&(tt<90)).sum()/10
        frac=(e[np.argmax(np.where(w,m,-1))]>2).mean()
        print(g, r.id, 'M%.2f coh %.1f pk %.0fs dur>half %.1fs chans>2x %.2f'%(r.M if r.M==r.M else -9, r.coh, r.t_pk, dur, frac))
