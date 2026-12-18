import sys; sys.path.insert(0,'/home/ak287/pnw_seismic_event_detection/src/subtype')
import das_check as D, pandas as pd, numpy as np
from scipy.signal import sosfiltfilt
def coh(t, q=50):
    tt,x=D.read(t,-60,120); x=x[:,1:]
    y=np.abs(sosfiltfilt(D.SOS_HF, x-x.mean(0), axis=0)); n=20; y=np.apply_along_axis(lambda v: np.convolve(v,np.ones(n)/n,'same'),0,y)
    nz=(tt>=-60)&(tt<-5); y=y/(np.median(y[nz],0)+1e-30)
    m=np.percentile(y,q,axis=1); s=(tt>=-5)&(tt<60)
    return 20*np.log10(m[s].max()/np.median(m[nz])), tt[s][np.argmax(m[s])]
for s in ['2025-08-10T00:26:20','2025-07-24T05:05:53','2025-07-15T14:45:10','2025-07-16T12:23:30','2025-08-09T13:00:00','2025-07-20T03:00:00','2025-07-25T09:13:00','2025-07-28T21:40:00','2025-07-29T18:00:00','2025-08-02T20:20:00']:
    t=pd.Timestamp(s,tz='UTC'); print(s, 'q50 %.1f at %.0f'%coh(t,50), ' q75 %.1f at %.0f'%coh(t,75))
