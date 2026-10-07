# Helpers for phase3: SNR from the 1 s mean-square envelope (phase3/env), matching phase2_fetch.snr when given its windows.
import numpy as np
def rms5(ms,t0_bin,a,b):
    """Non-overlapping 5 s RMS values in [a, b) s relative to t0; empty if under 5 s of data."""
    i,j=max(int(np.floor(a))-t0_bin,0),min(int(np.floor(b))-t0_bin,len(ms)); seg=ms[i:j]
    m=len(seg)//5
    if m==0: return np.array([])
    v=seg[:m*5].reshape(m,5)
    v=v[~np.isnan(v).any(1)]
    return np.sqrt(v.mean(1))
def snr_win(ms,t0_bin,noise,signal):
    nz=rms5(ms,t0_bin,*noise); sg=rms5(ms,t0_bin,*signal)
    if not len(nz) or not len(sg) or np.median(nz)==0: return np.nan
    return float(sg.max()/np.median(nz))
