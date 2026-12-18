p='/home/ak287/pnw_seismic_event_detection/src/source/forward_impacts.py'
s=open(p).read()
old=s[s.index('def clipped(x):'):s.index('def build_egfs():')]
new='''def clipped(x):
    """Flat-topped runs (clipping / telemetry boxcars): >= 4 equal consecutive samples at >= 95% of the component maximum."""
    for c in x:
        a = np.abs(c); hi = a >= 0.95 * a.max(); same = np.r_[False, np.diff(c) == 0] & hi
        run = np.convolve(same.astype(int), np.ones(3, int), "valid")
        if (run >= 3).any():
            return True
    return False


def single_event(g):
    """EGF window is one clean impulsive event: envelope peak within 8 s of the start, nothing after 12 s above 30% of the
    peak, and no one-sample spike (max |z| < 8 x the 99.5th percentile)."""
    e = _env(g[0]); ip = int(np.argmax(e)); z = np.abs(g[0])
    return ip < 9 * FS and e[int(13 * FS):].max() < 0.3 * e[ip] and z.max() < 8 * np.percentile(z, 99.5)


'''
s=s.replace(old,new)
a='''        g = x[:, i0:i1].copy(); tap = np.hanning(int(FS))[: int(FS / 2)]; g[:, -len(tap):] *= tap[::-1]'''
b=a+'''
        if not single_event(g):
            rej["not_single"] += 1; continue'''
assert a in s; s=s.replace(a,b).replace('rej = dict(clip=0, no_p=0)','rej = dict(clip=0, not_single=0, no_p=0)')
s=s.replace('''EGF selection: 3-comp SNR 35-60 dB, no flat-topped (clipped / boxcar glitch) samples,''','''EGF selection: 3-comp SNR 35-60 dB, no flat-topped runs (clipping / boxcar glitch), one clean event in the window
(peak within 8 s, no later arrival > 30% of the peak, no one-sample spike),''')
open(p,'w').write(s)
