"""Verify amploc_fast against AmpLoc on the surfcat ESEC Rainier events.

    ~/miniconda3/envs/amploc/bin/python amploc_fast_verify.py ref      # AmpLoc's own code on the same waveforms
    ~/miniconda3/envs/amploc/bin/python amploc_fast_verify.py fast     # amploc_fast amplitudes + fits + timing
    ~/miniconda3/envs/amploc/bin/python amploc_fast_verify.py fitref   # AmpLoc's grid search on fast amplitudes (subset)
    ~/miniconda3/envs/amploc/bin/python amploc_fast_verify.py compare

Reference data (read only): surfcat data/esec_loc/{events.csv, amploc.csv, waveforms/<id>/event.mseed}
and the isolated AmpLoc DB amploc_work/data/rainier/amp_rainier.db (amp_method_id 140).
Windows as in surfcat scripts/esec_amploc.py: ESEC start - 5 s + i*15 s, i = 0..7; noise = 120 s before.
"""
import os
import sqlite3
import sys
import time
import warnings

import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime, read

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SC = '/home/ak287/surfcat/data/esec_loc'
DB = os.path.join(SC, 'amploc_work/data/rainier/amp_rainier.db')
SCR = os.path.join(HERE, 'amploc_fast_scratch')
WORK = os.path.join(SCR, 'work')
PRE, NWIN, SARA = 5, 8, 15


def events():
    a = pd.read_csv(os.path.join(SC, 'amploc.csv'))
    ev = pd.read_csv(os.path.join(SC, 'events.csv'), parse_dates=['start']).set_index('eventid')
    ev = ev.loc[sorted(a.eventid.unique())]
    return ev


def windows(start):
    s = UTCDateTime(pd.Timestamp(start).to_pydatetime()) - PRE
    return [s + i * SARA for i in range(NWIN)]


def load_st(eid):
    return read(os.path.join(SC, 'waveforms', str(eid), 'event.mseed'))


# ---------------------------------------------------------------------------- AmpLoc reference
def ref():
    os.environ['WORKING_DIR'] = WORK
    os.environ.setdefault('TQDM_DISABLE', '1')
    from loguru import logger
    logger.remove()
    from amploc.interface_helper import load_config
    from amploc.lib.calc import amp_processing
    from amploc_fast import AmpLocSetup
    S = AmpLocSetup()
    cfg = load_config(os.path.join(WORK, 'config', 'rainier_config_full.yaml'))
    cfg['correction_file'] = [os.path.join(WORK, 'data/rainier/corrections', f'rainierCorrections_M3_{f}.txt')
                              for f in cfg['freq']]
    cur = {}

    def fake_get_data(sta_list, start_window, stop_window, **kw):
        """amp_processing.get_data -> waveform_utils.get_waveform_data with the PNWSTORE adapter
        (pre-2023: blank location matches any location, gaps merged masked) or EarthScope FDSN
        (2023+: exact location, gaps filled 'latest' by the final merge); response attached
        from the EarthScope inventory; final S.merge(method=0, fill_value='latest') sorts by id."""
        t1, t2 = start_window - 60, stop_window + 60
        pnw = t1 < UTCDateTime(2023, 1, 1)
        out = Stream()
        for n in sta_list:
            net, sta, loc, cha = n.split('.')
            s = cur['st'].select(network=net, station=sta, location='*' if (pnw and loc == '') else loc,
                                 channel=cha).slice(t1, t2).copy()
            if not s:
                continue
            if pnw:
                s.merge(method=1, fill_value=None)
            for tr in s:
                tr.attach_response(S.inventory)
            out += s
        out.merge(method=0, fill_value='latest')
        return out

    amp_processing.get_data = fake_get_data
    rows, tim = [], []
    for eid, e in events().iterrows():
        cur['st'] = load_st(eid)
        w = windows(e.start)
        ss, se = w[0], w[-1] + SARA
        for f in cfg['freq']:
            t0 = time.perf_counter()
            try:
                S_ = amp_processing.create_masked_streams(ss, se, ss - cfg['noise_window'], ss, f, cfg, parallel=False)
            except SystemExit:
                continue
            tim.append(time.perf_counter() - t0)
            for tr in S_:
                net, sta, loc, cha = tr.id.split('.')
                for i, t in enumerate(w):
                    ts = tr.slice(starttime=t - 5, endtime=t + 5, nearest_sample=False)
                    if len(ts.data) != 1:
                        continue
                    v = float(ts.max())
                    nz = tr.stats.get('amploc_noise', None)
                    rows.append(dict(eventid=eid, win=i, freq=float(f), nslc=tr.id, scnl=f'{sta}.{cha}.{net}.{loc}',
                                     amp=abs(v), snr=v / nz if nz else np.nan))
        print(eid, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(SCR, 'ref_amps.csv'), index=False)
    print(f'AmpLoc create_masked_streams: {np.mean(tim):.2f} s per event-frequency')


# ---------------------------------------------------------------------------------- fast
def fast():
    from amploc_fast import AmpLocSetup, amploc_amplitudes, locate_windows
    t = time.perf_counter()
    S = AmpLocSetup()
    print(f'setup {time.perf_counter() - t:.1f} s')
    A, L, T = [], [], []
    for rep in range(2):          # second pass = warm response cache (steady state of a batch)
        A, L = [], []
        for eid, e in events().iterrows():
            st = load_st(eid)
            t0 = time.perf_counter()
            amps = amploc_amplitudes(st, windows(e.start), S)
            t1 = time.perf_counter()
            locs = locate_windows(amps, S)
            t2 = time.perf_counter()
            T.append(dict(rep=rep, eventid=eid, n_sta=amps.nslc.nunique(), t_amp=t1 - t0, t_fit=t2 - t1,
                          n_fit=len(locs)))
            A.append(amps.assign(eventid=eid))
            L.append(locs.assign(eventid=eid))
    pd.concat(A).to_csv(os.path.join(SCR, 'fast_amps.csv'), index=False)
    pd.concat(L).to_csv(os.path.join(SCR, 'fast_locs.csv'), index=False)
    T = pd.DataFrame(T)
    T.to_csv(os.path.join(SCR, 'fast_timing.csv'), index=False)
    print(T.groupby('rep')[['t_amp', 't_fit', 'n_sta', 'n_fit']].median())


# ------------------------------------------------------------------- AmpLoc fit on same amps
def fitref(n_max=60):
    """AmpLoc's own parallel_grid_locs on amploc_fast amplitudes, for a random subset of windows."""
    os.environ['WORKING_DIR'] = WORK
    from loguru import logger
    logger.remove()
    from amploc.interface_helper import load_config
    from amploc.lib.calc.amp import Amp
    from amploc.lib.calc.locgrid import LocGrid, subset_grid_loc_ls
    from amploc.lib.calc.spatial_amp import SpatialAmp
    from amploc.lib.calc import amp_helper
    from amploc_fast import AmpLocSetup, fit_window
    S = AmpLocSetup()
    cfg = load_config(os.path.join(WORK, 'config', 'rainier_config_full.yaml'))
    _, chans = amp_helper.read_sta_info_config(cfg)
    g = LocGrid(clon=cfg['grid_center_lon'], clat=cfg['grid_center_lat'], depth=cfg['dep'], xdim=cfg['xdim'],
                ydim=cfg['ydim'], zdim=cfg['zdim'], xdelta=cfg['xdelta'], ydelta=cfg['ydelta'], zdelta=cfg['zdelta'],
                chans=chans)
    t = time.perf_counter()
    g.get_radius_grid()
    print(f'AmpLoc radius grid {time.perf_counter() - t:.1f} s')
    A = pd.read_csv(os.path.join(SCR, 'fast_amps.csv'))
    keys = A[['eventid', 'win', 'freq']].drop_duplicates().sample(frac=1, random_state=0).head(n_max)
    rows = []
    for k in keys.itertuples():
        a = A[(A.eventid == k.eventid) & (A.win == k.win) & (A.freq == k.freq)]
        sa = SpatialAmp()
        for r in a.itertuples():
            net, sta, loc, cha = r.nslc.split('.')
            x = Amp(sta, cha, net, '' if pd.isna(loc) else loc, UTCDateTime(r.win_start), config=cfg)
            x.add_max_amp(r.amp, None)
            sa.append(x)
        t0 = time.perf_counter()
        _, sub = subset_grid_loc_ls(sa, g.latvec, g.lonvec, g.depvec, freq=k.freq, beta=3.5, Q=200,
                                    calc_residual_planes=False, pre_calc_grid=g.rad_dict, ndelta=3.0, decfacdelta=2.0,
                                    xdim=30, ydim=30, zdim=4, xdelta=0.5, ydelta=0.5, zdelta=1.0, min_stas=2,
                                    r_threshold=0.0, cull_residuals=False, cull_leverage=False, percent_threshold=0.0,
                                    restrict_slope=[-10.0, 0.0])
        t_ref = time.perf_counter() - t0
        t0 = time.perf_counter()
        me = fit_window(a.nslc.values, a.amp.values, S, k.freq)
        t_me = time.perf_counter() - t0
        rows.append(dict(eventid=k.eventid, win=k.win, freq=k.freq, n=len(a),
                         ref_lat=getattr(sub, 'latitude', None), ref_lon=getattr(sub, 'longitude', None),
                         ref_dep=getattr(sub, 'depth', None), ref_res=getattr(sub, 'residual', None),
                         ref_a0=getattr(sub, 'magnitude', None), t_ref=t_ref,
                         lat=me and me.get('latitude'), lon=me and me.get('longitude'), dep=me and me.get('depth'),
                         res=me and me.get('residual'), a0=me and me.get('amplitude'), t_me=t_me))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(SCR, 'fitref.csv'), index=False)


# ------------------------------------------------------------------------------- compare
def km(lat1, lon1, lat2, lon2):
    return np.hypot((lon1 - lon2) * 111.32 * np.cos(np.radians(46.85)), (lat1 - lat2) * 110.57)


def db_amps():
    a = pd.read_csv(os.path.join(SC, 'amploc.csv'))
    # amploc.csv 'win' = floor((start_time - s) / 15); start_time is strftime-truncated, so when the
    # picked envelope sample sits a few ms before the window start (25, 27, 83, 120, 176) every window
    # is labelled one too low (-1..6). Re-derive the window from the nearest 15 s step.
    s0 = events().start - pd.Timedelta(seconds=PRE)
    a['win_csv'] = a.win
    a['win'] = ((pd.to_datetime(a.start_time) - a.eventid.map(s0)).dt.total_seconds() / SARA).round().astype(int)
    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)
    s = pd.read_sql('select l.event_key, s.scnl, s.amplitude, s.snr, s.center_freq from loc_to_amp l '
                    'join station_amp_loc s on s.amp_key = l.amp_key join amp_loc a on a.event_key = l.event_key '
                    'where a.amp_method_id = 140', con)
    s = s.merge(a[['event_key', 'eventid', 'win', 'freq']], on='event_key')
    return a, s


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return f'median {np.median(x):.4f}  p5-p95 {np.percentile(x, 5):.4f}-{np.percentile(x, 95):.4f}  n {len(x)}'


def compare():
    from amploc_fast import AmpLocSetup, fit_window, pick_first_strongest
    pd.set_option('display.width', 200)
    a, s = db_amps()
    F = pd.read_csv(os.path.join(SCR, 'fast_amps.csv'))
    F['scnl'] = F.scnl.fillna('')
    L = pd.read_csv(os.path.join(SCR, 'fast_locs.csv'))
    out = []

    # 1. code equivalence on identical waveforms: amploc_fast vs AmpLoc's create_masked_streams
    rp = os.path.join(SCR, 'ref_amps.csv')
    if os.path.exists(rp):
        R = pd.read_csv(rp)
        m = R.merge(F, on=['eventid', 'win', 'freq', 'nslc'], how='outer', suffixes=('_ref', ''), indicator=True)
        print('\n[1] amploc_fast vs AmpLoc code on the same event.mseed:', m._merge.value_counts().to_dict())
        b = m[m._merge == 'both']
        print('    amp ratio  ', q(b.amp / b.amp_ref), ' max |ratio-1|', f'{np.nanmax(np.abs(b.amp / b.amp_ref - 1)):.2e}')
        print('    snr ratio  ', q(b.snr / b.snr_ref))

    # 2. vs the DB (what AmpLoc stored from PNWstore/FDSN data)
    m = s.merge(F, on=['eventid', 'win', 'freq', 'scnl'], how='left', suffixes=('_db', ''))
    print(f'\n[2] DB station rows (amp_method_id 140): {len(s)}; matched by amploc_fast: {m.amp.notna().sum()}')
    mm = m[m.amp.notna()]
    print('    amp ratio fast/DB (DB rounded to 1e-9 m/s)       ', q(mm.amp / mm.amplitude))
    big = mm[mm.amplitude >= 1e-7]
    print('    amp ratio fast/DB, DB amp >= 1e-7 (rounding <0.5%)', q(big.amp / big.amplitude))
    print('    exact after rounding to 1e-9:', f'{np.mean(np.isclose(mm.amp.round(9), mm.amplitude, rtol=0, atol=1e-12)):.1%}')
    print('    snr ratio fast/DB (full precision)               ', q(mm.snr / mm.snr_db))
    r = mm.snr / mm.snr_db
    print('    |snr ratio - 1| < 1e-6:', f'{np.mean(np.abs(r - 1) < 1e-6):.1%}', ' < 1%:', f'{np.mean(np.abs(r - 1) < 0.01):.1%}')
    for fq in (3.0, 6.0):
        z = mm[mm.freq == fq]
        print(f'    {fq:g} Hz: snr ratio {q(z.snr / z.snr_db)}')
    bad = mm[np.abs(r - 1) > 0.01]
    if len(bad):
        print('    stations with >1% snr mismatch:', bad.groupby('scnl').size().sort_values(ascending=False).head(10).to_dict())
        print('    events with >1% snr mismatch:', bad.groupby('eventid').size().sort_values(ascending=False).head(10).to_dict())
    # station sets per located window
    ks = s.groupby(['eventid', 'win', 'freq']).scnl.apply(frozenset)
    kf = F.groupby(['eventid', 'win', 'freq']).scnl.apply(frozenset)
    j = pd.concat([ks.rename('db'), kf.rename('fast')], axis=1, join='inner')
    print(f'    located windows with identical station set: {np.mean(j.db == j.fast):.1%} of {len(j)}')
    d = j[j.db != j.fast]
    if len(d):
        print('    set differences (db-only | fast-only):')
        for (e_, w_, f_), r_ in d.head(12).iterrows():
            print(f'      ev {e_} w{w_} {f_:g} Hz: {sorted(r_.db - r_.fast)} | {sorted(r_.fast - r_.db)}')

    # 3. locations
    S = AmpLocSetup()
    print('\n[3] locations vs amploc.csv (AmpLoc stored)')
    # 3a: our fit on the DB's own (rounded) amplitudes
    rows = []
    for (e_, w_, f_), g in s.groupby(['eventid', 'win', 'freq']):
        g = g.copy()
        sta, cha, net, loc = zip(*[x.split('.') for x in g.scnl])
        nslc = [f'{n}.{st}.{lo}.{c}' for n, st, lo, c in zip(net, sta, loc, cha)]
        r_ = fit_window(nslc, g.amplitude.values, S, f_)
        if r_ and 'latitude' in r_:
            rows.append(dict(eventid=e_, win=w_, freq=f_, **{k: r_[k] for k in ('latitude', 'longitude', 'depth', 'residual', 'amplitude')}))
    D = pd.DataFrame(rows).merge(a, on=['eventid', 'win', 'freq'], suffixes=('', '_st'))
    dd = km(D.latitude, D.longitude, D.latitude_st, D.longitude_st)
    print(f'    3a fast fit on DB amplitudes: n {len(D)}/{len(a)}  offset median {dd.median():.3f} km, '
          f'<=0.01 km {np.mean(dd <= 0.01):.1%}, <=0.25 km {np.mean(dd <= 0.25):.1%}, max {dd.max():.2f} km; '
          f'depth equal {np.mean(np.isclose(D.depth, D.depth_st)):.1%}; |dR2| median {np.median(np.abs(D.residual - D.residual_st)):.4f}')
    # 3b: end to end
    E = L.merge(a, on=['eventid', 'win', 'freq'], how='outer', suffixes=('', '_st'), indicator=True)
    print('    3b end-to-end window match:', E._merge.value_counts().to_dict())
    B = E[E._merge == 'both']
    de = km(B.latitude, B.longitude, B.latitude_st, B.longitude_st)
    print(f'    3b end-to-end: offset median {de.median():.3f} km, <=0.01 km {np.mean(de <= 0.01):.1%}, '
          f'<=0.25 km {np.mean(de <= 0.25):.1%}, <=1 km {np.mean(de <= 1):.1%}, max {de.max():.2f} km; '
          f'depth equal {np.mean(np.isclose(B.depth, B.depth_st)):.1%}; '
          f'|dR2| median {np.median(np.abs(B.residual - B.residual_st)):.4f}; a0 ratio {q(B.amplitude / B.amplitude_st)}; '
          f'n_sta equal {np.mean(B.n_sta == B.n_sta_st):.1%}')
    for fq in (3.0, 6.0):
        z = B.freq == fq
        print(f'      {fq:g} Hz: offset median {de[z].median():.3f} km, <=0.25 km {np.mean(de[z] <= 0.25):.1%} (n {z.sum()})')
    same = B.set_index(['eventid', 'win', 'freq']).index.isin(j[j.db == j.fast].index)
    print(f'    3c windows whose station set matches the DB (n {same.sum()}): offset median {de[same].median():.4f} km, '
          f'max {de[same].max():.4f} km, <=0.25 km {np.mean(de[same] <= 0.25):.1%}, depth equal '
          f'{np.mean(np.isclose(B.depth[same], B.depth_st[same])):.1%}, max |dR2| {np.abs(B.residual - B.residual_st)[same].max():.4f}, '
          f'a0 max |ratio-1| {np.abs(B.amplitude / B.amplitude_st - 1)[same & (B.amplitude_st > 1e-6)].max():.4f} (a0 > 1e-6)')
    miss = E[E._merge != 'both']
    print('    windows located by only one side:', miss.groupby(['eventid', '_merge'], observed=True).size().to_dict())
    # 4. first / strongest
    print('\n[4] AmpLoc-first and amp_max (strongest) windows, 6 Hz')
    a6 = a[a.freq == 6]
    st_first = a6.loc[a6.groupby('eventid').win.idxmin()].set_index('eventid')
    st_max = a6.loc[a6.groupby('eventid').amplitude.idxmax()].set_index('eventid')
    P = pick_first_strongest(L, freq=6, by='eventid').set_index('key')
    P = P.join(st_first[['win', 'latitude', 'longitude']].add_prefix('sf_')).join(
        st_max[['win', 'latitude', 'longitude']].add_prefix('sm_')).dropna(subset=['sf_win'])
    fo = km(P.first_lat, P.first_lon, P.sf_latitude, P.sf_longitude)
    so = km(P.strongest_lat, P.strongest_lon, P.sm_latitude, P.sm_longitude)
    print(f'    events {len(P)}; first window same {np.mean(P.first_win == P.sf_win):.0%}, offset median {fo.median():.3f} km, '
          f'<=0.25 km {np.mean(fo <= 0.25):.0%}')
    print(f'    strongest window same {np.mean(P.strongest_win == P.sm_win):.0%}, offset median {so.median():.3f} km, '
          f'<=0.25 km {np.mean(so <= 0.25):.0%}')
    P.to_csv(os.path.join(SCR, 'first_strongest.csv'))
    B.assign(offset_km=de).to_csv(os.path.join(SCR, 'loc_compare.csv'), index=False)
    mm.to_csv(os.path.join(SCR, 'amp_compare.csv'), index=False)

    fr = os.path.join(SCR, 'fitref.csv')
    if os.path.exists(fr):
        X = pd.read_csv(fr).dropna(subset=['ref_lat'])
        dx = km(X.lat, X.lon, X.ref_lat, X.ref_lon)
        print(f'\n[5] AmpLoc grid search vs fast fit on identical amplitudes: n {len(X)}, identical node '
              f'{np.mean(dx < 1e-6):.0%}, max offset {dx.max():.3f} km, max |dR2| {np.abs(X.res - X.ref_res).max():.2e}, '
              f'a0 ratio max dev {np.abs(X.a0 / X.ref_a0 - 1).max():.2e}; time AmpLoc {X.t_ref.median():.2f} s vs fast '
              f'{1000 * X.t_me.median():.1f} ms per window')


if __name__ == '__main__':
    {'ref': ref, 'fast': fast, 'fitref': fitref, 'compare': compare}[sys.argv[1]]()
