"""Station QC over the relabel run (relabel_stream.py days/<date>/qxn.csv): find station-periods whose data are not
usable for the amplitude features, like CC.RUSH in March-June 2020 (spikes of ~0.02 m/s). They are written to
data/station_qc/bad_spans.csv, which event_net.event_feats reads to leave those stations out (training and relabel).

Per event, each station's amplitude relative to the event: r = log10(amp) minus the median log10(amp) of the event's
stations, so event size cancels. Per station and day: n events, median r, median SNR. Against the station's all-time
medians (r0, snr0), a day with at least MIN_EV events is
  broken  |r - r0| >= BROKEN (1000x): no gain, site or source change does that
  dead    r - r0 <= -STEP and SNR <= LOW_SNR, at least DROP dB below snr0:
          much quieter and the station sees little but its own noise
  noisy   r - r0 >= STEP with the same SNR condition: louder, but it is noise, not signal (UW.RCS 2022)
Runs of such days of one kind (gaps of up to GAP days bridged, at least MIN_DAYS days) form spans. The all-time
baseline also catches faults that last years (UW.RVC 2015, 2018-19; UW.STAR 2012, 2016, 2018-19).

Two more rules (2026-11-10), because the SNR condition above cannot fire at stations whose usual SNR is already low:
UW.LO2 read ~14x quieter from Oct 2018 to May 2019 (gain loss, events no longer heard) at a usual SNR of 3.9 dB.
  gain_low   the centred 7-day median of r - r0 <= -GAIN (6x quieter), whatever the SNR
  gain_high  the 7-day median of r - r0 >= GAIN while the SNR stays below snr0: louder but not clearer. Louder and
             clearer is left alone, since a nearby source does that (UW.RCS Nov-Dec 2024)
  excess     twins (stations within TWIN_KM of each other, e.g. UW.LO2 / UW.LON): the 7-day median of the station's
             detection count over its twin's, against their usual ratio (2-year moving median), >= EXCESS while
             the twin itself is a fair reference: it detects normally (>= 1/4 of its 1-year moving median and
             >= MIN_TWIN_DET a day), is not in a dead, broken or gain_low day and does not read TWIN_QUIET
             below its usual level; the station itself must also detect at a normal level (UW.LON's detections
             fail from 2019, see LON_EN in the notes). Catches local spurious detections (UW.LO2 Feb-Aug 2013, Aug-Oct 2018). Comparing against
             the nearest non-twin stations was tried and rejected: the network changes too much (335 spans, mostly
             false).
These spans need at least MIN_DAYS_NEW days. A gap of up to BRIDGE days between one of them and another bad span of
the same station is bad too (the twin rule switches itself off while fake detections make the twin look quiet). A check of whether a station still hears events loud at its neighbours
was also tried and rejected: a station next to a noisy twin looks deaf.
Only days the relabel run has finished are checked; rerun when it is done.

    OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/station_qc.py
      data/station_qc/bad_spans.csv; /data/wsd01/ak287/relabel/station_qc/station_day.csv;
      dashboard/association/data/station_qc.json
"""
import os, glob, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DAYS = "/data/wsd01/ak287/relabel/days"
OUT = "/data/wsd01/ak287/relabel/station_qc"
SPANS = os.path.join(HERE, "..", "..", "data", "station_qc", "bad_spans.csv")
DASH = os.path.join(HERE, "..", "..", "dashboard", "association", "data", "station_qc.json")
MIN_EV, GAP, MIN_DAYS = 20, 3, 3
BROKEN, STEP, LOW_SNR, DROP = 3.0, 0.5, 3.5, 3.0
GAIN, EXCESS, TWIN_KM, MIN_DAYS_NEW, MIN_TWIN_DET, TWIN_QUIET, BRIDGE = 0.8, np.log10(2.5), 1.0, 7, 10, 0.3, 14
DET = os.path.join(HERE, "..", "..", "data", "detection_gpu")
STA_CSV = os.path.join(HERE, "..", "..", "data", "trends", "stations.csv")


def one_day(d):
    f = os.path.join(d, "qxn.csv")
    if not os.path.exists(os.path.join(d, "DONE")) or not os.path.exists(f) or os.path.getsize(f) < 10:
        return None
    q = pd.read_csv(f, usecols=["id", "station", "amp", "snr_db"])
    q = q[q.amp > 0]
    q["la"] = np.log10(q.amp)
    q["r"] = q.la - q.groupby("id").la.transform("median")
    g = q.groupby("station").agg(n=("r", "size"), r=("r", "median"), la=("la", "median"), snr=("snr_db", "median"))
    return g.reset_index().assign(day=os.path.basename(d))


def runs(x, min_days=MIN_DAYS):
    """Runs of one kind in a station's bad days, gaps of up to GAP days bridged: [(kind, rows)]."""
    out, cur = [], []
    for i, r in enumerate(x.itertuples()):
        if cur and (r.kind != cur[-1].kind or (r.t - cur[-1].t).days > GAP + 1):
            out.append(cur); cur = []
        cur.append(r)
    return [c for c in out + [cur] if len(c) >= min_days]


def n_det(args):
    """Detections per day of one station (GPU detection files)."""
    ns, year = args
    out = {}
    for f in glob.glob(os.path.join(DET, str(year), ns + "_*_events.csv")):
        with open(f) as fh:
            out[os.path.basename(f).split("_")[1]] = sum(1 for _ in fh) - 1
    return ns, out


def twins():
    S = pd.read_csv(STA_CSV)
    S = S[S.net != "SY"].assign(ns=lambda d: d.net + "." + d.sta).reset_index(drop=True)
    xy = np.c_[S.lon * 111.2 * np.cos(np.radians(46.85)), S.lat * 111.2]
    return [(S.ns[i], S.ns[j]) for i in range(len(S)) for j in range(i + 1, len(S)) if np.hypot(*(xy[i] - xy[j])) <= TWIN_KM]


def new_rules(sd):
    """Days of kind gain_low / gain_high (per station, from sd) and excess (twins, from detection counts)."""
    out = []
    for st, x in sd.groupby("station"):
        x = x.set_index("t").sort_index()
        dev7 = x.dev.rolling("7D", center=True, min_periods=4).median()
        out.append(pd.DataFrame(dict(station=st, t=x.index[dev7 <= -GAIN], kind="gain_low")))
        out.append(pd.DataFrame(dict(station=st, t=x.index[(dev7 >= GAIN) & (x.snr < x.snr0)], kind="gain_high")))
    sick = pd.concat(out + [sd.loc[sd.kind.isin(["dead", "broken"]), ["station", "t", "kind"]]])     # twin not a fair reference
    sick = set(zip(sick.station, sick.t))
    quiet = {st: x.set_index("t").sort_index().dev.rolling("7D", center=True, min_periods=4).median() for st, x in sd.groupby("station")}
    pairs = twins()
    sts = sorted({s for p in pairs for s in p})
    with Pool(8) as p:
        res = p.map(n_det, [(s, y) for s in sts for y in range(2010, 2027)])
    N = {}
    for s, d in res:
        N.setdefault(s, {}).update(d)
    N = pd.DataFrame({s: pd.Series(d) for s, d in N.items()})
    N.index = pd.to_datetime(N.index, format="%Y%m%d")
    N = N.sort_index()
    for a, b in pairs:
        for s, tw in ((a, b), (b, a)):
            if s not in N or tw not in N:
                continue
            x = N[[s, tw]].dropna()
            if len(x) < 60:
                continue
            ratio = np.log10((x[s] + 1) / (x[tw] + 1))
            base = ratio.rolling("731D", center=True, min_periods=60).median()      # local: UW.LON's detections fail from 2019
            dev7 = (ratio - base).rolling("7D", center=True, min_periods=4).median()
            tw_ok = ((x[tw] >= 0.25 * x[tw].rolling("365D", center=True, min_periods=60).median()) & (x[tw] >= MIN_TWIN_DET)
                     & ~pd.Series([(tw, t) in sick for t in x.index], index=x.index)
                     & (x[s].rolling("365D", center=True, min_periods=60).median() >= MIN_TWIN_DET))
            if tw in quiet:                            # the twin reading quieter than usual (half-recovered UW.LO2, May 2019)
                tw_ok &= ~(quiet[tw].reindex(x.index) <= -TWIN_QUIET).fillna(False)
            out.append(pd.DataFrame(dict(station=s, t=x.index[(dev7 >= EXCESS) & tw_ok], kind="excess", twin=tw)))
    return pd.concat(out, ignore_index=True), pairs


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.dirname(SPANS), exist_ok=True)
    days = sorted(glob.glob(os.path.join(DAYS, "20*")))
    with Pool(8) as p:
        sd = pd.concat([r for r in p.map(one_day, days, chunksize=20) if r is not None], ignore_index=True)
    sd["t"] = pd.to_datetime(sd.day)
    sd = sd[sd.n >= MIN_EV].sort_values(["station", "t"]).reset_index(drop=True)
    sd["dev"] = sd.r - sd.groupby("station").r.transform("median")
    sd["snr0"] = sd.groupby("station").snr.transform("median")
    quiet = (sd.snr <= LOW_SNR) & (sd.snr0 - sd.snr >= DROP)
    sd["kind"] = np.select([sd.dev.abs() >= BROKEN, quiet & (sd.dev <= -STEP), quiet & (sd.dev >= STEP)],
                           ["broken", "dead", "noisy"], "ok")
    sd.to_csv(os.path.join(OUT, "station_day.csv"), index=False)

    rows = []
    for st, x in sd[sd.kind != "ok"].groupby("station"):
        for c in runs(x):
            a, b = c[0].t, c[-1].t
            inside = sd[(sd.station == st) & (sd.t >= a) & (sd.t <= b)]
            rows.append(dict(station=st, kind=c[0].kind, start=str(a.date()), end=str((b + pd.Timedelta(1, "D")).date()),
                             days=(b - a).days + 1, bad_days=len(c), events=int(inside.n.sum()),
                             factor=round(float(10 ** inside.dev.median()), 4), snr=round(float(inside.snr.median()), 1),
                             snr0=round(float(inside.snr0.iloc[0]), 1)))
    new, pairs = new_rules(sd)
    print("twins:", pairs)
    for (st, kind), x in new.sort_values("t").groupby(["station", "kind"]):
        for c in runs(x, MIN_DAYS_NEW):
            a, b = c[0].t, c[-1].t
            inside = sd[(sd.station == st) & (sd.t >= a) & (sd.t <= b)]
            rows.append(dict(station=st, kind=kind, start=str(a.date()), end=str((b + pd.Timedelta(1, "D")).date()),
                             days=(b - a).days + 1, bad_days=len(c), events=int(inside.n.sum()),
                             factor=round(float(10 ** inside.dev.median()), 4) if len(inside) else np.nan,
                             snr=round(float(inside.snr.median()), 1) if len(inside) else np.nan,
                             snr0=round(float(inside.snr0.iloc[0]), 1) if len(inside) else np.nan))
    # bridge: a gap of up to BRIDGE days between a span of the new rules and another bad span of the same station is
    # bad too (UW.LO2 1-15 Oct 2018 between excess and gain_low: its fake detections make the twin look quiet, which
    # switches the excess rule off); the gap becomes a span of the new rule's kind, earlier spans stay as they were
    sp = pd.DataFrame(rows).sort_values(["station", "start"])
    NEW = {"gain_low", "gain_high", "excess"}
    for st, x in sp.groupby("station"):
        x = x.sort_values("start")
        iv = list(zip(pd.to_datetime(x.start), pd.to_datetime(x.end), x.kind))
        for i in range(len(iv)):
            for j in range(len(iv)):
                (a0, a1, ka), (b0, b1, kb) = iv[i], iv[j]
                if b0 <= a1 or not (ka in NEW or kb in NEW) or (b0 - a1).days > BRIDGE:
                    continue
                if any(c0 < b0 and c1 > a1 for c0, c1, _ in iv):          # something already covers part of the gap
                    continue
                inside = sd[(sd.station == st) & (sd.t >= a1) & (sd.t < b0)]
                rows.append(dict(station=st, kind=ka if ka in NEW else kb, start=str(a1.date()), end=str(b0.date()),
                                 days=(b0 - a1).days, bad_days=0, events=int(inside.n.sum()),
                                 factor=round(float(10 ** inside.dev.median()), 4) if len(inside) else np.nan,
                                 snr=round(float(inside.snr.median()), 1) if len(inside) else np.nan,
                                 snr0=round(float(inside.snr0.iloc[0]), 1) if len(inside) else np.nan))
    sp = pd.DataFrame(rows).drop_duplicates(["station", "start", "end"]).sort_values(["station", "start"])
    sp.to_csv(SPANS, index=False)                      # end is exclusive (the day after the last bad day)

    # events with at least one bad station (each day's events are nearly all seen by every station: max n per day)
    bad = pd.Series(False, index=sd.index)
    for r in sp.itertuples():
        bad |= (sd.station == r.station) & (sd.t >= r.start) & (sd.t < r.end)
    ev_day = sd.groupby("day").n.max()
    touched = int(sd[bad].groupby("day").n.max().sum())
    print(f"{sd.station.nunique()} stations, {sd.day.nunique()} days ({sd.t.min().date()} - {sd.t.max().date()}), "
          f"{sd.n.sum():,} event-stations; events with a bad station ~{touched:,} of {int(ev_day.sum()):,}")
    print(sp.groupby("kind").agg(spans=("events", "size"), days=("days", "sum"), station_events=("events", "sum")).to_string())
    print(sp.sort_values("events", ascending=False).head(40).to_string(index=False))

    # dashboard: per station and month, the share of days of each kind; per station-year medians; the spans
    sd["m"] = sd.t.dt.to_period("M").astype(str)
    mo = sd.groupby(["station", "m"]).kind.value_counts(normalize=True).unstack(fill_value=0).round(3).reset_index()
    yr = sd.assign(y=sd.t.dt.year).groupby(["station", "y"]).agg(dev=("dev", "median"), snr=("snr", "median"),
                                                              n=("n", "sum")).round(2).reset_index()
    json.dump(dict(n_sta=int(sd.station.nunique()), first=str(sd.t.min().date()), last=str(sd.t.max().date()),
                   n_ev=int(ev_day.sum()), touched=touched, rule=dict(broken=BROKEN, step=STEP, low_snr=LOW_SNR, drop=DROP),
                   spans=sp.to_dict("records"), months=mo.to_dict("records"), years=yr.to_dict("records")),
              open(DASH, "w"), separators=(",", ":"))
    print(DASH, os.path.getsize(DASH), "bytes")


if __name__ == "__main__":
    main()
