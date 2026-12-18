"""What are the extra px detections at UW.RCS (Camp Muir) after its 2021-22 repair? From the v3 detector output
(data/detection_gpu) on usable RCS days, with UW.LO2 alongside for comparison:
  rate:     px and su per usable day by year,
  clock:    px per usable day by local hour, 2018-21 against 2023-25 (people at Camp Muir: daytime, weekends,
            the May-Sep climbing season; wind or a machine: no daily shape),
  week, month, and the detection length (end - start) and SNR,
  examples: 6 + 6 random RCS px detections (SNR >= 5) before and after: Z trace 1-20 Hz and spectrogram.

  ~/miniconda3/envs/surface/bin/python src/trends/rcs_px.py
Out: data/trends/rcs_px.txt / .json; /data/wsd01/ak287/trends/rcs_px/{montage_*.jpg, fig/*.jpg}
"""
import os, sys, glob, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
from old_trend import TR

DET = os.path.join(HERE, "..", "..", "data", "detection_gpu")
OUT = "/data/wsd01/ak287/trends/rcs_px"
ERA = {"2018-21": (2018, 2021), "2023-25": (2023, 2025)}


def read(f):
    d = pd.read_csv(f, usecols=["class", "max_prob", "start_time", "end_time", "peak_time", "snr"])
    d["ns"] = os.path.basename(f).split("_")[0]
    return d


def fig(r):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scipy.signal as ss
    import relabel_stream as RS
    f = os.path.join(OUT, "fig", r["code"] + ".jpg")
    if os.path.exists(f):
        return r["code"], True
    t = RS.utc(r["peak_time"])
    try:
        raw = RS.read_station("UW.RCS", r["day"])
        st = RS.window(raw, t - 80, t + 100).select(channel="?HZ").merge(fill_value=0)
        tr = st[0]; tr.detrend("demean")
        fs = tr.stats.sampling_rate
        x = ss.sosfiltfilt(ss.butter(4, [1, 20], "bandpass", fs=fs, output="sos"), tr.data.astype(float))
    except Exception:
        return r["code"], False
    tt = np.arange(len(x)) / fs + (tr.stats.starttime - t)
    fg, ax = plt.subplots(2, 1, figsize=(7, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 0.9], hspace=0.06))
    ax[0].plot(tt, x / (np.abs(x).max() + 1e-30), lw=0.5, color="k"); ax[0].set_yticks([])
    ax[0].text(0.005, 0.93, f"UW.RCS {r['code']}  {r['local']}  snr {r['snr']:.0f}", transform=ax[0].transAxes, va="top", fontsize=7)
    fr, ts, S = ss.spectrogram(x, fs=fs, nperseg=256, noverlap=224)
    L = 10 * np.log10(S + 1e-30)
    ax[1].pcolormesh(ts + tt[0], fr, L, shading="auto", cmap="magma", vmin=np.percentile(L, 30), vmax=np.percentile(L, 99.5))
    ax[1].set_ylim(1, 25); ax[1].set_ylabel("Hz", fontsize=7); ax[1].tick_params(labelsize=7)
    ax[1].set_xlabel("s from detection peak", fontsize=7); ax[1].set_xlim(-60, 90)
    fg.savefig(f, dpi=80, bbox_inches="tight", pil_kwargs=dict(quality=70)); plt.close(fg)
    return r["code"], True


def main():
    os.makedirs(os.path.join(OUT, "fig"), exist_ok=True)
    fs = sorted(glob.glob(os.path.join(DET, "20*", "UW.RCS_*_events.csv")) + glob.glob(os.path.join(DET, "20*", "UW.LO2_*_events.csv")))
    with Pool(16) as p:
        D = pd.concat([x for x in p.imap(read, [f for f in fs if os.path.getsize(f) > 50], chunksize=50)], ignore_index=True)
    D["tp"] = pd.to_datetime(D.peak_time, utc=True)
    D["day"] = D.tp.dt.tz_localize(None).dt.normalize()
    D["len"] = (pd.to_datetime(D.end_time, utc=True) - pd.to_datetime(D.start_time, utc=True)).dt.total_seconds()
    lt = D.tp.dt.tz_convert("America/Los_Angeles")
    D["hour"], D["dow"], D["month"], D["year"] = lt.dt.hour, lt.dt.dayofweek, lt.dt.month, D.tp.dt.year
    sd = pd.read_csv(os.path.join(TR, "station_days.csv"), parse_dates=["day"])
    sd["ns"] = sd.net + "." + sd.sta
    T, out = [], {}
    for ns in ["UW.RCS", "UW.LO2"]:
        ok = pd.DatetimeIndex(sorted(sd[sd.usable & (sd.ns == ns)].day))
        g = D[(D.ns == ns) & D.day.isin(set(ok))]
        nd = pd.Series(1, index=ok).groupby(ok.year).sum()
        r = {int(y): dict(days=int(nd[y]), **{c: round(float(((g.year == y) & (g["class"] == c)).sum() / nd[y]), 1) for c in ["eq", "px", "su"]})
             for y in nd.index if nd[y] >= 60}
        out[f"{ns} year"] = r
        T.append(f"{ns}: detections per usable day by year (eq/px/su)")
        T += [f"  {y}: {v['days']:3d} d  eq {v['eq']:6.1f}  px {v['px']:6.1f}  su {v['su']:6.1f}" for y, v in r.items()]
        if ns != "UW.RCS":
            continue
        ne = {e: int(((ok.year >= a) & (ok.year <= b)).sum()) for e, (a, b) in ERA.items()}
        g = g.assign(era=np.select([g.year.between(*ERA["2018-21"]), g.year.between(*ERA["2023-25"])], list(ERA), None))
        px = g[(g["class"] == "px") & g.era.notna()]
        H = px.groupby(["era", "hour"]).size().unstack(0).fillna(0) / pd.Series(ne)
        out["hour"] = H.round(2).to_dict()
        T.append("\nUW.RCS px per usable day by local hour, 2018-21 | 2023-25 | ratio")
        T += [f"  {h:02d}: {H.loc[h, '2018-21']:5.2f} | {H.loc[h, '2023-25']:5.2f} | x{H.loc[h, '2023-25'] / max(H.loc[h, '2018-21'], 1e-9):.2f}" for h in H.index]
        okd = pd.Series(ok)
        for name, key, lab in [("weekday", "dow", lambda k: "weekend" if k >= 5 else "weekday"), ("month", "month", lambda k: k)]:
            T.append(f"\nUW.RCS px per usable day of that {name}: 2018-21 | 2023-25")
            kd = okd.map(lambda d: lab(d.dayofweek) if key == "dow" else d.month)
            out[name] = {}
            for k in sorted(set(kd)):
                v = []
                for e, (a, b) in ERA.items():
                    n_d = int(((kd == k) & okd.dt.year.between(a, b)).sum())
                    v.append(((px[key].map(lab) == k) & (px.era == e)).sum() / max(n_d, 1))
                out[name][str(k)] = [round(float(x), 2) for x in v]
                T.append(f"  {k}: {v[0]:6.2f} | {v[1]:6.2f}  x{v[1] / max(v[0], 1e-9):.2f}")
        T.append("\nUW.RCS px detection length (s) and SNR, median [25-75%]")
        for e, h in px.groupby("era"):
            q = lambda s: f"{s.median():.0f} [{s.quantile(.25):.0f}-{s.quantile(.75):.0f}]"
            T.append(f"  {e}: n={len(h)} length {q(h.len)}  snr {q(h.snr)}  max_prob {h.max_prob.median():.2f}  SNR>=5 share {(h.snr >= 5).mean():.2f}")
            out[f"px {e}"] = dict(n=len(h), len=float(h.len.median()), snr=float(h.snr.median()), snr5=float((h.snr >= 5).mean()))
        rng = np.random.default_rng(0)
        X = []
        for e in ERA:
            h = px[(px.era == e) & (px.snr >= 5)]
            h = h.iloc[rng.choice(len(h), 9, replace=False)].copy()
            h["code"] = [f"PX{e[:4]}_{i:02d}" for i in range(len(h))]
            X.append(h)
        X = pd.concat(X)
        X["day"] = X.day.dt.strftime("%Y-%m-%d")
        X["local"] = X.tp.dt.tz_convert("America/Los_Angeles").dt.strftime("%Y-%m-%d %H:%M %a")
        with Pool(6) as p:
            ok_f = dict(p.map(fig, X[["code", "day", "peak_time", "snr", "local"]].to_dict("records")))
        X = X[X.code.map(ok_f)].groupby("era").head(6)
        from PIL import Image
        for e in ERA:
            ims = [Image.open(os.path.join(OUT, "fig", c + ".jpg")) for c in X.code[X.era == e]]
            w, h = ims[0].size
            M = Image.new("RGB", (w * 2, h * 3), "white")
            for i, im in enumerate(ims):
                M.paste(im.resize((w, h)), ((i % 2) * w, (i // 2) * h))
            M.save(os.path.join(OUT, f"montage_{e}.jpg"), quality=70)
        T.append(f"\nexamples: {OUT}/montage_2018-21.jpg, montage_2023-25.jpg")
    open(os.path.join(TR, "rcs_px.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "rcs_px.json"), "w"), indent=1, default=str)
    print("\n".join(T))


if __name__ == "__main__":
    main()
