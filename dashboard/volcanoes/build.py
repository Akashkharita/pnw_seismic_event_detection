"""Data for the Cascade volcano comparison page (index.html): the transfer test of src/retrain/other_volcanoes.py
(per-station QuakeXNet v13, sum_prob event label) and Baker su waveforms next to Rainier su / px.

  ~/miniconda3/envs/surface/bin/python dashboard/volcanoes/build.py   -> data.json, index.html (template.html + data)
Waveforms: the highest-SNR station (SNR >= 6 dB), Z ground velocity 1-20 Hz, tref-20 .. +80 s, 25 Hz; spectrograms 1 s steps, 2.56 s
windows, 1-24 Hz, dB re each trace's maximum. Spectra: |FFT| of that station, tref-5 .. +30 s (the window of
the frequency index), each normalised to its 1-20 Hz mean, median per group on a log frequency grid.
Rainier: PNSN su / px of the event_net test set (2021-2022, Rainier stations <= 22 km of the summit), labelled with
the same sum_prob rule on event_net qxn.csv.
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "retrain"))
import other_volcanoes as OV
from event_net import PRE, FS

OUT = "/data/wsd01/ak287/other_volcanoes"
EN = "/data/wsd01/ak287/event_net"
SOS = butter(4, [1, 20], "bandpass", fs=FS, output="sos")
MIN_SNR = 6                                                # dB; weaker events are left out of spectra and examples
FGRID = np.round(np.geomspace(0.5, 24, 40), 3)
rng = np.random.default_rng(1)


def best(z):
    """The station with the highest SNR: Z 1-20 Hz RMS in tref-5 .. +30 s over the RMS of tref-100 .. -30 s. Returns
    (raw Z velocity, station, snr_db). The loudest raw trace is often a noisy station, not the event."""
    v = z["vel"][:, 2].astype(np.float64) * z["amp"][:, None]
    f = sosfiltfilt(SOS, v - v.mean(1, keepdims=True), axis=1)
    sig = np.sqrt((f[:, (PRE - 5) * FS:(PRE + 30) * FS] ** 2).mean(1))
    noi = np.sqrt((f[:, (PRE - 100) * FS:(PRE - 30) * FS] ** 2).mean(1)) + 1e-30
    snr = 20 * np.log10(sig / noi)
    i = int(np.nanargmax(snr))
    return v[i], str(z["stations"][i]), float(snr[i])


def fi(x):
    """Frequency index as other_volcanoes.freq_index, on the given trace: log10 mean |X| 10-20 Hz over 1-5 Hz."""
    w = x[(PRE - 5) * FS:(PRE + 30) * FS]
    X = np.abs(np.fft.rfft((w - w.mean()) * np.hanning(len(w))))
    f = np.fft.rfftfreq(len(w), 1 / FS)
    return float(np.log10(X[(f >= 10) & (f <= 20)].mean() / (X[(f >= 1) & (f <= 5)].mean() + 1e-30) + 1e-30))


def shape(x):
    """Envelope shape of the 1-20 Hz Z trace (1 s smoothed Hilbert envelope, tref-10 .. +80 s, noise = median of
    tref-100 .. -30 s removed): rise_s = start (first sample above 10% of the peak) to peak; dur_s = start to the last
    sample above 10% of the peak."""
    from scipy.signal import hilbert
    y = sosfiltfilt(SOS, x - x.mean())
    e = np.convolve(np.abs(hilbert(y)), np.ones(FS) / FS, "same")
    e = np.clip(e - np.median(e[(PRE - 100) * FS:(PRE - 30) * FS]), 0, None)
    w = e[(PRE - 10) * FS:(PRE + 80) * FS]
    k = int(np.argmax(w))
    above = np.flatnonzero(w >= 0.1 * w[k])
    return (k - above[0]) / FS, (above[-1] - above[0]) / FS


def spectrum(x):
    w = x[(PRE - 5) * FS:(PRE + 30) * FS]
    X = np.abs(np.fft.rfft((w - w.mean()) * np.hanning(len(w))))
    f = np.fft.rfftfreq(len(w), 1 / FS)
    s = np.interp(FGRID, f, X)
    return s / s[(FGRID >= 1) & (FGRID <= 20)].mean()


def trace(x):
    y = sosfiltfilt(SOS, x - x.mean())[(PRE - 20) * FS:(PRE + 80) * FS]
    wav = y[::2] / np.abs(y).max()
    n, hop = 128, 50                                       # 2.56 s windows, 1 s steps
    fr = np.fft.rfftfreq(n, 1 / FS)
    keep = (fr >= 1) & (fr <= 24)
    S = np.array([np.abs(np.fft.rfft(y[i:i + n] * np.hanning(n)))[keep] for i in range(0, len(y) - n, hop)])
    S = 20 * np.log10(S / S.max() + 1e-6)
    return dict(wav=np.round(wav, 3).tolist(), spec=np.clip(np.round(S), -60, 0).astype(int).T.tolist(),
                spec_f=np.round(fr[keep], 2).tolist())


def main():
    ev = pd.read_csv(os.path.join(OUT, "events.csv"))
    R = pd.read_csv(os.path.join(OUT, "results.csv"))
    R = R.merge(ev[["id"] + [c for c in ["sta_km", "mag", "esec_name", "esec_type"] if c not in R]], on="id", how="left")
    v13 = R[R.model == "v13"]
    pn = v13[v13.source == "pnsn"]
    # summary: share of each predicted class per volcano and analyst class (v13 and v3), all and 2023-25 only
    summ = []
    for m in ["v13", "v3"]:
        g = R[(R.model == m) & (R.source == "pnsn")]
        for per, gg in [("all", g), ("2023-2025", g[g.year >= 2023])]:
            for (vo, c), x in gg.groupby(["volcano", "cls"]):
                summ.append(dict(model=m, period=per, volcano=vo, cls=c, n=len(x), **{f"p_{k}": round((x.pred == k).mean(), 3) for k in OV.CL},
                                 n_sta=float(x.n_sta.median()), fi=round(float(x.fi.median()), 2)))
    # Rainier reference with the same rule
    ea = pd.read_csv(os.path.join(EN, "events.csv"))
    A = ea[(ea.split == "test") & (ea.source == "pnsn")]
    q = pd.read_csv(os.path.join(EN, "qxn.csv")).query("model == 'v13'")
    rl = OV.event_labels(q[q.id.isin(A.id)]).merge(A[["id", "cls", "tref"]], on="id")
    for c, x in rl.groupby("cls"):
        summ.append(dict(model="v13", period="2021-2022", volcano="rainier", cls=c, n=len(x),
                         **{f"p_{k}": round((x.pred == k).mean(), 3) for k in OV.CL}, n_sta=float(x.n_sta.median()) if "n_sta" in x else None))
    # groups for spectra / FI / examples
    groups = {
        "baker_su_px": pn[(pn.volcano == "baker") & (pn.cls == "su") & (pn.pred == "px")],
        "baker_su_su": pn[(pn.volcano == "baker") & (pn.cls == "su") & (pn.pred == "su")],
        "helens_su": pn[(pn.volcano == "helens") & (pn.cls == "su")],
        "hood_su": pn[(pn.volcano == "hood") & (pn.cls == "su")],
        "helens_px": pn[(pn.volcano == "helens") & (pn.cls == "px")],
        "rainier_su": rl[rl.cls == "su"],
        "rainier_px": rl[rl.cls == "px"],
    }
    wdir = {k: (os.path.join(EN, "wave") if k.startswith("rainier") else os.path.join(OUT, "wave")) for k in groups}
    spec, fis, ex, shp = {}, {}, [], {}
    NEX = {"baker_su_px": 4, "baker_su_su": 2, "rainier_su": 3, "rainier_px": 3, "helens_su": 2}
    for k, g in groups.items():
        ids = g.id.tolist()
        if len(ids) > 250:
            ids = list(rng.choice(ids, 250, replace=False))
        S, F, ok, SH = [], [], [], []
        for i in ids:
            f = os.path.join(wdir[k], f"{i}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f, allow_pickle=True)
            if not len(z["vel"]):
                continue
            x, sta, snr = best(z)
            if not np.isfinite(x).all() or np.abs(x).max() == 0 or snr < MIN_SNR:
                continue
            S.append(spectrum(x)); F.append(fi(x)); ok.append((i, sta, x, snr)); SH.append(shape(x))
        S = np.array(S)
        spec[k] = dict(n=len(S), n_tried=len(ids), med=np.round(np.median(S, 0), 4).tolist(), q25=np.round(np.percentile(S, 25, 0), 4).tolist(),
                       q75=np.round(np.percentile(S, 75, 0), 4).tolist())
        fis[k] = np.round(np.array(F)[np.isfinite(F)], 3).tolist()
        shp[k] = dict(rise=[round(a, 1) for a, _ in SH], dur=[round(b, 1) for _, b in SH])
        # examples: the events nearest the group's median FI, among those with a clear signal
        if k in NEX and ok:
            Fa = np.array(F)
            order = np.argsort(np.abs(Fa - np.nanmedian(Fa)))
            row = g.set_index("id")
            for j in order[:NEX[k]]:
                i, sta, x, snr = ok[j]
                r = row.loc[i]
                ex.append(dict(group=k, id=i, station=sta, tref=str(r["tref"] if "tref" in r else r.get("tref_used", "")), fi=round(float(Fa[j]), 2), snr_db=round(snr, 1),
                               rise_s=SH[j][0], dur_s=SH[j][1], pred=str(r.pred), p=dict(eq=round(float(r.sum_eq), 2), px=round(float(r.sum_px), 2), su=round(float(r.sum_su), 2))
                               if "sum_eq" in r else None, **trace(x)))
    esec = v13[v13.source == "esec"].merge(R[(R.model == "v3") & (R.source == "esec")][["id", "pred"]], on="id", suffixes=("", "_v3"))
    esec = esec[["volcano", "esec_name", "esec_type", "year", "n_sta", "pred", "pred_v3"]].sort_values(["volcano", "year"])
    data = json.dumps(dict(summary=summ, fgrid=FGRID.tolist(), spectra=spec, fi=fis, shape=shp, examples=ex,
                           esec=esec.to_dict("records")), default=lambda o: None if o != o else o).replace("NaN", "null")
    open(os.path.join(HERE, "data.json"), "w").write(data)
    t = open(os.path.join(HERE, "template.html")).read()
    open(os.path.join(HERE, "index.html"), "w").write(t.replace("/*DATA*/null", data))
    print({k: v["n"] for k, v in spec.items()}, len(ex))


if __name__ == "__main__":
    main()
