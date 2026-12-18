"""Tables for the surface-event-types dashboard (ledger C70-C73) -> data/subtype/dash/

  refs.csv          reference events per class and volcano
  accuracy.csv      balanced accuracy per task and feature set (feasibility.json)
  confusion.csv     6-class confusion, all physics (5-fold x3)
  features.csv      key features per reference event (long + multi-station)
  anim.json         example events for the moving-source animation: per station x, y (km from summit), distance and the
                    1-20 Hz 2-s RMS envelope (1 s steps, from 120 s before the start), as recorded and faded to 18 and 12 dB
  fade.json         one station of one example, the 1-20 Hz trace as min/max per 0.5 s, at each noise-test level
  noise.csv         noise test accuracy per task, level and mode (noise_test.json)
  catalog_snr.csv   histogram of catalog su SNR (median of the 3 best stations), 50k random su
  helens_fi.csv     St Helens debris flows and avalanches: frequency index at the peak, event and day-before noise
  cands.csv         predicted types of the biggest unlabelled Rainier su (apply.py), if present

  ~/miniconda3/envs/surface/bin/python src/subtype/export_dash.py
"""
import os, sys, json
import numpy as np, pandas as pd
import scipy.signal as ss

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import feasibility as F

OUT = os.path.join(F.REPO, "data", "subtype", "dash")
EXAMPLES = {"rockfall": ["esec177", "esec120", "esec26"], "snow avalanche": ["logR37", "esec176", "esec335"]}
FADE_ID = "esec177"
NICE = {"short physics": "Short window", "long physics": "Whole event", "multi-station": "Across stations",
        "long + multi": "Whole event + stations", "all physics": "All waveform", "context": "Season and hour only", "all": "All + season"}


def km_xy(lat, lon, la0, lo0):
    return (lon - lo0) * 111.32 * np.cos(np.radians(la0)), (lat - la0) * 110.57


def main():
    os.makedirs(OUT, exist_ok=True)
    R = pd.read_csv(os.path.join(F.W, "refs.csv"))
    R.groupby(["cls", "volcano"]).size().rename("n").reset_index().to_csv(os.path.join(OUT, "refs.csv"), index=False)

    J = json.load(open(os.path.join(F.OUT, "feasibility.json")))
    rows = []
    for k, v in J.items():
        for pre, task in [("pair Rainier rockfall / snow avalanche ", "Rainier: rockfall vs snow avalanche"),
                          ("pair Helens debris flow / snow avalanche ", "St Helens: debris flow vs snow avalanche"),
                          ("pair None icequake / summit LF ", "Rainier: icequake vs summit LF"),
                          ("6 classes, 5-fold x3, ", "All six types")]:
            if k.startswith(pre):
                fs = k[len(pre):]
                rows.append(dict(task=task, features=NICE[fs], key=fs, accuracy=v if isinstance(v, float) else v["balanced_accuracy"],
                                 chance=0.5 if task != "All six types" else round(1 / 6, 3)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "accuracy.csv"), index=False)
    cm = J["6 classes, 5-fold x3, all physics"]["confusion"]
    pd.DataFrame([dict(true=a, pred=b, n=cm[i][j]) for i, a in enumerate(F.CLASSES) for j, b in enumerate(F.CLASSES)]).to_csv(
        os.path.join(OUT, "confusion.csv"), index=False)

    L = pd.read_csv(os.path.join(F.W, "features_long.csv"))
    M = pd.read_csv(os.path.join(F.W, "features_multi.csv"))
    X = R[["id", "cls", "volcano", "source"]].merge(L[["id", "L_snr_db", "L_env_flatness", "L_fi_peak"]], on="id").merge(
        M[["id", "M_peak_time_spread_s", "M_env_similarity", "M_fi_spread", "M_n_sta"]], on="id", how="left")
    X.round(3).to_csv(os.path.join(OUT, "features.csv"), index=False)

    # animation: envelopes per station for the examples, as recorded and faded
    rng = np.random.default_rng(3)
    anim = []
    for cls, ids in EXAMPLES.items():
        for i in ids:
            r = R[R.id == i].iloc[0]
            z = np.load(os.path.join(F.W, "wave_multi", f"{i}.npz"), allow_pickle=True)
            nz = np.load(os.path.join(F.W, "noise", f"{i}.npz"), allow_pickle=True)
            la0, lo0 = F.VOLC[r.volcano]
            for lvl in [None, 18.0, 12.0]:
                nn = nz if lvl is not None else {"data": [np.zeros(1)] * len(z["data"])}     # as recorded: every station
                d, ev_db, snr = F.degrade(z, nn, lvl, rng)
                sta = []
                for name, x, fs, la, lo in zip(d["stations"], d["data"], d["fs"], d["lat"], d["lon"]):
                    e = F._env1(x, fs)
                    i0 = int((F.LONG_PRE - 30) / F.RMS_STEP)
                    no = np.median(e[:i0])
                    rec = bool(e[i0:].max() >= 3 * no)
                    xx, yy = km_xy(la, lo, la0, lo0)
                    sta.append(dict(station=str(name), x=round(float(xx), 2), y=round(float(yy), 2),
                                    d_km=round(float(np.hypot(xx, yy)), 2), recorded=rec, snr_db=round(float(20 * np.log10(e[i0:].max() / no)), 1),
                                    peak_s=float(i0 + np.argmax(e[i0:])) - F.LONG_PRE,
                                    env=[round(float(v), 3) for v in (e / e[i0:].max())[:720]]))
                lv = "As recorded" if lvl is None else f"{lvl:.0f} dB"
                fm = F.multi_features(d, (la0, lo0))
                anim.append(dict(id=i, cls=cls, level=lv, note=str(r.note), t0=str(r.t0), event_db=round(float(ev_db), 1),
                                 peak_spread_s=fm.get("M_peak_time_spread_s"), env_similarity=fm.get("M_env_similarity"),
                                 n_recorded=fm.get("M_n_sta"), stations=sta))
    json.dump(anim, open(os.path.join(OUT, "anim.json"), "w"), default=lambda o: None if o != o else float(o))

    # fade: best station of FADE_ID, trace at each level
    z = np.load(os.path.join(F.W, "wave_multi", f"{FADE_ID}.npz"), allow_pickle=True)
    nz = np.load(os.path.join(F.W, "noise", f"{FADE_ID}.npz"), allow_pickle=True)
    fade = []
    rng = np.random.default_rng(5)
    for lvl in F.NOISE_LEVELS:
        d, ev_db, snr = F.degrade(z, nz, lvl, rng)
        k = int(np.argmax(snr))
        x, fs = np.asarray(d["data"][k], float), d["fs"][k]
        y = ss.sosfiltfilt(ss.butter(4, [1, min(20, 0.45 * fs)], "bandpass", fs=fs, output="sos"), ss.detrend(x))
        n = int(0.5 * fs)
        y = y[:len(y) // n * n].reshape(-1, n)
        lo, hi = y.min(1), y.max(1)
        s = max(abs(lo).max(), abs(hi).max())
        e = F._env1(x, fs)
        meas = 20 * np.log10(e[90:].max() / np.median(e[:90]))
        fade.append(dict(level="As recorded" if lvl is None else f"{lvl:.0f} dB", station_snr_db=round(float(meas), 1),
                         lo=[round(float(v / s), 3) for v in lo], hi=[round(float(v / s), 3) for v in hi]))
    json.dump(dict(id=FADE_ID, note=str(R[R.id == FADE_ID].note.iloc[0]), dt=0.5, t_start=-F.LONG_PRE, levels=fade),
              open(os.path.join(OUT, "fade.json"), "w"))

    N = json.load(open(os.path.join(F.OUT, "noise_test.json")))
    rows = []
    for task, lv in N.items():
        if task == "signatures":
            continue
        for l, v in lv.items():
            rows += [dict(task=task, level=l, mode="Learned on big, tested on faded", accuracy=v["A_big_to_small"], too_few_stations=v["no_multi"]),
                     dict(task=task, level=l, mode="Learned and tested on faded", accuracy=v["B_same_size"], too_few_stations=v["no_multi"])]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "noise.csv"), index=False)
    sg = []
    for k, lv in N["signatures"].items():
        for l, v in lv.items():
            sg.append(dict(feature=k, level=l, rockfall=v["rockfall"], avalanche=v["avalanche"], p=round(v["p"], 4)))
    pd.DataFrame(sg).to_csv(os.path.join(OUT, "signatures.csv"), index=False)

    A = pd.read_parquet("/data/wsd01/ak287/trends/amps.parquet")
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "label"])
    s = C[C.label == "su"].sample(50000, random_state=0)
    g = A[A.id.isin(s.id)].sort_values("snr_db", ascending=False).groupby("id").snr_db.apply(lambda q: q.head(3).median())
    h, b = np.histogram(g.clip(0, 60), bins=np.arange(0, 62, 2))
    pd.DataFrame(dict(snr_lo=b[:-1], snr_hi=b[1:], share=(h / h.sum()).round(4))).to_csv(os.path.join(OUT, "catalog_snr.csv"), index=False)

    Q = pd.read_csv(os.path.join(F.W, "helens_check.csv"))
    Nf = pd.read_csv(os.path.join(F.W, "features_noise.csv"))
    c = Nf[Nf.level == "clean"].set_index("id")
    Q = Q.merge(R[["id", "source", "t0"]], on="id")
    pd.DataFrame(dict(id=Q.id, cls=Q.cls, source=Q.source, date=Q.t0.str[:10], event_fi=Q.id.map(c.L_fi_peak).round(2),
                      noise_fi=Q.L_fi_peak.round(2), event_db=Q.id.map(c.clean_db))).to_csv(os.path.join(OUT, "helens_fi.csv"), index=False)

    p = os.path.join(F.REPO, "data", "subtype", "cands_pred.csv")
    if os.path.exists(p):
        P = pd.read_csv(p)
        cols = ["id", "t0", "M", "d_summit_km", "pred", "p_pred", "month", "clean_db", "M_peak_time_spread_s", "M_env_similarity", "L_fi_peak"]
        P[[c_ for c_ in cols if c_ in P]].round(3).to_csv(os.path.join(OUT, "cands.csv"), index=False)
    for f in sorted(os.listdir(OUT)):
        print(f, os.path.getsize(os.path.join(OUT, f)))


if __name__ == "__main__":
    main()
