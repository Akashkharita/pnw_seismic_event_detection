"""Rainier benchmark: eq / px / su / noise traces at Rainier stations, 2021-2022 (no model trained on them), each
labelled by evidence that does not come from QuakeXNet, in tiers.

Sources (all already in the training format, velocity 50 Hz, onset at sample 5500):
  pnsn     quakexnet_retrain_vel events.h5 rows at RAINIER stations, test years: analyst eq / px (comcat) and su (exotic)
  px_seen  the same for px before 2021 (train/val for v6+), reported apart because the models saw them
  curated  summit_su curated.h5, 2021-2022 (physics-labelled summit su, held out of v13 training)
  noise    rainier_noise.h5 windows 2021-2022 (150 s)
Tiers (gold = two independent kinds of evidence agree; silver = the catalog label only):
  eq       gold if the pickers call the event eq-like (summit_su.py rule: volpick S >= 0.5 at >= 5 stations <= 15 km
           from the summit, or surfcat E >= 0.5 at >= 2)
  px       gold if local daytime (08-17 h) and at a quarry: >= QUARRY_N other PNSN explosions within QUARRY_KM
  su pnsn  gold if not eq-like and the surfcat su picker fires (a4 P >= 0.5) at >= 2 stations; eq-like -> "conflict"
  curated  gold (summit location, no blasts there + not eq-like + >= 3 stations agree; summit_su.py)
  noise    gold if noise_clean.py passes it (no drift, picker P < 0.25 and E < 0.5, peak/median <= 10 dB, STA/LTA <= 4)

Stages:
  ~/miniconda3/envs/surface/bin/python src/retrain/bench.py sample --out /data/wsd01/ak287/bench
  ~/miniconda3/envs/surface/bin/python src/retrain/pick_summit.py fetch --out /data/wsd01/ak287/bench --procs 24
  PYTHONPATH=/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/pick_summit.py pick --out ...
  ~/miniconda3/envs/surface/bin/python src/retrain/bench.py label --out ...     -> traces.csv, bench.h5, label_report.txt
  ~/miniconda3/envs/surface/bin/python src/retrain/bench.py eval --out ... --models v6=models/quakexnet_v6/best.pt ...
"""
import os, sys, argparse
import numpy as np, pandas as pd, h5py

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pick_summit import STATIONS, km
from summit_su import NEAR, PTH, N_S, N_E
from train import RAINIER, FS, WIN, ONSET, CLS

V, SU = "/data/wsd01/ak287/quakexnet_retrain_vel", "/data/wsd01/ak287/summit_su"
COMCAT = "/data/whd02/niyiyu_data/PNWML/comcat/metadata.csv"
TEST_FROM, QUARRY_KM, QUARRY_N = 2021, 3.0, 5
OFFSETS = [10, 25, 40]                                  # onset position in the 100 s window, s


def sample(out):
    e = pd.read_csv(os.path.join(V, "events.csv"))
    e["row"], e["year"] = np.arange(len(e)), e.onset.str[:4].astype(int)
    e = e[e.station_code.isin(RAINIER)]
    e = e[(e.year >= TEST_FROM) | ((e.cls == "px") & (e.year < TEST_FROM))].copy()
    e["source"] = np.where(e.year >= TEST_FROM, "pnsn", "px_seen")
    e["id"] = e.cls + "_" + e.event_id.astype(str)
    ev = e.groupby("id").agg(group=("source", "first"), cls=("cls", "first"), tref=("onset", "min"),
                             lat=("source_latitude_deg", "first"), lon=("source_longitude_deg", "first"),
                             origin=("source_origin_time", "first")).reset_index()
    ev["sta"] = ";".join(STATIONS)
    ev.to_csv(os.path.join(out, "events.csv"), index=False)
    e.to_csv(os.path.join(out, "pnsn_traces.csv"), index=False)
    print(ev.groupby(["group", "cls"]).size().to_string(), "\ntraces", e.groupby(["source", "cls"]).size().to_dict(), flush=True)


def eq_like(pk):
    """summit_su.py eq rule per event id, from pick_summit picks.csv."""
    win = lambda c: pk[c].where(pk[c + "_t"].between(40, 100), 0.0)
    pk = pk.assign(vS=win("volpick_S"), aE=win("a4_E"), aP=win("a4_P"))
    n = pk[pk.station.isin(NEAR)].groupby("id").agg(nS=("vS", lambda x: (x >= PTH).sum()), nE=("aE", lambda x: (x >= PTH).sum()))
    a = pk.groupby("id").agg(nP=("aP", lambda x: (x >= 0.5).sum()), n_sta=("station", "size"))
    r = a.join(n).fillna(0)
    r["eq_like"] = (r.nS >= N_S) | (r.nE >= N_E)
    return r


def label(out):
    ev = pd.read_csv(os.path.join(out, "events.csv"))
    tr = pd.read_csv(os.path.join(out, "pnsn_traces.csv"))
    ev = ev.join(eq_like(pd.read_csv(os.path.join(out, "picks.csv"))), on="id")
    # px evidence: local daytime, and a quarry = repeated PNSN explosions at the same place (all years)
    o = pd.to_datetime(ev.origin, utc=True, format="ISO8601", errors="coerce")
    ev["local_hour"] = o.dt.tz_convert("America/Los_Angeles").dt.hour
    c = pd.read_csv(COMCAT, low_memory=False, usecols=["event_id", "source_latitude_deg", "source_longitude_deg", "source_type"])
    c = c[c.source_type == "explosion"].drop_duplicates("event_id")
    ev["quarry_n"] = [int((km(c.source_latitude_deg, c.source_longitude_deg, la, lo) <= QUARRY_KM).sum()) - 1
                      if np.isfinite(la) else -1 for la, lo in zip(ev.lat, ev.lon)]
    ev["dist_summit_km"] = km(ev.lat, ev.lon)
    picked = ev.n_sta.notna()
    ev["tier"] = "silver"
    ev.loc[(ev.cls == "eq") & picked & ev.eq_like.eq(True), "tier"] = "gold"
    ev.loc[(ev.cls == "px") & ev.local_hour.between(8, 17) & (ev.quarry_n >= QUARRY_N), "tier"] = "gold"
    ev.loc[(ev.cls == "su") & picked & ev.eq_like.eq(False) & (ev.nP >= 2), "tier"] = "gold"
    ev.loc[(ev.cls == "su") & ev.eq_like.eq(True), "tier"] = "conflict"
    ev.loc[~picked & (ev.cls != "px"), "tier"] = "no_picks"
    tr = tr.merge(ev[["id", "tier", "local_hour", "quarry_n", "dist_summit_km", "eq_like", "nS", "nE", "nP"]], on="id")
    tr = tr.assign(station=tr.station_network_code + "." + tr.station_code, src_file="events", label=tr.cls)

    cu = pd.read_csv(os.path.join(SU, "curated_built.csv"))
    cu["src_row"] = np.arange(len(cu))
    cu = cu[cu.onset.str[:4].astype(int) >= TEST_FROM].assign(source="curated", tier="gold", label="su", src_file="curated")
    cu = cu.rename(columns={"dist": "dist_sta_km"})

    rn = pd.read_csv(os.path.join(V, "rainier_noise.csv"))
    fl = pd.read_csv("/data/wsd01/ak287/noise_clean/flags.csv").query("set == 'rainier'").set_index("row")
    rn = rn.join(fl[["peak_med_db", "stalta_max", "a4_p", "a4_e", "drift"]])
    rn["src_row"] = np.arange(len(rn))
    rn = rn[rn.trace_start_time.str[:4].astype(int) >= TEST_FROM].copy()
    clean = ~rn.drift & (rn.a4_p < 0.25) & (rn.a4_e < 0.5) & (rn.peak_med_db <= 10) & (rn.stalta_max <= 4)
    rn = rn.assign(source="noise", label="no", tier=np.where(clean, "gold", "silver"), src_file="noise",
                   station=rn.station_network_code + "." + rn.station_code, id="no_" + rn.src_row.astype(str))

    tr["src_row"] = tr.row
    cols = ["id", "source", "label", "tier", "station", "onset", "src_file", "src_row"]
    T = pd.concat([tr, cu, rn], ignore_index=True)
    T = T[cols + [k for k in T.columns if k not in cols and k not in ("row",)]]
    ev_rows = T.src_file != "noise"
    X = np.zeros((ev_rows.sum(), 3, 14000), np.float16); E = np.zeros((ev_rows.sum(), 280), np.float32)
    for f, path in [("events", os.path.join(V, "events.h5")), ("curated", os.path.join(SU, "curated.h5"))]:
        m = (T.src_file[ev_rows] == f).to_numpy()
        r = T.src_row[ev_rows][m].to_numpy().astype(int); o = np.argsort(r)
        with h5py.File(path) as h:
            x, en = h["X"][np.sort(r)], h["env"][np.sort(r)]
        X[np.where(m)[0][o]], E[np.where(m)[0][o]] = x, en
    with h5py.File(os.path.join(V, "rainier_noise.h5")) as h:
        N = h["X"][np.sort(T.src_row[~ev_rows].to_numpy().astype(int))]
    T["h5_row"] = -1
    T.loc[ev_rows, "h5_row"] = np.arange(ev_rows.sum())
    nr = T.src_row[~ev_rows].to_numpy().astype(int)
    T.loc[~ev_rows, "h5_row"] = np.argsort(np.argsort(nr))
    # trace SNR: Z 1-20 Hz envelope peak in the 30 s after the onset over the median of the 60 s ending 5 s before
    pre = np.median(E[:, ONSET // FS - 65:ONSET // FS - 5], 1)
    T.loc[ev_rows, "snr_db"] = 10 * np.log10(E[:, ONSET // FS:ONSET // FS + 30].max(1) / (pre + 1e-30))
    with h5py.File(os.path.join(out, "bench.h5"), "w") as h:
        h["X"], h["env"], h["N"] = X, E, N
    T.to_csv(os.path.join(out, "traces.csv"), index=False)
    ev.to_csv(os.path.join(out, "events_labelled.csv"), index=False)

    L = ["== benchmark traces by source / label / tier", T.groupby(["source", "label", "tier"]).size().unstack(fill_value=0).to_string(),
         "\n== events by source / class / tier", ev.groupby(["group", "cls", "tier"]).size().unstack(fill_value=0).to_string(),
         "\n== evidence medians per class (pnsn events with picks)",
         ev[ev.n_sta.notna()].groupby(["group", "cls"])[["nS", "nE", "nP", "n_sta", "quarry_n", "local_hour"]].median().to_string(),
         "\n== px: daytime share / quarry share / distance to summit km (median)",
         ev[ev.cls == "px"].groupby("group").apply(lambda g: pd.Series(dict(n=len(g), day=g.local_hour.between(8, 17).mean(),
            quarry=(g.quarry_n >= QUARRY_N).mean(), dist=g.dist_summit_km.median()))).round(2).to_string(),
         "\n== traces per station (gold events)", T[T.tier == "gold"].groupby(["station", "label"]).size().unstack(fill_value=0).to_string()]
    open(os.path.join(out, "label_report.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def evaluate(out, models):
    import torch
    sys.path.insert(0, os.path.join(HERE, ".."))
    from train import Prep
    from load_model import load_quakexnet
    from sklearn.metrics import f1_score
    dev = "cuda"
    T = pd.read_csv(os.path.join(out, "traces.csv"), low_memory=False)
    with h5py.File(os.path.join(out, "bench.h5")) as h:
        X, N = torch.tensor(h["X"][:], device=dev), torch.tensor(h["N"][:], device=dev)
    ms = {"v3": load_quakexnet(device=dev).eval()}
    for nm in models:
        k, p = nm.split("=")
        m = load_quakexnet(device=dev); m.load_state_dict(torch.load(p, map_location=dev)); ms[k] = m.eval()
    ev_m = (T.src_file != "noise").to_numpy()
    hr = T.h5_row.to_numpy().astype(int)
    P = {}
    with torch.no_grad():
        for k, m in ms.items():
            prep, acc = Prep(m, dev), np.zeros((len(T), len(OFFSETS), 4))
            for j, o in enumerate(OFFSETS):
                for a in range(0, len(T), 512):
                    sl = np.arange(a, min(a + 512, len(T)))
                    w = torch.stack([X[hr[i], :, ONSET - o * FS:ONSET - o * FS + WIN] if ev_m[i] else
                                     N[hr[i], :, j * 1250:j * 1250 + WIN] for i in sl]).float()
                    acc[sl, j] = torch.softmax(m(prep(w)), -1).cpu().numpy()
            P[k] = acc
            np.save(os.path.join(out, f"probs_{k}.npy"), acc)
    lab = T.label.map(CLS.index).to_numpy()
    snr_bin = pd.cut(T.snr_db, [-np.inf, 5, 10, 20, np.inf], labels=["<5", "5-10", "10-20", ">20"]).astype(str)
    rows = []
    def add(sub, name, pred, y, k):
        r = dict(model=k, subset=name, n=int(sub.sum()))
        if sub.sum() == 0:
            return
        yy, pp = y[sub], pred[sub]
        r["macro_f1"] = round(float(f1_score(yy, pp, average="macro", labels=np.unique(yy))), 3)
        for c in ["eq", "px", "su", "no"]:
            t = yy == CLS.index(c)
            if t.any():
                r[f"{c}_n"] = int(t.sum())
                for c2 in ["eq", "px", "su", "no"]:
                    r[f"{c}->{c2}"] = round(float((pp[t] == CLS.index(c2)).mean()), 3)
        rows.append(r)
    for k, acc in P.items():
        pred = acc.argmax(-1)                                   # (trace, offset)
        y = np.repeat(lab[:, None], len(OFFSETS), 1)
        g = (T.tier == "gold").to_numpy()[:, None].repeat(len(OFFSETS), 1)
        src = T.source.to_numpy()[:, None].repeat(len(OFFSETS), 1)
        sb = snr_bin.to_numpy()[:, None].repeat(len(OFFSETS), 1)
        add(g & (src != "px_seen"), "gold (unseen)", pred, y, k)
        add((T.tier != "conflict").to_numpy()[:, None] & (src != "px_seen"), "gold+silver (unseen)", pred, y, k)
        for s in ["pnsn", "curated", "noise", "px_seen"]:
            add(g & (src == s), f"gold {s}", pred, y, k)
        for b in ["<5", "5-10", "10-20", ">20"]:
            add(g & (src != "px_seen") & (src != "noise") & (sb == b), f"gold events SNR {b}", pred, y, k)
        # event level: mean probability over the event's traces and offsets
        e = T[ev_m].assign(**{c: acc[ev_m].mean(1)[:, i] for i, c in enumerate(CLS)})
        e = e[e.tier == "gold"].groupby(["id", "source", "label"])[CLS].mean().reset_index()
        e_pred = e[CLS].to_numpy().argmax(1)[:, None]
        e_y = e.label.map(CLS.index).to_numpy()[:, None]
        add((e.source != "px_seen").to_numpy()[:, None], "EVENT gold (unseen)", e_pred, e_y, k)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(out, "eval.csv"), index=False)
    L = []
    for sub in R.subset.unique():
        x = R[R.subset == sub].set_index("model")
        cols = ["n", "macro_f1"] + [c for c in ["eq->eq", "eq->px", "px->px", "px->su", "px->eq", "su->su", "su->px", "su->eq", "no->no"] if c in x]
        L.append(f"\n== {sub}\n" + x[cols].to_string())
    st = T[(T.tier == "gold") & (T.label == "su")]
    L.append("\n== gold su -> px share by station (trace level, all offsets)")
    L.append(pd.DataFrame({k: pd.Series((P[k][st.index].argmax(-1) == CLS.index("px")).mean(1), index=st.index).groupby(st.station).mean()
                           for k in P}).assign(n=st.groupby("station").size()).round(2).sort_values("n", ascending=False).to_string())
    open(os.path.join(out, "eval_report.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "label", "eval"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*", default=[])
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "wave"), exist_ok=True)
    {"sample": lambda: sample(a.out), "label": lambda: label(a.out), "eval": lambda: evaluate(a.out, a.models)}[a.stage]()


if __name__ == "__main__":
    main()
