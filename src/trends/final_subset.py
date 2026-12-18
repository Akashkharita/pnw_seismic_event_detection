"""Does the Sep 2022 network growth change the final event labels? The final classifier (relabel_stream.label:
gradient boosting on network features of v13 probabilities, picks and amplitudes, trained on events before 2021)
re-run on the same events twice: with every station, and with only the 2019 stations (the six CC stations within
22 km added in 2020-21 removed: CRBN, GTWY, KAUT, OPCH, PARA, VOIT). 60 random usable RCS + LO2 days per era
(2019-21, 2023-25; seed 0), all catalog events of those days, and the counted RCS + LO2 events among them.
If the 2023-25 su share comes back with OLD stations only, the extra stations push the final label away from su;
the network features (vote shares, top-3 loudest, amplitude decay, picks) show which.

  OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/trends/final_subset.py   (without the cap sklearn stalls on this machine)
Out: data/trends/final_subset.txt / .json; /data/wsd01/ak287/trends/final_subset/feats.csv
"""
import os, sys, json, shutil, tempfile
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
from old_trend import TR

RELABEL = "/data/wsd01/ak287/relabel/days"
OUT = "/data/wsd01/ak287/trends/final_subset"
# The final labels only use stations within 22 km (pick_summit.STATIONS), so the far CC stations of Sep 2022 (ARAT, TABR,
# ...) never enter them. Within 22 km, six CC stations joined in 2020-21; OLD = the 2019 set, NEW = those six.
NEW = {"CC.CRBN", "CC.GTWY", "CC.KAUT", "CC.OPCH", "CC.PARA", "CC.VOIT"}
CL = ["eq", "px", "su"]
COLS = None


def feats(day):
    from event_net import event_feats
    d = os.path.join(RELABEL, day)
    if not os.path.exists(os.path.join(d, "DONE")) or os.path.getsize(os.path.join(d, "qxn.csv")) < 50:
        return None
    full = event_feats(d, "v13").assign(stations="all")
    tmp = tempfile.mkdtemp(dir=OUT)
    try:
        shutil.copy(os.path.join(d, "events.csv"), tmp)
        for f in ["qxn.csv", "picks.csv"]:
            x = pd.read_csv(os.path.join(d, f))
            x[~x.station.isin(NEW)].to_csv(os.path.join(tmp, f), index=False)
        old = event_feats(tmp, "v13").assign(stations="old")
    finally:
        shutil.rmtree(tmp)
    return pd.concat([full, old]).assign(day=day)


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from event_net import event_feats
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, "feats.csv")
    if not os.path.exists(f):
        ud = pd.to_datetime(pd.read_csv("/data/wsd01/ak287/trends/usable_pair_days.csv").day)
        rng = np.random.default_rng(0)
        days = []
        for a, b in [(2019, 2021), (2023, 2025)]:
            x = ud[(ud.dt.year >= a) & (ud.dt.year <= b)]
            days += list(x.iloc[rng.choice(len(x), 60, replace=False)].dt.strftime("%Y-%m-%d"))
        with Pool(12) as p:
            F = pd.concat([x for x in p.imap_unordered(feats, days) if x is not None], ignore_index=True)
        F.to_csv(f, index=False)
    F = pd.read_csv(f)
    EN = "/data/wsd01/ak287/event_net"
    g = event_feats(EN, "v13")
    cols = [c for c in g if c.startswith("q_")] + ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det",
                                                     "nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
    tr = g[g.split == "train"]; y = tr.cls.map(CL.index)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=1 / y.map(y.value_counts()))
    F["label"] = np.array(CL)[clf.predict_proba(F[cols]).argmax(1)]
    F["era"] = np.where(pd.to_datetime(F.day).dt.year <= 2021, "2019-21", "2023-25")
    from drift_review import events
    E, _ = events()
    F["counted"] = F.id.isin(set(E.id))
    final = pd.read_pickle("/data/wsd01/ak287/final/labels.pkl")[["id", "label"]].set_index("id").label
    F["final"] = F.id.map(final)
    T, out = [f"days {F.day.nunique()}, events {F.id.nunique()} (counted RCS+LO2 {F[F.counted].id.nunique()})"], {}
    for name, h in [("all events", F), ("counted RCS+LO2 events", F[F.counted])]:
        T.append(f"\n{name}: label shares by era, all stations vs OLD stations only (production final label in brackets)")
        for e, x in h.groupby("era"):
            s = {k: x[x.stations == k].label.value_counts(normalize=True).reindex(CL, fill_value=0).round(3) for k in ["all", "old"]}
            fin = x[x.stations == "all"].final.value_counts(normalize=True).reindex(CL, fill_value=0).round(3)
            out[f"{name} {e}"] = {k: v.to_dict() for k, v in s.items()} | {"final": fin.to_dict()}
            T.append(f"  {e}: all " + " ".join(f"{c} {s['all'][c]:.2f}" for c in CL) + "   old-only " + " ".join(f"{c} {s['old'][c]:.2f}" for c in CL)
                     + "   (final " + " ".join(f"{c} {fin[c]:.2f}" for c in CL) + ")")
        W = h.pivot_table(index="id", columns="stations", values="label", aggfunc="first").dropna().join(h.drop_duplicates("id").set_index("id").era)
        for e, x in W.groupby("era"):
            T.append(f"   {e} all -> old: " + ", ".join(f"{a}->{b} {n}" for (a, b), n in x.groupby(["all", "old"]).size().items() if a != b) + f"  (of {len(x)})")
    T.append("\nsu share per year, all stations | old only: all events ; counted events")
    F["year"] = pd.to_datetime(F.day).dt.year
    for y, x in F.groupby("year"):
        a = {k: (x[(x.stations == k)].label == "su").mean() for k in ["all", "old"]}
        c = {k: (x[(x.stations == k) & x.counted].label == "su").mean() for k in ["all", "old"]}
        T.append(f"  {y}: {a['all']:.2f} | {a['old']:.2f}  ;  {c['all']:.2f} | {c['old']:.2f}   (days {x.day.nunique()})")
    T.append("\nnetwork features of the counted events, median, all stations | old only")
    feat = ["n_sta", "n_det", "q_su_vote", "q_px_vote", "q_eq_vote", "q_su_top3", "q_px_top3", "top_d_summit", "amp_decay", "nP", "ps_share"]
    for e, x in F[F.counted].groupby("era"):
        a, o = x[x.stations == "all"][feat].median(), x[x.stations == "old"][feat].median()
        T.append(f"  {e}: " + "  ".join(f"{k} {a[k]:.2f}|{o[k]:.2f}" for k in feat))
    open(os.path.join(TR, "final_subset.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "final_subset.json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    main()
