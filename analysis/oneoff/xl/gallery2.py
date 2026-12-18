# Gallery 2: sub-events after splitting with n_core >= 5 that Wes did not label (12 random), next to 4 Wes-labelled ones.
import numpy as np, pandas as pd, obspy, matplotlib, warnings
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from obspy import UTCDateTime as T
warnings.filterwarnings("ignore")
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/stations"
C = "/data/wsd01/ak287/helicorder/iris_cache"
INK, INK2, MUTED, AMB, SU, EQ, BAND = "#0b0b0b", "#52514e", "#898781", "#eda100", "#2a78d6", "#eb6834", "#fbe7b5"
SEL = ["UW.STAR", "UW.RCM", "UW.RCS", "CC.MILD", "CC.OBSR", "UW.RER", "CC.PARA", "CC.COPP", "CC.PANH", "UW.LON", "UW.FMW", "CC.GNOB", "CC.PR05", "CC.RUSH", "CC.LONR", "CC.PR04", "CC.OPCH"]
S = pd.read_csv("/data/wsd01/ak287/helicorder_sel/split/split.csv").dropna(subset=["onset"])
E = pd.read_csv("/data/wsd01/ak287/helicorder_sel/catalog/events.csv").set_index("event_id")
d = pd.read_csv("/home/ak287/pnw_seismic_event_detection/data/pensive_labels_20261123.csv", parse_dates=["Signal Start (UTC)"])
w = d[d.Subnet == "Rainier"].copy(); w["t"] = w["Signal Start (UTC)"].dt.tz_localize("UTC").astype("int64") / 1e9
w = w[(w.t >= T("2026-11-13").timestamp) & (w.t < T("2026-11-20").timestamp)]
wt = w.t.values
S["wes"] = [w.Label.values[np.argmin(np.abs(wt - (o + 10)))] if np.any((o - 20 <= wt) & (o + 40 >= wt)) else None for o in S.onset]
X = S[(S.n_core >= 5) & S.wes.isna()]
print(len(X), "unlabelled sub-events with n_core >= 5; by n_core", X.n_core.value_counts().sort_index().to_dict())
pick = pd.concat([X[X.n_core == 5].sample(4, random_state=1), X[X.n_core == 6].sample(4, random_state=2), X[X.n_core >= 7].sample(4, random_state=3)])
ref = pd.concat([S[(S.wes == lab) & (S.n_core >= 5)].sample(1, random_state=5) for lab in ("su", "lf", "rs", "eq")])
cache = {}
def trace(ns, t0, t1):
    day = str(t0.date)
    if (ns, day) not in cache:
        try: st = obspy.read(f"{C}/{ns}/{day}.mseed").select(component="Z"); st.merge(fill_value=0); cache[(ns, day)] = st
        except Exception: cache[(ns, day)] = None
    st = cache[(ns, day)]
    if st is None or not len(st): return None
    tr = st[0].slice(t0, t1).copy()
    if tr.stats.npts < 100: return None
    tr.detrend("demean"); tr.taper(0.03); tr.filter("bandpass", freqmin=1, freqmax=min(20, 0.45 * tr.stats.sampling_rate), corners=4, zerophase=True)
    return tr
def panel(ax, r, title, col):
    t0 = T(r.onset) - 30; core = set(r.stations.split(",")); mem = set(E.loc[r.event_id, "stations"].split(","))
    ax.axvspan(0, 12, color=BAND, lw=0, zorder=0)
    for i, ns in enumerate(SEL):
        tr = trace(ns, t0, t0 + 150)
        if tr is None: continue
        y = tr.data / (np.abs(tr.data).max() + 1e-12)
        ax.plot(tr.times() - 30, len(SEL) - 1 - i + 0.48 * y, lw=0.35, color=INK if ns in core else ("#8e8c85" if ns in mem else "#cfcdc6"), zorder=2)
        ax.text(-32, len(SEL) - 1 - i, ns.split(".")[1], fontsize=5.5, ha="right", va="center", color=INK if ns in core else MUTED)
    ax.set_xlim(-30, 120); ax.set_ylim(-1, len(SEL)); ax.set_yticks([]); ax.tick_params(labelsize=7)
    for s in ("left", "top", "right"): ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", fontsize=8.5, pad=3, color=col, fontweight="bold")
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.035, 0.965, "STATION SELECTION", fontsize=11, color=AMB, fontweight="bold", va="top")
fig.text(0.035, 0.935, f"After splitting: {len(X)} events on ≥ 5 stations within 12 s that Wes did not label", fontsize=18, fontweight="bold", color=INK, va="top")
fig.text(0.035, 0.888, "Top row: Wes-labelled events for reference. Rows 2–4: 12 random unlabelled (4 with 5 core stations, 4 with 6, 4 with 7+). Each panel starts 30 s before the onset.\n"
         "Vertical 1–20 Hz, each trace scaled to its own peak; black = core station (onset inside the 12 s band), mid-grey = in the group but outside it, light = not detected.", fontsize=9.5, color=INK2, va="top")
lab = lambda r: pd.Timestamp(r.onset, unit="s").strftime("%m-%d %H:%M:%S")
cells = [(r, f"Wes: {r.wes} · {lab(r)} UTC · {r.n_core} core", SU if r.wes != "eq" else EQ) for r in ref.itertuples()]
cells += [(r, f"#{r.event_id}{'' if r.k == 0 else '.' + str(r.k)} · {lab(r)[:-3]} UTC · {r.n_core} core · {E.loc[r.event_id, 'label']}", INK) for r in pick.itertuples()]
for k, (r, t_, col) in enumerate(cells):
    i, j = divmod(k, 4)
    ax = fig.add_axes([0.05 + j * 0.238, 0.645 - i * 0.2, 0.2, 0.16]); panel(ax, r, t_, col)
    if i == 3: ax.set_xlabel("s after onset", fontsize=7.5)
    else: ax.set_xticklabels([])
fig.savefig(f"{OUT}/3_split_gallery.png"); plt.close(fig)
pick.to_csv(f"{OUT}/3_split_gallery_events.csv", index=False)
print(pick[["event_id", "k", "n_core", "n_sub"]].assign(t=pick.onset.map(lambda o: pd.Timestamp(o, unit="s"))).to_string())
