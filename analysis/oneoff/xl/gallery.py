# Gallery: 12 random events seen on >= 8 of the 17 selected stations that Wes did not label, next to 4 Wes-labelled events.
import numpy as np, pandas as pd, obspy, matplotlib, warnings
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from obspy import UTCDateTime as T
warnings.filterwarnings("ignore")
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/stations"
C = "/data/wsd01/ak287/helicorder/iris_cache"
INK, INK2, MUTED, AMB, SU, EQ = "#0b0b0b", "#52514e", "#898781", "#eda100", "#2a78d6", "#eb6834"
SEL = ["UW.STAR", "UW.RCM", "UW.RCS", "CC.MILD", "CC.OBSR", "UW.RER", "CC.PARA", "CC.COPP", "CC.PANH", "UW.LON", "UW.FMW", "CC.GNOB", "CC.PR05", "CC.RUSH", "CC.LONR", "CC.PR04", "CC.OPCH"]  # by distance
E = pd.read_csv("/data/wsd01/ak287/helicorder_sel/catalog/events.csv")
X = pd.read_csv("sel17_nonwes_n8.csv")
rng = np.random.default_rng(7)
pick = pd.concat([X[X.n_sta == 8].sample(4, random_state=1), X[X.n_sta.isin([9, 10])].sample(4, random_state=2), X[X.n_sta >= 11].sample(4, random_state=3)])
d = pd.read_csv("/home/ak287/pnw_seismic_event_detection/data/pensive_labels_20261123.csv", parse_dates=["Signal Start (UTC)"])
w = d[d.Subnet == "Rainier"].copy(); w["t"] = w["Signal Start (UTC)"].dt.tz_localize("UTC"); w = w[(w.t >= "2026-11-13") & (w.t < "2026-11-20")]
E["a"] = pd.to_datetime(E.t_first, utc=True, format="ISO8601") - pd.Timedelta(30, "s"); E["b"] = pd.to_datetime(E.t_last, utc=True, format="ISO8601") + pd.Timedelta(40, "s")
ref = []
for lab, n in (("su", 1), ("lf", 1), ("rs", 1), ("eq", 1)):
    for r in w[w.Label == lab].sample(frac=1, random_state=4).itertuples():
        m = E[(E.a <= r.t) & (E.b >= r.t)]
        if len(m) and m.n_sta.max() >= 8:
            e = m.sort_values("n_sta").iloc[-1]; ref.append(dict(event_id=e.event_id, n_sta=e.n_sta, label=e.label, stations=e.stations, wes=lab, t=e.t)); break
ref = pd.DataFrame(ref)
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
    t0 = T(pd.Timestamp(E.set_index("event_id").loc[r.event_id, "t_first"]).isoformat()) - 30
    used = set(r.stations.split(","))
    for i, ns in enumerate(SEL):
        tr = trace(ns, t0, t0 + 150)
        if tr is None: continue
        y = tr.data / (np.abs(tr.data).max() + 1e-12); tt = tr.times() - 30
        ax.plot(tt, len(SEL) - 1 - i + 0.48 * y, lw=0.35, color=INK if ns in used else "#bdbbb3")
    for i, ns in enumerate(SEL):
        ax.text(-32, len(SEL) - 1 - i, ns.split(".")[1], fontsize=5.5, ha="right", va="center", color=INK if ns in used else MUTED)
    ax.set_xlim(-30, 120); ax.set_ylim(-1, len(SEL)); ax.set_yticks([]); ax.tick_params(labelsize=7)
    for s in ("left", "top", "right"): ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", fontsize=8.5, pad=3, color=col, fontweight="bold")
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.035, 0.965, "STATION SELECTION", fontsize=11, color=AMB, fontweight="bold", va="top")
fig.text(0.035, 0.935, "Events on ≥ 8 of the 17 selected stations that Wes did not label: real or noise?", fontsize=18, fontweight="bold", color=INK, va="top")
fig.text(0.035, 0.888, "Top row: Wes-labelled events for reference. Rows 2–4: 12 random of the 289 unlabelled (4 with 8 stations, 4 with 9–10, 4 with 11+). "
         "\nVertical 1–20 Hz, each trace scaled to its own peak; dark = station in the event, grey = not. Event numbers match the dashboard week (17-station run).", fontsize=9.5, color=INK2, va="top")
cells = [(r, f"Wes: {r.wes} · {pd.Timestamp(r.t).strftime('%m-%d %H:%M')} UTC · {r.n_sta} sta · ours {r.label}", SU if r.wes != "eq" else EQ) for r in ref.itertuples()]
cells += [(r, f"#{r.event_id} · {pd.Timestamp(r.t).strftime('%m-%d %H:%M')} UTC · {r.n_sta} sta · ours {r.label}", INK) for r in pick.itertuples()]
for k, (r, t_, col) in enumerate(cells):
    i, j = divmod(k, 4)
    ax = fig.add_axes([0.05 + j * 0.238, 0.645 - i * 0.2, 0.2, 0.16]); panel(ax, r, t_, col)
    if i == 3: ax.set_xlabel("s after first detection", fontsize=7.5)
    else: ax.set_xticklabels([])
fig.savefig(f"{OUT}/2_unlabelled_gallery.png"); plt.close(fig)
pick.to_csv(f"{OUT}/2_unlabelled_gallery_events.csv", index=False); print(ref[["wes", "event_id", "n_sta"]].to_string()); print(pick[["event_id", "t", "n_sta", "label"]].to_string())
