import numpy as np, pandas as pd, obspy, matplotlib, warnings
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from obspy import UTCDateTime as T
warnings.filterwarnings("ignore")
C = pd.read_csv("/data/wsd01/ak287/helicorder_sel/catalog_split/events.csv")
SEL = ["UW.STAR", "UW.RCM", "UW.RCS", "CC.MILD", "CC.OBSR", "UW.RER", "CC.PARA", "CC.COPP", "CC.PANH", "UW.LON", "UW.FMW", "CC.GNOB", "CC.PR05", "CC.RUSH", "CC.LONR", "CC.PR04", "CC.OPCH"]
cache = {}
def tr_(ns, t0, t1):
    k = (ns, str(t0.date))
    if k not in cache:
        try: s = obspy.read(f"/data/wsd01/ak287/helicorder/iris_cache/{ns}/{t0.date}.mseed").select(component="Z"); s.merge(fill_value=0); cache[k] = s
        except Exception: cache[k] = None
    if cache[k] is None: return None
    tr = cache[k][0].slice(t0, t1).copy(); tr.detrend("demean"); tr.filter("bandpass", freqmin=1, freqmax=20, zerophase=True); return tr
groups = [974, 1421, 1547, 2008, 2054, (2494, 2495)]
fig, axs = plt.subplots(2, 3, figsize=(15, 9))
for ax, g in zip(axs.flat, groups):
    ps = g if isinstance(g, tuple) else (g,)
    s = C[C.parent.isin(ps)].sort_values("onset"); t0 = T(s.onset.min()) - 20
    for i, ns in enumerate(SEL):
        tr = tr_(ns, t0, t0 + 100)
        if tr is None: continue
        ax.plot(tr.times() - 20, len(SEL) - i + 0.45 * tr.data / abs(tr.data).max(), lw=0.3, color="k")
        ax.text(-22, len(SEL) - i, ns.split(".")[1], fontsize=6, ha="right")
    for r, c in zip(s.itertuples(), ["C0", "C1", "C2", "C3"]):
        ax.axvline(r.onset - s.onset.min(), color=c, lw=1.5); ax.text(r.onset - s.onset.min(), len(SEL) + 1, f"k{r.k} n={r.n_sta}", color=c, fontsize=8)
    ax.set_title(f"group {g} · {pd.Timestamp(s.onset.min(), unit='s')}", fontsize=9); ax.set_yticks([]); ax.set_xlim(-20, 80)
fig.tight_layout(); fig.savefig("dup_look.png", dpi=100)
