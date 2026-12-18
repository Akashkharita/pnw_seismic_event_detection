# LF slide 3a: how the pick numbers are counted, station by station, for an earthquake and a summit 'eq' the model calls su
import sys
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
from pick_summit import STATIONS
from summit_su import NEAR
from scipy.signal import butter, sosfiltfilt
SR, PTH = 100, 0.3
PK = pd.read_csv("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/lf_picks.csv")
SUM = (46.85194, -121.76009)
kmd = lambda la, lo, la0, lo0: np.hypot((lo - lo0) * 111.32 * np.cos(np.radians(46.85)), (la - la0) * 110.57)
sos = butter(4, [1, 20], "bandpass", fs=SR, output="sos")
OK_, NO_ = "#1baf7a", "#c9c7bf"
T0, T1 = -2, 10

def panel(fig, x0, eid, ttl):
    r = E[E.id == eid].iloc[0]; col = GN[r.group][1]
    z = np.load(f"{RV}/wave/{eid}.npz", allow_pickle=True); idx = {s: k for k, s in enumerate(z["stations"])}
    p = PK[(PK.id == eid) & PK.station.isin(idx) & PK.station.isin(STATIONS)].copy()
    p["d_sum"] = [kmd(STATIONS[s][0], STATIONS[s][1], *SUM) for s in p.station]
    p["d_ev"] = [kmd(STATIONS[s][0], STATIONS[s][1], r.lat, r.lon) for s in p.station]
    p = p[p.d_sum <= 22].sort_values("d_ev").reset_index(drop=True)
    inw = lambda c: (p[c] >= PTH) & p[c + "_t"].between(-5, 20)
    p["E"] = inw("a4_E") & p.station.isin(NEAR); p["S"] = inw("volpick_S") & p.station.isin(NEAR)
    p["PS"] = inw("stead_P") & inw("stead_S")
    both = inw("volpick_P") & inw("volpick_S"); spv = (p.volpick_S_t - p.volpick_P_t).where(both)
    p["SP"] = spv.where(spv.between(0.2, 15))
    n = len(p)
    fig.text(x0, 0.785, ttl, fontsize=12.5, fontweight="bold", color=col, va="bottom")
    a = fig.add_axes([x0, 0.2, 0.25, 0.52])
    for i, q in p.iterrows():
        y = n - 1 - i; x = z["data"][idx[q.station]][0].astype(float); t = np.arange(len(x)) / SR - 60
        yy = sosfiltfilt(sos, x - x.mean()); k = (t >= T0) & (t <= T1); yy = yy / max(np.abs(yy[k]).max(), 1e-12)
        a.plot(t[k], y + 0.42 * yy[k], color=col if q.d_sum <= 15 else MUTED, lw=0.5)
        for c_, cc in (("volpick_P", INK), ("volpick_S", BAD)):
            if q[c_] >= PTH and T0 <= q[c_ + "_t"] <= T1: a.plot([q[c_ + "_t"]] * 2, [y - 0.45, y + 0.45], color=cc, lw=1.6)
        if q.E and T0 <= q.a4_E_t <= T1: a.plot(q.a4_E_t, y + 0.3, "v", ms=6.5, color=EQ, mec=INK, mew=0.4, zorder=5)
        a.text(T0 - 0.2, y, f"{q.station.split('.')[1]}  {q.d_ev:.0f} km", fontsize=8.5, ha="right", va="center", color=INK if q.d_sum <= 15 else MUTED)
    a.set_xlim(T0, T1); a.set_ylim(-0.8, n - 0.3); a.set_yticks([]); a.spines["left"].set_visible(False)
    a.set_xlabel("s after the PNSN origin", fontsize=9.5); a.tick_params(axis="x", labelsize=9)
    c = fig.add_axes([x0 + 0.255, 0.2, 0.16, 0.52]); c.set_xlim(-0.5, 3.5); c.set_ylim(-0.8, n - 0.3); c.axis("off")
    for j_, h in enumerate(["eq\nonset", "S\n(volc.)", "P+S\n(STEAD)", "S − P"]):
        c.text(j_, n - 0.1, h, fontsize=8.5, ha="center", va="bottom", color=INK2, fontweight="bold", linespacing=1.0)
    for i, q in p.iterrows():
        y = n - 1 - i; far = q.d_sum > 15
        for j_, key in enumerate(["E", "S", "PS"]):
            if far and key in ("E", "S"): c.text(j_, y, "–", fontsize=10, ha="center", va="center", color=MUTED)
            else: c.text(j_, y, "✓" if q[key] else "·", fontsize=12 if q[key] else 14, ha="center", va="center", color=OK_ if q[key] else NO_, fontweight="bold")
        c.text(3, y, "" if pd.isna(q.SP) else f"{q.SP:.1f}", fontsize=8.5, ha="center", va="center", color=INK)
    tot = [f"{int(p.E.sum())}", f"{int(p.S.sum())}", f"{p.PS.mean():.0%}", f"{p.SP.median():.1f} s"]
    c.plot([-0.5, 3.5], [-0.45, -0.45], color=INK, lw=0.8)
    for j_, v in enumerate(tot): c.text(j_, -0.75, v, fontsize=10.5, ha="center", va="center", color=INK, fontweight="bold")
    return dict(nE=int(p.E.sum()), nS=int(p.S.sum()), ps=p.PS.mean(), sp=p.SP.median(), cat=(int(r.nE), int(r.nS), r.ps_share, r.sp_med))

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "How the pick numbers are counted", "One row per station (nearest first), vertical ground motion 1–20 Hz; the columns are tallied at the bottom")
A = panel(fig, 0.085, "eq_eq_uw60464122", "An earthquake (PNSN eq, model eq)")
B = panel(fig, 0.57, "eq_su_shallow_uw61420602", "PNSN eq above sea level, model su")
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=INK, lw=1.6, label="P pick (volcano PhaseNet)"), Line2D([], [], color=BAD, lw=1.6, label="S pick (volcano PhaseNet)"),
                    Line2D([], [], marker="v", ls="", color=EQ, mec=INK, ms=7, label="earthquake-type onset (a4 picker)"),
                    Line2D([], [], marker="$✓$", ls="", color=OK_, ms=7, label="counted"), Line2D([], [], color=MUTED, lw=1, label="station > 15 km from summit (not in the counts)")],
           loc="lower left", bbox_to_anchor=(0.04, 0.085), ncol=5, frameon=False, fontsize=9.5, handletextpad=0.3, columnspacing=1.2)
fig.text(0.04, 0.085, "eq onset, S: count of stations within 15 km of the summit.   P+S: share of all stations where the STEAD-trained PhaseNet picks both P and S.\n"
         "S − P: median over stations where the volcano PhaseNet picks both. A pick counts at probability ≥ 0.3.",
         fontsize=10, color=INK, va="top", linespacing=1.4)
foot(fig, f"Tallies from every recorded station; the catalog counts only stations where the event was detected: earthquake {A['cat'][0]} / {A['cat'][1]} / {A['cat'][2]:.0%} / {A['cat'][3]:.1f} s, "
          f"summit eq {B['cat'][0]} / {B['cat'][1]} / {B['cat'][2]:.0%} / {B['cat'][3]:.1f} s.")
fig.savefig(f"{OUT}/3a_measures.png"); plt.close(fig)
print(A, B)
