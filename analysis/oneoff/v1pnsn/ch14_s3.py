# LF slide 3: (3a) what each number measures, on three example events; (3) how each number differs by label. exec'd from ch14_figs.py
import sys
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
from pick_summit import STATIONS
from scipy.signal import butter, sosfiltfilt
SR = 100; NEAR_KM, PTH = 15, 0.3
PK = pd.read_csv("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/lf_picks.csv")
SPEC = np.load(f"{RV}/spectra.npy", allow_pickle=True).item(); FR = np.fft.rfftfreq(2048, 1 / SR)
SPI = {}
for g in GN:                                                     # spectra.npy rows follow events.csv order within each group
    ids = [i for i in E[E.group == g].id if (E.set_index("id").FI.get(i) == E.set_index("id").FI.get(i))]
    for i, s in zip(ids, SPEC[g]): SPI[i] = s
SUMMIT = (46.85194, -121.76009)
km = lambda la, lo, la0, lo0: np.hypot((lo - lo0) * 111.32 * np.cos(np.radians(46.85)), (la - la0) * 110.57)
EX = [("eq_eq_uw60464122", "Earthquake (PNSN eq, model eq)"), ("eq_su_shallow_uw61420602", "PNSN eq above sea level, model su"),
      ("su_su_61295577", "Surface event (PNSN su, model su)")]
sos = butter(4, [1, 20], "bandpass", fs=SR, output="sos")

def station_for(r):
    z = np.load(f"{RV}/wave/{r.id}.npz", allow_pickle=True); p = PK[PK.id == r.id].set_index("station")
    rows = []
    for k, ns in enumerate(z["stations"]):
        if ns not in p.index or ns not in STATIONS: continue
        q = p.loc[ns]; la, lo = STATIONS[ns][0], STATIONS[ns][1]
        both = q.volpick_P >= PTH and q.volpick_S >= PTH and 0.2 <= q.volpick_S_t - q.volpick_P_t <= 15
        rows.append((not both, km(la, lo, r.lat, r.lon) if pd.notna(r.lat) else 0, k, ns))
    _, d, k, ns = sorted(rows)[0]
    return z["data"][k][0].astype(float), ns, p.loc[ns], d

# ---------- 3a: how the pick numbers are counted ----------
exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch14_s3a.py").read())

# ---------- 3b: frequency index ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The frequency index", "Spectrum of the first 20 s, averaged over the 3 closest stations, for the three example events")
a = fig.add_axes([0.07, 0.17, 0.5, 0.6])
a.axvspan(1, 3, color="#ece6f6", zorder=0); a.axvspan(8, 16, color="#fbe5d8", zorder=0)
kk = (FR >= 0.8) & (FR <= 25); rows = []
for eid, ttl in EX:
    r = E[E.id == eid].iloc[0]; col = GN[r.group][1]; s = SPI[eid] / SPI[eid][(FR >= 1) & (FR < 3)].mean()     # scaled so the 1-3 Hz mean = 1
    a.loglog(FR[kk], s[kk], color=col, lw=1.4, label=ttl)
    hi = s[(FR >= 8) & (FR < 16)].mean(); a.hlines(hi, 8, 16, color=col, lw=3.2, zorder=4); rows.append((ttl, col, hi, np.log10(hi)))
a.hlines(1, 1, 3, color=INK, lw=3.2, zorder=4)
a.text(1.73, 1.6, "low band\n1–3 Hz\n(mean = 1)", fontsize=10.5, ha="center", va="bottom", color=INK)
a.text(11.3, 3, "high band\n8–16 Hz", fontsize=10.5, ha="center", va="bottom", color=INK)
a.set_xlim(0.8, 25); a.set_xticks([1, 2, 3, 5, 8, 16]); a.set_xticklabels(["1", "2", "3", "5", "8", "16"]); a.minorticks_off()
a.set_xlabel("frequency (Hz)"); a.set_ylabel("amplitude ÷ its 1–3 Hz mean"); a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
a.legend(loc="lower left", fontsize=10.5, frameon=True, framealpha=0.9, edgecolor="none")
t_ = fig.add_axes([0.62, 0.17, 0.36, 0.6]); t_.axis("off")
t_.text(0, 1.0, "FI = log₁₀( mean 8–16 Hz ÷ mean 1–3 Hz )", fontsize=14, fontweight="bold", color=INK, va="top")
t_.text(0, 0.9, "0 = as much high as low; −1 = ten times less high-frequency", fontsize=11, color=INK2, va="top")
for i, (ttl, col, hi, fi) in enumerate(rows):
    y = 0.72 - i * 0.2
    t_.text(0, y, ttl, fontsize=11.5, fontweight="bold", color=col, va="top")
    t_.text(0, y - 0.07, f"log₁₀( {hi:.2f} ÷ 1 ) = {fi:+.2f}", fontsize=13, color=INK, va="top")
fig.text(0.07, 0.09, "Earthquakes keep their high frequencies; surface events and the above-sea-level 'earthquakes' lose them. "
         "The thick bars are the two band means\nthat go into the ratio (each spectrum is scaled so its 1–3 Hz mean is 1).", fontsize=11, color=INK, va="top", linespacing=1.4)
foot(fig, "Spectra: |FFT| of the first 20.48 s after the PNSN origin, Hann window, 3 closest stations with SNR > 3 (src/retrain/summit_eq_review.py).")
fig.savefig(f"{OUT}/3b_freq_index.png"); plt.close(fig)

# ---------- 3: how each number differs by label ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Between an earthquake and a surface event", "Each dot is one hand-checked event (20 per group); line = group median")
order = ["eq_eq", "eq_su_deep", "eq_su_shallow", "su_su"]; short = ["earth-\nquake", "eq called su,\nbelow sea lvl", "eq called su,\nabove sea lvl", "surface\nevent"]
feat = [("FI", "Frequency index", "log₁₀(8–16 Hz ÷ 1–3 Hz)", None), ("nE", "Earthquake-onset flags", "stations (a4)", None),
        ("nS", "S picks", "stations (volcano PhaseNet)", None), ("ps_share", "P and S both picked", "share of stations (STEAD)", "pct"),
        ("sp_med", "Median S − P", "seconds", None)]
rng = np.random.default_rng(0)
for i, (colm, ttl, yl, fmt) in enumerate(feat):
    a = fig.add_axes([0.065 + i * 0.192, 0.2, 0.14, 0.5])
    for k, g in enumerate(order):
        v = E[E.group == g][colm].dropna().to_numpy(); xj = k + rng.uniform(-0.22, 0.22, len(v))
        if colm in ("nE", "nS"): v = v + rng.uniform(0, 0.12, len(v))       # counts: small vertical jitter so dots do not stack
        a.scatter(xj, v, s=16, color=GN[g][1], alpha=0.75, edgecolor="white", lw=0.4, zorder=3)
        md = E[E.group == g][colm].median(); a.hlines(md, k - 0.32, k + 0.32, color=INK, lw=2.2, zorder=4)
    a.set_xticks([]); a.set_xlim(-0.6, 3.6); a.spines["bottom"].set_visible(False)
    a.set_title(ttl, loc="left", fontsize=12, fontweight="bold", color=INK); a.set_ylabel(yl, fontsize=9.5); a.tick_params(axis="y", labelsize=9.5)
    if fmt == "pct": a.yaxis.set_major_formatter(lambda q, _: f"{100 * q:.0f}%")
    if colm == "sp_med": a.set_ylim(0, 6)
    a.grid(axis="y", color=GRID); a.set_axisbelow(True)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=GN[g][1], ms=8, label=lab) for g, lab in zip(order, ["earthquake", "PNSN eq → model su, below sea level",
           "PNSN eq → model su, above sea level", "surface event"])], loc="upper left", bbox_to_anchor=(0.035, 0.825), ncol=4, frameon=False, fontsize=11.5,
           handletextpad=0.2, columnspacing=1.6)
fig.text(0.065, 0.185, "dots left → right in each panel: same order as the legend", fontsize=9.5, color=MUTED, va="top")
fig.text(0.04, 0.12, "The above-sea-level 'earthquakes' sit with surface events on frequency, earthquake-onset flags and STEAD P+S, but the volcano picker\n"
         "still finds S at ~5 stations, between the two. Either PNSN mislabels them, or they are shallow low-frequency (glacier) quakes.",
         fontsize=12, color=INK, va="top", linespacing=1.45)
foot(fig, "/data/wsd01/ak287/summit_eq_review/events.csv (review page https://claude.ai/artifact/MTq1CwhXZzs2dhzmvBLrho). Definitions on the previous slide.")
fig.savefig(f"{OUT}/3_features.png"); plt.close(fig)
