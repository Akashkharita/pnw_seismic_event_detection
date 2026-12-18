exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch9_head.py").read())
GAIN = "#c9c8c1"
c = pd.read_csv("/data/wsd01/ak287/trends/station_terms.csv")
qs = sorted(c.quarter.unique()); lo = c[c.station == "UW.LO2"].set_index("quarter").c
lo_f = pd.Series(lo.reindex(qs).to_numpy()).interpolate(method="nearest").ffill().bfill().set_axis(qs)
tq = np.array([int(q[:4]) + (int(q[-1]) - 1) / 4 for q in qs])
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Why the magnitude needs a reference station", "Station gains are only known relative to each other, so one station has to hold the scale still")
X = [0.05, 0.29, 0.53, 0.77]; W = 0.19
def step(k, t1, t2):
    fig.text(X[k], 0.775, f"{k + 1}", fontsize=22, fontweight="bold", color=AMB, va="bottom")
    fig.text(X[k] + 0.025, 0.783, t1, fontsize=13.5, fontweight="bold", color=INK, va="bottom")
    fig.text(X[k] + 0.025, 0.7, t2, fontsize=11, color=INK2, va="bottom", linespacing=1.3)
# 1: one reading = size + gain
step(0, "One reading, 2 unknowns", "reading = event size + station term\n(gain, site, usual distance)")
a = fig.add_axes([X[0] + 0.01, 0.2, W - 0.01, 0.42])
for i, (sz, g) in enumerate([(5, 0), (4, 1), (3, 2)]):
    a.bar(i, sz, color=COL["su"], width=0.6); a.bar(i, g, bottom=sz, color=GAIN, width=0.6)
    a.text(i, sz / 2, f"{sz}", ha="center", va="center", color="white", fontsize=13, fontweight="bold")
    if g: a.text(i, sz + g / 2, f"+{g}", ha="center", va="center", color=INK, fontsize=12, fontweight="bold")
a.axhline(5, color=INK, ls="--", lw=1.2); a.text(2.45, 5.12, "all read 5", ha="right", fontsize=11, color=INK)
a.set_xticks([0, 1, 2]); a.set_xticklabels(["big event\nnormal station", "smaller\nlouder", "smaller still\nloudest"], fontsize=9.5)
a.set_yticks([]); a.spines["left"].set_visible(False); a.set_ylim(0, 6)
a.text(0, -0.36, "", transform=a.transAxes)
fig.text(X[0] + 0.01, 0.635, "■ event size", color=COL["su"], fontsize=10.5, fontweight="bold"); fig.text(X[0] + 0.1, 0.635, "■ station term", color="#9a998f", fontsize=10.5, fontweight="bold")
# 2: ladder slides
step(1, "Events fix the gaps", "gaps between stations: known\nwhole ladder: can still slide")
b = fig.add_axes([X[1] + 0.02, 0.2, W - 0.02, 0.42])
q0 = "2016Q1"; lad = c[(c.quarter == q0) & c.station.isin(["UW.RCS", "UW.FMW", "UW.LO2", "UW.RCM"])].set_index("station").c
lad = lad - lad["UW.LO2"]
for xx, sh, col, al in [(0, 0.0, INK, 1), (1, 0.3, MUTED, 0.6)]:
    b.plot([xx, xx], [lad.min() + sh - 0.05, lad.max() + sh + 0.05], color=col, lw=1.5, alpha=al)
    for st, v in lad.items():
        b.plot(xx, v + sh, "o", ms=10, color=col, alpha=al, mec="white")
        if xx == 0: b.text(xx - 0.12, v + sh, st.split(".")[1], ha="right", va="center", fontsize=10.5, color=INK2)
b.annotate("", (1, lad.max() + 0.33), (0.05, lad.max() + 0.02), arrowprops=dict(arrowstyle="-|>", color=AMB, lw=2, connectionstyle="arc3,rad=-0.3"))
b.text(1.15, lad.min() + 0.15, "stations +0.3\nevents −0.3\n= same\nreadings", ha="left", va="bottom", fontsize=10, color=AMB, fontweight="bold")
b.set_xlim(-0.8, 2.0); b.set_ylim(lad.min() - 0.15, lad.max() + 0.45); b.axis("off")
b.text(0, lad.min() - 0.12, "real gaps,\n" + q0, ha="center", va="top", fontsize=9.5, color=MUTED)
# 3: pin LO2
step(2, "Pin it on LO2", "same sensor 2010–2025 and\nsteady against PNSN magnitudes")
cax = fig.add_axes([X[2] + 0.04, 0.2, W - 0.03, 0.36])
cax.plot(tq, lo_f.values - lo_f.mean(), color=MUTED, lw=1.8, label="old pin: FMW+LON+LO2")
cax.plot(tq, np.zeros_like(tq), color=INK, lw=3, label="new pin: LO2")
cax.axvspan(2018, 2019.25, color="#fff3d6", lw=0, zorder=0)
dd = lo_f[[q for q in qs if q >= "2020"]].mean() - lo_f[[q for q in qs if q < "2017"]].mean()
cax.text(2019.4, -0.32, f"old pin: after 2019\nevents {abs(dd) / coef['alpha']:.1f} M too big", fontsize=10, color=BAD, va="top", fontweight="bold")
cax.set_ylim(-0.5, 0.4); cax.set_ylabel("LO2 gain term (log₁₀)", fontsize=11); cax.tick_params(labelsize=10)
cax.set_xticks([2010, 2018, 2025]); cax.legend(frameon=False, fontsize=9.5, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0)
cax.text(2018.6, 0.39, "FMW/LON\nchanged", fontsize=9, color=AMB, ha="center", va="top")
# 4: earthquakes set the scale once and check it
step(3, "Earthquakes check it", "they set the scale once;\ngains come from all events")
d1 = fig.add_axes([X[3] + 0.05, 0.47, W - 0.06, 0.13])
d1.barh([1, 0], [4423, 68], color=[COL["su"], COL["eq"]], height=0.6); d1.set_xscale("log"); d1.set_xlim(10, 2e4)
d1.set_yticks([1, 0]); d1.set_yticklabels(["all events", "earthquakes"], fontsize=10); d1.tick_params(axis="x", labelsize=9)
for y_, v in [(1, 4423), (0, 68)]: d1.text(v * 1.2, y_, f"{v:,}", va="center", fontsize=10.5, fontweight="bold")
d1.set_title("readings per station per quarter", fontsize=10, color=INK2, loc="left")
d2 = fig.add_axes([X[3] + 0.05, 0.2, W - 0.06, 0.18]); yrs = sorted(held); med = np.array([held[y][0] for y in yrs])
d2.plot(yrs, med, color=INK, lw=2.2, marker="o", ms=3.5); d2.axhline(0, color=MUTED, lw=1); d2.set_ylim(-0.5, 0.5)
d2.set_title("held-out quakes: our M − PNSN", fontsize=10, color=INK2, loc="left"); d2.tick_params(labelsize=9); d2.set_xticks([2010, 2018, 2025])
d2.text(0.97, 0.08, "15-yr drift −0.02", transform=d2.transAxes, ha="right", fontsize=10.5, fontweight="bold", color=COL["px"])
fig.text(0.05, 0.075, "Gains from all events (65× more readings), pinned to LO2.  Earthquakes set the scale once and stay free to check it.",
         fontsize=12, color=INK, va="bottom")
foot(fig, "Counts: median per station-quarter, SNR ≥ 10 dB. Held-out: fit on even, test on odd events. Gain terms: /data/wsd01/ak287/trends/station_terms.csv")
fig.savefig(f"{OUT}/2a_why_reference.png"); plt.close(fig)
