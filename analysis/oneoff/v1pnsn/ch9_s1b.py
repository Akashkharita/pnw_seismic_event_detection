exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch9_head.py").read())
P = pd.read_parquet("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/mag/cal_rows.parquet")
al, be, ga = coef["alpha"], coef["beta"], coef["gamma"]
P["lr"] = np.log10(P.R); P["y0"] = P.la - P.c - P.site            # amplitude after station gain + site
P["y1"] = P.y0 - al * P.M_ref                                     # ... and after the earthquake's size
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Term β (and γ): how fast amplitude falls with distance", f"β is the slope of amplitude against distance, once each quake's size is taken out ({P.id.nunique():,} PNSN/USGS earthquakes)")
X = [0.07, 0.39, 0.71]; W = 0.25
def step(k, t1, t2):
    fig.text(X[k] - 0.02, 0.775, f"{k + 1}", fontsize=22, fontweight="bold", color=AMB, va="bottom")
    fig.text(X[k] + 0.005, 0.783, t1, fontsize=13.5, fontweight="bold", color=INK, va="bottom")
    fig.text(X[k] + 0.005, 0.735, t2, fontsize=11, color=INK2, va="bottom", linespacing=1.3)
xt = [np.log10(v) for v in (2, 5, 10, 20, 40)]
def xax(a):
    a.set_xticks(xt); a.set_xticklabels(["2", "5", "10", "20", "40"]); a.set_xlabel("distance (km)", fontsize=11.5); a.tick_params(labelsize=10); a.set_xlim(np.log10(1.5), np.log10(45))
# 1: one earthquake
n = P.groupby("id").agg(n=("R", "size"), rr=("lr", lambda x: x.max() - x.min()), M=("M_ref", "first"))
eid = "v2_1020678"; e = P[P.id == eid]
step(0, "One earthquake", f"M {e.M_ref.iloc[0]:.1f} at {len(e)} stations. Corrected = minus\nthe station's gain (per quarter) and site")
a = fig.add_axes([X[0], 0.2, W, 0.48])
raw = e.la - e.la.mean() + e.y0.mean()
for xr, y1_, y2_ in zip(e.lr, raw, e.y0): a.plot([xr, xr], [y1_, y2_], color="#d9d8d2", lw=1, zorder=1)
a.scatter(e.lr, raw, s=45, facecolor="white", ec=MUTED, lw=1.3, zorder=2, label="raw reading")
a.scatter(e.lr, e.y0, s=60, color=COL["eq"], ec="white", zorder=3, label="station-corrected")
b1 = np.polyfit(e.lr, e.y0, 1); xx = np.linspace(e.lr.min(), e.lr.max(), 10); a.plot(xx, np.polyval(b1, xx), color=INK, lw=2)
a.legend(frameon=False, fontsize=10, loc="upper right", handletextpad=0.2)
xax(a); a.set_ylabel("log₁₀ amplitude", fontsize=11)
# 2: two magnitude slices
step(1, "Many earthquakes", "bigger quake = whole band shifted up\n(lines: the fitted rule, slope −0.97)")
b = fig.add_axes([X[1], 0.2, W, 0.48])
for (lo, hi), col in [((0.4, 0.6), "#f2b38f"), ((1.4, 1.6), COL["eq"]), ((2.4, 2.8), "#a8411a")]:
    s = P[P.M_ref.between(lo, hi)]; b.scatter(s.lr, s.y0, s=4, color=col, alpha=0.25, lw=0)
    xx = np.linspace(np.log10(2), np.log10(40), 10); y_ = -be * xx + np.median(s.y0 + be * s.lr); b.plot(xx, y_, color=col, lw=2.5)
    b.text(np.log10(42), y_[-1], f"M {(lo + hi) / 2:.1f}\n({len(s):,})", fontsize=9.5, color=col, va="center", fontweight="bold")
xax(b); b.set_xlim(np.log10(1.5), np.log10(80)); b.set_ylim(-3, 3.5)
# 3: remove size -> one rule
step(2, "Take out each quake's size", f"all {len(P):,} readings fall on one line;\nits slope is −β = −{be:.2f}")
c3 = fig.add_axes([X[2], 0.2, W, 0.48])
c3.hexbin(P.lr, P.y1, gridsize=40, cmap="Oranges", mincnt=3, bins="log", extent=(np.log10(1.5), np.log10(45), P.y1.quantile(.002), P.y1.quantile(.998)), lw=0)
xx = np.linspace(np.log10(1.5), np.log10(45), 20); yy = -be * xx - ga * 10 ** xx + np.median(P.y1 + be * P.lr + ga * P.R)
c3.plot(xx, yy, color=INK, lw=2.5)
x2, x16 = np.log10(2), np.log10(16); y2, y16 = np.interp([x2, x16], xx, yy)
c3.annotate("", (x16, y16), (x2, y2), arrowprops=dict(arrowstyle="-|>", color=COL["su"], lw=2))
c3.text(0.04, 0.06, f"2 → 16 km (8× farther):\namplitude ÷ {8 ** be:.1f}", transform=c3.transAxes, fontsize=11, color=COL["su"], fontweight="bold")
xax(c3); c3.set_ylabel("log₁₀ amplitude − c − site − 0.93·M", fontsize=10.5)
c3.text(0.96, 0.92, f"slope = −β = −{be:.2f}", transform=c3.transAxes, ha="right", fontsize=12.5, fontweight="bold", color=INK)
fig.text(0.07, 0.075, f"β = {be:.2f}: 2× farther = ÷{2 ** be:.2f} amplitude.   γ = {ga:+.4f} per km bends the line slightly: over 40 km only {abs(ga) * 40:.2f}, so negligible.",
         fontsize=12, color=INK, va="bottom")
foot(fig, "β, γ come from the joint least-squares fit (with α and site). Single quakes alone give ~1.2. Station correction cuts scatter 0.44 → 0.35. Only 60 readings < 3 km.")
fig.savefig(f"{OUT}/1b_distance_rule.png"); plt.close(fig)
print(eid, len(e), b1)
