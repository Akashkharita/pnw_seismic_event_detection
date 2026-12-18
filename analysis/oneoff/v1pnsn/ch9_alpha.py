exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch9_head.py").read())
P = pd.read_parquet("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/mag/cal_rows.parquet")
al, be, ga = coef["alpha"], coef["beta"], coef["gamma"]
P["y"] = P.la - P.c - P.site + be * np.log10(P.R) + ga * P.R
E = P.groupby("id").agg(y=("y", "mean"), M=("M_ref", "first"))
b_yM = np.polyfit(E.M, E.y, 1); b_My = np.polyfit(E.y, E.M, 1)
CF = COL["eq"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Term α: how size turns into amplitude", "Learned from 7,129 earthquakes whose magnitude PNSN already measured")
X = [0.05, 0.37, 0.69]
def step(k, t1, t2):
    fig.text(X[k], 0.775, f"{k + 1}", fontsize=22, fontweight="bold", color=AMB, va="bottom")
    fig.text(X[k] + 0.025, 0.783, t1, fontsize=13.5, fontweight="bold", color=INK, va="bottom")
    fig.text(X[k] + 0.025, 0.725, t2, fontsize=11, color=INK2, va="bottom", linespacing=1.3)
# 1: the idea (two rulers)
step(0, "The idea (Richter)", "magnitude = log of amplitude, after\ntaking out distance and station")
a = fig.add_axes([X[0] + 0.01, 0.17, 0.25, 0.5]); a.axis("off"); a.set_xlim(0, 1); a.set_ylim(-0.4, 3.4)
for xx, step_, lab, col in [(0.22, 1.0, "Richter's\ndefinition", INK2), (0.72, al, "ours\n(fitted)", CF)]:
    a.plot([xx, xx], [0, 3], color=col, lw=2)
    for m in range(4):
        y = m; a.plot([xx - 0.03, xx + 0.03], [y, y], color=col, lw=2)
        amp = (10 ** step_) ** m; a.text(xx - 0.06, y, f"×{amp:,.0f}" if amp >= 10 else f"×{amp:.0f}", ha="right", va="center", fontsize=11, color=col)
        a.text(xx + 0.06, y, f"M {m}", ha="left", va="center", fontsize=11, color=col, fontweight="bold")
    a.text(xx, -0.35, lab, ha="center", va="top", fontsize=11, color=col, fontweight="bold")
a.text(0.5, 3.35, "amplitude needed for each magnitude", ha="center", fontsize=10.5, color=INK2)
# 2: our data
step(1, "Our data", f"each dot = one earthquake: its station-\nand distance-corrected amplitude")
b = fig.add_axes([X[1] + 0.03, 0.17, 0.25, 0.5])
b.hexbin(E.M, E.y, gridsize=32, cmap="Oranges", mincnt=1, bins="log", extent=(-0.5, 3.1, -0.8, 3.0), lw=0)
bins = np.arange(-0.25, 2.76, 0.25); E["bin"] = pd.cut(E.M, bins); md = E.groupby("bin", observed=True).agg(M=("M", "median"), y=("y", "median"), n=("y", "size")); md = md[md.n >= 10]
b.plot(md.M, md.y, "o", ms=8, color=INK, mec="white", zorder=4, label="median per 0.25 M")
xx = np.array([-0.5, 3.0]); b.plot(xx, np.polyval(b_yM, xx), color=CF, lw=2.5, label=f"fit: slope {b_yM[0]:.2f}")
b.set_xlim(-0.5, 3.0); b.set_ylim(-0.8, 3.0); b.set_xlabel("PNSN magnitude (ML)", fontsize=11.5); b.set_ylabel("log₁₀ amplitude, corrected", fontsize=11.5); b.tick_params(labelsize=10)
b.legend(frameon=False, fontsize=10, loc="upper left")
b.annotate("", (2.0, np.polyval(b_yM, 2.0)), (1.0, np.polyval(b_yM, 1.0)), arrowprops=dict(arrowstyle="-", color=INK, lw=0))
b.plot([1, 2, 2], [np.polyval(b_yM, 1), np.polyval(b_yM, 1), np.polyval(b_yM, 2)], color=INK, lw=1.2, ls="--")
b.text(1.5, np.polyval(b_yM, 1) - 0.18, "+1 M", ha="center", fontsize=10.5); b.text(2.05, np.polyval(b_yM, 1.5), f"+{b_yM[0]:.2f}\n= ×{10 ** b_yM[0]:.1f}", fontsize=10.5, va="center")
# 3: direction matters
step(2, "Which way to fit matters", "noise in the x-variable flattens a\nstraight-line fit, so x must be the cleaner one")
c3 = fig.add_axes([X[2] + 0.03, 0.17, 0.25, 0.5])
c3.scatter(E.M, E.y, s=2, color="#e8e7e1", lw=0)
c3.plot(xx, np.polyval(b_yM, xx), color=CF, lw=2.5, label=f"amplitude on M: α = {b_yM[0]:.2f} (used)")
c3.plot(xx, (xx - b_My[1]) / b_My[0] if False else np.polyval([1 / b_My[0], -b_My[1] / b_My[0]], xx), color=COL["su"], lw=2.5, ls="--", label=f"M on amplitude: α = {1 / b_My[0]:.2f}")
c3.set_xlim(-0.5, 3.0); c3.set_ylim(-0.8, 3.0); c3.set_xlabel("PNSN magnitude (ML)", fontsize=11.5); c3.tick_params(labelsize=10)
c3.legend(frameon=False, fontsize=9.5, loc="upper left")
c3.text(0.98, 0.04, "PNSN's M is cleaner than one\nevent's amplitude (few stations),\nso amplitude goes on y", transform=c3.transAxes, ha="right", fontsize=9.5, color=INK2)
fig.text(0.05, 0.075, f"Result: 1 magnitude = ×{10 ** al:.1f} in amplitude (Richter's ×10 is for Wood-Anderson displacement; ours is 1–20 Hz velocity).", fontsize=12, color=INK, va="bottom")
foot(fig, "α comes out of the joint fit with β, γ and site (src/magnitude/magnitude.py, fit). Panel 2 averages each quake's stations; same slope as the joint fit.")
fig.savefig(f"{OUT}/a5b_alpha.png"); plt.close(fig)
print(b_yM, 1 / b_My[0])
