exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch9_head.py").read())
P = pd.read_parquet("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/mag/cal_rows.parquet")
al, be, ga = coef["alpha"], coef["beta"], coef["gamma"]
CM, CG, CF, CL = COL["su"], "#8a6d1f", COL["eq"], "#2f8f8f"
# ---------------- a5a: the joint fit ----------------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "How the fit works: one equation per reading", "Every station reading of a known earthquake is one equation; the computer finds the numbers that fit them all")
e = P[P.id == "v2_1020678"].sort_values("R").head(3)
fig.text(0.04, 0.765, f"One earthquake (PNSN M {e.M_ref.iloc[0]:.2f}), three of its readings:", fontsize=13.5, fontweight="bold", color=INK, va="bottom")
for k, r in enumerate(e.itertuples()):
    y = 0.69 - k * 0.075; st = r.station.split(".")[1]
    x = 0.05
    for t, col in [(f"{r.la - r.c:+.2f}", CM), ("  =  ", INK), ("α", CF), (f"·{r.M_ref:.2f}", INK), ("  −  ", INK), ("β", CF), (f"·log₁₀({r.R:.1f})", CL),
                   ("  −  ", INK), ("γ", CF), (f"·{r.R:.1f}", CL), ("  +  ", INK), (f"site_{st}", CF)]:
        tt = fig.text(x, y, t, fontsize=15, color=col, fontweight="bold" if col == CF else "normal", va="center")
        x += tt.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width
fig.text(0.05, 0.455, "left: measured amplitude minus the station's gain c    •    orange: unknown    •    M and R: known from PNSN", fontsize=10.5, color=INK2)
# matrix picture
a = fig.add_axes([0.06, 0.12, 0.42, 0.28]); rng = np.random.default_rng(3); nr, ns = 10, 12
M = np.zeros((nr, 3 + ns))
for i in range(nr):
    M[i, :3] = [0.7, 0.85, 0.55]; M[i, 3 + rng.integers(ns)] = 1
a.imshow(M, cmap="Oranges", aspect="auto", vmin=0, vmax=1.3); a.set_xticks([0, 1, 2] + [3 + ns // 2]); a.set_xticklabels(["α", "β", "γ", "one site per station (23)"], fontsize=10.5)
a.set_yticks([]); a.set_ylabel("readings", fontsize=10.5); [sp.set_visible(False) for sp in a.spines.values()]; a.tick_params(length=0)
a.text(ns + 3.2, nr / 2, "×  83,303\nrows", fontsize=12, va="center", color=INK)
# right: solve
box(fig, 0.6, 0.48, 0.36, 0.26, TINT)
fig.text(0.62, 0.71, "83,303 equations", fontsize=16, fontweight="bold", color=INK, va="top")
fig.text(0.62, 0.66, "26 unknowns: α, β, γ and 23 sites", fontsize=13, color=INK2, va="top")
fig.text(0.62, 0.6, "least squares: pick the 26 numbers that\nmake left and right sides closest, over\nall rows (each earthquake counts once)", fontsize=12, color=INK2, va="top", linespacing=1.4)
arrow(fig, (0.78, 0.47), (0.78, 0.41))
box(fig, 0.6, 0.13, 0.36, 0.26, "#eaf1fb")
for k, (sym, v) in enumerate([("α", f"{al:.2f}"), ("β", f"{be:.2f}"), ("γ", f"{ga:+.4f}")]):
    fig.text(0.63 + k * 0.11, 0.32, sym, fontsize=22, fontweight="bold", color=CF, va="center"); fig.text(0.63 + k * 0.11, 0.25, v, fontsize=16, fontweight="bold", color=INK, va="center")
fig.text(0.63, 0.17, "+ 23 site numbers (own slide)", fontsize=12, color=INK2, va="center")
foot(fig, "Fitted in the amplitude direction; rows weighted 1/√(stations per quake). src/magnitude/magnitude.py (fit); /data/wsd01/ak287/magnitude/coefs.json")
fig.savefig(f"{OUT}/a5a_joint_fit.png"); plt.close(fig)

# ---------------- a5c: site ----------------
P["r"] = P.la - P.c - al * P.M_ref + be * np.log10(P.R) + ga * P.R
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Term site: what is left at each station", "Take out the quake's size and the distance; what remains at a station is its own constant (plus noise)")
show = [("CC.PANH", CF), ("UW.LO2", INK), ("UW.STAR", CM), ("CC.KAUT", "#a8411a")]
a = fig.add_axes([0.07, 0.15, 0.5, 0.57])
fig.text(0.07, 0.77, "leftover = log₁₀A − c − α·M + β·log₁₀R + γ·R", fontsize=13.5, fontweight="bold", color=INK, va="bottom")
for k, (st, col) in enumerate(show):
    d = P[P.station == st]; w = 1 / P.groupby("id").id.transform("size")[d.index]
    h, ed = np.histogram(d.r, bins=np.arange(-7.6, -4.6, 0.05), weights=w); h = h / h.max() * 0.8
    a.fill_between(ed[:-1], k, k + h, step="post", color=col, alpha=0.35, lw=0); a.step(ed[:-1], k + h, where="post", color=col, lw=1.2)
    s_ = coef["site"][st]; a.plot([s_, s_], [k, k + 0.9], color=col, lw=3)
    a.text(-7.55, k + 0.45, st.split(".")[1], fontsize=12, fontweight="bold", color=col, va="center")
    a.text(s_ + 0.05, k + 0.85, f"site {s_:.2f}", fontsize=10.5, color=col, fontweight="bold")
a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlim(-7.6, -4.7); a.set_xlabel("leftover (log₁₀ m/s)", fontsize=11.5); a.tick_params(labelsize=10)
fig.text(0.63, 0.7, "site = the average leftover", fontsize=15, fontweight="bold", color=INK, va="top")
fig.text(0.63, 0.645, "the thick line in each bump; it is\nexactly what the fit returns", fontsize=12, color=INK2, va="top", linespacing=1.4)
fig.text(0.63, 0.5, "Why about −6?", fontsize=15, fontweight="bold", color=INK, va="top")
fig.text(0.63, 0.445, "units: amplitudes are in m/s (~10⁻⁶).\nOnly the differences between stations\nmatter: PANH − KAUT = 0.59, so PANH\nreads ~4× louder at the same distance.", fontsize=12, color=INK2, va="top", linespacing=1.4)
fig.text(0.63, 0.24, "Width of a bump = how noisy that\nstation is → its 'usual miss' in the\nuncertainty slides.", fontsize=12, color=INK2, va="top", linespacing=1.4)
foot(fig, "Leftover per calibration reading (83,303); bumps weighted like the fit (each quake once). site = weighted mean, identical to coefs.json.")
fig.savefig(f"{OUT}/a5c_site.png"); plt.close(fig)
