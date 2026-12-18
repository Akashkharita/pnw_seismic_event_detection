exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch9_head.py").read())
g = pd.read_csv("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/mag/raw_drift.csv")
g = g[g["size"] >= 50]
full = g.groupby("station").year.count(); full = full[full >= 15].index
sd = g[g.station.isin(full)].groupby("station")["median"].std().sort_values()
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Why LO2 holds the scale", "Each station's own magnitude for PNSN earthquakes, with no gain correction: does the station stay put over 15 years?")
a = fig.add_axes([0.08, 0.2, 0.52, 0.52])
fig.text(0.08, 0.77, "Station magnitude − PNSN magnitude, by year", fontsize=13.5, fontweight="bold", color=INK, va="bottom")
fig.text(0.08, 0.74, "each line centred on its own 15-year median; flat = steady station", fontsize=11, color=INK2, va="bottom")
TEAL = "#2f8f8f"
for st, col, lw, lab in [("UW.FMW", AMB, 2, "FMW"), ("UW.LON", PUR, 2, "LON"), ("UW.RCS", COL["su"], 2, "RCS"), ("UW.OBSR" if False else "CC.OBSR", TEAL, 2, "OBSR"), ("UW.LO2", INK, 3.5, "LO2")]:
    x = g[g.station == st].sort_values("year"); y = x["median"] - x["median"].median()
    a.plot(x.year, y, color=col, lw=lw, marker="o", ms=4 if lw < 3 else 5, zorder=5 if st == "UW.LO2" else 3)
    a.text(2025.4, y.iloc[-1] + {"RCS": 0.08, "OBSR": -0.08}.get(lab, 0), lab, color=col, fontsize=11.5, fontweight="bold", va="center")
a.axhline(0, color=MUTED, lw=1); a.set_ylim(-0.4, 0.75); a.set_xlim(2009.5, 2026.6); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
a.set_ylabel("magnitude units", fontsize=12); a.tick_params(labelsize=11)
a.annotate("FMW upgraded", (2019, 0.62), (2014.2, 0.62), fontsize=10.5, color=AMB, va="center", arrowprops=dict(arrowstyle="-|>", color=AMB, lw=1.3))
a.annotate("LON channel change", (2019, 0.3), (2013.2, 0.42), fontsize=10.5, color=PUR, va="center", arrowprops=dict(arrowstyle="-|>", color=PUR, lw=1.3))
a.annotate("RCS mostly down", (2022, 0.21), (2022.3, 0.5), fontsize=10.5, color=COL["su"], ha="center", arrowprops=dict(arrowstyle="-|>", color=COL["su"], lw=1.3))
b = fig.add_axes([0.73, 0.2, 0.22, 0.52])
fig.text(0.68, 0.77, "Steadiness ranking", fontsize=13.5, fontweight="bold", color=INK, va="bottom")
fig.text(0.68, 0.74, f"year-to-year wobble, the {len(sd)} stations with ≥ 15 years", fontsize=11, color=INK2, va="bottom")
names = [s.split(".")[1] for s in sd.index]
b.barh(range(len(sd))[::-1], sd.values, color=[INK if s == "UW.LO2" else "#c9c8c1" for s in sd.index], height=0.65)
b.set_yticks(range(len(sd))[::-1]); b.set_yticklabels(names, fontsize=11.5)
for i, v in zip(range(len(sd))[::-1], sd.values): b.text(v + 0.006, i, f"±{v:.2f}", va="center", fontsize=10.5, color=INK if i == len(sd) - 1 else INK2, fontweight="bold" if i == len(sd) - 1 else "normal")
b.set_xlim(0, 0.36); b.set_xticks([]); b.spines["bottom"].set_visible(False)
fig.text(0.08, 0.085, f"LO2: same sensor for 15 years and the steadiest station against PNSN (±{sd['UW.LO2']:.2f}). OBSR and RCS come next; FMW and LON jump in 2019.",
         fontsize=12, color=INK, va="bottom")
foot(fig, "PNSN/USGS ML earthquakes ≤ 40 km, SNR ≥ 10 dB, years with ≥ 50 readings. Wobble = std of yearly medians. No gain term used: independent of the anchor.")
fig.savefig(f"{OUT}/2b_why_lo2.png"); plt.close(fig)
