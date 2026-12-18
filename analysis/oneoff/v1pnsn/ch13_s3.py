# glacier slide 3: side 'trends' with a changing vs a fixed station set; how each panel was made. exec'd from ch13_figs.py
from matplotlib.lines import Line2D
txt = open(f"{T}/sectors.txt").read().split("big:")[0]
old = {m.group(1): (float(m.group(2)), float(m.group(3)), float(m.group(4))) for m in re.finditer(r"\n  (\w+)\s+mean [\d.]+/day  x([\d.]+) \[([\d.]+)-([\d.]+)\]", txt)}
L = {k: v["f"] for k, v in json.load(open(f"{T}/loc_stability.json"))["B"].items()}
secs = ["NE", "E", "S", "SW", "W", "N", "summit", "far"]
nmz = {"NE": "NE (Emmons, Winthrop)", "E": "E (Cowlitz, Ingraham)", "S": "S (Nisqually, Kautz)", "SW": "SW (Tahoma)", "W": "W (Puyallup, Mowich)",
       "N": "N (Carbon)", "summit": "summit (< 1.5 km)", "far": "far (> 9 km)"}
ST = pd.read_csv(f"{T}/stations.csv"); ST = ST[ST.d_summit_km <= 20].copy()
ST["x"] = (ST.lon - SF.SUMMIT[1]) * SF.KX; ST["y"] = (ST.lat - SF.SUMMIT[0]) * SF.KY
CORE6 = ["OBSR", "RCS", "FMW", "RCM", "LO2", "RER"]; FLAKY = ["STAR", "RVC", "PANH", "LON"]
GREY = "#9a9890"

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Glacier 'trends' that were the station set", "15-year change in surface events per day on each side of the mountain (90% range), counted two ways")
PAN = [(old, "A. Station set changes", GREY,
        "Events: old-rule su (seen at ≥ 3 of RCS, RER, FMW, LO2)\nStations: the 10 of 2010–13, whichever were up\nthat day (STAR, RVC, PANH, LON often down)\nDays: all four old sites up"),
       ({s_: (L[s_]["f"], L[s_]["lo"], L[s_]["hi"]) for s_ in secs}, "B. Station set fixed", SU,
        "Events: cleaned su (RCS + LO2 trend count)\nStations: only the 6 that ran all 16 years\n(blue on the map); other stations' data dropped\nDays: only the 2,491 with all six up")]
for k, (src, ttl, col, how) in enumerate(PAN):
    x0 = 0.165 + k * 0.29
    fig.text(x0, 0.79, ttl, fontsize=13.5, fontweight="bold", color=INK, va="bottom")
    fig.text(x0, 0.775, how, fontsize=9.3, color=INK2, va="top", linespacing=1.3)
    a = fig.add_axes([x0, 0.19, 0.25, 0.44]); y = np.arange(len(secs))[::-1]
    for yy, s_ in zip(y, secs):
        f, lo, hi = src[s_]; sig = lo > 1 or hi < 1
        a.errorbar(f, yy, xerr=[[f - lo], [hi - f]], fmt="o", ms=8, color=BAD if sig else col, capsize=3.5, lw=2)
        a.text(min(hi, 3.3) + 0.06, yy, f"×{f:.2f}" + (" *" if sig else ""), fontsize=9.5, va="center", color=INK)
    a.axvline(1, color=INK2, lw=1.2); a.set_xlim(0, 3.7); a.set_yticks(y, [nmz[s_] for s_ in secs] if k == 0 else [""] * len(secs), fontsize=10.5)
    a.tick_params(axis="x", labelsize=10); a.set_xlabel("15-year factor (1 = no change)", fontsize=10)
    a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.spines["left"].set_visible(False)

m = fig.add_axes([0.745, 0.2, 0.235, 0.52]); m.set_aspect("equal")
for nm, ring in G:
    m.fill(ring[:, 0], ring[:, 1], color="#dcebf4", lw=0, zorder=1)
for az in (15, 85, 145, 205, 255, 315):                                    # side boundaries, 1.5-9 km out
    t_ = np.radians(az); m.plot([1.5 * np.sin(t_), 9 * np.sin(t_)], [1.5 * np.cos(t_), 9 * np.cos(t_)], color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=2)
tt = np.linspace(0, 2 * np.pi, 200); m.plot(9 * np.sin(tt), 9 * np.cos(tt), color=INK2, lw=0.8, ls=(0, (3, 2))); m.plot(1.5 * np.sin(tt), 1.5 * np.cos(tt), color=INK2, lw=0.8, ls=(0, (3, 2)))
for nm_, az, rr in (("NE", 50, 6.5), ("E", 115, 6.5), ("S", 175, 6.5), ("SW", 230, 4.5), ("W", 285, 6.5), ("N", 345, 6.5)):
    t_ = np.radians(az); m.text(rr * np.sin(t_), rr * np.cos(t_), nm_, fontsize=9, fontweight="bold", color=INK2, ha="center", va="center", zorder=3)
for _, r in ST.iterrows():
    if r.sta in CORE6:   kw = dict(marker="^", ms=10, color=SU, mec=INK, mew=0.6)
    elif r.sta in FLAKY: kw = dict(marker="^", ms=9, color="white", mec=INK, mew=1.2)
    else:                kw = dict(marker="o", ms=4, color=GREY, mec="none")
    m.plot(r.x, r.y, ls="", zorder=5, **kw)
    if r.sta in CORE6 or r.sta in FLAKY:
        dx, dy = {"STAR": (-1.2, -1.3), "RCM": (0.3, -1.4), "RCS": (-0.2, 1.3), "OBSR": (-1.5, 1.2), "RER": (-1.8, 1.0), "LO2": (-2.3, 0.0),
                  "LON": (2.3, 0.0)}.get(r.sta, (0, 1.3))
        m.text(r.x + dx, r.y + dy, r.sta, fontsize=8.5, fontweight="bold" if r.sta in CORE6 else "normal", color=INK, ha="center", va="center", zorder=6)
m.plot(0, 0, "*", ms=12, color=AMB, mec=INK, mew=0.6, zorder=6)
m.set_xlim(-20, 20); m.set_ylim(-20, 20); m.set_xticks([]); m.set_yticks([]); [sp.set_color(GRID) for sp in m.spines.values()]
m.plot([-18.5, -8.5], [-18.5, -18.5], color=INK, lw=2); m.text(-13.5, -17.4, "10 km", ha="center", fontsize=9)
m.set_title("Stations within 20 km", loc="left", fontsize=12.5, fontweight="bold", color=INK)
m.legend(handles=[Line2D([], [], marker="^", ls="", color=SU, mec=INK, ms=9, label="the 6 fixed stations (A and B)"),
                  Line2D([], [], marker="^", ls="", color="white", mec=INK, mew=1.2, ms=9, label="also in A, often down"),
                  Line2D([], [], marker="o", ls="", color=GREY, ms=5, label="added 2015–22, used in neither")],
         loc="upper center", bbox_to_anchor=(0.5, -0.01), frameon=False, fontsize=9, handletextpad=0.3)

fig.text(0.04, 0.1, "Both: location = median of two 3D grid-search locations, first-arrival picks (a4) and envelope onsets (env_onset), using only the stations listed.\n"
         "A: six sides seem to change (red *). B: none does. The side 'trends' came from stations going up and down; a change under about ×2 per side cannot be ruled out.",
         fontsize=10.5, color=INK, va="top", linespacing=1.45)
foot(fig, "A: data/trends/sectors.txt (src/trends/fixed_loc.py, sectors.py). B: data/trends/loc_stability.json (loc_stability.py, C57). Sides by azimuth from the summit, 1.5–9 km out.")
fig.savefig(f"{OUT}/3_trends.png"); plt.close(fig)
