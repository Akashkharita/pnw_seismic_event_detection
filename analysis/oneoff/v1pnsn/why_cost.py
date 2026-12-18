import json, re, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/v1_px_cost"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
PX, SU, NET = "#1baf7a", "#2a78d6", "#898781"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s):
    fig.text(0.04, 0.955, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.895, s, fontsize=14, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.015, t, fontsize=10.5, color=MUTED, va="bottom")
pc = lambda v: f"{100 * v:.0f}%"
e = pd.read_csv(f"{R0}/data/catalog_output/enveloc_located_all_relabeled.csv", usecols=["rounded_start", "most_common_class", "dist_from_summit_km", "num_stations", "detecting_stations"])
e["t"] = pd.to_datetime(e.rounded_start, utc=True, format="ISO8601"); lt = e.t.dt.tz_convert("America/Los_Angeles"); e["month"] = lt.dt.month; e["year"] = e.t.dt.year
s = e[(e.dist_from_summit_km <= 5) & e.most_common_class.isin(["su", "px"])].copy(); s["px"] = s.most_common_class == "px"
J = json.loads(re.search(r'id="d-json">(.*?)</script>', open(f"{R0}/dashboard/rainier_atlas.html").read(), re.S).group(1)); ST = J["S"]
nsta = [sum(1 for k in range(len(ST["sta"])) if ST["yrs"][k][j] > 0) for j in range(16)]
yrs = np.arange(2010, 2026); py = s.groupby("year").px.mean().reindex(yrs)

# ---------- slide 1: why ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The px label depends on the network more than on the source", f"Share of located summit events (≤ 5 km, {len(s):,} su + px) that v1 called px")
a = fig.add_axes([0.07, 0.48, 0.52, 0.33])
a.bar(yrs, py.values, 0.7, color=PX)
for y, v in zip(yrs, py.values): a.text(y, v + 0.006, pc(v), ha="center", fontsize=10.5, color=INK)
a.set_xticks(yrs[::3]); a.yaxis.set_major_formatter(lambda v, _: pc(v)); a.set_ylim(0, 0.27); a.grid(axis="x", visible=False)
a.set_title("By year: from 23% to 3% at the same summit", loc="left", fontsize=13.5, color=INK)
a2 = a.twinx(); a2.plot(yrs, nsta, color=NET, lw=2, marker="o", ms=4); a2.set_ylabel("stations detecting su", color=NET, fontsize=11.5); a2.tick_params(colors=NET, labelsize=10.5)
a2.spines["right"].set_visible(True); a2.spines["right"].set_color(NET); a2.grid(False); a2.set_ylim(0, max(nsta) * 1.15)
a2.text(2025.4, nsta[-1], "stations", color=NET, fontsize=11, va="center")
b = fig.add_axes([0.68, 0.48, 0.29, 0.33]); pn = s.groupby(s.num_stations.clip(upper=10)).px.mean()
b.bar(range(len(pn)), pn.values, 0.7, color=PX); b.set_xticks(range(len(pn)), [str(k) if k < 10 else "10+" for k in pn.index])
for i, v in enumerate(pn.values): b.text(i, v + 0.004, pc(v), ha="center", fontsize=10.5, color=INK)
b.yaxis.set_major_formatter(lambda v, _: pc(v)); b.set_ylim(0, 0.18); b.grid(axis="x", visible=False); b.set_xlabel("stations that detected it", fontsize=12)
b.set_title("By station count", loc="left", fontsize=13.5, color=INK)
c = fig.add_axes([0.07, 0.11, 0.52, 0.26])
sts = ["LON", "RVC", "LO2", "RCS", "STAR", "FMW", "RER", "PANH", "RCM", "OBSR"]; rows = []
for st in sts:
    h = s.detecting_stations.astype(str).str.contains(f"'{st}'"); rows.append((st, s[h].px.mean(), s[~h].px.mean()))
x = np.arange(len(rows))
c.bar(x - 0.18, [r[1] for r in rows], 0.36, color=PX); c.bar(x + 0.18, [r[2] for r in rows], 0.36, color="#bfe8d8")
c.set_xticks(x, sts, fontsize=11.5); c.yaxis.set_major_formatter(lambda v, _: pc(v)); c.grid(axis="x", visible=False); c.set_ylim(0, 0.19)
c.set_title("By station: px share when the station detected the event (dark) or not (light)", loc="left", fontsize=13, color=INK)
d = fig.add_axes([0.68, 0.11, 0.29, 0.26]); pm = s.groupby("month").px.mean()
d.bar(range(12), pm.values, 0.7, color=PX); d.set_xticks(range(12), list("JFMAMJJASOND")); d.yaxis.set_major_formatter(lambda v, _: pc(v)); d.set_ylim(0, 0.12); d.grid(axis="x", visible=False)
d.set_title("By month: a small seasonal swing", loc="left", fontsize=13.5, color=INK)
foot(fig, "Summit px and su have the same waveforms (previous slides), yet the px share moves 5-fold with the year, the station count and which stations detected the event.\n"
          "Stations: those with v1 su detections that year (2018 includes a temporary array). Located v1 events within 5 km of the summit; v1 labels.")
fig.savefig(f"{OUT}/1_why_px.png"); plt.close(fig)

# ---------- slide 2: cost ----------
su_y = s[~s.px].groupby("year").size().reindex(yrs); all_y = s.groupby("year").size().reindex(yrs)
early, late = slice(2011, 2015), slice(2021, 2025)
r_su = su_y.loc[late].mean() / su_y.loc[early].mean(); r_all = all_y.loc[late].mean() / all_y.loc[early].mean()
m = pd.read_parquet(f"{R0}/data/master_catalog.parquet", columns=["most_common_class"]); n_su = int((m.most_common_class == "su").sum()); n_px = int((m.most_common_class == "px").sum())
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The mislabels hide surface events, and more of them in early years", "Because the px share changes with the network, the error is not a constant: it bends the trend")
a = fig.add_axes([0.07, 0.15, 0.55, 0.64])
a.plot(yrs, all_y.values, color=INK, lw=2.4, marker="o", ms=6, label="su + summit px (px are su)")
a.plot(yrs, su_y.values, color=SU, lw=2.4, marker="o", ms=6, label="su as labelled by v1")
a.fill_between(yrs, su_y.values, all_y.values, color=PX, alpha=0.25, lw=0)
a.text(2011.2, all_y.loc[2011] * 1.12, "hidden in 'px'", color="#0f7d55", fontsize=13, fontweight="bold")
a.set_xticks(yrs[::3]); a.set_ylabel("located summit surface events per year"); a.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
a.legend(frameon=False, loc="upper left", fontsize=12.5); a.grid(axis="x", visible=False)
t = fig.add_axes([0.67, 0.15, 0.31, 0.64]); t.axis("off")
t.text(0, 0.98, "Change 2011–15 → 2021–25", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.88, f"×{r_su:.2f}", fontsize=34, fontweight="bold", color=SU, va="top"); t.text(0.5, 0.86, "su as labelled", fontsize=13, color=INK2, va="top")
t.text(0, 0.74, f"×{r_all:.2f}", fontsize=34, fontweight="bold", color=INK, va="top"); t.text(0.5, 0.72, "su + summit px", fontsize=13, color=INK2, va="top")
t.text(0, 0.57, f"The px error alone adds {100 * (r_su / r_all - 1):.0f}% to the\napparent rise of summit surface events.", fontsize=13.5, color=INK, va="top")
t.text(0, 0.38, "Whole catalog", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.3, f"v1 su: {n_su:,}\nv1 px: {n_px:,}, ~94% not blasts\n→ up to {n_px * 0.94 / n_su:.0%} more surface events\n   than v1 counts", fontsize=13, color=INK2, va="top", linespacing=1.4)
foot(fig, "Both curves also grow with the network (more stations, more located events); this slide isolates the px part of the error. Upper bound: some non-blast px are noise or\n"
          "distant earthquakes rather than surface events. Located v1 events within 5 km of the summit.")
fig.savefig(f"{OUT}/2_cost.png"); plt.close(fig)
print("ok", round(r_su, 2), round(r_all, 2), nsta)
