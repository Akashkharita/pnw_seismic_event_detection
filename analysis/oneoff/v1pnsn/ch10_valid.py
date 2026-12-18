exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch10_head.py").read())
V = "/data/wsd01/ak287/validate"
lab = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "label", "M"]).set_index("id")
import sys; sys.path.insert(0, "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn"); import pnsn_match
m = pnsn_match.load()
cc = pd.read_csv(f"{V}/matches_comcat.csv", low_memory=False); cc["final"] = cc.cat_id.map(lab.label).fillna("missed")
cc["yr"] = pd.to_datetime(cc.time, format="ISO8601").dt.year
es = pd.read_csv(f"{V}/matches_esec.csv", low_memory=False); es["final"] = es.cat_id.map(lab.label).fillna("missed")
es["date"] = pd.to_datetime(es.starttime.astype(str).str[:10], format="%Y_%m_%d")
COLS = ["eq", "su", "px", "noise", "far_eq", "missed"]; CN = {"eq": "earthquake", "su": "surface", "px": "explosion", "noise": "noise", "far_eq": "far eq", "missed": "not found"}
from matplotlib.colors import LinearSegmentedColormap
CMAP = LinearSegmentedColormap.from_list("b", ["#ffffff", "#2a78d6"])
def cm(ax, rows, data, title, rowlab, corr=None):
    M = np.array([[(d == c_).mean() for c_ in COLS] for d in data]); N = np.array([[(d == c_).sum() for c_ in COLS] for d in data])
    ax.imshow(M, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(COLS)):
            ax.text(j, i - 0.12, f"{M[i, j]:.0%}" if N[i, j] else "·", ha="center", va="center", fontsize=12.5, fontweight="bold", color="white" if M[i, j] > 0.55 else INK)
            if N[i, j]: ax.text(j, i + 0.22, f"{N[i, j]:,}", ha="center", va="center", fontsize=9, color="white" if M[i, j] > 0.55 else INK2)
    ax.set_xticks(range(len(COLS))); ax.set_xticklabels([CN[c_].replace("earthquake", "earth-\nquake").replace("explosion", "explo-\nsion").replace("not found", "not\nfound") for c_ in COLS], fontsize=10, rotation=0)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{rowlab(r)}\n(n = {len(d):,})" for r, d in zip(rows, data)], fontsize=11)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.axvline(len(COLS) - 1.5, color=INK, lw=1.2); ax.xaxis.set_ticks_position("top")
    if corr is not None:
        for i, v in enumerate(corr): ax.text(len(COLS) - 0.35, i, f"{v:.0%}", ha="left", va="center", fontsize=13, fontweight="bold", color=COL["px"])
        ax.text(len(COLS) - 0.35, -0.75, "found*", ha="left", va="center", fontsize=10.5, color=COL["px"], fontweight="bold")
    ax.set_title(title, fontsize=13.5, fontweight="bold", color=INK, loc="left", pad=34)

# ---------------- V1: what we checked against ----------------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What the catalog was checked against", "Three catalogs built without our catalog; each event is matched to ours by time")
sets = [("PNSN analyst catalog", "earthquakes, explosions and surface events picked\nand typed by PNSN analysts", m.assign(y=m.year), "earthquakes ≤ 75 km, explosions 20–100 km,\nsurface events ≤ 20 km of the summit", COL["su"]),
        ("USGS ComCat", "the national earthquake catalog, with event types\n(earthquake, explosion)", cc.assign(y=cc.yr), "≤ 100 km of the summit", COL["eq"]),
        ("ESEC", "Exotic Seismic Events Catalog: landslides, avalanches,\nice falls and debris flows (Allstadt et al.)", es.assign(y=es.date.dt.year), "Mount Rainier entries since 2010", COL["px"])]
for k, (name, what, d, scope, col) in enumerate(sets):
    y0 = 0.6 - k * 0.205
    fig.text(0.04, y0 + 0.13, name, fontsize=15, fontweight="bold", color=col, va="top")
    fig.text(0.04, y0 + 0.085, what, fontsize=11, color=INK2, va="top", linespacing=1.35)
    fig.text(0.04, y0 + 0.01, scope, fontsize=10.5, color=INK, va="top", linespacing=1.35)
    a = fig.add_axes([0.42, y0 - 0.02, 0.44, 0.15]); yc = d.y.value_counts().reindex(range(2010, 2026), fill_value=0)
    a.bar(yc.index, yc.values, color=col, width=0.75); a.set_xlim(2009.4, 2025.6); a.tick_params(labelsize=9.5); a.set_xticks([2010, 2015, 2020, 2025] if k == 2 else [])
    a.set_yticks([]); a.spines["left"].set_visible(False)
    fig.text(0.88, y0 + 0.06, f"{len(d):,}", fontsize=20, fontweight="bold", color=INK, va="center"); fig.text(0.88, y0 + 0.015, "events", fontsize=11, color=INK2, va="center")
fig.text(0.04, 0.09, "Match rule: nearest catalog event within −15 to +30 s of the expected arrival (ComCat −8 to +12 s; ESEC −60 to +120 s of the start time).", fontsize=11.5, color=INK, va="bottom")
foot(fig, "Matching: src/retrain/validate_final.py → /data/wsd01/ak287/validate/matches_*.csv. Labels: final catalog. ComCat contains PNSN's earthquakes, so the two overlap.")
fig.savefig(f"{OUT}/1c_checks.png"); plt.close(fig)

# ---------------- V2: PNSN confusion ----------------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Checked against PNSN analysts", "Rows: what PNSN called it. Columns: what our final catalog called it, or not found. Row shares, counts below")
NM = {"eq_in": "PNSN earthquake, ≤ 22 km", "eq_out": "PNSN earthquake, 22–75 km", "px": "PNSN explosion", "su": "PNSN surface event"}
RW = ["eq_in", "eq_out", "px", "su"]
for k, (per, sel) in enumerate([("2021–25 (never used in training)", m.year >= 2021), ("2010–20 (partly in training)", m.year <= 2020)]):
    a = fig.add_axes([0.165 + k * 0.47, 0.17, 0.3, 0.47]); d = m[sel]
    corr = []
    for r_ in RW:
        x = d[d.row == r_]; f_ = (x.final != "missed").mean(); c_ = x.chance.mean(); corr.append((f_ - c_) / (1 - c_))
    cm(a, RW, [d.final[d.row == r_] for r_ in RW], per, lambda r: NM[r].replace(", ", ",\n"), corr)
r = m[m.year >= 2021]; f = r[r.final != "missed"]
acc = {e_: (f.final[f.etype == e_] == e_).mean() for e_ in ["eq", "px", "su"]}
pre = (f.final[f.etype == "px"].isin(["px", "noise", "far_eq"])).mean()
fig.text(0.04, 0.075, f"2021–25, of the events found: earthquakes {acc['eq']:.0%} right, surface events {acc['su']:.0%}, explosions {acc['px']:.0%} ({pre:.0%} before the blast clean-up sent some to noise).",
         fontsize=11.5, color=INK, va="bottom")
foot(fig, f"*found, corrected for chance: a random catalog event falls in the −15..+30 s window for ~{r.chance.mean():.0%} of times (2021–25). Region: eq ≤ 75 km, px 20–100 km, su ≤ 20 km.")
fig.savefig(f"{OUT}/1d_pnsn_confusion.png"); plt.close(fig)

# ---------------- V3: what we miss (PNSN by magnitude) ----------------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What we miss is mostly small", "Share of PNSN earthquakes found by our catalog, by PNSN magnitude (2010–25, ≤ 75 km)")
a = fig.add_axes([0.08, 0.22, 0.52, 0.5]); bins = np.arange(-1.0, 3.01, 0.25)
for e_, col in [("eq", COL["eq"])]:
    d = m[(m.etype == e_) & m.mag.notna()]; g = d.groupby(pd.cut(d.mag, bins), observed=True).final.agg(lambda x: (x != "missed").mean()); n = d.groupby(pd.cut(d.mag, bins), observed=True).size()
    g = g[n >= 15]; xm = [iv.mid for iv in g.index]
    a.plot(xm, g.values, "o-", color=col, lw=2.2, ms=6, label=f"PNSN {CN[e_]}s")
ch_ = m.chance[m.etype == "eq"].mean(); a.axhline(ch_, color=MUTED, ls="--", lw=1.2); a.text(-0.95, ch_ + 0.02, f"chance match level ({ch_:.0%})", fontsize=10, color=MUTED)
a.set_ylim(0, 1.02); a.yaxis.set_major_formatter(lambda q, _: f"{q:.0%}"); a.set_xlabel("PNSN magnitude", fontsize=12); a.set_ylabel("found by our catalog", fontsize=12)
a.grid(color=GRID); a.set_axisbelow(True)
b = fig.add_axes([0.68, 0.22, 0.28, 0.5]); fig.text(0.68, 0.77, "Not found vs found", fontsize=13.5, fontweight="bold", color=INK, va="bottom")
d = m[m.etype == "eq"]
b.hist([d.mag[d.final == "missed"].dropna(), d.mag[d.final != "missed"].dropna()], bins=np.arange(-1, 3.01, 0.2), color=[MUTED, COL["eq"]], label=["not found", "found"], histtype="stepfilled", alpha=0.6)
b.set_yticks([]); b.spines["left"].set_visible(False); b.set_xlabel("PNSN magnitude (earthquakes)", fontsize=11); b.legend(frameon=False, fontsize=10.5)
mm, mf = d.mag[d.final == "missed"].median(), d.mag[d.final != "missed"].median()
b.text(0.02, 0.92, f"median M: missed {mm:.1f}, found {mf:.1f}", transform=b.transAxes, fontsize=10.5, color=INK)
fs_ = {}
for e_ in ["su", "px"]:
    x = m[m.etype == e_]; f_ = (x.final != "missed").mean(); c_ = x.chance.mean(); fs_[e_] = (f_ - c_) / (1 - c_)
fig.text(0.04, 0.06, f"Our catalog needs 3 stations per event, so the smallest are missed.\nPNSN gives no magnitude for surface events and explosions; overall {fs_['su']:.0%} and {fs_['px']:.0%} of them are found (2010–25, chance-corrected).", fontsize=11.5, color=INK, va="bottom")
foot(fig, "Matched within −15..+30 s; curve is raw (dashed line: chance level). Bins with ≥ 15 events. PNSN matches: /data/wsd01/ak287/validate/matches_pnsn.csv")
fig.savefig(f"{OUT}/1e_pnsn_missed.png"); plt.close(fig)

# ---------------- V4: ComCat confusion ----------------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Checked against USGS ComCat", "Rows: ComCat type and distance from the summit. Columns: our final label")
rows = [("earthquake", (0, 20)), ("earthquake", (20, 50)), ("earthquake", (50, 100)), ("explosion", (20, 50)), ("explosion", (50, 100))]
data = [cc.final[(cc.type == t) & (cc.dist > lo) & (cc.dist <= hi)] for t, (lo, hi) in rows]
a = fig.add_axes([0.2, 0.2, 0.55, 0.47]); cm(a, rows, data, "", lambda r: f"{r[0]}, {r[1][0]}–{r[1][1]} km")
b = fig.add_axes([0.81, 0.25, 0.16, 0.4]); fig.text(0.79, 0.73, "Near earthquakes\nfound, by size", fontsize=12.5, fontweight="bold", color=INK, va="bottom")
d = cc[(cc.type == "earthquake") & (cc.dist <= 20)]; bb = pd.cut(d.mag, [-2, 0, 0.5, 1, 1.5, 5]); g = d.groupby(bb, observed=True).final.agg(lambda x: (x != "missed").mean())
b.barh(range(len(g))[::-1], g.values, color=COL["eq"], height=0.65); b.set_yticks(range(len(g))[::-1]); b.set_yticklabels(["< 0", "0–0.5", "0.5–1", "1–1.5", "≥ 1.5"], fontsize=10)
for i, v in zip(range(len(g))[::-1], g.values): b.text(v - 0.02, i, f"{v:.0%}", ha="right", va="center", fontsize=10, color="white", fontweight="bold")
b.set_xlim(0, 1); b.set_xticks([]); b.spines["bottom"].set_visible(False); b.set_ylabel("ComCat M", fontsize=10.5)
fig.text(0.04, 0.07, "Within 50 km: 90% of earthquakes found, 85–88% called earthquakes; explosions 20–50 km 83% right.\nBeyond 50 km (outside the 22 km network) most small earthquakes are missed.", fontsize=11.5, color=INK, va="bottom")
foot(fig, "ComCat includes PNSN's earthquakes, so this is not fully independent of the PNSN check. /data/wsd01/ak287/validate/matches_comcat.csv")
fig.savefig(f"{OUT}/1f_comcat_confusion.png"); plt.close(fig)

# ---------------- V5: ESEC ----------------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Checked against ESEC: known landslides and avalanches", f"{len(es)} Mount Rainier events since 2010 from the Exotic Seismic Events Catalog; what our catalog did with each")
es = es.sort_values("date").reset_index(drop=True)
a = fig.add_axes([0.06, 0.15, 0.9, 0.6]); a.axis("off"); a.set_xlim(0, 1); a.set_ylim(len(es) + 0.5, -1.2)
for x, h_ in [(0.0, "date"), (0.11, "ESEC type"), (0.38, "place"), (0.64, "our label"), (0.78, "P(surface)"), (0.9, "stations")]:
    a.text(x, -0.8, h_, fontsize=11, color=MUTED)
for i, r_ in es.iterrows():
    found = r_.final != "missed"; col = COL["su"] if r_.final == "su" else (BAD if not found else COL.get(r_.final, INK))
    place = str(r_["name"]).replace(", Mount Rainier", "").replace("Mount Rainier", "—")
    a.text(0.0, i, r_.date.strftime("%Y-%m-%d"), fontsize=11, color=INK, va="center")
    a.text(0.11, i, str(r_.type), fontsize=11, color=INK, va="center"); a.text(0.38, i, place, fontsize=11, color=INK2, va="center")
    a.text(0.64, i, "surface event" if r_.final == "su" else ("not found" if not found else CN[r_.final]), fontsize=11, color=col, va="center", fontweight="bold")
    a.text(0.78, i, f"{r_.p_su:.3f}" if found else "", fontsize=11, color=INK2, va="center"); a.text(0.9, i, f"{r_.n_sta:.0f}" if found else "", fontsize=11, color=INK2, va="center")
nf = (es.final != "missed").sum(); ns = (es.final == "su").sum()
fig.text(0.04, 0.08, f"{nf} of {len(es)} found, and all {ns} found are labelled surface event. The 2 missed: a 2010 snow avalanche and a 2019 debris flow.", fontsize=12, color=INK, va="bottom")
foot(fig, "ESEC: Allstadt, McVey & Malone 2017 (USGS data release, doi 10.5066/F7251H3W) and later entries. /data/wsd01/ak287/validate/matches_esec.csv")
fig.savefig(f"{OUT}/1g_esec.png"); plt.close(fig)
print(acc, len(m), len(cc), len(es))
