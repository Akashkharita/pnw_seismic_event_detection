import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R0 = "/home/ak287/pnw_seismic_event_detection"
OUT = f"{R0}/dashboard/book/figures/v1_px_what"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
PX, SU, EQ, BLAST, TIE = "#1baf7a", "#2a78d6", "#eb6834", "#0b0b0b", "#eda100"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s):
    fig.text(0.04, 0.94, t, fontsize=24, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.875, s, fontsize=15, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.025, t, fontsize=11.5, color=MUTED, va="bottom")
pc = lambda v: f"{100 * v:.0f}%"
r = pd.read_csv(f"{R0}/data/master_catalog_relabeled.csv", usecols=["most_common_class", "final_class", "tie", "num_stations", "frac_px", "high_confidence", "low_confidence"])
e = pd.read_csv(f"{R0}/data/catalog_output/enveloc_located_all_relabeled.csv", usecols=["most_common_class", "final_class", "tie", "dist_from_summit_km"])
px = r[r.most_common_class == "px"]; sp = e[(e.most_common_class == "px") & (e.dist_from_summit_km <= 5)]

# ---- 1: ties ----
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "1 in 4 v1 explosions won a px/su tie by alphabetical order", "When the station votes tied, v1 took the class that comes first in the alphabet: px beats su")
ex = fig.add_axes([0.04, 0.6, 0.92, 0.2]); ex.axis("off"); ex.set_xlim(0, 100); ex.set_ylim(0, 10)
ex.text(0, 8.5, "Example: v1 event MR0000132 (2010-01-04 14:24), station votes from strongest to weakest", fontsize=13.5, color=INK, fontweight="bold")
votes = [("1st", "su"), ("2nd", "su"), ("3rd", "px"), ("4th", "px")]
for i, (st, v) in enumerate(votes):
    x0 = 1 + i * 11
    ex.add_patch(plt.Rectangle((x0, 1.5), 9.5, 4.8, fc={"px": PX, "su": SU, "eq": EQ}[v], ec="none", alpha=0.9))
    ex.text(x0 + 4.75, 4.6, v, ha="center", va="center", fontsize=17, color="#ffffff", fontweight="bold"); ex.text(x0 + 4.75, 2.5, st, ha="center", va="center", fontsize=11.5, color="#ffffff")
ex.text(48, 4.6, "su 2 · px 2  →  tie  →  v1 says 'px' (alphabet)", fontsize=15, color=INK, va="center")
ex.text(48, 2.0, "the two strongest votes were su, so a strongest-vote rule says su", fontsize=12.5, color=INK2, va="center")
ax = fig.add_axes([0.24, 0.13, 0.5, 0.36])
rows = [("all v1 px", px), ("located px within\n5 km of the summit", sp)]
for i, (lab, g) in enumerate(rows):
    t_su = ((g.tie) & (g.final_class == "su")).mean(); t_px = ((g.tie) & (g.final_class == "px")).mean(); clear = 1 - t_su - t_px
    ax.barh(i, clear, 0.55, color=PX); ax.barh(i, t_px, 0.55, left=clear, color="#8fd9bd"); ax.barh(i, t_su, 0.55, left=clear + t_px, color=TIE)
    ax.text(clear / 2, i, f"clear px majority {pc(clear)}", ha="center", va="center", color="#ffffff", fontsize=12.5, fontweight="bold")
    ax.text(clear + t_px + t_su / 2, i, pc(t_su), ha="center", va="center", color=INK, fontsize=13, fontweight="bold")
    ax.text(clear + t_px / 2, i, pc(t_px), ha="center", va="center", color=INK, fontsize=12)
ax.set_yticks([0, 1], [r_[0] for r_ in rows]); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xticks([]); ax.grid(False)
for s_ in ("bottom", "left"): ax.spines[s_].set_visible(False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#8fd9bd"), plt.Rectangle((0, 0), 1, 1, color=TIE)],
          labels=["tie, stays px with the strongest-vote rule", "tie, becomes su with the strongest-vote rule"], loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=False, fontsize=12)
foot(fig, f"{len(px):,} v1 px; {len(sp):,} located within 5 km. Strongest-vote rule: on a tie, take the tied class with the highest single-station probability (src/relabel_ties.py).")
fig.savefig(f"{OUT}/1_ties.png"); plt.close(fig)

# ---- 2: weak votes ----
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Most v1 explosions rest on two station votes and low confidence", "How many stations voted px, and how confident the network was, by class")
a = fig.add_axes([0.07, 0.15, 0.4, 0.62])
npx = (px.frac_px * px.num_stations).round().astype(int).clip(upper=6).value_counts(normalize=True).sort_index()
a.bar(range(len(npx)), npx.values, 0.7, color=[PX if k == 2 else "#8fd9bd" for k in npx.index])
for i, v in enumerate(npx.values): a.text(i, v + 0.012, pc(v), ha="center", fontsize=13, color=INK)
a.set_xticks(range(len(npx)), [str(k) if k < 6 else "6+" for k in npx.index]); a.set_xlabel("stations that voted px"); a.yaxis.set_major_formatter(lambda v, _: pc(v)); a.grid(axis="x", visible=False)
a.set_title(f"{pc(npx.loc[2])} of v1 px: only 2 stations said px", loc="left", fontsize=14, color=INK)
b = fig.add_axes([0.58, 0.15, 0.38, 0.62])
cls = [("su", SU), ("eq", EQ), ("px", PX)]
for i, (c, col) in enumerate(cls):
    g = r[r.most_common_class == c]; hi, lo = g.high_confidence.mean(), g.low_confidence.mean()
    b.barh(i - 0.18, hi, 0.34, color=col); b.barh(i + 0.18, lo, 0.34, color=col, alpha=0.4)
    b.text(hi + 0.01, i - 0.18, f"high {pc(hi)}", va="center", fontsize=12.5, color=INK, fontweight="bold" if c == "px" else None)
    b.text(lo + 0.01, i + 0.18, f"low {pc(lo)}", va="center", fontsize=12.5, color=INK2)
b.set_yticks(range(3), ["Surface events", "Earthquakes", "Explosions"]); b.invert_yaxis(); b.set_xlim(0, 0.42); b.xaxis.set_major_formatter(lambda v, _: pc(v)); b.grid(axis="y", visible=False)
b.set_title("Only 2% of v1 px are high-confidence", loc="left", fontsize=14, color=INK)
foot(fig, "High confidence: mean station probability ≥ 0.75 and vote margin ≥ 0.67. Low: mean station probability < 0.65 (the v1 flags).")
fig.savefig(f"{OUT}/2_weak_votes.png"); plt.close(fig)

# ---- 3: waveforms ----
M = pd.read_csv(f"{R0}/src/review/px_waveform_comparison/metrics_200.csv"); M = M[(M.snr >= 10) & (M.snr <= 40)]   # same SNR band as 3b: weak events read as high-frequency (noise)
G = [("A", "Summit px\n(v1, ≤ 5 km)", PX), ("D", "Small summit su\n(v1, same station count)", SU), ("B", "PNSN explosions\n(real blasts)", BLAST)]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Summit 'explosions' have the waveform of small surface events", f"One station per event, signal-to-noise 10–40 only ({(M.group == 'A').sum()} px, {(M.group == 'D').sum()} su, {(M.group == 'B').sum()} blasts); box = middle half, line = median")
mets = [("dur", "signal duration (s)", (0, 28)), ("rise", "rise time to the peak (s)", (0, 13)), ("fi", "frequency index\nlog₁₀ (10–20 Hz / 1–5 Hz)", (-1.6, 0.6))]
for j, (m, lab, yl) in enumerate(mets):
    ax = fig.add_axes([0.07 + j * 0.32, 0.2, 0.25, 0.56])
    data = [M[M.group == k][m].dropna().values for k, _, _ in G]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color="#ffffff", lw=2.5), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    for p, (_, _, col) in zip(bp["boxes"], G): p.set_facecolor(col); p.set_edgecolor(col)
    for i, d in enumerate(data): ax.text(i + 1.32, np.median(d), f"{np.median(d):.{0 if m == 'dur' else 1 if m == 'rise' else 2}f}", va="center", fontsize=12, color=INK)
    ax.set_xticks([1, 2, 3], ["summit\npx", "small\nsu", "real\nblasts"]); ax.set_title(lab, loc="left", fontsize=14, color=INK); ax.grid(axis="x", visible=False); ax.set_ylim(*yl)
foot(fig, "Mann–Whitney, Holm-corrected: summit px vs small su p ≥ 0.49 on all three (src/review/px_waveform_comparison). Median SNR 19, 19, 16.\n"
          "SNR-matched because weak signals look high-frequency (noise fills 10–20 Hz). Blasts (36 km away) peak at a lower frequency: see the spectra.")
fig.savefig(f"{OUT}/3_waveforms.png"); plt.close(fig)

# ---- 4: pickers ----
ps = pd.read_csv("/data/wsd01/ak287/pick_summit/picks.csv"); pt = pd.read_csv("/data/wsd01/ak287/pick_train/picks.csv")
P = pd.concat([ps, pt]); grp = [("summit_px", "Summit px (v1)", PX), ("summit_su", "Summit su (v1)", SU), ("summit_eq", "PNSN earthquakes\n≤ 5 km of summit", EQ), ("train_px", "Real blasts\n(training px)", BLAST)]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Pickers find S waves in quakes and blasts, not in summit px", "Share of station traces where a deep-learning picker finds an S arrival (probability > 0.3)")
ax = fig.add_axes([0.08, 0.17, 0.62, 0.6]); x = np.arange(len(grp)); w = 0.36
for k, (col_, lab, alpha) in enumerate([("stead_S", "PhaseNet (STEAD)", 1), ("volpick_S", "PhaseNet (volcano picks)", 0.45)]):
    vals = [(P[P.group == g][col_] > 0.3).mean() for g, _, _ in grp]
    ax.bar(x + (k - 0.5) * w, vals, w * 0.92, color=[c for _, _, c in grp], alpha=alpha)
    for i, v in enumerate(vals): ax.text(i + (k - 0.5) * w, v + 0.015, pc(v), ha="center", fontsize=12.5, color=INK)
ax.set_xticks(x, [l for _, l, _ in grp]); ax.yaxis.set_major_formatter(lambda v, _: pc(v)); ax.set_ylim(0, 1.05); ax.grid(axis="x", visible=False)
t = fig.add_axes([0.74, 0.17, 0.24, 0.6]); t.axis("off")
t.text(0, 0.97, "Reading", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.86, "Solid bars: PhaseNet trained on\nSTEAD; light bars: PhaseNet\ntrained on volcano picks.\n\nSummit px and summit su look\nthe same to both pickers.\nEarthquakes and real blasts\nshow S waves; summit px don't.", fontsize=13, color=INK2, va="top", linespacing=1.4)
foot(fig, "Summit: 200 px, 200 su (located ≤ 5 km, 2020–22), 150 PNSN earthquakes; all stations within 22 km. Training px: 200 PNSN blasts,\n"
          "analyst-picked station only (higher SNR, so an upper reference). src/retrain/pick_summit.py")
fig.savefig(f"{OUT}/4_pickers.png"); plt.close(fig)

# ---- 5: summary ----
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "So what are v1's explosions?", "Five checks on v1, one picture: mostly small surface events, very few blasts")
items = [("~6%", "behave like blasts (working-hours clock)", "previous section", PX),
         ("25%", "won a px/su tie only by alphabetical order", "16% of all px flip to su with a strongest-vote rule", TIE),
         ("2%", "are high-confidence (su: 20%)", "69% rest on just two px votes", PX),
         ("= su", "summit px match small surface events", "same duration, rise and frequency; same picker response", SU),
         ("62%", "of located px sit within 5 km of the summit", "nobody blasts there; the nearest PNSN blast is 13 km away", EQ)]
for i, (big, txt, sub, col) in enumerate(items):
    y = 0.76 - i * 0.135
    fig.text(0.06, y, big, fontsize=30, fontweight="bold", color=col, va="center")
    fig.text(0.22, y + 0.018, txt, fontsize=16, color=INK, va="center"); fig.text(0.22, y - 0.03, sub, fontsize=12.5, color=INK2, va="center")
fig.text(0.06, 0.07, "A classifier quirk adds to it: 3-component traces were 71% of training px but 41% of training su, so 3-component input leans px (C06).",
         fontsize=12.5, color=INK2)
foot(fig, "The checks overlap (one event can be a tie, summit, and low-confidence), so the numbers are not parts of one whole.")
fig.savefig(f"{OUT}/5_summary.png"); plt.close(fig)
print("ok")
