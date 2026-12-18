import sys, os
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.signal import butter, sosfiltfilt
from pick_summit import STATIONS, km
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/ch7_final_labels"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834", "far_eq": "#8a5cc7", "noise": "#9a9993"}; AMB, BAD, TINT = "#eda100", "#d03b3b", "#f4f3ee"
NAME = {"su": "surface event", "eq": "earthquake", "px": "explosion", "far_eq": "distant earthquake", "noise": "noise"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="FINAL LABELS"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
pc = lambda v, d=0: f"{100 * v:.{d}f}%"

c = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "t_onset", "local_hour", "weekday", "label", "p_blast", "far_quake", "pnsn_type"])
c["model"] = np.where(c.label.isin(["px", "far_eq", "noise"]), "px", c.label)
day = c.local_hour.between(8, 16); wk = c.weekday < 5; c["work"] = day & wk; c["day"] = day
pn = c.pnsn_type == "px"
CH_WORK = 9 / 24 * 5 / 7

# ---------- 1: clock ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The classifier's 'explosions' do not keep blasting hours", "Run on the whole catalog (2010–25), it calls 22,699 events explosions. Real blasts happen on weekdays in working hours")
a = fig.add_axes([0.07, 0.2, 0.5, 0.55]); h = np.arange(25)
for sel, col, lab, lw in ((c.model == "px", COL["px"], f"classifier explosions (n = {(c.model == 'px').sum():,})", 2.8), (pn, INK, f"PNSN-catalogued explosions (n = {pn.sum():,})", 2.2)):
    v, _ = np.histogram(c.local_hour[sel].dropna(), h); a.step(h[:-1], v / v.sum(), where="post", color=col, lw=lw, label=lab)
a.axhline(1 / 24, color=MUTED, lw=1.2, ls=(0, (4, 3))); a.text(0.3, 1 / 24 + 0.004, "no clock", fontsize=10.5, color=MUTED, ha="left")
a.axvspan(8, 17, color="#fff3d6", lw=0, zorder=0); a.text(12.5, 0.003, "working hours", fontsize=11, color="#b07a00", ha="center", va="bottom")
a.set_xlim(0, 24); a.set_xticks(range(0, 25, 3)); a.set_xlabel("local hour"); a.set_ylabel("share of events"); a.yaxis.set_major_formatter(lambda q, _: pc(q))
a.legend(frameon=False, fontsize=12, loc="upper left"); a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.set_ylim(0, 0.2); a.set_yticks(np.arange(0, 0.21, 0.04))
b = fig.add_axes([0.66, 0.2, 0.31, 0.55]); rows = [("no clock (chance)", CH_WORK, MUTED), ("PNSN explosions", c.work[pn].mean(), INK),
       ("classifier explosions", c.work[c.model == "px"].mean(), COL["px"]), ("classifier earthquakes", c.work[c.model == "eq"].mean(), COL["eq"]),
       ("classifier surface events", c.work[c.model == "su"].mean(), COL["su"])]
y = np.arange(len(rows))[::-1]; b.barh(y, [r[1] for r in rows], 0.62, color=[r[2] for r in rows])
for yy, r in zip(y, rows): b.text(r[1] + 0.015, yy, pc(r[1]), va="center", fontsize=12.5, fontweight="bold" if "classifier explosions" in r[0] else None)
b.set_yticks(y, [r[0] for r in rows], fontsize=11.5); b.set_xlim(0, 1.12); b.xaxis.set_major_formatter(lambda q, _: pc(q)); b.grid(axis="x", color=GRID); b.set_axisbelow(True)
b.set_title("Share in weekday working hours (8–17 h)", loc="left", fontsize=13, fontweight="bold", color=INK)
fig.text(0.04, 0.1, f"Only {pc(c.work[c.model == 'px'].mean())} of the classifier's explosions fall in working hours, against {pc(c.work[pn].mean())} of PNSN's: "
         "roughly one in four behaves like a blast.", fontsize=13, color=INK, va="top")
foot(fig, "Final catalog (1,553,791 events, 2010–25), labels from the event-level classifier before any clean-up. PNSN explosions = catalog events matched to a PNSN 'px'.")
fig.savefig(f"{OUT}/1_clock.png"); plt.close(fig)

# ---------- 2: waveforms ----------
e = pd.read_csv("/data/wsd01/ak287/px_review/events.csv").set_index("id")
sos = butter(4, [1, 20], btype="band", fs=100, output="sos")
EX = [("px_pnsn_v2_860729", "A real blast (PNSN explosion)", "arrivals move out across the network,\nworking hours"),
      ("px_night_v2_852149", "A night 'explosion'", "no coherent arrival: noise and\nsingle-station spikes"),
      ("px_far_v2_588536", "A distant-earthquake 'explosion'", "M 6.0, 82° away (ComCat): the wave\narrives everywhere at once")]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What the other 'explosions' are", "Vertical component, 1–20 Hz, each trace scaled to its own maximum, stations sorted by distance from the summit")
for k, (i, ttl, sub) in enumerate(EX):
    d = np.load(f"/data/wsd01/ak287/px_review/wave/{i}.npz", allow_pickle=True); st = list(d["stations"])
    a = fig.add_axes([0.06 + k * 0.315, 0.16, 0.27, 0.54]); t = np.arange(d["data"].shape[-1]) / 100 - 60; w = (t > -20) & (t < 80)
    o = np.argsort([km(*STATIONS[s][:2]) for s in st]); n = 0
    for j in o:
        z = d["data"][j, 2] if np.abs(d["data"][j, 2]).max() > 0 else d["data"][j, 0]
        if np.abs(z).max() == 0: continue
        z = sosfiltfilt(sos, z.astype(float)); z = z / np.abs(z[w]).max()
        a.plot(t[w], z[w] * 0.45 + n, lw=0.45, color=INK); a.text(-21, n, st[j].split(".")[1], fontsize=7.5, ha="right", va="center", color=INK2); n += 1
    a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlim(-20, 80); a.set_xlabel("seconds from the catalog time", fontsize=11); a.tick_params(labelsize=10)
    tt = pd.Timestamp(e.loc[i, "tref"]).tz_convert("America/Los_Angeles")
    a.set_title(ttl, loc="left", fontsize=13.5, fontweight="bold", color=[COL["px"], MUTED, COL["far_eq"]][k], pad=44)
    a.text(0, 1.012, f"{tt:%d %b %Y, %H:%M} local\n" + sub, transform=a.transAxes, fontsize=10, color=INK2, va="bottom", linespacing=1.3)
foot(fig, "Hand review of 60 classifier explosions (15 PNSN-matched, 20 at night, 15 near the summit, 10 near a ComCat arrival):\nnight and near-summit ones are mostly not events. src/retrain/px_review.py.")
fig.savefig(f"{OUT}/2_waveforms.png"); plt.close(fig)

# ---------- 3: far quakes ----------
A = np.sort(pd.read_csv("/data/wsd01/ak287/validate/far_eq_arrivals.csv").arr.values)
ts = c.t_onset.astype("int64").to_numpy() / 1e9
def flag(t):
    i = np.searchsorted(A, t - 90); f = np.zeros(len(t), bool)
    for s in range(8):
        j = np.clip(i + s, 0, len(A) - 1); dd = t - A[j]; f |= (dd >= -15) & (dd <= 90)
    return f
ch = flag(ts + 5400)
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Distant earthquakes: matched by the clock", "Flag: catalog onset within −15 to +90 s of a predicted P arrival from ComCat (100–800 km and M ≥ 2, or anywhere and M ≥ 5)")
a = fig.add_axes([0.07, 0.2, 0.48, 0.55]); labs = ["px", "eq", "su"]; x = np.arange(3); wb = 0.36
obs = [c.far_quake[c.model == l].mean() for l in labs]; nul = [ch[(c.model == l).to_numpy()].mean() for l in labs]
a.bar(x - wb / 2, obs, wb, color=[COL[l] for l in labs], label="observed"); a.bar(x + wb / 2, nul, wb, color="#d6d5cf", label="chance (same events, clock shifted 90 min)")
for xx, v in zip(list(x - wb / 2) + list(x + wb / 2), obs + nul): a.text(xx, v + 0.003, pc(v, 1), ha="center", fontsize=12)
a.set_xticks(x, ["classifier\nexplosions", "classifier\nearthquakes", "classifier\nsurface events"], fontsize=12); a.yaxis.set_major_formatter(lambda q, _: pc(q))
a.set_ylim(0, 0.15); a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.legend(frameon=False, fontsize=11.5, loc="upper right")
a.set_title("Events flagged as a distant earthquake", loc="left", fontsize=13.5, fontweight="bold", color=INK)
kd = c.t_onset.dt.strftime("%Y-%m-%d") == "2025-07-30"; kp = (kd & (c.model == "px")).sum(); kf = (kd & (c.model == "px") & c.far_quake).sum()
t_ = fig.add_axes([0.62, 0.2, 0.36, 0.55]); t_.axis("off")
t_.text(0, 1.0, "Reading it", fontsize=15, fontweight="bold", color=INK, va="top")
t_.text(0, 0.9, f"• {pc(obs[0], 1)} of classifier explosions sit on a\n  distant P arrival, ~{obs[0] / nul[0]:.0f}× chance. Surface\n  events and earthquakes barely do.\n\n"
        f"• Example: the M 8.8 Kamchatka earthquake\n  (29 Jul 2025) and its aftershocks. On 30 Jul\n  (UTC): {kp} classifier explosions, {kf} on a\n  ComCat arrival.\n\n"
        "• The classifier was never shown a distant\n  earthquake, so it put them in 'explosion'.\n  Flagged ones become 'distant earthquake'.", fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "ComCat arrivals: /data/wsd01/ak287/validate/far_eq_arrivals.csv (predicted P times). The flag is stored for every event (far_quake); it changes the label only for explosions.")
fig.savefig(f"{OUT}/3_far_quakes.png"); plt.close(fig)

# ---------- 4: blast score ----------
px = c[c.model == "px"].copy(); night = (px.local_hour >= 20) | (px.local_hour <= 5)
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "A blast score, trained without the clock", "Positives: classifier explosions matched to PNSN explosions. Negatives: classifier explosions at night (20–06 h)")
a = fig.add_axes([0.07, 0.2, 0.38, 0.52]); bins = np.linspace(0, 1, 21)
for sel, col, lab in ((px.pnsn_type == "px", INK, "PNSN explosions"), (night & ~px.far_quake & (px.pnsn_type != "px"), MUTED, "night explosions")):
    v, _ = np.histogram(px.p_blast[sel].dropna(), bins); a.step(bins[:-1], v / v.sum(), where="post", color=col, lw=2.4, label=lab)
a.axvline(0.9, color=BAD, lw=1.6, ls=(0, (4, 3))); a.text(0.885, 0.6, "cut 0.9", color=BAD, fontsize=11.5, ha="right")
a.set_xlabel("blast score (out-of-fold by year)"); a.set_ylabel("share of events"); a.yaxis.set_major_formatter(lambda q, _: pc(q)); a.legend(frameon=False, fontsize=11.5, loc="upper center")
a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.set_title("Training classes", loc="left", fontsize=13.5, fontweight="bold", color=INK)
b = fig.add_axes([0.55, 0.2, 0.4, 0.52]); cuts = np.linspace(0, 0.98, 50); dpx = px[px.day & (px.pnsn_type != "px") & ~px.far_quake]
wkend = [(dpx.weekday[dpx.p_blast >= q] >= 5).mean() for q in cuts]; kept = [(px.p_blast[px.pnsn_type == "px"] >= q).mean() for q in cuts]
b.plot(cuts, wkend, color=COL["px"], lw=2.6, label="weekend share of daytime explosions\n(not PNSN, not distant; a check the score never saw)")
b.plot(cuts, kept, color=INK, lw=2.2, ls=(0, (5, 2)), label="PNSN explosions kept")
pnw = (px.weekday[(px.pnsn_type == "px") & px.day] >= 5).mean(); b.axhline(pnw, color=INK, lw=1, ls=":"); b.text(0.02, pnw + 0.02, f"PNSN blasts: {pc(pnw, 1)} weekend", fontsize=10.5, color=INK2)
b.axvline(0.9, color=BAD, lw=1.6, ls=(0, (4, 3)))
i9 = np.argmin(np.abs(cuts - 0.9)); w9 = (dpx.weekday[dpx.p_blast >= 0.9] >= 5).mean(); k9 = (px.p_blast[px.pnsn_type == "px"] >= 0.9).mean()
b.text(0.88, w9 + 0.05, pc(w9, 1), color=COL["px"], fontsize=12.5, fontweight="bold", ha="right"); b.text(0.88, k9 - 0.08, pc(k9), color=INK, fontsize=12.5, fontweight="bold", ha="right")
b.set_xlabel("blast-score cut"); b.yaxis.set_major_formatter(lambda q, _: pc(q)); b.set_ylim(0, 1.05); b.legend(frameon=False, fontsize=10.5, loc="center left")
b.grid(axis="y", color=GRID); b.set_axisbelow(True); b.set_title("Choosing the cut", loc="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.04, 0.095, f"At 0.9 the weekend share of daytime explosions falls from {pc(wkend[0])} (as if no clock) to {pc(w9, 1)}, towards the {pc(pnw, 1)} of PNSN blasts.\n"
         f"The price: {pc(1 - k9)} of PNSN-matched explosions fall below the cut.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, "Score: boosted trees on the 21 event features + station count, no hour, weekday or year; 5 folds by year. src/retrain/px_clean.py, final_labels.py.")
fig.savefig(f"{OUT}/4_blast_score.png"); plt.close(fig)

# ---------- 5: final labels ----------
cnt = c.label.value_counts()
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The final labels", f"{len(c):,} events, 2010–25. The classifier's {(c.model == 'px').sum():,} explosions split three ways")
L = [("su", "surface event"), ("eq", "earthquake"), ("px", "explosion"), ("far_eq", "distant earthquake"), ("noise", "noise")]
a = fig.add_axes([0.04, 0.12, 0.92, 0.66]); a.axis("off"); a.set_xlim(0, 1); a.set_ylim(0, 1)
X = [0.0, 0.3, 0.5, 0.72]
for x, hd in zip(X, ["label", "events", "share of catalog", "weekday working hours"]): a.text(x, 0.97, hd, fontsize=12, fontweight="bold", color=MUTED, va="center")
for k, (l, nm) in enumerate(L):
    y = 0.85 - k * 0.15
    if l in ("px", "far_eq", "noise"): a.add_patch(Rectangle((-0.01, y - 0.065), 1.0, 0.13, color="#eef6f1" if l == "px" else TINT, lw=0))
    a.add_patch(Rectangle((0.0, y - 0.03), 0.015, 0.06, color=COL[l], lw=0)); a.text(0.03, y, nm, fontsize=15, fontweight="bold", color=INK, va="center")
    a.text(X[1], y, f"{cnt[l]:,}", fontsize=17, fontweight="bold", color=INK, va="center"); a.text(X[2], y, pc(cnt[l] / len(c), 1 if cnt[l] / len(c) < 0.1 else 0), fontsize=15, color=INK2, va="center")
    wv = c.work[c.label == l].mean(); a.text(X[3], y, pc(wv), fontsize=15, color=COL["px"] if l == "px" else INK2, fontweight="bold" if l == "px" else None, va="center")
a.text(0.99, 0.85 - 2 * 0.15 + 0.0, "blast score ≥ 0.9\nand no distant arrival", fontsize=11, color=INK2, ha="right", va="center")
a.text(0.99, 0.85 - 3 * 0.15, "on a ComCat P arrival", fontsize=11, color=INK2, ha="right", va="center")
a.text(0.99, 0.85 - 4 * 0.15, "the rest: mostly not events", fontsize=11, color=INK2, ha="right", va="center")
fig.text(0.04, 0.1, f"Kept explosions are {pc(c.work[c.label == 'px'].mean())} in working hours (PNSN blasts {pc(c.work[pn].mean())}, chance {pc(CH_WORK)}). "
         "The three shaded rows came from the classifier's 'explosion'.", fontsize=12.5, color=INK, va="top")
foot(fig, "/data/wsd01/ak287/final/catalog.parquet (label; p_blast and far_quake columns). Working hours = Mon–Fri, 08–17 local.")
fig.savefig(f"{OUT}/5_final_labels.png"); plt.close(fig)

# ---------- 6: PNSN check ----------
m = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False)
lab = c.set_index("id").label; m["final"] = m.cat_id.map(lab); m["model"] = np.where(m.final.isin(["px", "far_eq", "noise"]), "px", m.final)
reg = ((m.etype == "eq") & (m.dist <= 75)) | ((m.etype == "px") & m.dist.between(20, 100)) | ((m.etype == "su") & ((m.dist <= 20) | m.dist.isna()))
r = m[reg & (m.year >= 2021) & m.cat_id.notna()]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Checked against PNSN, 2021–25", "PNSN events in the Rainier region that the catalog found; share given each final label. These years were never used for training")
order = ["eq", "px", "su", "far_eq", "noise"]
a = fig.add_axes([0.2, 0.3, 0.55, 0.42])
for k, et in enumerate(["eq", "px", "su"]):
    x = r[r.etype == et]; left = 0
    for l in order:
        v = (x.final == l).mean()
        if v <= 0: continue
        a.barh(2 - k, v, 0.6, left=left, color=COL[l], edgecolor="white", lw=1)
        if v > 0.035: a.text(left + v / 2, 2 - k, pc(v), ha="center", va="center", fontsize=12, color="white", fontweight="bold")
        left += v
    a.text(-0.01, 2 - k, f"PNSN {NAME[et]}s\n(n = {len(x):,})", ha="right", va="center", fontsize=12.5, color=INK)
a.set_yticks([]); a.set_xlim(0, 1); a.xaxis.set_major_formatter(lambda q, _: pc(q)); a.spines["left"].set_visible(False)
a.legend(handles=[Rectangle((0, 0), 1, 1, color=COL[l]) for l in order], labels=[NAME[l] for l in order], frameon=False, fontsize=11.5, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.2))
xp = r[r.etype == "px"]; mp, fp = (xp.model == "px").mean(), (xp.final == "px").mean()
t_ = fig.add_axes([0.79, 0.25, 0.2, 0.5]); t_.axis("off")
t_.text(0, 1.0, "The clean-up's cost", fontsize=14, fontweight="bold", color=INK, va="top")
t_.text(0, 0.9, f"PNSN blasts labelled\nexplosion: {pc(mp)} before,\n{pc(fp)} after.\n\n{pc((xp.final == 'noise').mean())} went to 'noise'.\nA cleaner explosion list,\nfewer of them.", fontsize=12, color=INK2, va="top", linespacing=1.45)
eqd = c.day[c.label == "eq"].mean(); pnd = c.day[c.pnsn_type == "eq"].mean()
fig.text(0.04, 0.17, f"Caveat: this checks the strong, catalogued events only. The catalog's {cnt['eq']:,} earthquakes are {pc(eqd)} in daytime against {pc(pnd)} for PNSN's, so\n"
         "some weak 'earthquakes' are probably daytime noise or surface events.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, "Region: earthquakes ≤ 75 km, explosions 20–100 km, surface events ≤ 20 km of the summit. Matching: /data/wsd01/ak287/validate/matches_pnsn.csv; labels: final catalog.")
fig.savefig(f"{OUT}/6_pnsn_check.png"); plt.close(fig)
print("ok")
