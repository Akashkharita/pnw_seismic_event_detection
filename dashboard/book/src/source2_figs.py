"""Slide figures 14-24 of the book chapter 'Source features': full instrument response, site terms per sensor epoch,
the step-2 source features, their honest tests, the source-feature clustering, the NPS window fix with the blind test,
and the infrasound check (dashboard/book/figures/ch16_source/).

Data: dashboard/cluster_explainer/data/source2.json (build_source2.py, from /data/wsd01/ak287/source/epoch and resp).
    ~/miniconda3/envs/surface/bin/python dashboard/book/src/source2_figs.py
"""
import os, json, textwrap
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures", "ch16_source")
D = json.load(open(os.path.join(HERE, "..", "..", "cluster_explainer", "data", "source2.json")))
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
BLUE, AMB, BAD, TINT, GOOD, GRAY, SRC = "#2a78d6", "#eda100", "#d03b3b", "#f4f3ee", "#1baf7a", "#b9b8b0", "#d48a00"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
BANDS = ["1-2", "2-4", "4-8", "8-16"]; BN = {"1-2": "1–2 Hz", "2-4": "2–4 Hz", "4-8": "4–8 Hz", "8-16": "8–16 Hz"}
SRCS = "Data: /data/wsd01/ak287/source/epoch; figure data dashboard/cluster_explainer/data/source2.json."
PLAIN = {"src_24_12": "Spectrum slope 1–2 → 2–4 Hz", "src_48_24": "Spectrum slope 2–4 → 4–8 Hz", "src_816_48": "Spectrum slope 4–8 → 8–16 Hz",
         "dur0_24": "Duration at the source", "dur_slope_24": "Duration growth with distance", "pk_slope_24": "Peak delay per km",
         "pk_scatter_24": "Peak-time scatter", "site_left_24": "Station-to-station leftover", "rise_near": "Rise time, nearest station",
         "impacts_near": "Number of impacts", "L_dur10_s": "Old: duration (1 station)"}
RA = "rockfall vs snow avalanche"


def head(fig, t, s, eb="SOURCE FEATURES"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, textwrap.fill(s, 112), fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, textwrap.fill(t, 170), fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
def new(): return plt.figure(figsize=(12.8, 7.2), dpi=150)
def save(fig, name): fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("wrote", name)
def card(fig, x, y, w, h, title, body, width=30, col=INK2):
    box(fig, x, y, w, h, TINT)
    fig.text(x + 0.018, y + h - 0.03, title, fontsize=13, color=MUTED, va="top", fontweight="bold")
    fig.text(x + 0.018, y + h - 0.085, textwrap.fill(body, width), fontsize=13.5, color=col, va="top", linespacing=1.5)
def sep(a): return max(a, 1 - a)


os.makedirs(OUT, exist_ok=True)

# 14: the sensor is not flat
fig = new()
head(fig, "Some sensors hear high pitch louder than the label says", "Each sensor has one 'loudness number' (sensitivity, at 1 Hz). Older short-period sensors are not flat: STAR reads ~4× too loud above 4 Hz")
a = fig.add_axes([0.08, 0.17, 0.52, 0.58]); R = D["response"]
show = [("STAR (L-22 sensor)", "UW.STAR@EHZ:2014-10-13", BAD), ("RCS, RCM, RER, FMW before 2018–22 (L-4C)", "UW.RCS", AMB),
        ("LON (Trillium 120, 40 samples/s)", "UW.LON@HHZ:2019-06-19", BLUE), ("CC stations, new posthole sensors", "CC.PARA", GOOD)]
x = np.arange(4)
for lab, k, c in show:
    v = [R[k]["ratio"][b] for b in BANDS]; a.plot(x, v, "-o", color=c, lw=2.5, ms=8, label=lab)
a.axhline(1, color=INK, lw=1); a.set_xticks(x, [BN[b] for b in BANDS]); a.set_ylabel("true response ÷ the one number"); a.set_ylim(0.8, 4.7)
a.legend(frameon=False, fontsize=11.5, loc="upper left"); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
f = D["fit"]
card(fig, 0.65, 0.2, 0.31, 0.55, "Removing the full response", "Overall fit almost unchanged: the station site term had already absorbed each sensor's fixed error "
     f"(held-out su spread 2–4 Hz {f['scalar sensitivity']['2-4']['std']} → {f['full response']['2-4']['std']}). It matters only where a station changed sensor.", 30)
foot(fig, "|H(f)| from the StationXML response (EarthScope station service) at the band centres, divided by the stated sensitivity. Counts → m/s by spectral division "
     "(water level 1%), PS_RESP=1 in src/source/path_site.py. " + SRCS)
save(fig, "14_response.png")

# 15: sensor-epoch site terms
fig = new()
head(fig, "One site term per sensor period removes most sensor jumps", "Leftover after minus before each sensor or digitiser change (sample su, 2–4 Hz). Grey: one site term per station. Blue: one per sensor period")
a = fig.add_axes([0.14, 0.2, 0.46, 0.58]); s1, s2 = D["steps_resp"], D["steps_epoch"]
keys = [k for k in s1 if k in s2]; keys = sorted(keys, key=lambda k: abs(s1[k]["2-4"]))
y = np.arange(len(keys))
a.barh(y + 0.2, [s1[k]["2-4"] for k in keys], 0.38, color=GRAY, label="one site term per station")
a.barh(y - 0.2, [s2[k]["2-4"] for k in keys], 0.38, color=BLUE, label="one per sensor period")
a.set_yticks(y, keys); a.axvline(0, color=INK, lw=1); a.set_xlim(-0.6, 0.6); a.grid(axis="x", color=GRID); a.set_axisbelow(True)
a.set_xlabel("jump in leftover, log10 (+0.3 ≈ 2× louder after)"); a.legend(frameon=False, fontsize=11, loc="lower right")
nk = sum(1 for v in D["epochs"].values() for n in v.values() if n > 0)
card(fig, 0.65, 0.2, 0.31, 0.58, "Sensor periods", f"{nk} site terms for 12 stations, from the StationXML epoch of the channel actually recorded (RER's old EHZ ran next to the new HHZ "
     "until 2023). A period with fewer than 25 earthquakes is merged into its neighbour. Left: STAR 2014 (−0.26 at 1–2 Hz), OBSR 2024 (84 earthquakes) and RCM (−0.1, its jump was small already).", 30)
foot(fig, f"Held-out su spread 1–2/2–4/4–8/8–16 Hz: " + "; ".join(f"{n} " + "/".join(f"{v[b]['std']:.3f}" for b in BANDS) for n, v in f.items())
     + ". Earthquake site terms split-half r " + "/".join(f"{f['full response + sensor epochs'][b]['split']:.2f}" for b in BANDS) + " (more terms, same earthquakes). " + SRCS)
save(fig, "15_epochs.png")

# 16: the ten features
fig = new()
head(fig, "Step 2: ten numbers about the source", "Measured on the cleaned amplitudes (distance and station removed), mostly from several stations together", eb="SOURCE FEATURES · STEP 2")
groups = [("Spectrum (pitch of the source)", BLUE, ["src_24_12", "src_48_24", "src_816_48"], "Source level of one band minus the band below: low- or high-pitched source"),
          ("Duration", GOOD, ["dur0_24", "dur_slope_24"], "Seconds above a quarter of the peak at each station vs distance: value at distance 0 = how long the source lasts; slope = how much the path stretches it"),
          ("Timing across stations", AMB, ["pk_slope_24", "pk_scatter_24", "site_left_24"], "When the peak arrives at each station vs distance, and how much stations disagree: a moving source (avalanche running downhill) peaks out of order"),
          ("Nearest station", SRC, ["rise_near", "impacts_near"], "How fast the shaking grows (seconds) and how many separate bursts it has: a crack is instant, a fall builds up and hits several times")]
for i, (t, c, fs, why) in enumerate(groups):
    x0 = 0.04 + (i % 2) * 0.47; y0 = 0.46 - (i // 2) * 0.36
    box(fig, x0, y0, 0.45, 0.32, TINT); fig.text(x0 + 0.018, y0 + 0.29, t, fontsize=15, fontweight="bold", color=c, va="top")
    fig.text(x0 + 0.018, y0 + 0.235, "\n".join("• " + PLAIN[f] for f in fs), fontsize=13, color=INK, va="top", linespacing=1.5)
    fig.text(x0 + 0.018, y0 + 0.235 - 0.05 * len(fs) - 0.005, textwrap.fill(why, 60), fontsize=11.5, color=INK2, va="top", linespacing=1.4)
foot(fig, f"{D['n_sample']:,} sample su; a band is used when ≥ 4 stations are above 10 dB and at most 1/3 are below. src/source/source_features.py. " + SRCS)
save(fig, "16_features.png")

# 17: path test
fig = new()
head(fig, "Test 1: a source number should not follow distance or loudness", "Largest correlation of each feature with distance, number of stations, signal-to-noise, location error and year (sample su)", eb="SOURCE FEATURES · STEP 2")
a = fig.add_axes([0.3, 0.13, 0.42, 0.66]); P = D["path"]
mx = {f: max(abs(v) for v in P[f].values() if v is not None) for f in P}; ks = sorted(mx, key=mx.get)
which = {f: max(P[f], key=lambda c: abs(P[f][c]) if P[f][c] is not None else 0) for f in P}
cols = [GOOD if mx[f] < 0.2 else (AMB if mx[f] <= 0.3 else BAD) for f in ks]
a.barh(range(len(ks)), [mx[f] for f in ks], 0.62, color=cols)
for i, f in enumerate(ks): a.text(mx[f] + 0.008, i, f"{mx[f]:.2f} ({which[f].replace('snr3', 'SNR').replace('mean_R', 'distance').replace('loc_spread_km', 'location error')})", va="center", fontsize=11, color=INK2)
a.set_yticks(range(len(ks)), [PLAIN[f] for f in ks]); a.axvline(0.2, color=INK, lw=1, ls="--"); a.set_xlim(0, 0.6); a.set_xlabel("largest |Spearman ρ|")
a.grid(axis="x", color=GRID); a.set_axisbelow(True)
card(fig, 0.78, 0.25, 0.19, 0.5, "Reading", "Green < 0.2: pass. Amber up to 0.3: borderline, kept. Red: the 4–8 → 8–16 Hz slope follows signal-to-noise (the top band drowns in noise for weak events); dropped.", 20)
foot(fig, "Spearman ρ with mean and nearest station distance, number of stations, event SNR, location spread and year. src/source/source_features.py → source_tests.json. " + SRCS)
save(fig, "17_path.png")

# 18: rockfall vs avalanche, honest
fig = new()
H = D["honest"]["pairs"][RA]; ep = H["episodes"]
head(fig, "Test 2: rockfall vs snow avalanche, done honestly", f"Only {ep['rockfall']} rockfall and {ep['snow avalanche']} avalanche episodes. Counting episodes, not events, and correcting for 11 tries, no single feature is sure; together they do better",
     eb="SOURCE FEATURES · STEP 3")
a = fig.add_axes([0.3, 0.2, 0.4, 0.59]); fe = H["features"]
ks = sorted(fe, key=lambda f: sep(fe[f]["auc"]))
for i, f in enumerate(ks):
    v = fe[f]; s = sep(v["auc"]); lo, hi = (v["ci"] if v["auc"] >= 0.5 else [1 - v["ci"][1], 1 - v["ci"][0]])
    a.plot([lo, hi], [i, i], color=GRAY, lw=3, solid_capstyle="round"); a.plot(s, i, "o", color=GOOD if v["p_holm"] < 0.05 else (AMB if v["p"] < 0.05 else INK2), ms=10)
a.set_yticks(range(len(ks)), [PLAIN[f] for f in ks]); a.axvline(0.5, color=INK, lw=1); a.set_xlim(0.3, 1.0); a.set_xlabel("separation (AUC, 0.5 = coin toss) with 95% range over episodes")
a.grid(axis="x", color=GRID); a.set_axisbelow(True)
a.plot([], [], "o", color=AMB, ms=9, label="p < 0.05 alone, not after correction"); a.plot([], [], "o", color=INK2, ms=9, label="no clear signal")
fig.legend(frameon=False, fontsize=11, loc="lower left", bbox_to_anchor=(0.725, 0.13))
cb = H["combined"]
card(fig, 0.74, 0.3, 0.23, 0.49, "All together", f"Logistic regression, one episode held out at a time: AUC {cb['all_ok']['auc']:.2f} with 9 features, {cb['path_pass']['auc']:.2f} with the 3 that pass test 1. "
     f"Shuffling labels between episodes gives ≥ {cb['all_ok']['auc']:.2f} only {cb['all_ok']['p'] * 100:.1f}% of the time.", 24)
bf = min(fe, key=lambda f: fe[f]["p"]); SEA = D["honest"]["season_auc_summer_vs_winter"]; sea = f"{min(SEA.values()):.2f}–{max(SEA.values()):.2f}"
foot(fig, f"AUC per feature; CI from resampling episodes; p from 5,000 episode-label shuffles, Holm-corrected over the {len(fe)} features (best {PLAIN[bf].lower()} p {fe[bf]['p']:.3f} → {fe[bf]['p_holm']:.2f}). "
     f"Episode = same class within 14 days; references include the re-aligned NPS events. Season check on sample su (summer vs winter): AUC {sea} for every feature, so the season alone does not make these differences. "
     "src/source/source_tests.py. " + SRCS)
save(fig, "18_honest.png")

# 19: three questions, one picture
fig = new()
head(fig, "How well can the source numbers tell types apart?", "Out-of-sample AUC (one episode held out at a time); grey tick = what shuffled labels reach 95% of the time", eb="SOURCE FEATURES · STEP 3")
a = fig.add_axes([0.08, 0.16, 0.56, 0.6]); pairs = list(D["honest"]["pairs"]); w = 0.36
for j, (s, c, lab) in enumerate([("path_pass", GOOD, "3 features that pass test 1"), ("all_ok", BLUE, "9 features (all but the noisy one)")]):
    v = [D["honest"]["pairs"][p]["combined"][s] for p in pairs]; xx = np.arange(3) + (j - 0.5) * w
    a.bar(xx, [x["auc"] for x in v], w * 0.9, color=c, label=lab)
    for xi, x in zip(xx, v): a.plot([xi - w * 0.4, xi + w * 0.4], [x["null_95"]] * 2, color=INK2, lw=2.5); a.text(xi, x["auc"] + 0.01, f"{x['auc']:.2f}", ha="center", fontsize=12, color=INK)
a.set_xticks(range(3), ["rockfall vs\nsnow avalanche", "mass movement\nvs icequake", "mass movement\nvs summit LF"]); a.set_ylim(0.5, 1.0); a.set_ylabel("AUC")
a.legend(frameon=False, fontsize=11, loc="upper left"); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
mm = D["honest"]["pairs"]["mass movement vs icequake"]["features"]
ok = lambda f: "survives" if mm[f]["p_holm"] < 0.05 else "does not survive"
card(fig, 0.68, 0.22, 0.29, 0.54, "Best single numbers", f"Mass movement vs icequake: rise time {sep(mm['rise_near']['auc']):.2f} ({ok('rise_near')} correction), impacts {sep(mm['impacts_near']['auc']):.2f} ({ok('impacts_near')}). "
     "Falls and flows build up slowly and hit several times; icequakes and summit LF start at once. Rockfall vs avalanche is the hard one.", 28)
foot(fig, "Rainier references: ESEC, flow log, NPS geologic-event database (re-aligned), REDPy icequakes, PNSN summit LF; mass movement = rockfall, snow avalanche, ice fall, debris flow. "
     "src/source/source_tests.py → source_tests_honest.json. " + SRCS)
save(fig, "19_three.png")

# 20: a count makes a step
fig = new()
C = D["cluster"]; s9 = C["all_ok"]["k"]["2"]["profile"]
head(fig, "First clustering: the number of impacts made a false split", "One cluster was exactly 'two or more impacts' at every k (9,693 events, identical in every refit): a small whole number becomes a step, as the pulse count did before",
     eb="SOURCE FEATURES · CLUSTERING")
a = fig.add_axes([0.08, 0.17, 0.5, 0.58]); sw = C["all_ok"]["sweep"]; sw2 = C["all_ok_noimp"]["sweep"]
a.plot([r["k"] for r in sw], [r["ari"] for r in sw], "-o", color=BAD, lw=2.5, label="with the impacts count")
a.plot([r["k"] for r in sw2], [r["ari"] for r in sw2], "-o", color=BLUE, lw=2.5, label="without it")
a.set_xlabel("number of clusters k"); a.set_ylabel("stability (refit agreement, ARI)"); a.set_ylim(0.4, 1.02); a.legend(frameon=False, fontsize=11, loc="lower left")
a.grid(axis="y", color=GRID); a.set_axisbelow(True)
card(fig, 0.64, 0.22, 0.32, 0.53, "So", "The impacts count stays a feature for tests and for describing clusters, but is left out of the clustering. Without it the clusters are still stable up to k = 6 "
     "and do not follow distance, loudness or year (η² ≤ 0.05).", 32)
foot(fig, "KMeans on quantile-normalised features, k = 2..8; stability = mean adjusted Rand index of 10 refits on 80% subsamples. src/source/source_cluster.py (--no-impacts). " + SRCS)
save(fig, "20_impacts.png")

# 21: the clusters vs the references
fig = new()
K = C["all_ok_noimp"]["k"]["4"]; pr = K["profile"]; rf = K["refs"]
order = sorted(pr, key=lambda c: -pr[c]["rise_near"])
names = {}
for c in order:
    p = pr[c]
    names[c] = (f"slow build-up, long" if p["rise_near"] >= 7 else ("short source, grows with distance" if p["dur0_24"] < 6 else ("long, peaks out of order" if p["pk_scatter_24"] >= 2.5 else "medium, tidy")))
mmc = order[0]
MMS = [rf[k].get(mmc, 0) for k in ["rockfall", "snow avalanche", "ice fall", "debris flow"]]
head(fig, f"k = 4: one cluster holds the falls and flows", f"{pr[mmc]['n'] / sum(pr[c]['n'] for c in pr) * 100:.0f}% of sample su sit in a slow-build-up, long-lasting cluster that holds {min(MMS) * 100:.0f}–{max(MMS) * 100:.0f}% of every mass-movement reference and few icequakes",
     eb="SOURCE FEATURES · CLUSTERING")
a = fig.add_axes([0.25, 0.24, 0.42, 0.53]); cls = ["rockfall", "snow avalanche", "ice fall", "debris flow", "icequake", "summit LF"]
M = np.array([[rf[k].get(c, 0) for c in order] for k in cls])
a.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]): a.text(j, i, f"{M[i, j] * 100:.0f}%", ha="center", va="center", fontsize=12.5, color="white" if M[i, j] > 0.55 else INK)
a.set_yticks(range(len(cls)), [f"{k} ({D['n_refs'].get(k, '')})" for k in cls]); a.set_xticks(range(len(order)), [textwrap.fill(names[c], 16) + f"\n{int(pr[c]['n']):,} su" for c in order], fontsize=10.5)
a.spines[:].set_visible(False); a.tick_params(length=0)
p = pr[mmc]
card(fig, 0.71, 0.22, 0.26, 0.54, "The mass-movement cluster", f"Rise time {p['rise_near']:.0f} s (others 2–4 s), source duration {p['dur0_24']:.0f} s, duration does not grow with distance. "
     "Rockfall and avalanche land in it alike: clustering does not split them.", 26)
foot(fig, "Shares of each reference class per cluster (row = 100%), fitted model applied to the references; 8 features without the impacts count; stability ARI 0.96, η² of SNR, distance, year, M ≤ 0.04. "
     "src/source/source_cluster.py → source/epoch/cluster. " + SRCS)
save(fig, "21_clusters.png")

# 23: NPS windows re-aligned, then the blind test
fig = new(); N = D["nps"]; B = D["blind"]["rockfall vs snow avalanche"]
nok = sum(e["shift_s"] is not None and abs(e["shift_s"]) >= 30 for e in N["events"]); dr = [e["cls"] for e in N["events"] if not e["clear"]]
head(fig, "NPS events: fix the windows, then test blind", f"{nok} of {len(N['events'])} NPS windows were off by 30 s or more; {len(dr)} events have no clear onset ({dr.count('debris flow')} debris flows, {dr.count('ice fall')} ice falls). "
     "Re-aligned, a model trained without them ranks both rockfalls above every avalanche", eb="SOURCE FEATURES · BLIND TEST")
for j, (eid, ttl) in enumerate([("mora42a", "Avalanche 42a: shaking began before the window"), ("mora169", "Avalanche 169: shaking over before the window")]):
    st = N["stacks"][eid]; a = fig.add_axes([0.07, 0.5 - j * 0.31, 0.5, 0.22]); y = np.array(st["y"]); t = (np.arange(len(y)) * st["dt"] - st["rep"]) / 60
    a.plot(t, y, color=INK2, lw=1.4); a.set_yscale("log"); a.set_ylim(0.8, max(60, y.max() * 1.3)); a.set_xlim(t[0], t[-1])
    for x, c, lab in [(st["old"], BAD, "old window start"), (st["new"], GOOD, "new start (network onset)")]:
        a.axvline((x - st["rep"]) / 60, color=c, lw=2.2, label=lab)
    a.set_title(ttl, fontsize=13, color=INK, loc="left"); a.set_ylabel("signal / noise", fontsize=11); a.grid(axis="y", color=GRID)
    if j == 0: a.legend(frameon=False, fontsize=10.5, loc="upper right")
a.set_xlabel("minutes from the reported time")
a = fig.add_axes([0.66, 0.19, 0.31, 0.53]); ev = sorted(B["events"], key=lambda e: e["score"])
for i, e in enumerate(ev):
    rf_ = e["cls"] == "rockfall"; a.barh(i, e["score"], color=SRC if rf_ else BLUE, height=0.65)
    a.text(e["score"] + (0.15 if e["score"] >= 0 else -0.15), i, e["id"].replace("mora", "#"), va="center", ha="left" if e["score"] >= 0 else "right", fontsize=11, color=INK2)
a.axvline(0, color=INK, lw=1); a.set_yticks([]); a.set_xlabel("rockfall score (> 0 = called rockfall)"); a.spines["left"].set_visible(False)
from matplotlib.patches import Patch
a.legend(handles=[Patch(color=SRC, label="NPS rockfall"), Patch(color=BLUE, label="NPS avalanche")], frameon=False, fontsize=10.5, loc="lower right")
ncor = sum((e["called"] == e["cls"]) for e in B["events"])
a.set_title(f"Blind: AUC {B['auc']:.2f}, {ncor} of {len(ev)} right at 0", fontsize=13, color=INK, loc="left")
foot(fig, "NPS geologic-event database (morageology.com), timed Rainier events. Signal = median 2–8 Hz envelope / noise over stations within 15 km. Onset = walking back from the stack peak until signal/noise stays under 2 for 5 s; clear = peak ≥ 5 at ≥ 3 stations; "
     "the 12-min windows were re-fetched from that onset. Blind model: logistic regression on the 9 all_ok features trained on ESEC + flow-log events only. "
     "src/source/nps_realign.py, source_blind.py. " + SRCS)
save(fig, "23_nps.png")

# 24: infrasound check
fig = new(); I = D["infra"]; K4 = D["cluster"]["all_ok_noimp"]["k"]["4"]["profile"]
nm4 = lambda c: ("slow build-up, long" if K4[c]["rise_near"] >= 7 else ("short source, grows with distance" if K4[c]["dur0_24"] < 6 else ("long, peaks out of order" if K4[c]["pk_scatter_24"] >= 2.5 else "medium, tidy")))
nf, nc = I["n"]["True"], I["n"]["False"]; sl = I["in_slow_cluster"]
head(fig, "An independent check: events heard in the air", f"Infrasound marks surface sources (rock and ice falls). The {nf} su it fires on land in the slow, long cluster more often than {nc} magnitude-matched su it does not fire on "
     f"({sl['True'] * 100:.0f}% vs {sl['False'] * 100:.0f}%)", eb="SOURCE FEATURES · INFRASOUND CHECK")
a = fig.add_axes([0.07, 0.2, 0.36, 0.52]); mb = list(I["in_slow_by_mbin"]["True"]); xx = np.arange(len(mb)); w = 0.38
a.bar(xx - w / 2, [I["in_slow_by_mbin"]["False"][m] * 100 for m in mb], w * 0.92, color=GRAY, label="infrasound silent")
a.bar(xx + w / 2, [I["in_slow_by_mbin"]["True"][m] * 100 for m in mb], w * 0.92, color=SRC, label="infrasound fires")
a.set_xticks(xx, [m.replace("[", "M ").replace(")", "").replace(", 9.0", "+").replace(", ", " to ") for m in mb], fontsize=11)
a.set_ylabel("% in the slow, long cluster"); a.legend(frameon=False, fontsize=11, loc="upper left"); a.set_ylim(0, 45); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
a.set_title("Higher in every magnitude bin", fontsize=13, color=INK, loc="left")
a = fig.add_axes([0.53, 0.2, 0.2, 0.52]); fs_ = I["fire_share_by_cluster"]; cs = sorted(fs_, key=lambda c: -fs_[c])
a.barh(range(len(cs)), [fs_[c] * 100 for c in cs], color=[SRC if fs_[c] > 0.25 else GRAY for c in cs], height=0.6); a.invert_yaxis()
a.set_yticks(range(len(cs)), [textwrap.fill(nm4(c), 16) for c in cs], fontsize=11); a.set_xlabel("% of the cluster's events that fire")
a.axvline(nf / (nf + nc) * 100, color=INK, lw=1, ls="--"); a.text(nf / (nf + nc) * 100 + 0.5, -0.5, "all", fontsize=10, color=INK2, va="bottom")
a.set_title("Fire share per cluster", fontsize=13, color=INK, loc="left")
card(fig, 0.77, 0.2, 0.2, 0.52, "Weak, right way", f"The falls-and-flows model trained on the references scores firing events higher: AUC {I['classifier_auc']:.2f} (rise time alone {I['feature_auc']['rise_near']:.2f}). "
     "The rule itself misses 7 of 18 falls and fires on 4% of quakes, so even a perfect model would reach only ~0.78.", 21)
foot(fig, "Infrasound arrival rule (C79) on located su within 10 km of the summit since Jul 2020 (data/subtype/catalog_infra.csv); controls: 3 non-firing su per firing one from the same magnitude bin. "
     "Same features and k = 4 clustering as the references (refit agreement 1.00). src/source/infra_check.py → source/epoch/infra. " + SRCS)
save(fig, "24_infra.png")

# 22: summary
fig = new()
head(fig, "Where the source features stand", "What is solid, what is promising, what comes next", eb="SOURCE FEATURES · SUMMARY")
HP = D["honest"]["pairs"]; ra = HP[RA]; epr = ra["episodes"]
items = [("Solid", GOOD, f"Cleaning with full response and site terms per sensor period. Falls and flows vs icequakes / summit LF: AUC {HP['mass movement vs summit LF']['combined']['all_ok']['auc']:.2f}–{HP['mass movement vs icequake']['combined']['all_ok']['auc']:.2f} out of sample. "
          "A stable cluster of slow, long events that holds most mass-movement references, and more infrasound-heard su."),
         ("Promising", AMB, f"Rockfall vs avalanche: AUC {ra['combined']['all_ok']['auc']:.2f} out of sample ({epr['rockfall']} + {epr['snow avalanche']} episodes), and blind on NPS events both rockfalls rank above every avalanche. "
          "Still no single feature is sure, and clustering does not split them."),
         ("Next", BLUE, "More labelled episodes, above all rockfalls. Moving-source speed from sliding-window locations. Use the mass-movement cluster as a catalogue flag, with the reference shares as its accuracy.")]
for k, (t1, col, body) in enumerate(items):
    x0 = 0.04 + k * 0.315; box(fig, x0, 0.2, 0.29, 0.58, TINT)
    fig.text(x0 + 0.018, 0.74, t1, fontsize=19, fontweight="bold", color=col, va="top"); fig.text(x0 + 0.018, 0.65, textwrap.fill(body, 30), fontsize=14.5, color=INK2, va="top", linespacing=1.55)
foot(fig, "Code: src/source/path_site.py (PS_RESP, PS_EPOCH), source_features.py, source_tests.py, source_cluster.py, nps_realign.py, source_blind.py, infra_check.py. Outputs /data/wsd01/ak287/source/epoch.")
save(fig, "22_summary.png")
