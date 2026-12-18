"""Book page for chapter 16 (source features), step 5: are the source clusters different sources? Literature review of
unsupervised clustering (18 studies) and of mass-movement / glacier / network studies (14), four checks
(src/source/cluster_validity.py) as slides 25-30 (source3_figs.py), and the ranked next ideas. Writes src/source3.html.

    ~/miniconda3/envs/surface/bin/python dashboard/book/src/source3_figs.py
    ~/miniconda3/envs/surface/bin/python dashboard/book/src/source3_page.py
"""
import os, json, html as H
from source_page import img, STYLE, FOLDER                     # noqa: E402
from lit_clustering import LIT, LIT2

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "..", "..", "cluster_explainer", "data", "source2.json")))
V = D["validity"]; di = V["discrete"]["all"]; sy = V["synth"]; ex = V["external"]; co = V["controls"]
oe, nf = co["subsets"]["odd_even"], co["subsets"]["near_far"]
spec = [f for f in oe["rho"] if f.startswith("src_")]; shape = [f for f in oe["rho"] if not f.startswith("src_")]
rs = lambda r, fs: f"{min(r[f] for f in fs):.2f}–{max(r[f] for f in fs):.2f}"
FIGS = [
    ("25_lit.png", "How 18 clustering studies checked their clusters",
     "Most studies named their clusters by time patterns (daily or seasonal cycles) or by other sensors; a few compared with labels. Only Johnson 2020 and Jenkins 2021 tested against 'no structure', "
     "and only Unglert 2016 used synthetic truth. None had to split two similar source types with ~20 labelled episodes. Four checks were taken from them."),
    ("26_discrete.png", "Check 1: is there a natural number of groups?",
     f"Against one Gaussian cloud with the same correlations, synthetic two-type data jump at k = {sy['two_types']['metrics']['k_gap']} in the gap statistic; the su do not jump at any k. "
     f"Their extra structure grows smoothly with k (gap 0.01 at k = 3 to 0.04 at k = 7), more than our synthetic continuum, so the cloud is lopsided but not split into a few groups. "
     f"Silhouette at k = 4: {di['sil_k4']:.2f} for the su, {di['sil_k4_null']:.2f} for the cloud. "
     f"A mixture model is sure (> 0.9) of {100 * di['cert']['share_gt_090']:.0f}% of su vs {100 * di['cert_null']['share_gt_090']:.0f}% in the cloud: the su cloud is lopsided, but not split. "
     "BIC and HDBSCAN could not tell (BIC wants 7–8 components even for the synthetic continuum; HDBSCAN calls everything noise in both)."),
    ("27_synth.png", "Check 2: synthetic events with known truth",
     f"Impact trains, smooth flows and mixes were sent through real station geometry, site terms, path model and noise. With two true types the clustering recovers them "
     f"(source duration and rise time follow the type, |ρ| {abs(sy['two_types']['rho_alpha']['dur0_24']):.2f} and {abs(sy['two_types']['rho_alpha']['rise_near']):.2f}). "
     f"With a continuum, k = 4 clusters still repeat on refits (agreement {sy['continuum']['metrics']['ari_k4']:.2f}): our 0.96 says the clusters are reproducible, not that they are separate. "
     "The synthetic events are cleaner than real ones, so real gaps would be harder to see."),
    ("28_external.png", "Check 3: do other sensors and the weather see the clusters?",
     f"Infrasound: the slow and the medium clusters are heard {100 * max(v['share'] for v in ex['infra'].values()):.0f}% of the time, the icequake-like one {100 * min(v['share'] for v in ex['infra'].values()):.0f}% "
     f"(all four differ from the {100 * ex['infra_base']:.0f}% average, binomial p < 0.03). Shares by month change by a few points (the short-source cluster is more common in winter). "
     "Weather in the 24 h before barely differs between clusters within a month (AUC 0.48–0.52)."),
    ("29_controls.png", "Check 4: controls",
     f"Pre-event noise predicts the cluster no better than chance (balanced accuracy {co['noise']['from_noise']:.2f}; 0.25 = chance), SNR and distance slightly ({co['noise']['from_path']:.2f}). "
     f"With half the stations, the spectral slopes repeat (Spearman ρ {rs(oe['rho'], spec)} between odd and even stations) but the multi-station shape features do not (ρ {rs(oe['rho'], shape)}), "
     f"so the same event lands in the same cluster only {100 * oe['agree']:.0f}% of the time (near vs far half {100 * nf['agree']:.0f}%). Other methods draw other borders (ARI 0.24–0.40; 0.85 for complete cases), "
     "but in each the slow cluster holds more falls and flows than icequakes and summit LF."),
    ("30_summary.png", "So, are the clusters different sources?",
     "One direction is real: from impulsive and short to slow-building and long, with mass movements at one end, icequakes and summit LF at the other, infrasound agreeing, and every method keeping the order. "
     "The four boxes are not separate source types. Next: a continuous falls-and-flows score with uncertainty, steadier multi-station features, and labels."),
]
TILES = [("no jump", "in the gap statistic at any k (two true types jump at k = 2)"),
         (f"{100 * oe['agree']:.0f}%", "same cluster from odd vs even stations"),
         (f"{co['noise']['from_noise']:.2f}", "predicting the cluster from noise (0.25 = chance)")]
IDEAS = [
    ("Make the multi-station shape features steadier", "Our controls", "Duration, peak timing and station leftover do not repeat from half the stations. Fit them on the whole envelope "
     "(e.g. a cross-station envelope model) and with all stations, and measure split-half reliability before clustering again."),
    ("Source efficiency: corrected energy vs source duration", "Allstadt 2018 (Hibert 2011, Kean 2015)", "Falls are seismically efficient and compact, snow avalanches less, flows least. "
     "The residual of path-corrected source energy against source duration is one number we do not have yet; cheap."),
    ("Repeating-family membership", "Allstadt & Malone 2014, Thelen 2013", "Run their family recipe (1–10 Hz, CC 0.7 within a day) on RCS, RCM, STAR; add family size and repeats within ±1 day per su. "
     "A physical axis for icequakes that envelope features cannot give."),
    ("Snow-loading trigger test per cluster", "Allstadt & Malone 2014", "Daily counts against snowfall at 0–7 day lags, Nov–Apr, seasonal cycle removed, storms shifted within season as the null. "
     "Icequakes should lag snowfall by 1–2 days; avalanches should follow at once."),
    ("Graded infrasound measures", "Moran 2008, Allstadt 2018", "Acoustic/seismic energy ratio, impulsiveness, lag between infrasound and seismic peaks for 2020+ su; "
     "check first whether our arrival rule missed the ESEC snow avalanches that ESEC lists as heard (2023-12-10 Emmons, 2024-02-10 Nisqually)."),
    ("Check label purity", "ESEC, Allstadt 2018", "Several ESEC 'snow avalanches' were detected 17–78 km away, beyond what snow alone usually gives; they may carry ice or rock. "
     "Mixed labels would blur rockfall vs avalanche."),
    ("Physics checks with ESEC geometry", "ESEC v4.0", "Apparent speed = runout / source duration; energy vs mass × drop height; peak-time order vs crown→toe direction. A consistency check on ~12 events, not training."),
    ("Sequence context", "Norris 1994, Allstadt 2018", "Rockfalls come in sequences: number of su at the same place within ±6 h and ±3 days, and the gaps between them."),
    ("Within-event spectral change", "Allstadt 2018", "Path-corrected spectral centroid of the first ~20% of the event vs the rest (impulsive onset vs gradual build-up)."),
    ("Is the 2010 Winthrop swarm in the catalogue?", "Thelen 2013", "Count catalogue su near 46.86° N, 121.77° W, 20 May – 10 Jun 2010, vs background: tells how many glacier swarm events the catalogue holds."),
]
SKIP = ["DEC / autoencoder clustering: makes a cloud look discrete by construction, and learned embeddings already collapsed here (Mousavi 2019, Snover 2021, Zali 2024).",
        "Array covariance and beamforming: no phase coherence between our stations at 5–20 km (Shi 2021, Soubestre 2018, Chamarczuk 2020).",
        "SOM: the answer changes with the map size (Unglert 2016).",
        "Choosing seeds, k or features by the labels (Duque 2020): accuracy then looks good by construction.",
        "Absolute frequency thresholds from other volcanoes, or 'impulsive = earthquake' (Allstadt 2018, Moran 2008).",
        "Force inversion for typing: only the few largest su are big enough (Kanamori & Given 1982, Allstadt 2013).",
        "Debris-flow and outburst-flood methods: out of scope (short-period discrete su only)."]

fs = "\n".join(f'<figure><img src="{img(f)}" alt="{t}"><figcaption><b>{i + 1} · {t}.</b> {c} <span class="path">dashboard/book/figures/{FOLDER}/{f}</span></figcaption></figure>'
               for i, (f, t, c) in enumerate(FIGS))
ts = "\n".join(f'<div class="tile"><div class="v">{v}</div><div class="k">{k}</div></div>' for v, k in TILES)
VC = {"use": "Use", "maybe": "Partly", "skip": "Skip", "out": "Out of scope"}
row1 = "".join(f"<tr><td>{H.escape(g)}</td><td><b>{H.escape(s)}</b><div class='cit'>{H.escape(c)}</div></td><td>{H.escape(d)}</td><td>{H.escape(m)}; k: {H.escape(k)}</td>"
               f"<td>{H.escape(v)}</td><td>{H.escape(t)}</td><td class='v-{vd}'>{VC[vd]}</td></tr>" for g, s, c, d, m, k, v, t, vd, _ in LIT)
row2 = "".join(f"<tr><td>{H.escape(g)}</td><td><b>{H.escape(s)}</b><div class='cit'>{H.escape(c)}</div></td><td>{H.escape(w)}</td><td class='v-{vd}'>{VC[vd]}</td></tr>" for g, s, c, w, vd in LIT2)
ideas = "".join(f"<li><b>{H.escape(t)}</b> <span class='src'>({H.escape(s)})</span><br>{H.escape(b)}</li>" for t, s, b in IDEAS)
skip = "".join(f"<li>{H.escape(x)}</li>" for x in SKIP)
EXTRA = """
.tbl{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;font-size:13.5px;min-width:900px}th,td{text-align:left;vertical-align:top;padding:8px 10px;border-bottom:1px solid var(--line)}
th{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}.cit{font-size:12px;color:var(--muted);margin-top:2px}
.v-use{color:#1baf7a;font-weight:600}.v-maybe{color:#c88a00;font-weight:600}.v-skip,.v-out{color:var(--muted)}
h2{font-size:22px;margin:10px 0 0;text-wrap:balance}section p{color:var(--ink2);max-width:75ch;margin:6px 0}
ol.ideas,ul.skip{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 18px 14px 36px;margin:0;display:grid;gap:10px;color:var(--ink2)}
ol.ideas b,ul.skip b{color:var(--ink)}.src{color:var(--muted);font-size:13px}
"""
html = (f'<title>Source Clusters Check</title>\n<style>{STYLE}{EXTRA}</style>\n<div class="wrap">\n<header><div class="eyebrow">Chapter 16 · Source features</div>\n'
        f'<h1>Are the source clusters different sources?</h1>\n<p class="lede">What 32 studies did, four checks taken from them, and what they say about our four su source clusters: '
        f'one real direction from impulsive to slow-building, but no separate boxes.</p></header>\n'
        f'<section class="tiles" aria-label="Key numbers">{ts}</section>\n{fs}\n'
        f'<section><h2>What to try next (short-period su)</h2><p>Ranked by expected value for telling short-period su apart; each from a reviewed study or from the checks above.</p>'
        f'<ol class="ideas">{ideas}</ol></section>\n'
        f'<section><h2>What not to try</h2><ul class="skip">{skip}</ul></section>\n'
        f'<section><h2>Literature 1: unsupervised clustering of seismic signals (18)</h2><p>Read 30 Nov 2026 from full texts where open; paywalled ones from abstracts, theses or author copies.</p>'
        f'<div class="tbl"><table><thead><tr><th>Group</th><th>Study</th><th>Data</th><th>Method</th><th>How clusters were checked</th><th>What we take</th><th>Verdict</th></tr></thead><tbody>{row1}</tbody></table></div></section>\n'
        f'<section><h2>Literature 2: mass movements, glaciers and the Rainier network (14)</h2><p>Debris-flow and outburst-flood papers are listed but out of scope.</p>'
        f'<div class="tbl"><table><thead><tr><th>Group</th><th>Study</th><th>What it gives us</th><th>Verdict</th></tr></thead><tbody>{row2}</tbody></table></div></section>\n'
        f'<footer>Code: src/source/cluster_validity.py (discrete, synth, external, controls) → /data/wsd01/ak287/source/epoch/validity. Figures: dashboard/book/src/source3_figs.py from '
        f'dashboard/cluster_explainer/data/source2.json; literature lists dashboard/book/src/lit_clustering.py.</footer>\n</div>\n')
open(os.path.join(HERE, "source3.html"), "w").write(html)
print("wrote source3.html", round(len(html) / 1e6, 2), "MB")
