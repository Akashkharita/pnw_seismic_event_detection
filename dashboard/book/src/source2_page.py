"""Book page for chapter 16 (source features), steps 1b-4: full instrument response, site terms per sensor epoch, the
source features, their honest tests, the source-feature clustering, the NPS blind test and the infrasound check. Embeds the
slide figures 14-24 of
dashboard/book/figures/ch16_source (source2_figs.py) as JPEG and writes src/source2.html (layout of source_page.py).

    ~/miniconda3/envs/surface/bin/python dashboard/book/src/source2_figs.py
    ~/miniconda3/envs/surface/bin/python dashboard/book/src/source2_page.py
"""
import os, json
from source_page import img, STYLE, FOLDER                     # noqa: E402  (source_page also rewrites source.html)

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "..", "..", "cluster_explainer", "data", "source2.json")))
H = D["honest"]["pairs"]; RA = "rockfall vs snow avalanche"; cb = H[RA]["combined"]
K = D["cluster"]["all_ok_noimp"]["k"]["4"]; mmc = max(K["profile"], key=lambda c: K["profile"][c]["rise_near"]); nmm = int(K["profile"][mmc]["n"])
ntot = int(sum(p["n"] for p in K["profile"].values()))
ep = H[RA]["episodes"]; fe = H[RA]["features"]; bf = min(fe, key=lambda f: fe[f]["p"]); SEA = D["honest"]["season_auc_summer_vs_winter"]
MMS = [K["refs"][k].get(mmc, 0) for k in ["rockfall", "snow avalanche", "ice fall", "debris flow"]]; OTH = [K["refs"][k].get(mmc, 0) for k in ["icequake", "summit LF"]]
B = D["blind"]["rockfall vs snow avalanche"]; BM = D["blind"]["mass movement vs icequake"]; I = D["infra"]
ncor = sum(e["called"] == e["cls"] for e in B["events"]); wrong = [e["id"].replace("mora", "") for e in B["events"] if e["called"] != e["cls"]]
mmi, mml = H["mass movement vs icequake"]["combined"]["all_ok"]["auc"], H["mass movement vs summit LF"]["combined"]["all_ok"]["auc"]
FIGS = [
    ("14_response.png", "Some sensors hear high pitch louder than the label says",
     "Dividing by one sensitivity number assumes a flat sensor. STAR's L-22 is ~4× more sensitive above 4 Hz, the L-4C stations 1.3–1.6×, LON at 40 samples/s 1.3× at 8–16 Hz. "
     "Removing the full StationXML response changes the overall fit very little, because each station's site term had absorbed its fixed error; it matters only where a sensor changed."),
    ("15_epochs.png", "One site term per sensor period removes most sensor jumps",
     "Every sensor or digitiser change of the 12 stations was checked. With one site term per station the leftover jumped at FMW 2018 (+0.47), STAR 2014, RER 2022, PANH 2018 and OBSR 2016. "
     "With one per sensor period (the StationXML epoch of the channel actually recorded, merged when under 25 earthquakes) most jumps are gone; STAR 2014 at 1–2 Hz and OBSR 2024 remain. "
     "PANH stays quiet for su at 4–16 Hz in both periods, so that is not the sensor."),
    ("16_features.png", "Step 2: ten numbers about the source",
     "Spectrum slopes of the cleaned source level, source duration and its growth with distance, peak timing across stations, the station-to-station leftover, and the rise time and number of impacts at the nearest station."),
    ("17_path.png", "Test 1: a source number should not follow distance or loudness",
     "Three features pass (< 0.2), six are borderline (≤ 0.26) and are kept, the 4–8 → 8–16 Hz slope follows the signal-to-noise and is dropped."),
    ("18_honest.png", "Test 2: rockfall vs snow avalanche, done honestly",
     f"The earlier AUCs counted events; the references are {ep['rockfall']} rockfall and {ep['snow avalanche']} avalanche episodes (with the re-aligned NPS events). With episode resampling and a Holm correction over {len(fe)} features no single feature is sure "
     f"(best: {bf}, p {fe[bf]['p']:.3f} → {fe[bf]['p_holm']:.2f}). Together, one episode held out at a time: AUC {cb['all_ok']['auc']:.2f} (9 features, p {max(cb['all_ok']['p'], 0.002):.3f} from episode shuffles), "
     f"{cb['path_pass']['auc']:.2f} with the 3 that pass test 1 (without the NPS events: 0.81 and 0.75). Summer vs winter su differ little in every feature (AUC {min(SEA.values()):.2f}–{max(SEA.values()):.2f})."),
    ("19_three.png", "How well can the source numbers tell types apart?",
     f"Falls and flows vs icequakes: AUC {mmi:.2f}; vs summit LF: {mml:.2f} (out of sample, far above shuffled labels). Rise time and number of impacts are the strongest single numbers. Rockfall vs avalanche is the hard pair."),
    ("20_impacts.png", "First clustering: the number of impacts made a false split",
     "With the impacts count, one cluster was exactly 'two or more impacts' at every k. The count is left out of the clustering (kept for tests and descriptions); without it clusters are stable up to k = 6 and do not follow distance, loudness or year."),
    ("21_clusters.png", "k = 4: one cluster holds the falls and flows",
     f"{nmm:,} of {ntot:,} sample su ({100 * nmm / ntot:.0f}%) sit in a slow-build-up, long-lasting cluster that holds {100 * min(MMS):.0f}–{100 * max(MMS):.0f}% of every mass-movement reference class and only {100 * min(OTH):.0f}–{100 * max(OTH):.0f}% of icequakes and summit LF. "
     "Rockfall and avalanche references land there alike: the clustering does not split them."),
    ("23_nps.png", "NPS events: fix the windows, then test blind",
     "The NPS geologic-event database gives dated rockfalls and avalanches, but the first windows started at the largest catalogue event near the reported time. For avalanches 42a and 42c the shaking began 35–60 s earlier, "
     "for 169 it was over before the window. 13 events have no clear onset in the network envelope (11 drawn-out debris flows and ice falls 161 and 191) and are dropped; "
     "the 13 clear ones (2 rockfalls, 5 avalanches, 3 ice falls, 3 debris flows) were re-fetched from their onset. "
     f"A model trained without them ranks both NPS rockfalls above all {B['n']['snow avalanche']} NPS avalanches (AUC {B['auc']:.2f}); at the default threshold {ncor} of {len(B['events'])} are right ({', '.join(wrong)} called rockfall). "
     f"Falls/flows vs icequake transfers less well: {100 * BM['called_mm']:.0f}% of NPS mass movements are called mass movement (debris flow 3/3, rockfall 0/2)."),
    ("24_infra.png", "An independent check: events heard in the air",
     f"The infrasound rule fires on surface sources (11 of 18 rock/ice-fall references, 4% of quakes). Of {I['n']['True']} firing su, {100 * I['in_slow_cluster']['True']:.0f}% land in the slow, long cluster, "
     f"vs {100 * I['in_slow_cluster']['False']:.0f}% of {I['n']['False']} magnitude-matched silent su, higher in every magnitude bin. The reference-trained falls-and-flows model scores firing su higher (AUC {I['classifier_auc']:.2f}). "
     "Weak, but the rule's own misses and false alarms cap it near 0.78."),
    ("22_summary.png", "Where the source features stand",
     f"Solid: cleaning, and falls/flows vs icequakes/summit LF. Promising: rockfall vs avalanche (AUC {cb['all_ok']['auc']:.2f}, {ep['rockfall']} + {ep['snow avalanche']} episodes; blind NPS ranking perfect on 2 + 5 events). "
     "Next: more labelled rockfall episodes, moving-source speed, and the mass-movement cluster as a catalogue flag."),
]
TILES = [(f'<span style="color:#1baf7a">{H["mass movement vs icequake"]["combined"]["all_ok"]["auc"]:.2f}</span>', "falls and flows vs icequakes, out of sample"),
         (f'<span style="color:#d48a00">{cb["all_ok"]["auc"]:.2f}</span>', f"rockfall vs avalanche, out of sample ({ep['rockfall']} + {ep['snow avalanche']} episodes)"),
         (f"{100 * nmm / ntot:.0f}%", "of sample su in the mass-movement cluster")]
fs = "\n".join(f'<figure><img src="{img(f)}" alt="{t}"><figcaption><b>{i + 1} · {t}.</b> {c} <span class="path">dashboard/book/figures/{FOLDER}/{f}</span></figcaption></figure>'
               for i, (f, t, c) in enumerate(FIGS))
ts = "\n".join(f'<div class="tile"><div class="v">{v}</div><div class="k">{k}</div></div>' for v, k in TILES)
html = (f'<title>Source Features 2</title>\n<style>{STYLE}</style>\n<div class="wrap">\n<header><div class="eyebrow">Chapter 16 · Source features</div>\n'
        f'<h1>Source numbers: cleaner sensors, honest tests, first clusters, outside checks</h1>\n<p class="lede">The full instrument response and one site term per sensor period finish the cleaning. '
        f'Ten source numbers are then tested against distance and against labelled events, counting episodes rather than events, and the ones that pass are clustered. '
        f'Two outside checks follow: dated NPS events tested blind, and su heard by the infrasound arrays.</p></header>\n'
        f'<section class="tiles" aria-label="Key numbers">{ts}</section>\n{fs}\n'
        f'<footer>Code: src/source/path_site.py (PS_RESP, PS_EPOCH; eqsite, fit2), source_features.py, source_tests.py, source_cluster.py, nps_realign.py, source_blind.py, infra_check.py → /data/wsd01/ak287/source/epoch. '
        f'Figures: dashboard/book/src/source2_figs.py from dashboard/cluster_explainer/data/source2.json (build_source2.py).</footer>\n</div>\n')
open(os.path.join(HERE, "source2.html"), "w").write(html)
print("wrote source2.html", round(len(html) / 1e6, 2), "MB")
