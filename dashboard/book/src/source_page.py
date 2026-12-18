"""Book page for chapter 16 (source features), step 1: removing the path and the site. Embeds the slide figures of
dashboard/book/figures/ch16_source (made by source_figs.py) as JPEG and writes src/source.html. Same page layout as
explosions_page.py (copied here so the other chapters are not rebuilt).

    ~/miniconda3/envs/surface/bin/python dashboard/book/src/source_figs.py
    ~/miniconda3/envs/surface/bin/python dashboard/book/src/source_page.py
"""
import os, io, json, base64
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = "ch16_source"
D = json.load(open(os.path.join(HERE, "..", "..", "cluster_explainer", "data", "pathsite.json")))
fit = D["fit2"]; chk = D["check"]
ver = D["versions"]; cw = {(r["band"], r["win"]): r for r in D["coda"]["test"]}; eqd = D["eq"]; g = D["gain"]; nr = D["near"]
coda20 = ", ".join(f"{100 * cw[(b, '20-40')]['drop']:.0f}%" for b in ["1-2", "2-4", "4-8", "8-16"])
FIGS = [
    ("01_idea.png", "What a station hears = source × road × room",
     "A station reading mixes the source with the road (geometric spreading and attenuation, stronger at high pitch) and the room "
     "(site amplification). Model per band (1–2, 2–4, 4–8, 8–16 Hz): log10 A = source + site − N log10 R − K R; the source term is what we keep."),
    ("02_distance.png", "Why the first fit failed (1): each station sees one distance",
     "Most su sit near the summit, so each station sees a narrow distance range (RCS 1–8 km, LON 10–15 km). Site and distance terms then trade off: "
     "the first joint fit gave negative attenuation at 1–2 and 8–16 Hz, which is impossible."),
    ("03_weak.png", "Why the first fit failed (2): weak far readings were dropped",
     "At 8–16 Hz, 40–50% of station readings beyond 6 km are under 10 dB. Dropping them leaves only loud events far away, so the decay looks flat. "
     f"The fix keeps them as upper limits (censored fit; {fit['8-16']['n_cens']:,} such readings at 8–16 Hz)."),
    ("04_coda.png", "First fix tried: the room from earthquake echoes (coda)",
     f"Site terms from the coda ({D['coda']['win'][0]}–{D['coda']['win'][1]} s after the first peak) of {min(D['coda']['n_eq'].values())}–{max(D['coda']['n_eq'].values())} local "
     "earthquakes per band. In theory late scattered energy is the same everywhere, so station differences there are the ground only. Tested next."),
    ("05_coda_test.png", "The echoes still fade with distance, at every lapse time",
     f"Coda drop per doubling of distance at 20–40 s: {coda20} (1–2 to 8–16 Hz, all above 0). "
     "Later windows (40–140 s) do not reach 0 and keep only ~20–40 earthquakes; 8–16 Hz is in the noise after 80 s. A volcano scatters strongly, so the energy "
     "has not evened out while the coda is above the noise: coda site terms still carry distance and are not used."),
    ("06_eq_site.png", "Better: earthquakes happen all around the mountain",
     f"Each station records earthquakes over 3–15× its distance range for su, so ground and distance separate. {min(eqd['n_eq'].values())}–{max(eqd['n_eq'].values())} ComCat "
     f"earthquakes (hypocentral distance, epicentre within 40 km): site terms agree between two halves (r {min(eqd['split_half'].values()):.2f}–{max(eqd['split_half'].values()):.2f}), "
     "do not depend on the spreading assumed, and leave held-out earthquakes flat with distance (±0.07). These are the site terms used now."),
    ("07_gain_bug.png", "A bug found at PANH: the sensor change was removed twice",
     f"The station × quarter gain terms of the trend work were fitted on counts: at PANH they step {g['term_step']} at the Sep 2018 sensor swap (Guralp CMG-6T to Trillium "
     f"Compact Posthole), the size of its sensitivity change ({g['sensitivity_step']}). Our amplitudes are already m/s with each epoch's sensitivity, so they are no longer applied. "
     "Without them PANH has no step (su or earthquakes), the old RCS/STAR metadata problems do not appear (125 of 131 station-years within ±0.3), and the su spread drops in every band."),
    ("08_test.png", "The test: after cleaning, distance stops mattering",
     "Model fitted on half the events, tested on the other half where every station is above 10 dB (no censoring). "
     + "; ".join(f"{b} Hz worst bin {max(abs(p['med']) for p in chk[b]['after']):.2f}" for b in ['1-2', '2-4', '4-8', '8-16']) + "."),
    ("09_card.png", "Report card: 1–2, 2–4 and 4–8 Hz pass",
     "Pass = attenuation positive, held-out leftover within ±0.1 at every distance, leftover spread below raw. Versions compared on held-out su (spread 1–2/2–4/4–8/8–16 Hz): "
     + "; ".join(f"{k}: " + "/".join(f"{v[b]['std']:.3f}" for b in ['1-2', '2-4', '4-8', '8-16']) for k, v in ver.items()) + "."),
    ("10_near.png", "Close sources are fine; weak events are the caveat",
     f"On complete events the 0–4 km bins are within ±0.1. Using 3-D distance (source height from the DEM, median {nr['src_elev_med']} km, {nr['dz_med']} km above the station) "
     f"changes nothing, and location quality (spread median {nr['spread_med']} km) moves the near bins by ~0.05. In events where many stations were under 10 dB, "
     "the stations that heard it look 0.2–0.35 too loud (selection), so source features in step 2 use events with at most 1/3 of stations too weak."),
    ("11_leftover.png", "What is left per station",
     "Held-out leftover per station at 4–8 Hz: PANH −0.22, PARA −0.15, RCS +0.12, the rest within ±0.13. At 2–4 Hz PANH is at 0. PARA (Paradise precip tower, "
     "posthole at 1 m) is a little quieter in winter. No direction (radiation) signal at PANH: the station-side vs far-side difference was distance."),
    ("12_q.png", "Cleaning works, but Q is not a result",
     "Spreading 0.5 and 1.0 clean the data equally well (same leftover spread) but give very different Q, so the model is used only as a correction; Q is not quoted."),
    ("13_summary.png", "What we can use",
     f"A path- and site-corrected source level per band for {D['n_spectra']:,} su (source_spectra.parquet), reliable at 1–8 Hz for events with most stations above the noise. "
     "Step 2 measures source features from it."),
]
TILES = [('<span style="color:#1baf7a">1–8 Hz</span>', "flat with distance after cleaning, on held-out events"),
         (f'{min(eqd["n_eq"].values())}–{max(eqd["n_eq"].values())}', "earthquakes give the station site terms (coda echoes did not)"),
         ('<span style="color:#d03b3b">2×</span>', "sensor change at PANH removed twice by old gain terms: fixed")]


def img(f):
    im = Image.open(os.path.join(HERE, "..", "figures", FOLDER, f)).convert("RGB").resize((1280, 720), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=76, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


STYLE = open(os.path.join(HERE, "explosions_page.py")).read().split('STYLE = """', 1)[1].split('"""', 1)[0]
fs = "\n".join(f'<figure><img src="{img(f)}" alt="{t}"><figcaption><b>{i + 1} · {t}.</b> {c} <span class="path">dashboard/book/figures/{FOLDER}/{f}</span></figcaption></figure>'
               for i, (f, t, c) in enumerate(FIGS))
ts = "\n".join(f'<div class="tile"><div class="v">{v}</div><div class="k">{k}</div></div>' for v, k in TILES)
html = (f'<title>Source Features</title>\n<style>{STYLE}</style>\n<div class="wrap">\n<header><div class="eyebrow">Chapter 16 · Source features</div>\n'
        f'<h1>Cleaning the sound: removing the road and the room</h1>\n<p class="lede">To cluster surface events by what happened at the source, the distance (road) '
        f'and the ground under each station (room) have to come out first. Step 1 builds that correction and tests it on held-out events.</p></header>\n'
        f'<section class="tiles" aria-label="Key numbers">{ts}</section>\n{fs}\n'
        f'<footer>Code: src/source/path_site.py (steps amps, coda, fit2) → /data/wsd01/ak287/source. Figures: dashboard/book/src/source_figs.py from '
        f'dashboard/cluster_explainer/data/pathsite.json (build_pathsite.py). PowerPoint: dashboard/slides/path_site/path_site_step1.pptx. '
        f'Interactive version: the clustering explainer dashboard, section "Cleaning the sound".</footer>\n</div>\n')
open(os.path.join(HERE, "source.html"), "w").write(html)
print("wrote source.html", round(len(html) / 1e6, 2), "MB")
