"""Book pages for chapter 2 (problem with the explosions). Embeds slide figures from dashboard/book/figures/<folder>
as JPEG and writes src/explosions.html (do v1 px behave like blasts?) and src/px_what.html (so what are they?).

    ~/miniconda3/envs/surface/bin/python dashboard/book/src/explosions_page.py
"""
import os, io, base64
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
FIGS1 = [("1_hour.png", "Real blasts keep working hours; v1 explosions do not",
         "97% of PNSN explosions fall between 8 am and 6 pm. v1 px (46%) and the v1 px on the summit (40%) are spread over the day like v1 surface events (41%)."),
        ("2_weekday.png", "Real blasts stop at weekends; v1 explosions do not",
         "99% of PNSN explosions are on Monday to Friday; v1 px are at 71%, exactly the share of 5 days in 7."),
        ("3_map.png", "v1 explosions sit on the volcano; real blasts are far from it",
         "62% of located v1 px are within 5 km of the summit. The nearest PNSN explosion is 13 km away and their median distance is 162 km."),
        ("4_how_many.png", "At most a few percent of v1 explosions can be real blasts",
         "Mixing the blast clock with the surface-event clock, v1 px fit about 6% blasts (2–8% across three clocks): roughly 2,800 to 9,500 of 114,544."),
        ("5_summary.png", "v1 finds real blasts, but most v1 explosions are not blasts",
         "61% of PNSN explosions within 100 km are found and called px, but only ~6% of v1 px behave like blasts. Any v1 px count, map or trend is mostly not about blasts.")]
FIGS2 = [("1_ties.png", "1 in 4 v1 explosions won a px/su tie by alphabetical order",
          "On a vote tie v1 took the alphabetically first class, so px beat su. With a strongest-vote rule 16% of all v1 px, and 31% of the located summit px, become su."),
         ("2_weak_votes.png", "Most v1 explosions rest on two station votes and low confidence",
          "69% of v1 px were called px by only two stations, and only 2% are high-confidence (surface events: 20%)."),
         ("3a_waveform_examples.png", "Summit px look like small surface events at the same stations",
          "Two typical events per group, waveform and spectrogram. Summit px and small summit su (both ~3 km from the station) look alike; blasts, recorded ~36 km away, show a separate P arrival and a longer coda."),
         ("3b_waveform_all.png", "Matched on signal strength, summit px and small su look the same",
          "Every event with signal-to-noise 10–40, noise floor removed: summit px and small su share the envelope and the spectrum (peak 3–4 Hz). Blasts decay more slowly and peak lower (~2.3 Hz), as a source 36 km away should."),
         ("3_waveforms.png", "Summit 'explosions' have the waveform of small surface events",
          "Signal-to-noise 10–40 only, as for the spectra: duration, rise time and frequency index of summit px match small summit su (p ≥ 0.49). Unmatched, the weaker blasts looked higher-frequency because noise fills 10–20 Hz; matched, their frequency index is the same and their spectral peak is lower."),
         ("4_pickers.png", "Pickers find S waves in quakes and blasts, not in summit px",
          "Two PhaseNet pickers see S arrivals as rarely in summit px (11%, 33%) as in summit su (10%, 33%), against 44–74% for nearby earthquakes and 80–94% for blasts."),
         ("5_summary.png", "So what are v1's explosions?",
          "Mostly small surface events and noise: ~6% behave like blasts, a quarter won a tie by the alphabet, 2% are high-confidence, and 62% of the located ones sit on the summit.")]

def img(folder, f):
    im = Image.open(os.path.join(HERE, "..", "figures", folder, f)).convert("RGB").resize((1280, 720), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=76, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()

STYLE = """
:root{--bg:#f4f3ef;--panel:#fff;--ink:#141414;--ink2:#4c4b47;--muted:#7d7b75;--line:#dcdad3;--px:#1baf7a;--blast:#141414}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#141413;--panel:#1d1d1b;--ink:#f0efec;--ink2:#c3c2b7;--muted:#8f8d86;--line:#33322f;--px:#2fc48e;--blast:#f0efec;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#141413;--panel:#1d1d1b;--ink:#f0efec;--ink2:#c3c2b7;--muted:#8f8d86;--line:#33322f;--px:#2fc48e;--blast:#f0efec;color-scheme:dark}
body{background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding-block:28px 48px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:grid;gap:22px}
.eyebrow{font:600 12px ui-monospace,Menlo,monospace;letter-spacing:.12em;text-transform:uppercase;color:var(--px)}
h1{font-size:clamp(26px,4vw,40px);line-height:1.1;margin:4px 0 8px;text-wrap:balance}
.lede{color:var(--ink2);max-width:70ch;margin:0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile .v{font:700 30px/1.1 system-ui;letter-spacing:-.01em}.tile .k{color:var(--ink2);font-size:14px;margin-top:4px}
figure{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}
figure img{display:block;width:100%;height:auto;background:#fff}
figcaption{padding:10px 14px 12px;font-size:14.5px;color:var(--ink2);border-top:1px solid var(--line)}
figcaption b{color:var(--ink)}.path{display:block;margin-top:4px;font:12px ui-monospace,Menlo,monospace;color:var(--muted)}
footer{font-size:13px;color:var(--muted);border-top:1px solid var(--line);padding-top:12px}
"""

def page(out, title, folder, figs, h1, lede, tiles, footer, eyebrow='Chapter 2 · Problem with the explosions'):
    fs = "\n".join(f'<figure><img src="{img(folder, f)}" alt="{t}"><figcaption><b>{i + 1} · {t}.</b> {c} <span class="path">dashboard/book/figures/{folder}/{f}</span></figcaption></figure>'
                   for i, (f, t, c) in enumerate(figs))
    ts = "\n".join(f'<div class="tile"><div class="v">{v}</div><div class="k">{k}</div></div>' for v, k in tiles)
    html = (f'<title>{title}</title>\n<style>{STYLE}</style>\n<div class="wrap">\n<header><div class="eyebrow">{eyebrow}</div>\n'
            f'<h1>{h1}</h1>\n<p class="lede">{lede}</p></header>\n<section class="tiles" aria-label="Key numbers">{ts}</section>\n{fs}\n<footer>{footer}</footer>\n</div>\n')
    open(os.path.join(HERE, out), "w").write(html); print("wrote", out, round(len(html) / 1e6, 2), "MB")

FIGS0 = [("1_detect.png", "From continuous data to a detection",
           "A real surface event (20 Feb 2015, PNSN su 3 km from the summit). A 100 s window of 3-component data slides along 10 s at a time; QuakeXNet gives four class probabilities per window; a detection starts and ends where the 5-window smoothed probability crosses 0.15 and needs a peak of at least 0.5. Every station does the same; detections close in time are grouped into one event, labelled by the most common class."),
          ("2_stations.png", "A network that grew from 8 to 30 stations",
           "41 stations and 94,211 station-days run through QuakeXNet. About 9–10 stations a day until 2017, 14–24 from 2018, about 30 after 8 new stations came in Sep–Oct 2022."),
          ("3_catalog.png", "The first catalog (v1): 1.4 million events",
           "1,412,270 events: 735k surface events (52%), 563k earthquakes (40%, including distant regional quakes), 115k explosions (8%). Yearly counts grow with the station count. Median 4 stations per event; 44% have the minimum of 3."),
          ("4_when.png", "Seasonal patterns in the v1 catalog",
           "Each month compared with its own year to remove network growth. Surface events dip in June and peak in October; v1 explosions peak in October–December, which blasts would not. Time of day is not shown: the v1 run has an unexplained excess of events after UTC midnight in every class."),
          ("6_enveloc.png", "How ENVELOC locates an event",
           "A real surface event (PNSN 60983761, 12 Mar 2015, 9 stations). 1: smoothed 1–8 Hz envelopes, nearest station on top. 2: two envelopes slid past each other give a delay and a match C (pairs with C < 0.5 dropped); 36 pairs here. 3: at every grid point ENVELOC predicts the pair delays from S travel times and scores how well the envelopes correlate at them; the best point (orange) is 1.4 km from the PNSN analyst location. Median error on 180 PNSN events with a real location: 1.9 km."),
          ("7_amploc.png", "How AmpLoc locates an event",
           "A real surface event with a median AmpLoc error (PNSN 62146332, 19 Jul 2025, M 0.7). 1: station-corrected 6 Hz amplitudes; 14 of 27 stations are at least twice their noise (≥ 5 needed). 2: from a poor trial point the amplitudes scatter (R² 0.05); from AmpLoc's best point they fall off along ln A = ln A₀ + n ln r − B r (R² 0.84), B = πf/(Qβ), Q 200, β 3.5 km/s. 3: R² at every grid point (best over depth); AmpLoc lands 2.6 km from PNSN. AmpLoc uses no timing; median error 2.6 km vs ENVELOC 1.9 km.")]
page("intro.html", "QuakeXNet on Rainier", "ch1_intro", FIGS0, "QuakeXNet on Rainier: detection, stations and the first catalog",
     "How the model turns continuous data into events, which stations it ran on for 16 years, and what the first catalog looks like.",
     [('1,412,270', "events in the v1 catalog, 2010–2025"), ('41', "stations, 94,211 station-days"), ('9 → 30', "stations running per day, 2010 → 2025")],
     "Sources: data/label_rules/example_traces.json; data/detection_gpu/run_log.csv; data/master_catalog.parquet. Script: scratchpad v1pnsn/ch1_figs.py.",
     eyebrow="Chapter 1 · QuakeXNet on Rainier")

page("explosions.html", "v1 Explosion Check", "v1_explosions", FIGS1, "Do v1's explosions behave like blasts?",
     "Blasts are set off by people: in working hours, on weekdays, at quarries and road works, not on the summit. We checked v1's 114,544 px detections against 6,587 explosions that PNSN analysts confirmed.",
     [('97% <span style="color:var(--muted);font-weight:500">vs</span> <span style="color:var(--px)">46%</span>', "in 8 am – 6 pm: PNSN explosions vs v1 px (42% for no clock at all)"),
      ('<span style="color:var(--px)">62%</span>', "of located v1 px are within 5 km of the summit; the nearest PNSN explosion is 13 km away"),
      ('<span style="color:var(--px)">~6%</span>', "of v1 px behave like blasts (2–8% across hour, weekday and working-hours clocks)")],
     "Sources: data/master_catalog.parquet (v1 labels), data/catalog_output/enveloc_located_all.csv (v1 locations), /data/wsd01/ak287/live/pnsn.csv (PNSN explosions, 2010–2025). Local time is US Pacific. Recall numbers in figure 5 come from the luck-corrected v1–PNSN match on the atlas page.")
page("px_what.html", "What v1 Explosions Are", "v1_px_what", FIGS2, "So what are v1's explosions?",
     "If most v1 px are not blasts, what are they? Five checks on the v1 votes, the waveforms and two phase pickers point the same way: mostly small surface events on the summit.",
     [('<span style="color:#eda100">25%</span>', "of v1 px won a px/su tie only by alphabetical order"),
      ('<span style="color:var(--px)">2%</span>', "of v1 px are high-confidence (surface events: 20%)"),
      ('= su', "summit px match small surface events in waveform and in picker response")],
     "Sources: data/master_catalog_relabeled.csv (votes, ties; src/relabel_ties.py), src/review/px_waveform_comparison/metrics_200.csv (waveforms), /data/wsd01/ak287/pick_summit and pick_train (phase pickers, src/retrain/pick_summit.py). Ledger C06, C07.")

FIGS3 = [("1_why_px.png", "The px label depends on the network more than on the source",
          "At the same summit the share of located events called px falls from 23% (2010) to 3% (2025) as the network grows, from 15% for 4-station events to 2% for 10+, and moves with which stations detected the event; the seasonal swing is small (7–10%)."),
         ("2_cost.png", "The mislabels hide surface events, and more of them in early years",
          "Counting summit px as su, summit surface events grow ×1.64 from 2011–15 to 2021–25 instead of ×1.84: the px error alone adds 12% to the apparent rise. Catalog-wide, up to 15% more surface events than v1 counts.")]
page("px_cost.html", "Why v1 Said px", "v1_px_cost", FIGS3, "Why did v1 say px, and what did it cost?",
     "Summit px have the waveforms of small surface events, so why did the classifier call them px? The share it calls px tracks the network, and because the network changed, the error bends the long-term counts.",
     [('<span style="color:var(--px)">23% → 3%</span>', "summit events called px, 2010 to 2025, at the same summit"),
      ('<span style="color:var(--px)">15% → 2%</span>', "px share for 4-station vs 10+-station events"),
      ('<span style="color:#2a78d6">+12%</span>', "apparent rise of summit surface events added by the px error alone (×1.84 vs ×1.64)")],
     "Source: data/catalog_output/enveloc_located_all_relabeled.csv (v1 labels, located events within 5 km of the summit); station counts from the atlas (stations with v1 su detections each year). Script: why_cost.py (scratchpad v1pnsn).")

FIGS4 = [("01_time_offset.png", "v1's event time comes ~40 s before the shaking",
          "v1 kept the start of the first 100 s detection window that fired. Against PNSN arrivals v1 times sit 10–100 s early (most often ~45 s); QuakeXNet peak times and an STA/LTA onset detector both give a median of ~40 s."),
         ("02_blast_windows.png", "One blast reads 'su' or 'px' depending on where it sits in the window",
          "Station PR05: with the blast in the window's right half QuakeXNet says su (0.81), with the blast near the start as in training it says px (0.67), and on the coda su again."),
         ("03_blast_all_stations.png", "Each station calls the blast 'px' only inside the training window",
          "The same blast at 13 stations: the 6 that call it px (> 0.5) all do so with the onset 5–40 s into the window, and say su on either side."),
         ("04_shift_test.png", "Outside the trained window, blasts turn 'su' and quakes fade to 'none'",
          "200 PNSN events per class slid through the window: blasts are px 85% of the time at the trained positions and drift to su or 'none' outside; earthquakes drop to 'none'; surface events stay su or 'none'."),
         ("05_model_problem.png", "QuakeXNet's labels are only right where it was trained to look",
          "Right-label share at the trained positions vs early and coda windows: blasts 85% → 18% → 10%, earthquakes 90% → 61% → 11%, surface events 72% → 48% → 58%."),
         ("06_association.png", "Association: turning station detections into events",
          "Each station detects on its own; association groups detections that happen together at 3 or more stations and votes the label. It fails in two ways: wrong members swing the vote, and leftover detections form extra events (ghosts)."),
         ("07_v1_grouping.png", "How v1 grouped one blast: a wrong label and an extra event",
          "The ground shook once. v1 grouped detections by when they started: the early 'su' detections started together with the 'px' ones and outvoted them (su 5, px 3), and background detections at OBSR, RCM and RCS became an extra 'eq' event."),
         ("08_start_vs_peak_example.png", "Start times mix early and centred detections; peaks separate them",
          "By start time the early 'su' and the centred 'px' detections form one blob; by peak time they split into early su, centred px and coda su. The peak is when the event sits where the classifier was trained to see it."),
         ("09_start_vs_peak_all.png", "Across 3,190 PNSN events, peaks line up and carry the right label",
          "A station-to-station spread of 25–45 s in start times shrinks to ~10 s in peak times. The peak-aligned detection is right for 63% of blasts instead of 43%; regrouping the same detections by peak raises macro F1 from 0.862 to 0.879, at a small cost for surface events (88% → 81%)."),
         ("10_ghosts.png", "Ghost events: events in the catalog that never shook",
          "A group of ≥ 3 stations that fired together with no shaking of its own (energy test). With v1-style grouping about 8 per 100 PNSN events (~6 after correction), 73% labelled su, made of background detections or leftover early and coda windows."),
         ("11_v1_summary.png", "What the v1 catalog taught us",
          "Location, explosions and association: three measured problems, each with a cause we can now fix.")]
def page_ch3():
    global STYLE
    page("association.html", "v1 Association Problems", "ch3_association", FIGS4, "Problem with the association",
         "QuakeXNet only labels an event right when it sits where it was trained to look, and v1 grouped detections by when they started, exactly when the event sits in the wrong place. The result: an early event time, blasts labelled as surface events, and ghost events.",
         [('<span style="color:#eb6834">~40 s</span>', "v1 event time before the shaking (median)"),
          ('<span style="color:#2a78d6">85% → 35%</span>', "blasts called px with the onset 5–40 s vs 41–59 s into the window"),
          ('<span style="color:#eb6834">6–8</span>', "ghost-like extra events per 100 PNSN events, 73% labelled su")],
         "Sources: fig_data.json (v1–PNSN timing), data/label_rules/assoc_example.json (blast detections), data/master_catalog.parquet (v1 events), data/label_rules/shift_test.json, data/label_rules/phase3/ghost_summary.json.",
         eyebrow="Chapter 3 · Problem with the association")
page_ch3()



FIGS6 = [("1_three_changes.png", "Fixing the association: three changes, same classifier",
          "Group detections by their peak (60 s, one vote per station), weight each vote by the station's SNR, and merge quiet groups into the next one (energy test). All chosen on 2010–17 without the PNSN origin."),
         ("2_event_time.png", "The event time now sits on the shaking",
          "Against PNSN arrivals, v1 times sit ~48 s early and spread over 100 s (~35% within ±15 s); peak-grouped times sit a constant ~25 s after the arrival (~80% within ±15 s)."),
         ("3_labels.png", "Labels before and after, on the same detections",
          "Macro F1 on held-out 2018–22 PNSN events: 0.862 (v1 grouping) → 0.879 (peak) → 0.893 (+ SNR) → 0.899 (+ merge). Blasts called su 26% → 17%; events the classifier never saw 0.827 → 0.852."),
         ("4_ghosts.png", "Ghosts before and after: most fake events go, real ones stay",
          "Ghost-like groups 10.4 → 1.1 per 100 PNSN events, real early groups kept 8.7 → 8.3. On the whole catalog, extra events near PNSN events fall 0.63 → 0.57 (control unchanged); 1 of 321 close real pairs merged."),
         ("5_example_after.png", "The blast after the fix: right label, one ghost left",
          "The blast is now its own group voted px (4.4 vs 1.5). Its early 'su' windows still form a ghost: RCM, RCS and LO2 had short spikes before the blast, so the energy test keeps the group. The deeper cause is the classifier.")]
page("assoc_fix.html", "Fixing The Association", "ch4_assoc_fix", FIGS6, "Fixing the association",
     "Same classifier, same station detections: only how detections are grouped and counted changes. Three changes, each measured against PNSN without using its origin times.",
     [('<span style="color:#1baf7a">0.862 → 0.899</span>', "macro F1 against PNSN (held-out 2018–22)"),
      ('<span style="color:#1baf7a">26% → 17%</span>', "blasts labelled as surface events"),
      ('<span style="color:#8a5cc7">10.4 → 1.1</span>', "ghost events per 100 PNSN events")],
     "Sources: data/label_rules (phase2_assoc_blind.py, phase3_analyze.py, merge_energy.py, merge_example.json, env_example.json), catalog_v2 production check, v1–PNSN timing (scratchpad v2_timing.py).",
     eyebrow="Chapter 4 · Fixing the association")

FIGS7 = [("0_data.png", "The data the new model was trained and tested on",
          "PNWML analyst-reviewed recordings, split by event: 2002–2020 → train (85%) and validation (15%); 2021–22 → test (3,312 eq, 2,126 px, 500 su recordings, 3,380 noise). Each test recording is cut at 25 onset positions → 151,762 windows."),
         ("1_why_retrain.png", "Retraining step 1: show the classifier events anywhere in the window",
          "v4 keeps the architecture and training events but places the onset anywhere in the window. Blasts called su stay at 2–10% at every position (v3 up to 74%); macro F1 outside the old positions 0.39 → 0.80."),
         ("1b_confusion.png", "Old vs new model on the held-out test set",
          "Row-normalised confusion matrices on the 2021–22 test windows. Explosions right 40% → 84%, explosions called su 27% → 4%, earthquakes right 57% → 86%; but surface events called px 8% → 20%, the first sign of the summit problem."),
         ("2_v4_summit.png", "But v4 broke the summit: it called its surface events 'explosions'",
          "Nobody blasts on the summit, yet v4 raised the share of summit detections called px from 10% to 68% at OBSR (88% at PR04), mostly in weak events. The test split did show surface events called px rising (8% → 20%), but we only watched blasts called su. From then on every model had to pass a summit gate."),
         ("3a_snr.png", "Try 1 (v5, v6): was the model calling every weak signal an explosion?",
          "Training surface events were loud and blasts quiet (median 31 vs 24 dB). v5 buried events in noise down to 5 dB; v6 also removed the instrument response. Summit gate 53% and 34%: better, but not below the old model's 26%."),
         ("3b_station.png", "Try 2 (v7, v8, v9): was the model recognising stations instead of signals?",
          "Surface events sat on few stations, blasts on many. Station balancing (v7), Rainier background noise (v8) and random site response (v9) gave 52%, 52% and 41%: worse."),
         ("3c_noise_aug.png", "Try 3 (v10, v11, v12): was it the noise, or the way we showed the data?",
          "The 'quiet' Rainier noise held small events and drift. Cleaned noise (v10 35%, v11 48%) and three augmentations at once (v12 58%) never beat 26%. The cause was not noise, stations or inputs."),
         ("3_search.png", "Recap: eight versions, none beat the old model",
          "Noise burial, velocity input, station balancing, Rainier noise, site augmentation, cleaned noise and combined augmentations: none beat the old model's 26% on the summit gate; v6 (34%) was the best of them."),
         ("4_root_cause.png", "Training surface events were long; the summit's are short",
          "Only 17% of training surface events last under 8 s, against 52% of summit surface events. Short non-earthquake training signals were mostly blasts, so the model learned 'short and not a quake = px'; a physical-feature classifier trained on the same data makes the same mistake."),
         ("5_v13.png", "v13: add real summit surface events, and the summit gate passes",
          "Adding 3,098 picker-confirmed summit surface events to the training su brings the summit px share to 12% (old 26%) while keeping the test split (0.78) and raising the Rainier benchmark F1 (0.73 → 0.79). It is worse than the old model at OBSR and STAR (14% vs 8%, 9% vs 5%), and weak blasts called su rise 6% → 11%."),
         ("m_04.png", "Model card v4: fix the position problem", "Training, validation and test for v4, what changed from its parent, the summit gate, test-set numbers and the conclusion."),
         ("m_05.png", "Model card v5: bury events in noise", "Training, validation and test for v5, what changed from its parent, the summit gate, test-set numbers and the conclusion."),
         ("m_06.png", "Model card v6: ground velocity", "Training, validation and test for v6, what changed from its parent, the summit gate, test-set numbers and the conclusion."),
         ("m_07.png", "Model card v7: balance stations", "Training, validation and test for v7, what changed from its parent, the summit gate, test-set numbers and the conclusion."),
         ("m_08.png", "Model card v8: Rainier background noise", "Training, validation and test for v8, what changed from its parent, the summit gate, test-set numbers and the conclusion."),
         ("m_09.png", "Model card v9: random site response", "Training, validation and test for v9, what changed from its parent, the summit gate, test-set numbers and the conclusion."),
         ("m_10.png", "Model card v10: cleaned noise + Rainier", "Training, validation and test for v10, what changed from its parent, the summit gate, test-set numbers and the conclusion."),
         ("m_11.png", "Model card v11: cleaned regional noise only", "Training, validation and test for v11, what changed from its parent, the summit gate, test-set numbers and the conclusion."),
         ("m_12.png", "Model card v12: three augmentations", "Training, validation and test for v12, what changed from its parent, the summit gate, test-set numbers and the conclusion."),
         ("m_13.png", "Model card v13: add real summit surface events", "Training, validation and test for v13, what changed from its parent, the summit gate, test-set numbers and the conclusion.")]
page("new_model.html", "The New Model", "ch5_new_model", FIGS7, "The new model: retraining QuakeXNet",
     "The classifier only labelled events right at the onset positions it was trained on. Retraining fixed that, broke the summit, and took nine more versions to find out why: the training set had no short surface events.",
     [('<span style="color:#1baf7a">0.39 → 0.80</span>', "macro F1 outside the old onset positions (v3 → v4)"),
      ('<span style="color:#d03b3b">10% → 68%</span>', "summit detections called px at OBSR after the first retrain"),
      ('<span style="color:#1baf7a">26% → 12%</span>', "summit px share, old model → v13")],
     "Sources: models/quakexnet_v4/eval.log, gate_v5…gate_v13 (src/retrain/gate_compare.py), /data/wsd01/ak287/px_diag and summit_su, models/quakexnet_v13/eval_snr_pnwml, /data/wsd01/ak287/bench/eval_report.txt.",
     eyebrow="Chapter 5 · The new model")

FIGS8 = [("1_example.png", "One station's vote is noisy; the event is seen by twenty",
          "A summit surface event (PNSN, 3 Mar 2021): 17 of 20 stations vote explosion, so the station average says px. But the event is 21× louder at RCM, OBSR and RCS, 3.9 km from the summit, and the picker flags no earthquake onset; the event-level classifier says su."),
         ("2_features.png", "Three things a network sees that one station cannot",
          "Where the event is loudest (su near the summit, px towards the network edge), how many stations the surface-event picker flags as an earthquake onset, and how many give both P and S. QuakeXNet's per-station probabilities are the fourth input."),
         ("3_data.png", "Training and testing the event-level classifier",
          "Trained on events before 2021 (PNSN eq 800, px 219, su 800 + 800 curated summit su). Test A: PNSN analyst events 2021–22. Test B: 1,000 summit detections 2021–22, where nobody blasts."),
         ("4_ladder.png", "Adding what the network sees, step by step",
          "Test A macro F1 0.86 → 0.95 and summit explosions 14% → 1.5% with QuakeXNet + amplitude + pickers. Time of day adds nothing; without QuakeXNet the network features alone reach F1 0.91."),
         ("5_confusion.png", "Test A: from averaging stations to the event-level classifier",
          "Surface events called explosions 12% → 0%; earthquakes right 90% → 92%; earthquakes called surface events barely move (8% → 6%)."),
         ("6_old_vs_new.png", "Most of the gain comes from the event level, not the new model",
          "With the classifier on top, v3, v6 and v13 end within 1.3 F1 points and 0.4 points of summit explosions; v13 is best by a little. Averaged per event, the old v3 even beats v13."),
         ("7_limits.png", "What the event-level classifier does not solve",
          "The first, circular test (F1 0.957) was dropped for analyst and unfiltered tests; weak events (≤3 stations above 10 dB) stay hard; 9% of summit detections are called earthquakes with no ComCat match."),
         ("8_overview.png", "The labelling model: two stages",
          "Stage 1, QuakeXNet v13, labels each station's 100 s recording. Stage 2, boosted decision trees, takes 21 numbers per event (9 from QuakeXNet, 7 from phase pickers, 5 from amplitudes) and gives one label."),
         ("9_inputs.png", "The 21 input features of stage 2",
          "Permutation importance on test A: mean p(explosion) carries the most; amplitude and picker features overlap, so each looks small alone, but as groups they matter. Only one feature is tied to Rainier's summit; without it F1 0.944 → 0.935."),
         ("9b_feature_table.png", "The 21 inputs of the event-level classifier",
          "Every input with what it means and its median for earthquakes, explosions and surface events in the training events: 9 from QuakeXNet, 5 from amplitudes, 7 from phase pickers."),
         ("10_train_perf.png", "What it was trained on, and how it does",
          "Stage 1 on PNWML 2002–2020 (whole Pacific NW) + summit su; stage 2 on 2,619 Rainier events 2010–20. On 2021–22: macro F1 0.95, eq 92%, px 96%, su 98% right, summit explosions 1.5%; weak events F1 0.24."),
         ("11_other_volcanoes.png", "Other Cascade volcanoes: stage 1 transfers, stage 2 is untested",
          "QuakeXNet v13 alone gets ~90% of surface events and earthquakes right at St Helens and Hood (same on unseen 2023–25), but only 30% of Baker's impulsive surface events. The event-level stage has not been tested elsewhere."),
         ("12_backup_summit.png", "Backup: what if there is no summit, or a quarry next door?",
          "The summit-distance feature is a crude location. Retrained without it: F1 0.944 → 0.935, summit explosions 1.0% → 1.3%; with no QuakeXNet at all (10 amplitude + picker features) 0.909. With no summit, use the volcano centre or drop it; next to a quarry, use distance to each quarry, add time of day and retrain stage 2 locally.")]
page("event_level.html", "Event-Level Features", "ch6_event_level", FIGS8, "Event-level features: one label per event",
     "QuakeXNet labels each station separately. Combining every station within 22 km, with where the event is loudest and what phase pickers see, gives one label per event and does most of the work.",
     [('<span style="color:#1baf7a">0.86 → 0.95</span>', "macro F1 on PNSN analyst events 2021–22"),
      ('<span style="color:#1baf7a">14% → 1.5%</span>', "summit detections called explosion"),
      ('<span style="color:#d03b3b">0.24</span>', "macro F1 for weak events (≤3 stations above 10 dB)")],
     "Sources: src/retrain/event_net.py; /data/wsd01/ak287/event_net/fair_v13.txt, fair_v6.txt; /data/wsd01/ak287/event_net_v3/fair_v3.txt (all with station QC, rerun 17 Nov 2026).",
     eyebrow="Chapter 6 · Event-level features")

FIGS9 = [("1_clock.png", "The classifier's 'explosions' do not keep blasting hours",
          "Run on the whole catalog, the classifier calls 22,699 events explosions, but only 42% fall in weekday working hours (PNSN explosions 94%, chance 27%): roughly one in four behaves like a blast."),
         ("2_waveforms.png", "What the other 'explosions' are",
          "A real PNSN blast (arrivals move out across the network), a night 'explosion' (no coherent arrival, only noise and spikes) and a distant M 6.0 earthquake 82° away (arrives everywhere at once)."),
         ("2b_why_noise.png", "Why noise ends up as 'explosion'",
          "The classifier has no 'not an event' option. Noise gives no earthquake-onset flags (not an earthquake), and with no real source its loudest station is random and its amplitude flat (not a surface event); what is left looks like a distant quarry blast, so explosion became the catch-all class."),
         ("3_far_quakes.png", "Distant earthquakes: matched by the clock",
          "12.2% of classifier explosions sit within −15…+90 s of a predicted ComCat P arrival, ~10× chance; earthquakes and surface events barely do. These become 'distant earthquake'."),
         ("4a_blast_recipe.png", "How the blast score is built",
          "A second small classifier inside the classifier's explosions: 21 event features + station count, no clock; yes = 1,360 PNSN-matched explosions, no = 5,288 night explosions; boosted trees; every event scored by a model that never saw its year (AUC 0.98). It leans most on how many stations see the event."),
         ("4_blast_score.png", "A blast score, trained without the clock",
          "Trained on PNSN-matched explosions vs night explosions, out-of-fold by year, no time features. At 0.9 the weekend share of daytime explosions falls from 24% to 1.9%; 30% of PNSN-matched explosions fall below the cut."),
         ("5_final_labels.png", "The final labels",
          "1,553,791 events: 1,070,871 surface events, 460,221 earthquakes, 1,448 explosions (91% in working hours), 2,775 distant earthquakes, 18,476 noise."),
         ("6_pnsn_check.png", "Checked against PNSN, 2021–25",
          "Of PNSN events the catalog found in the Rainier region: earthquakes 95%, explosions 82% (93% before the clean-up; 10% went to noise), surface events 98% right. Catalog earthquakes are 44% daytime vs 36% for PNSN, so weak 'earthquakes' are partly contaminated.")]
page("final_labels.html", "Final Labels", "ch7_final_labels", FIGS9, "From classifier to final labels",
     "The event-level classifier had three classes. On the whole catalog its 'explosions' also held noise and distant earthquakes; a clock-matched far-quake flag and a blast score trained without the clock split them out.",
     [('<span style="color:#d03b3b">42%</span>', "of classifier explosions in working hours (PNSN 94%)"),
      ('<span style="color:#1baf7a">91%</span>', "of final explosions in working hours"),
      ('<span style="color:#d03b3b">93% → 82%</span>', "PNSN explosions labelled explosion, before → after the clean-up")],
     "Sources: /data/wsd01/ak287/final/catalog.parquet; src/retrain/px_clean.py, final_labels.py, px_review.py; /data/wsd01/ak287/validate/matches_pnsn.csv, far_eq_arrivals.csv.",
     eyebrow="Final labels")

FIGS10 = [("1_methods.png", "How an event gets its location",
           "One real surface event (2021-03-06, 17 stations). Arrival times measured three ways (a4 picker onsets, envelope onsets, ENVELOC shape match); each gives a location and the catalog keeps the median (east and north separately) plus a 90% radius. Located events: 42% have 1 method, 27% have 2, 31% have 3. AmpLoc was tested but is not used."),
          ("2_coverage.png", "How many surface events get a location",
           "45% of catalog surface events are located (first catalog 16%). 39% are seen by only 3 stations; with 9 or more stations almost all are located. Explosions: 97%."),
          ("3_accuracy.png", "How close are the locations?",
           "On PNSN surface events with a real location: catalog location median 1.9 km (ENVELOC 1.9, a4 2.6, envelope onsets 2.7, gated AmpLoc 2.6). Guessing 'the summit' is already 2.5 km."),
          ("4_pinned.png", "Most PNSN surface-event 'locations' sit on a station",
           "92% of PNSN surface events within 15 km sit exactly on a station (RCM 937, RCS 765, STAR 505). The accuracy test now uses only the 192 with a real location."),
          ("5_uncertainty.png", "A 90% radius for every location",
           "Bootstrap radii × 1.75 hold 89% of real errors on the reference events; catalog median 3.3 km. For 4-station locations (23% under 0.5 km) the radius is not meaningful."),
          ("6_limits.png", "What the location test cannot tell us",
           "References cluster near the summit (summit guess 2.5 km; on ESEC the summit guess beats ENVELOC); explosions are ~70 km away and cannot be tested; tuning ENVELOC gave no proven gain."),
          ("7_map.png", "Where the surface events are",
           "485,905 located surface events: 65% within 5 km of the summit, 79% within 10 km. Read on the scale of a few km.")]
page("location.html", "Location", "ch8_location", FIGS10, "Location: where the events are",
     "The final catalog locates events with the median of three onset-based methods and gives each a 90% radius, tested against PNSN surface events that have a real source location.",
     [('<span style="color:#2a78d6">16% → 45%</span>', "surface events located, first → final catalog"),
      ('<span style="color:#0b0b0b">1.9 km</span>', "median error on PNSN surface events with a real location"),
      ('<span style="color:#d03b3b">2.5 km</span>', "error of simply guessing 'the summit'")],
     "Sources: /data/wsd01/ak287/final/catalog.parquet; /data/wsd01/ak287/locate/uncert (ref_errors.csv, ref_pnsn.csv, report.txt); src/locate.",
     eyebrow="Location")

FIGS11 = [('a1_equation.png', 'The magnitude equation', 'M = (log₁₀A − c − site + β·log₁₀R + γ·R) / α. Each station turns its own reading into a magnitude; the event takes the median of its 3 nearest stations. A is measured; c comes from all events, pinned to LO2; site, α, β and γ come from the earthquake fit; R from the event location.'),
          ('a2_amplitude.png', 'Term A: the amplitude', 'Peak vertical ground velocity, band-passed 1–20 Hz, largest swing between −20 and +60 s from the event time. SNR = loudest 2 s in that window over the median 2 s of noise from −100 to −30 s; a station is used if SNR ≥ 6 dB (≥ 10 dB for the calibration). Example: STAR 0.45 µm/s (33 dB), LO2 0.06 µm/s (19 dB).'),
          ('a3_distance.png', 'Term R: the distance', 'Straight-line distance from the event to each station. Earthquakes use the ComCat location and depth; surface events our location with the source 1 km below the station (R ≥ 1 km); events without a location are put at the summit. Shares: ComCat 0.8%, our location 32.4%, summit 66.8%.'),
          ('a4_gain.png', 'Term c: how much each station over- or under-reads', "Found every quarter by comparing stations on the same events, no magnitudes needed. 1: event level = median reading of the stations that heard it (a yardstick, not the magnitude). 2: station c = median of (its reading − event level) over the quarter's events. 3: redo the event levels with c removed and repeat 6 times, until changes are below 0.01. 4: shift every c so LO2 stays at its usual level. It catches FMW's upgrade (~3× higher), LON's channel change (~2×) and one STAR quarter reading ~100× high."),
          ('2a_why_reference.png', 'Why the magnitude needs a reference station', "1: one reading is event size plus a station term (gain, site and the station's usual distance to the events, which mostly come from the summit area; the per-event distance is corrected later, in the calibration), so it cannot tell them apart. 2: many events fix the gaps between stations, but the whole ladder can still slide (every station +0.3, every event −0.3 gives the same readings). 3: so each quarter is pinned on LO2, which kept the same sensor 2010–2025 and whose amplitude stays steady against PNSN magnitudes (RCS and OBSR also kept steady, but less so; see the next slide); the old FMW+LON+LO2 pin made events after 2019 look 0.3 M too big. 4: gains use all events (median 4,423 readings per station-quarter vs 68 from earthquakes); earthquakes set the scale once and the held-out ones show a 15-year drift of −0.02."),
          ('2b_why_lo2.png', 'Why LO2 holds the scale', "Each station's own magnitude for PNSN/USGS earthquakes minus the PNSN magnitude, per year, with no gain term (so independent of the anchor), each centred on its 15-year median. LO2 is the steadiest of the 8 stations with 15+ years (year-to-year wobble ±0.03), then OBSR ±0.05 and RCS ±0.06 (RCS +0.2 in 2022, when it was mostly down). FMW (+0.6) and LON (+0.3) jump in 2019 after their equipment changes."),
          ('1a_calibration_quakes.png', 'The calibration earthquakes', '12,501 ComCat earthquakes matched to our catalog; 11,937 with a local magnitude (ML); 7,129 within 40 km of the summit (epicentre). Half are within 3.8 km of the summit, median depth 1.8 km; ML −0.3 to 3.0 (median 0.6, 80% between 0 and 1); 209–731 per year plus 1,570 in the 2025 swarm. Each is heard by 1–22 of our stations at SNR ≥ 10 dB (median 11), giving 83,303 readings.'),
          ('a5a_joint_fit.png', 'How the fit works: one equation per reading', 'Each station reading of a PNSN/USGS earthquake gives one equation: log₁₀A − c = α·M − β·log₁₀R − γ·R + site_station, with M and R known. 83,303 equations, 26 unknowns (α, β, γ and 23 sites); least squares picks the numbers that fit all of them best, each earthquake counting once.'),
          ('1b_distance_rule.png', 'Term β (and γ): how fast amplitude falls with distance', "1: one M 0.9 earthquake heard at 22 stations: farther stations record less. Station-corrected = the log amplitude minus that station's gain term (per quarter) and its site constant, so all stations are on one footing (cuts within-quake scatter from 0.44 to 0.35). 2: earthquakes of different size give parallel bands, shifted up 0.93 per magnitude. 3: after removing each quake's size, all 83,303 readings follow one line, amplitude ∝ R^−0.97, so 8× farther means ~7.5× smaller. One least-squares fit finds the distance slope, the size step and a constant per station together. Single quakes scatter (within-event slope ~1.2); only 60 readings are closer than 3 km, so the rule is least constrained there."),
          ('a5b_alpha.png', 'Term α: how size turns into amplitude', "Richter's idea: magnitude is the log of amplitude after removing distance and station. Plotting each earthquake's corrected amplitude against its PNSN magnitude gives a straight line of slope 0.93: 1 magnitude = ×8.5 amplitude. Fitting the other way round (M on amplitude) would give 1.16; the amplitude direction is used because PNSN's M is the cleaner variable."),
          ('a5c_site.png', 'Term site: what is left at each station', "After removing size (α·M) and distance (β·log₁₀R + γ·R) from each reading, what is left at a station is its own constant plus noise; site is the average leftover (exactly the fitted value). Values near −6 are just units (m/s); differences matter: PANH reads ~4× louder than KAUT at the same distance. The bump width is the station's usual miss."),
          ('a5_fit.png', 'The fit in one place', 'α 0.93 (1 magnitude = ×8.5 amplitude), β 0.97 (2× distance = ÷1.95), γ −0.0007 per km (negligible), and one site per station shown as loudness relative to LO2 at the same distance.'),
          ('a6_final.png', 'The final equation', 'M = (log₁₀A − c − site + 0.97·log₁₀R − 0.0007·R) / 0.93 for each station with SNR ≥ 6 dB; event M = median of the 3 nearest.'),
          ('a7_example.png', 'Worked example: one surface event', '2021-03-06 12:00:35 UTC: STAR (1.9 km) 0.23, RCM (3.4 km) 0.43, RCS (4.2 km) 0.12; median M = 0.23 (catalog 0.231). Farther stations (RER −0.34, OBSR +1.27) are not used.'),
          ('1_method.png', 'The worked example in pictures', 'Same surface event as the location slide (2021-03-06). Left: peak ground velocity at each station falls with distance. Middle: after correcting for distance (R^−0.97) and station site/gain each station gives its own magnitude; the event M is the median of the 3 nearest with SNR ≥ 6 dB (0.23). Right: the correction is fitted to 7,129 PNSN/USGS ML earthquakes within 40 km (in-sample, typical miss ±0.24).'),
          ('a8_unc_sources.png', 'Uncertainty: two ingredients', "Each station's usual miss against PNSN in the calibration (0.26 for GOBB to 1.06 for RUSH; STAR 0.39, RCM 0.33, RCS 0.34), and how much the 3 nearest disagree on this event (std 0.16). Uncertainty = √(usual miss²/3 + spread²/3)."),
          ('a9_unc_example.png', 'Uncertainty: worked example', "Mean usual miss 0.352, spread 0.157: √(0.0412 + 0.0082) = 0.22, so M = 0.23 ± 0.22 (catalog 0.222). 83% of the variance comes from the stations' usual miss."),
          ('a10_unc_check.png', 'Does the uncertainty hold up?', 'For the 7,129 calibration earthquakes, 73% of misses against PNSN fall within ±1 uncertainty (ideal 68%) and 96% within ±2 (ideal 95%), so it is honest, slightly generous. In-sample. Median catalog uncertainty 0.29; 97% of events use 3 stations. Location error and the distance rule below 3 km are not included.'),
          ('3_check.png', 'Checked against ComCat', 'Held-out earthquakes: our M − ComCat ML stays flat 2010–25 (−0.02 change, ~0.06 high on average, scatter ~0.25); the all-station median dips when stations were added. r = 0.77 on 7,737 matched ComCat ML.'),
          ('4_catalog.png', 'Magnitudes in the catalog', '99.9% of events have a magnitude (median uncertainty 0.29). Surface events median −0.30, explosions +0.33; earthquake sizes biased low by the summit-distance assumption. Surface events complete to M −0.05 or lower every year.'),
          ('5_old_new.png', 'Old size vs new magnitude', 'Against ComCat ML: the old size formula has slope 0.32 (squeezed range), the new magnitude slope 0.87 and r 0.77 vs 0.69.'),
          ('6_limits.png', 'What to keep in mind', '67% of events have no location (summit distance assumed; earthquakes come out too small); per-station scatter 0.26–1.06; a small +0.15 bump in 2019–20 left uncorrected.')]
page("magnitude.html", "Magnitude", "ch9_magnitude", FIGS11, "Magnitude: how big the events are",
     "A local magnitude from ground velocity, corrected for distance and station, calibrated on PNSN/USGS earthquakes and pinned to LO2, the steadiest long-running station, so it does not drift with the network.",
     [('<span style="color:#1baf7a">−0.02</span>', "change in our M − ComCat over 15 years (held out)"),
      ('<span style="color:#0b0b0b">0.29</span>', "median magnitude uncertainty"),
      ('<span style="color:#d03b3b">67%</span>', "of events without a location (summit distance assumed)")],
     "Sources: src/magnitude/magnitude.py; data/magnitude/report.txt; /data/wsd01/ak287/magnitude/coefs.json; /data/wsd01/ak287/trends/station_terms.csv; final catalog.",
     eyebrow="Magnitude")

FIGS12 = [("1_pipeline.png", "From 16 years of data to one catalog",
           "94,240 station-days read → 10.56 million single-station detections → 1.55 million events (≥ 3 stations) → labelled su 1.07 M, eq 0.46 M, noise 18,476, distant eq 2,775, px 1,448 → 45% of surface events located (485,905; explosions 97%; earthquakes are not located by us) → 99.9% with a magnitude. Checked against PNSN, ComCat and ESEC (next slides)."),
          ("1c_checks.png", "What the catalog was checked against",
           "Three catalogs built without ours: the PNSN analyst catalog (Rainier region: earthquakes ≤ 75 km, explosions 20–100 km, surface events ≤ 20 km), USGS ComCat (24,250 events ≤ 100 km; it contains PNSN's earthquakes) and ESEC (16 Rainier landslides, avalanches, ice falls and debris flows since 2010). Matched by time: nearest catalog event within −15 to +30 s of the expected arrival (ComCat −8 to +12 s, ESEC −60 to +120 s)."),
          ("1d_pnsn_confusion.png", "Checked against PNSN analysts",
           "Confusion matrices, PNSN type (rows; earthquakes split inside and outside our 22 km network) against our final label or not found. A random catalog event falls in the −15..+30 s window ~20% of the time, so found rates are also given chance-corrected. 2021–25 (never in training): earthquakes ≤ 22 km 83% found, 22–75 km 59%, explosions 86%, surface events 88%; of those found, 95% of earthquakes, 98% of surface events and 79% of explosions are labelled right (91% before the blast clean-up)."),
          ("1e_pnsn_missed.png", "What we miss is mostly small",
           "Share of PNSN earthquakes found rises from ~40–50% below M 0 to ~90% above M 1.5 (median M of missed 0.5, found 0.7): the catalog needs 3 stations per event. PNSN gives no magnitudes for surface events or explosions; 89% and 82% of them are found (2010–25, chance-corrected)."),
          ("1f_comcat_confusion.png", "Checked against USGS ComCat",
           "ComCat type and distance against our final label: earthquakes within 50 km ~90% found and 85–88% called earthquakes; explosions 20–50 km 83% right; beyond 50 km (outside the network) most small earthquakes are missed. Near earthquakes are found 71% below M 0 and 89–95% above."),
          ("1g_esec.png", "Checked against ESEC",
           "16 Mount Rainier ESEC events since 2010: 14 found, all labelled surface event (P(surface) 0.96–1.00); missed a 2010 snow avalanche and the 2019 Tahoma Creek debris flow."),
          ("1h_check_maps.png", "Where the PNSN events are, found or not",
           "PNSN events 2010–25 on a map, found (coloured) or not found (black ×), matched within −15..+30 s (raw shares; ~15–20% of matches could be chance), each panel at its own scale. Earthquakes: 76% found, 90% inside the 22 km network and 59% outside; the misses cluster far to the south-west and among small West Rainier Seismic Zone quakes. Explosions: 85% found. Surface events: 91% found, nearly all within 5 km of the summit. Stars: ESEC events (14 of 16 found)."),
          ("9_v1_vs_final.png", "First catalog (v1) vs final catalog",
           "Same PNSN events (2010–25; earthquakes ≤ 75 km, explosions ≤ 100 km, surface events ≤ 20 km) and the same chance-corrected matching for both catalogs. Found: surface events 73% → 89%, earthquakes 62% → 71%, explosions 72% → 82%. Right label of those found: surface 88% → 99%, earthquakes 95% → 96%, explosions 82% → 67% (the blast clean-up's price). Explosions in working hours 33% → 94% (PNSN 97%); surface events located 16% → 45%; explosions 114,544 → 1,448; ghost events 10.4 → 1.1 per 100 PNSN events; event time −48 s → ~0 s from the PNSN arrival."),
          ("1a_columns.png", "The catalog's 53 columns (1 of 2)",
           "Time, detection and label columns, with the values of the example surface event (2021-03-06 12:00 UTC). Note: top_station_d_summit_km is the amplitude-weighted summit distance of the 3 loudest stations, not of top_station."),
          ("1b_columns.png", "The catalog's 53 columns (2 of 2)",
           "Location, magnitude, PNSN/ComCat match and quality-flag columns, with the example event's values."),
          ("2_numbers.png", "The catalog in numbers",
           "1,070,871 surface events, 460,221 earthquakes, 1,448 explosions, 2,775 distant earthquakes, 18,476 noise. Yearly counts rise when stations were added, so raw counts are not a trend."),
          ("3_row.png", "What one row holds",
           "53 columns in seven groups (time, label, detection, location, magnitude, cross-match, quality flags); 17,730 rows matched to PNSN, 13,567 to ComCat, 505,338 located."),
          ("4_first_vs_final.png", "First catalog vs final catalog",
           "Event time, association, labels, classes, locations, magnitudes and quality flags: what changed from the v1 catalog to the delivered one."),
          ("5_how_to_use.png", "How to use it safely",
           "Flags: 20.9% uncertain labels, 18.8% on LO2 hum days, 2.9% RCS degraded, 0.9% in training, 1.1% trend_usable. Rules for trends, labels, locations and magnitudes."),
          ("6_next.png", "Delivered, and what comes next",
           "Delivered: catalog, README, code, checks. Science on top: precursors, seasonal and glacier patterns, LF earthquakes, other volcanoes. Not yet: SeisBench data product, event-level transfer, 4-station radius floor.")]
page("final_output.html", "Final Output", "ch10_final_output", FIGS12, "Final output: the catalog",
     "What the pipeline delivers: one row per event with labels, locations, magnitudes and quality flags, and how to use it without being misled.",
     [('<span style="color:#2a78d6">1,553,791</span>', "events, 2010–2025"),
      ('<span style="color:#0b0b0b">53</span>', "columns per event, documented in a README"),
      ('<span style="color:#d03b3b">not yet</span>', "SeisBench data product (after robustness checks)")],
     "Sources: /data/wsd01/ak287/final/catalog.parquet; data/catalog/README.md; data/master_catalog.parquet (v1); src/catalog/final_catalog.py.",
     eyebrow="Final output")

FIGS13 = [("1_question.png", "Do big surface events announce themselves?",
           "268 located big events (rock falls, ice falls, avalanches, debris flows, our largest surface events); small surface events within 3 km in the 1 h–7 d before, against the month before and 2,000 random times."),
          ("2_result.png", "Yes: small events pick up before big rock and ice failures",
           "148 isolated big events: ×1.37 in the last hour, ×1.29 in 24 h, ×1.14 in 7 days (all above random). By type: rock falls ×2.28, ice falls ×2.03, largest su ×1.26 in the last hour; avalanches none; debris flows too few."),
          ("4_real.png", "Real, or just easier to hear?",
           "Completeness and stations per event unchanged; the 24-h rise holds at every magnitude cut; the 7-day and b-value rises appear only with the smallest events (not proven)."),
          ("5_local.png", "Local in the last hour, mountain-wide over a day",
           "In the last hour only events within 3 km rise (near/far ×1.72 vs random 1.54); over 6–24 h events farther away, at far stations and noise detections rise too."),
          ("6_weather.png", "Is it just the weather?",
           "Failures came on ordinary weather days (ERA5); against weather-matched random times every rise stays."),
          ("7_helens.png", "A second volcano: Mount St Helens",
           "Before the 84 isolated largest PNSN surface events: ×1.28 in 1 h, ×1.30 over 6 h, ×1.15 over 24 h. Avalanches rise with everything else (storms); debris flows no rise; no locations, so locality untested."),
          ("8_summary.png", "What we can say",
           "Holds: last-day build-up, not hearing, local last hour, not weather, repeats at St Helens. Not proven: week-long and b-value rise, size dependence. Open: the mountain-wide 6–24 h rise, avalanches, Mount Hood.")]
page("precursors.html", "Precursors", "ch11_precursors", FIGS13, "Precursors: do big surface events announce themselves?",
     "Counting small surface events near the source before big rock falls, ice falls, avalanches and debris flows, tested against random times, detection changes, distance, weather and a second volcano.",
     [('<span style="color:#2a78d6">×1.29</span>', "small events in the 24 h before isolated big failures (random 95% ×1.07)"),
      ('<span style="color:#1baf7a">×1.72</span>', "near/far ratio in the last hour: the last-hour rise is local"),
      ('<span style="color:#d03b3b">none</span>', "build-up before snow avalanches")],
     "Sources: data/precursors (stack, mags, detect, where, storm, weather .json); data/helens/stack.json; claims ledger C61, C64–C69.",
     eyebrow="Precursors")

FIGS14 = [("1_cycle.png", "A strong seasonal cycle",
           "Monthly rate as a multiple of each year's mean (network growth cancels). Line = typical (median) year; shaded = range of the middle 8 of 16 years. Surface events lowest in July, highest in October and March. The map shows the three distance rings; the summit ring peaks in March, the glacier-snout ring in September–October."),
          ("2_raw_counts.png", "Raw counts are not a trend",
           "Whole-catalog surface events per day grow with each station addition; a fair trend needs the sensor-stable RCS + LO2 count, which shows a drop after 2022."),
          ("3_step.png", "The 2022 drop was measurement, not the mountain",
           "Removing events v13 was trained on, LO2 hum days and three bad RCS months takes the 15-year factor from ×0.67 to ×0.88 [0.65–1.08]: no significant change. Cross-check with 4 old sites (RCS, LO2/LON, RER, FMW; Z-only labels): ×1.03 [0.82–1.25], also no change, but support only because FMW and RER changed sensors."),
          ("4_sides.png", "A flank 'shift' that was the station set",
           "Each side's share of the located surface events per year (six compass sides 1.5–9 km out, the summit < 1.5 km, far > 9 km); a share does not depend on how many days were counted. Same events and days, located two ways. With each year's stations, events seemed to move south and to the summit and away from W, N and far (W ×0.35, N ×0.48, far ×0.47, summit ×2.08, all significant). Relocated with six stations up all 16 years, that pattern is gone; only the summit share edges up (×1.34 [1.04–1.65], borderline: with 8 sides at 90% about one such is expected by chance, and against all su including unlocated it is ×1.19 [0.89–1.52]). NE is ×0.98 [0.64–1.28]: the earlier per-day rate (×0.58) was pulled down by 2022, when only 62 days had all six stations up. Location here is the median of the first-arrival-pick and envelope-onset locations from the chosen station set, not the catalog location or ENVELOC. 2010 stations: STAR, RCM, RCS, RER, FMW, LON, LO2, RVC, OBSR, PANH."),
          ("5a_weather_anomaly.png", "Step 1: weather → a daily anomaly",
           "Worked example, summer 2021. Each day's Paradise maximum temperature minus the normal for that date (the 2010–25 mean on that date, smoothed over 31 days), averaged over that day and the two before: the 3-day anomaly a_d. Rain and new snow enter as log2(1 + amount), so +1 means twice as much. N_d is the cleaned RCS + LO2 surface-event count that day."),
          ("5a2_weather_model.png", "Step 2: count model with the seasons taken out",
           "Negative binomial regression of the daily count on month (seasonal cycle), the temperature anomaly per season, rain per season, winter new snow and a 15-year trend. The factor per +1 °C is e^β; 90% ranges come from refitting on 300 resamples of whole years. Summer days binned by anomaly follow the fitted line: about +0.8% events per °C, range including no effect."),
          ("5_weather.png", "Does warming change surface events?",
           "Day-to-day weather barely moves the rate (about +1% per °C); the observed warming predicts ×1.00 [0.97–1.03]. No rate follows heat at any lag or elevation. Weather comes from the Paradise SNOTEL station, 7.7 km south of the summit and 2,800 m lower; only its day-to-day swings are used."),
          ("5b_weather_reach.png", "Paradise weather is regional weather",
           "Thirteen other SNOTEL stations 17–55 km from Paradise follow its 3-day temperature swings at r = 0.87–0.97, its rain at 0.74–0.87 and its winter new snow at 0.34–0.70. Summer Tmax rose +1.5 to +2.8 °C at all of them (Paradise +1.9 °C), so the warming is regional. Not tested: the 2,800 m height gap between Paradise and the summit."),
          ("6_summary.png", "What the trends say",
           "Seasons yes; no detectable 15-year change in surface events; trends from ML catalogs need a fixed instrument set and a check of every processing change.")]
page("seasonal.html", "Seasons and Trends", "ch12_seasonal", FIGS14, "Seasons and trends: what changes over the year and over 15 years",
     "Surface events follow the seasons. Over 15 years the apparent changes came from the network, the model's training years and two stations; once removed, no significant trend remains.",
     [('<span style="color:#2a78d6">×0.88</span>', "15-year factor for surface events, range [0.65–1.08]"),
      ('<span style="color:#1baf7a">×1.00</span>', "change predicted by the observed warming"),
      ('<span style="color:#d03b3b">×0.67</span>', "the factor before removing three measurement effects")],
     "Sources: final catalog; data/trends (su_budget, loc_stability, climate_clean, climate_lag, snout_events); claims ledger C27–C60.",
     eyebrow="Seasons and trends")

FIGS15 = [("1_where.png", "Surface events sit high on the mountain",
           "165,867 located surface events 2021–25 on the 2021 NPS outlines with terrain; each glacier is shaded by its share of events. Half lie within 2.9 km of the summit (median ground height ~3,000 m); snouts sit at 1,200–2,100 m. Event share vs ice-area share: Emmons leads mainly by size (×1.3); high glaciers (Ingraham, Kautz, Liberty Cap, Nisqually ×1.4–1.7) get more than their size, low-reaching Carbon ×0.3. NPS 'Snow' = 283 perennial snowfields, left out."),
          ("2_resolution.png", "Can the locations tell glaciers apart?",
           "189 PNSN su with a real (not station-pinned) location vs our catalog location (onset median): median error 1.9 km against glaciers ~0.9 km wide. On the 151 PNSN puts on a flank, we pick the same glacier 21% (guess 8%), the same side 32% (guess 16%; next side 40%), the same river basin 42% [35–49%] (guess 23%; next basin 43%). Basins are the best unit but still coarse."),
          ("3_trends.png", "Glacier 'trends' that were the station set",
           "A: located with the 10 stations of 2010–13, whichever were up that day (STAR, RVC, PANH, LON often down): six sides seem to change significantly. B: relocated with only the 6 stations that ran all 16 years, counted on the 2,491 days all six were up: none does (changes under ×2 not ruled out). Both: location = median of a4 (first-arrival picks) and env_onset (envelope onsets) grid searches. Stations added 2015–22 are used in neither."),
          ("4_snouts.png", "Glacier snouts: seasonal, but steady over five years",
           "With 17 stations up throughout 2021–25, the snout band (5–10 km) is flat (×0.98) and does not rise in summer warm spells; it peaks every September–October."),
          ("5_summary.png", "What we can say about individual glaciers",
           "Where events are, their seasonal cycle and the absence of side changes: yes. Glacier-by-glacier trends: not yet; needs fixed-station relocation and sharper locations.")]
page("glaciers.html", "Glaciers", "ch13_glaciers", FIGS15, "Glaciers: what the catalog can say glacier by glacier",
     "Where surface events sit on Rainier's glaciers, how sharp the locations are compared with the glaciers, and why the apparent glacier trends were the station set.",
     [('<span style="color:#0b0b0b">1.9 km</span>', "median location error, vs glaciers ~0.9 km wide"),
      ('<span style="color:#d03b3b">6 → 0</span>', "sides with a significant 15-year change, changing vs fixed stations"),
      ('<span style="color:#1baf7a">×0.98</span>', "glacier-snout band, 2024–25 vs 2021–22")],
     "Sources: final catalog; data/glacier_outlines/nps2021; data/trends (sectors, loc_stability, snout_events); claims C24, C57, C60.",
     eyebrow="Glaciers")

FIGS16 = [("1_depth.png", "Some summit earthquakes look like surface events",
           "PNSN earthquakes within 10 km: the classifier calls 3% of those below sea level 'surface event', 13% of those 0–1.5 km above, and 45% of those more than 1.5 km above sea level."),
          ("2_look.png", "They are low-frequency",
           "Median spectra: shallow PNSN earthquakes called su fall off like surface events above ~5 Hz, unlike ordinary earthquakes; example spectrograms."),
          ("3a_measures.png", "How the pick numbers are counted",
           "One row per station for an earthquake and a PNSN eq above sea level that the model calls su. Earthquake-onset flags and S picks = stations within 15 km of the summit where the a4 picker sees an earthquake-type onset / the volcano PhaseNet picks S (probability ≥ 0.3); P+S = share of all stations where the STEAD PhaseNet picks both; S − P = median over stations with volcano P and S. Tallies from every recorded station; catalog values use detected stations only (5/8/44%/1.3 s and 0/6/9%/2.8 s)."),
          ("3b_freq_index.png", "The frequency index",
           "FI = log10(mean spectrum 8–16 Hz ÷ mean 1–3 Hz), first 20 s, 3 closest stations. Earthquake −0.19; above-sea-level 'earthquake' −0.67; surface event −0.73."),
          ("3_features.png", "Between an earthquake and a surface event",
           "Every event of the four 20-event groups, with the group median. Above-sea-level 'earthquakes' sit with surface events on frequency index, earthquake-onset flags and STEAD P+S, but the volcano picker still finds S at ~5 stations. Either PNSN mislabels or shallow low-frequency (glacier) quakes."),
          ("4_decision.png", "A score, not a new label",
           "No feature set separates them cleanly (LF classifier AUC 0.83); the catalog keeps 'surface event' and adds lf_pct for well-recorded summit events: 1,196 at ≥ 0.95 as a review list."),
          ("5_summary.png", "What we can say",
           "Found: shallow summit earthquakes often look like surface events. Open: mislabels or a third class. Next: analyst review of the top-ranked events.")]
page("lf.html", "Low-Frequency Earthquakes", "ch14_lf", FIGS16, "Low-frequency earthquakes near the summit",
     "Some PNSN earthquakes high in the cone look like surface events to our classifier: low-frequency, without clear earthquake onsets. The catalog keeps them as surface events and ranks them for review.",
     [('<span style="color:#8a5cc7">45%</span>', "of PNSN earthquakes > 1.5 km above sea level called surface event"),
      ('<span style="color:#0b0b0b">0.83</span>', "best AUC separating them from surface events"),
      ('<span style="color:#eda100">1,196</span>', "catalog events on the LF review list (lf_pct ≥ 0.95)")],
     "Sources: /data/wsd01/ak287/summit_eq_review; /data/wsd01/ak287/event_net/summit_depth.txt, summit_eq_su.txt; src/retrain/lf_score.py; final catalog lf_pct.",
     eyebrow="LF earthquakes")

FIGS17 = [("1_embedding.png", "First try: cluster QuakeXNet's own features",
           "QuakeXNet's 128 internal numbers collapse to ~3.7 effective dimensions inside the surface-event class; the second direction is confidence; clusters are unstable and split mainly by station count."),
          ("2_features.png", "Second try: physical features from the waveform",
           "21 Allstadt & Malone-style features give about 5× the within-cluster similarity gain of QuakeXNet's features on the same events (both beat chance); the effect is moderate."),
          ("3_k.png", "How many groups? Two",
           "k = 2 is best on similarity gain, silhouette and stability at once; k = 3–12 form a plateau."),
          ("4_groups.png", "The two groups: low- and high-frequency",
           "A purely spectral split (centroid 3.7 vs 10.5 Hz), not distance or station count; the high-frequency group peaks in late summer but includes 17% single-spike glitches."),
          ("5_types.png", "From clusters to named types",
           "Debris flow vs avalanche at St Helens is clear; rock fall vs avalanche ~0.7 on held-out episodes; blind test: avalanches 4/5, debris flows 8/15, rock falls 0/4, ice falls 0/5; catalog 'avalanche' calls mostly false."),
          ("6_infrasound.png", "Infrasound finds rock and ice falls",
           "Sound at ≥ 3 arrays within 10 s of the expected time fires for 11 of 18 rock/ice falls and 12 of 280 icequakes; about 20% of catalog surface events above M 1 are rock or ice falls."),
          ("7_summary.png", "What clustering can and cannot do",
           "Works: physical features, a low/high-frequency split, infrasound for rock/ice falls. Partly: avalanche vs rock fall, debris flows. Not yet: rock/ice falls from seismic alone, the avalanche label, types below M 0.")]
page("clustering.html", "Clustering", "ch15_clustering", FIGS17, "Clustering surface events: towards event types",
     "Inside the surface-event class: why the classifier's features cannot be clustered, what physical features find, and how far named types (rock fall, avalanche, debris flow) can go.",
     [('<span style="color:#2a78d6">k = 2</span>', "robust split: low- vs high-frequency surface events"),
      ('<span style="color:#d03b3b">0 of 9</span>', "rock and ice falls typed right in the blind test (seismic only)"),
      ('<span style="color:#1baf7a">11 of 18</span>', "rock/ice falls flagged by infrasound")],
     "Sources: data/su_clustering_output; data/su_features (k_sweep, k2_profile, k2_context); src/subtype; claims C70–C81.",
     eyebrow="Clustering")
