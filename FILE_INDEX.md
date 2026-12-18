# File index

Every script in this branch with the first line of its docstring (or header comment). Generated from the code; see [REPRODUCE.md](REPRODUCE.md) for how the pieces fit together.

## analysis/oneoff

| File | What |
|---|---|
| `add_embeds.py` |  |
| `add_tests.py` |  |
| `alt_entry.py` | Turn baz_<EID>.json into a gallery alt_locs entry (best point, 90% region for 5 deg azimuth error, rays). |
| `amp_cov.py` |  |
| `amp_ex.py` |  |
| `amp_ex2.py` |  |
| `atlas_amp.py` | Put the first-run AmpLoc locations (already in the atlas data blob) back on the Rainier atlas page. |
| `atlas_chk.py` | Add the 'Checks' band (v1 vs PNSN, why few located, px clock) to the Rainier atlas page. |
| `atlas_figs.py` |  |
| `atlas_figs2.py` |  |
| `aval_storm.py` | Are the small events before St Helens snow avalanches storm/noise driven? Compare su and non-su ("other") rises, |
| `baz_infra.py` | Back azimuths of the logR129 sound at each CC array (3 sensors, 14-58 m aperture) by frequency-domain |
| `baz_unc.py` |  |
| `bench_assoc_day.py` |  |
| `bench_read.py` |  |
| `bench_s2_day.py` |  |
| `bp_map.py` |  |
| `bp_t0.py` |  |
| `build_en.py` | Assemble the association explainer (explainer.html; index.html is the progress report, build_report.py): template.html + the blast example f |
| `build_standalone_en.py` | Standalone index.html: the claude.ai dashboard page (dash_page.html) with its data/*.csv embedded and a small |
| `chan.py` |  |
| `cmp.py` |  |
| `combo.py` |  |
| `combo2.py` |  |
| `das_t.py` |  |
| `das_w.py` |  |
| `dbg.py` |  |
| `dbg2.py` |  |
| `dbg3.py` |  |
| `dbg_iris.py` |  |
| `depth.py` |  |
| `detcount.py` |  |
| `dets_one.py` |  |
| `epcount.py` |  |
| `epochs.py` |  |
| `eq_su_comcat.py` |  |
| `fetch_esec327.py` |  |
| `glitch.py` |  |
| `hat.py` |  |
| `hearing_test.py` |  |
| `iso.py` |  |
| `js_tr.py` | MODES / KEYNAME |
| `lo2_attach.py` |  |
| `loc_infra.py` | Where must logR129 be for the infrasound arrivals to agree? |
| `loc_seis.py` | Seismic location of logR129 for comparison: (a) amplitude-decay grid fit on 2-8 Hz peak envelopes, |
| `locators_new.py` | Locators of surfcat's ESEC location test (/home/ak287/surfcat/scripts), wrapped for catalog events. The grid |
| `locators_old.py` | Locators of surfcat's ESEC location test (/home/ak287/surfcat/scripts), wrapped for catalog events. The grid |
| `lon_impact.py` |  |
| `long_diag.py` |  |
| `long_diag2.py` |  |
| `long_one.py` |  |
| `loud_infra_before_tail.py` | The loudest acoustic su: located with infrasound and shown in a gallery (10 Dec 2026). |
| `loud_methods.py` |  |
| `make_claims.py` | ---- catalog |
| `make_en.py` | Build dash_page_en.html from dash_page.html: English body block + targeted JS string edits. |
| `other_split.py` | Which "other" events rise before Rainier rock & ice failures: confident vs uncertain labels, eq vs noise |
| `parity.py` |  |
| `parity_s2_A.py` |  |
| `parity_s2_B.py` |  |
| `patch_fi.py` |  |
| `per_sta.py` |  |
| `qc_effect.py` | Effect of the station-QC drop (event_net.BAD_SPANS) on the tests: no drop / RUSH only / all QC spans |
| `redo.py` |  |
| `ref_3way.py` | Truth vs catalog seismic location vs automatic infrasound fix, on Rainier refs with array data (2020+). |
| `relabel_stream.v1.py` | Relabel catalog_v2 with the event-level classifier (QuakeXNet v13 + amplitude + pickers, event_net.py), one day |
| `run_some.py` |  |
| `sta16_compare.py` | All stations vs the 16 v3 stations: location error on the 197 real-location PNSN su (sta16_test). |
| `step2019.py` |  |
| `steps2.py` |  |
| `t_amp.py` |  |
| `t_xc.py` |  |
| `tau_grid.py` |  |
| `tau_week.py` |  |
| `time_feats.py` |  |
| `tri.py` |  |
| `trig_clogit.py` | Conditional logit (strata = event + its same-hour same-month referents): is sunshine/warming still linked to heard su |
| `tune_viz.py` |  |
| `v2_to_v3_count.py` |  |
| `v3_fix.py` |  |
| `v3_intro.py` | ---------------------------------------------------------------- v2 -> v3 explainer slides (0a-0c) |
| `v3_intro2.py` | ---------------------------------------------------------------- why v3, in detail (0a-0d) |
| `v3_map.py` | ---------------------------------------------------------------- where PNSN events were found / missed (map slides) |
| `v3_match_check.py` |  |
| `v3_stage2_summary.py` | match to v2 final by onset (nearest within 20 s) |
| `v3_steps.py` | ---------------------------------------------------------------- the v3 onset rule, step by step on the 0c group (0d1-0d6) |
| `weak_eq.py` |  |
| `win_err.py` |  |
| `write_results.py` |  |

## analysis/oneoff/ch7

| File | What |
|---|---|
| `px_clean_copy.py` | Which catalog px are blasts? A blast-vs-not score inside the px label (px_review.py: most non-blast px are noise or |

## analysis/oneoff/coh

| File | What |
|---|---|
| `gal.py` |  |
| `gal2.py` |  |
| `val.py` |  |

## analysis/oneoff/misfit_unc

| File | What |
|---|---|
| `run.py` | AmpLoc uncertainty from the grid misfit (P ∝ exp(-RSS/2σ²)) vs the station bootstrap, on the PNSN su references. |

## analysis/oneoff/qc

| File | What |
|---|---|
| `tr.py` |  |

## analysis/oneoff/review

| File | What |
|---|---|
| `build.py` |  |

## analysis/oneoff/translate

| File | What |
|---|---|
| `tr_csv.py` |  |
| `tr_page.py` |  |

## analysis/oneoff/v1pnsn

| File | What |
|---|---|
| `assoc_figs.py` |  |
| `blast_figs.py` |  |
| `ch10_figs.py` |  |
| `ch10_head.py` |  |
| `ch10_maps.py` |  |
| `ch10_new.py` | ---------------- 1: pipeline, figure-first ---------------- |
| `ch10_v1v2.py` |  |
| `ch10_valid.py` |  |
| `ch11_figs.py` |  |
| `ch12_figs.py` |  |
| `ch12_head.py` |  |
| `ch12_s1.py` |  |
| `ch12_s3_only.py` |  |
| `ch12_s4.py` |  |
| `ch12_s5.py` |  |
| `ch12_s5m.py` |  |
| `ch13_figs.py` |  |
| `ch13_s1.py` | glacier slide 1: where surface events are, with terrain, snouts, and event share vs ice area. exec'd from ch13_figs.py |
| `ch13_s1_only.py` |  |
| `ch13_s2.py` | glacier slide 2: how sharp are the locations? map of reference errors by river basin + hit rate per unit. exec'd from ch13_figs.py |
| `ch13_s2_only.py` |  |
| `ch13_s3.py` | glacier slide 3: side 'trends' with a changing vs a fixed station set; how each panel was made. exec'd from ch13_figs.py |
| `ch13_s3_only.py` |  |
| `ch14_figs.py` |  |
| `ch14_s3.py` | LF slide 3: (3a) what each number measures, on three example events; (3) how each number differs by label. exec'd from ch14_figs.py |
| `ch14_s3_only.py` |  |
| `ch14_s3a.py` | LF slide 3a: how the pick numbers are counted, station by station, for an earthquake and a summit 'eq' the model calls su |
| `ch14_s3a_only.py` |  |
| `ch15_figs.py` |  |
| `ch1_amploc.py` | AmpLoc how-it-works slide on one real reference event with a median AmpLoc error (same refit as dashboard/book/src/amploc_data.py). |
| `ch1_enveloc.py` | ENVELOC how-it-works slide on one real reference event (run in the enveloc env). Same call as src/locate/xcor.py. |
| `ch1_figs.py` | Intro slides before the v1-vs-PNSN matching: how QuakeXNet detects, where it ran, what came out, when events happen. |
| `ch1_pnsn.py` | Intro slide 5: the PNSN catalog used as the reference for v1 (map + counts). Same filters as fig_data.py. |
| `ch6_figs.py` |  |
| `ch6b_figs.py` |  |
| `ch6c_backup.py` |  |
| `ch6d_table.py` |  |
| `ch7_figs.py` |  |
| `ch7b_recipe.py` |  |
| `ch7c_why_noise.py` |  |
| `ch8_figs.py` |  |
| `ch8_s1.py` | ---------- 1: methods (figure-first, one real event) ---------- |
| `ch8_s1_only.py` |  |
| `ch9_alpha.py` |  |
| `ch9_figs.py` |  |
| `ch9_fitslides.py` | ---------------- a5a: the joint fit ---------------- |
| `ch9_head.py` |  |
| `ch9_new.py` | term colours: measured / from all events / from earthquake fit / from location |
| `ch9_s1.py` | ---------- 1: method (figure-first, same event as the location slide) ---------- |
| `ch9_s1_data.py` |  |
| `ch9_s1_only.py` |  |
| `ch9_s1a.py` |  |
| `ch9_s1b.py` |  |
| `ch9_s2a.py` |  |
| `ch9_s2b.py` |  |
| `checks.py` |  |
| `chk.py` |  |
| `clear_figs.py` |  |
| `conf.py` |  |
| `data_cm_figs.py` |  |
| `dt.py` |  |
| `fig_data.py` | v1 vs PNSN: per-event match/label at the real time and at 4 shifted times; metrics with bootstrap CIs. |
| `figs.py` |  |
| `fix1b.py` |  |
| `fix_figs.py` |  |
| `ghost_figs.py` |  |
| `loc_data.py` |  |
| `loc_figs.py` |  |
| `loc_robust.py` |  |
| `match.py` |  |
| `model_cards.py` |  |
| `pnsn_match.py` |  |
| `prof.py` |  |
| `prof2.py` |  |
| `px_data.py` |  |
| `px_figs.py` |  |
| `pxw_figs.py` |  |
| `retrain_figs.py` |  |
| `s4_only.py` |  |
| `search_figs.py` |  |
| `sections.py` | Contents slide + one section-break slide per section (current section highlighted, no numbers). |
| `shift_figs.py` |  |
| `snr_chk.py` | SNR-matched comparison: restrict all groups to SNR 10-40 and recompute dur, fi medians |
| `start_peak_stats.py` |  |
| `v1v2_data.py` |  |
| `v2_timing.py` |  |
| `wave_figs.py` |  |
| `why_cost.py` |  |

## analysis/oneoff/valdash

| File | What |
|---|---|
| `tr.py` |  |

## analysis/oneoff/wes

| File | What |
|---|---|
| `corr_spread.py` | Per-station spread of the coda ratios behind the method-3 corrections (AmpLoc get_coda_corr, same inputs as calc-corrections). |
| `env_v1.py` | v1 ENVELOC (src/locate_events.py preprocess_and_locate) on uw62169196, and v2 ENVELOC from the catalog's env.npz. |
| `fetch.py` | Raw waveforms (all channels) for uw62169196 at every AmpLoc / v1-detecting station, 09:00:00-09:10:00 UTC. |
| `ladder.py` | AmpLoc on uw62169196: reproduce v1, then add each v2 change one at a time. -> ladder.csv, amps_*.csv |
| `ladder2.py` |  |
| `slides.py` | Slides for Wes Thelen: the 4_disagree reference event (PNSN uw62169196), v1 ENVELOC and AmpLoc step by step, the AmpLoc |

## analysis/oneoff/xl

| File | What |
|---|---|
| `dup_look.py` |  |
| `gallery.py` | Gallery: 12 random events seen on >= 8 of the 17 selected stations that Wes did not label, next to 4 Wes-labelled events. |
| `gallery2.py` | Gallery 2: sub-events after splitting with n_core >= 5 that Wes did not label (12 random), next to 4 Wes-labelled ones. |
| `match.py` |  |
| `match2.py` | Wes labels vs. the week's events: all 33 stations vs. the selected 17. Shifted-time null for each. |
| `match3.py` | Wes labels vs. sub-events after splitting: is n_core (stations sharing the dominant transient within 12 s) a better cut than n_sta? |
| `split_check.py` |  |
| `sta_fig.py` | Station selection slide: map (20 km, groups, road, proposed set) + years installed + night noise. |

## dashboard

| File | What |
|---|---|
| `basemap.py` | pixel size (m) at lat ~46.85, z11 |
| `build_data.py` | Build dashboard data (data.json) + hillshade basemap (basemap.jpg). |
| `make_standalone.py` | Inline data + basemaps into one self-contained HTML that opens from disk (file://). |

## dashboard/association

| File | What |
|---|---|
| `build.py` | Assemble the association explainer (explainer.html from template.html, English explainer_en.html from template_en.html; index.html is the pr |
| `build_report.py` | Assemble the progress report (2 Oct - now) into dashboard/association/index.html: report_template.html + numbers |

## dashboard/aval_blind

| File | What |
|---|---|
| `build.py` | Avalanche Blind Labels: 40 winter su (src/subtype/aval_blind.py) under page codes B01..B40, with P(avalanche), the |

## dashboard/aval_review

| File | What |
|---|---|
| `build.py` | Avalanche Review: catalog su with a high storm-avalanche probability (C145, P > 0.5) next to M-matched low-P controls, on |

## dashboard/big_picture

| File | What |
|---|---|
| `build.py` | Assemble the big-picture page: template.html + data/big_picture.json (export_data.py) + the basemap crops, inlined |
| `export_data.py` | Numbers for the big-picture page (dashboard/big_picture): when and where Rainier's surface events happen, from the |
| `export_glaciers.py` | Glacier outlines for the big-picture page (dashboard/big_picture): every glacier on Mount Rainier, and real outlines |
| `export_hypsometry.py` | Where on Rainier the ice was lost: glacier area by elevation band and by flank, 1970 / 2015 / 2021, for the |

## dashboard/book

| File | What |
|---|---|
| `build.py` | Presentation book: existing dashboards arranged as pages, in committee-talk order. |

## dashboard/book/src

| File | What |
|---|---|
| `amploc_data.py` | Real-event data for the AmpLoc book page (src/amploc.html): five PNSN-located reference events refitted with |
| `explosions_page.py` | Book pages for chapter 2 (problem with the explosions). Embeds slide figures from dashboard/book/figures/<folder> |
| `lit_clustering.py` | Unsupervised clustering of seismic signals: the 18 studies reviewed on 30 Nov 2026 (full texts where open; abstracts, |
| `source2_figs.py` | Slide figures 14-24 of the book chapter 'Source features': full instrument response, site terms per sensor epoch, |
| `source2_page.py` | Book page for chapter 16 (source features), steps 1b-4: full instrument response, site terms per sensor epoch, the |
| `source3_figs.py` | Slide figures 25-30 of the book chapter 'Source features': what the clustering literature checks, and four checks of |
| `source3_page.py` | Book page for chapter 16 (source features), step 5: are the source clusters different sources? Literature review of |
| `source_figs.py` | Slide figures for the book chapter 'Source features', step 1 (path + site model): dashboard/book/figures/ch16_source/. |
| `source_page.py` | Book page for chapter 16 (source features), step 1: removing the path and the site. Embeds the slide figures of |

## dashboard/cluster_explainer

| File | What |
|---|---|
| `build.py` | Data for the su clustering explainer (catalog v3): data/explain.json. |
| `build_features.py` | Data for the "48 clues" section of the su clustering explainer: data/features.json. |
| `build_pathsite.py` | Data for the "removing the path and the site" section of the su clustering explainer and the book chapter 16: |
| `build_sample.py` | Data for the "sample and window" section of the su clustering explainer: data/sample.json. |
| `build_source2.py` | Data for the book chapter 16 slides 14+ and the explainer: full response, sensor-epoch site terms, step-2 source |

## dashboard/drift_review

| File | What |
|---|---|
| `build.py` | Blind review page for the labeller drift check (index.html = template.html + data). Only the codes and figures go |

## dashboard/heard_events

| File | What |
|---|---|
| `build_data.py` | Pack heard_profile results + basemaps for the Heard Surface Events page (9 Dec 2026). |

## dashboard/helicorder

| File | What |
|---|---|
| `export.py` | Data for the helicorder dashboard (dashboard/helicorder): one week of CC/UW stations at Mount Rainier with the |
| `make_station_lists.py` | Station lists for the helicorder week, the same way daily_detection_dynamic.fetch_active_stations builds them |
| `prefetch.py` | Download every station-day of the helicorder week (?H? channels, EarthScope token) into iris_cache/NET.STA/DATE.mseed. |
| `run_pipeline.sh` | Rebuild the helicorder dashboard data for one week (dates set in make_station_lists.py, prefetch.py and export.py). |

## dashboard/interview

| File | What |
|---|---|
| `build.py` | Assemble the interview dashboard: template.html + data.json (build_data.py) -> index.html. |
| `build_data.py` | Data for the interview dashboard (dashboard/interview): five panels on the Rainier surface-event catalogue. |

## dashboard/labelling

| File | What |
|---|---|
| `build.py` | Assemble the explainer page: template + app.js + data (summary.json, example traces trimmed to the display range, |

## dashboard/live

| File | What |
|---|---|
| `run_live.sh` | Rebuild dashboard/live/index.html every 20 minutes while the relabel and location runs go on. |
| `update.py` | Live dashboard of the relabel and location runs: dashboard/live/index.html, rebuilt every pass of run_live.sh. |

## dashboard/location_methods

| File | What |
|---|---|
| `build.py` | "How the events were located": ENVELOC and AmpLoc, as they were run for the Rainier Surface Event Atlas. |

## dashboard/long_su

| File | What |
|---|---|
| `build.py` | Long su Atlas: the sampled su with network envelope duration > 70 s (src/subtype/long_su.py), on the reference gallery's |

## dashboard/loud_su

| File | What |
|---|---|
| `build.py` | Heard su Atlas: the su heard on >= 8 infrasound arrays (src/subtype/loud_infra.py), on the reference gallery's page |

## dashboard/model_report_card

| File | What |
|---|---|
| `build_standalone.py` | Standalone index.html: the claude.ai dashboard page (dash_page.html) with its data/*.csv embedded and a small |

## dashboard/multi_review

| File | What |
|---|---|
| `build.py` | Multi-Event Review for the user: 40 su (src/stations/multi_review.py) under codes M01..M40 -- one event in surges, or |

## dashboard/noah_brief

| File | What |
|---|---|
| `assoc_demo.py` | Association worked example for the Noah brief: 40 minutes of real station detections (28 Jul 2020) run through |
| `bench_latency.py` | Real-time latency and association cost for the implementation section (amploc env). |
| `bench_stage1.py` | Stage-1 compute benchmark for the implementation section: one station-day (UW.RCM, 2020-07-28, HH 100 Hz) through |
| `build.py` | Meeting brief for Noah Harper (PNSN/CVO): real-time use of the Rainier event classifier. |
| `examples.py` | Real worked examples for the Noah brief: four PNSN-matched events run through stage 1 exactly as the catalog did. |
| `stage2_demo.py` | Stage-2 (event classifier) worked example for the Noah brief. |

## dashboard/ps_review

| File | What |
|---|---|
| `build.py` | Quake-Like Review for the user: 28 tier-A events (src/stations/ps_review.py) under codes Q01..Q28 -- does the record |

## dashboard/qa

| File | What |
|---|---|
| `build_locsta.py` | data/locsta.json for the 'loc-stations' card: location error of the real-location PNSN su with all stations vs the |
| `build_tierd.py` | Data for the Q&A dashboard's tier-D question: real example groups (kept vs dropped by the 12 s onset rule) with |
| `build_window.py` | Data for the Q&A card on where to place the onset window: envelope picks of three real groups from Wes's week |

## dashboard/ref_gallery

| File | What |
|---|---|
| `build_data.py` | Pack every reference rockfall, ice fall, snow avalanche and rock-ice avalanche for the Reference Gallery page (9 Dec 2026): |
| `build_zoom.py` | High-resolution map layers for the gallery's zoomable map (10 Dec 2026). |

## dashboard/slides/wes_clustering

| File | What |
|---|---|
| `features_slide.py` | One slide PNG: the 7 reduced envelope features used for clustering and scoring (physics_lab), with one real |
| `figs.py` | Figures for the Wes clustering deck (12 Dec 2026): continuum, duration at equal size, scored references, one high-P vs |

## dashboard/slides/wes_qc

| File | What |
|---|---|
| `figs.py` | Figures for the Wes QC slides (18 Dec 2026): one surging high-P event vs one low-P window that holds separate events |

## dashboard/small_review

| File | What |
|---|---|
| `build.py` | Blind review page for the v3 / v13 disagreements (index.html = template.html + data; src/trends/small_review.py |

## dashboard/station_map

| File | What |
|---|---|
| `build.py` | Station map animation: which stations QuakeXNet ran on, month by month, 2010-2025. |

## dashboard/station_qc

| File | What |
|---|---|
| `build.py` | Data for the Rainier Station QC page (index.html = template.html + data). Refreshes the parts that follow the QC |

## dashboard/summit_eq_review

| File | What |
|---|---|
| `build.py` |  |

## dashboard/training_data

| File | What |
|---|---|
| `build.py` | Build dashboard/training_data/index.html: template.html + data.json (src/retrain/export_training_data.py) + the |

## dashboard/trends

| File | What |
|---|---|
| `build.py` | Data for the Rainier event trends page (index.html): the detection network over time next to the raw event counts, |

## dashboard/volcanoes

| File | What |
|---|---|
| `build.py` | Data for the Cascade volcano comparison page (index.html): the transfer test of src/retrain/other_volcanoes.py |

## dashboard/wes_labels

| File | What |
|---|---|
| `build.py` | Surface Event Labels for Wes: 100 su (src/subtype/wes_blind.py) under page codes W001..W100, with P(avalanche) and the |

## data/label_rules

| File | What |
|---|---|
| `apply_summit.py` |  |
| `build_labeled.py` | For every PNSN-labelled event, collect per-station, per-class QuakeXNet scores from raw detections. |
| `build_mislabel.py` | Continuous uncertainty and mislabel score. |
| `build_raw.py` | Concatenate all raw per-station QuakeXNet detections into one parquet (per year, then merged) |
| `build_review_list.py` | (a) calibrate the winning score (margin_x_sqrtn) to P(label correct) with isotonic regression fit on 2010-18, |
| `build_summit.py` | Per-station class scores for located catalog events within 5 km of the summit (all years). |
| `export_assoc_example.py` |  |
| `export_catalog_v2.py` | Data for the labelling dashboard's "new catalog" stage (9) -> data/label_rules/catalog_v2.json, and refreshes the |
| `export_env_example.py` | Envelope of the association example (uw evid 30148) for the "Group A: real or ghost?" section of |
| `export_gpu_rerun.py` | Data for dashboard stage 4d (GPU re-run of detection) -> data/label_rules/gpu_rerun.json |
| `export_merge_example.py` | Export for the "Fix 1: station-overlap merge" dashboard section (dashboard/association): the overlap-only merge |
| `export_shift_test.py` | Export the onset-position shift test (src/review/shift_test/) and the training-window facts behind it |
| `export_story.py` | Data for the "Kahani" timeline in dashboard/association (one figure per step). amploc env, run from the repo root. |
| `fetch_examples.py` | Fetch waveforms for a handful of example events, rerun QuakeXNet on them and save compact traces for the |
| `find_assoc_example.py` |  |
| `ghost_count.py` | Ghost groups: does an association make extra >=3-station "events" next to a real PNSN event? |
| `merge_energy.py` | Merge rule against ghost groups (see ghost_count.py). Base = the new association: peak key, W60, one vote per |
| `merge_rule.py` | Merge rule against ghost groups (see ghost_count.py). Base = the new association: peak key, W60, one vote per |
| `phase2_analyze.py` | Phase 2 analysis: test detection thresholds, SNR filtering, adaptive (background-relative) thresholds, |
| `phase2_assoc_blind.py` | Step 1: origin-blind association. Simulate production association (gen_com_events_v3: anchor on earliest detection, |
| `phase2_combo.py` | Phase 2 combos: peak-time association stacked with SNR weighting / SNR filter; fixed windows chosen from phase2_analyze. |
| `phase2_fetch.py` | Phase 2 data: re-run QuakeXNet around a stratified sample of PNSN-labelled events (2010-2022, pnwstore) and keep |
| `phase2_training_overlap.py` | Step 2: which Phase 2 sample events were in QuakeXNet v3 training/test (approximate saved split, see |
| `phase3_analyze.py` | Phase 3: origin-blind SNR. Repeat the Phase 2 origin-blind association (peak key, W60) but measure each detection's |
| `phase3_env_utils.py` | Helpers for phase3: SNR from the 1 s mean-square envelope (phase3/env), matching phase2_fetch.snr when given its windows. |
| `phase3_fetch_env.py` | Phase 3 data: re-fetch the Z waveforms behind the Phase 2 events and keep a compact energy envelope, so SNR can be |
| `rules.py` | Event-label aggregation rules: turn per-station QuakeXNet scores into one event label. |
| `run_assoc_variants.py` | Phase 1: does the association rule lose the right class at noisy stations (the FMW case)? |
| `run_confidence.py` | Location-free "uncertain" flag for event labels, plus a closer look at sum_prob vs the current rule. |
| `run_px_timing.py` | Do px events follow blasting hours (weekday 08-17 Pacific)? Split by how unanimous the px vote is, |
| `run_rules.py` |  |
| `run_uncertainty.py` | Systematic test of location-free uncertainty measures for the sum_prob event label. |

## models/quakexnet_v14_logspec

| File | What |
|---|---|
| `run.sh` | v14 = v13 settings with the dB spectrogram input (--logspec); C51 |

## runs

| File | What |
|---|---|
| `after_v6.sh` |  |
| `gate_v5_run.sh` |  |
| `step3_run.sh` |  |
| `v10_run.sh` | v10 = v6 recipe + cleaned noise (noise_clean.py) with Rainier noise share 0.5; v11 = same, PNWML noise only |
| `v12_run.sh` | v12 = v6 recipe (velocity data, bury) + class-matched burial SNR + E/N dropout/rotation + clean/buried consistency |
| `v13_run.sh` | v13 = v6 recipe (velocity data, bury 0.5) + curated short summit su (summit_su.py, capped 600/station for train/val) |
| `v7_run.sh` |  |

## runs/bench

| File | What |
|---|---|
| `run.sh` | Rainier benchmark (src/retrain/bench.py); resumable: fetch skips existing wave/*.npz; delete a partial picks.csv before rerun |

## runs/catalog_v3

| File | What |
|---|---|
| `run.sh` | Catalog v3, step 1 (24 Nov 2026): 16-station network (GNOB dropped 24 Nov: noisy ridge site per Wes; PR05 covers that side) (LON on HH), 201 |
| `run_best15.sh` | v3 split with the window placed where it catches most stations (--mode best) and 15 s width (user, 25 Nov). Old 12 s/first split untouched. |

## runs/cluster

| File | What |
|---|---|
| `run.sh` |  |

## runs/cluster_v3

| File | What |
|---|---|
| `run.sh` | Clustering features for catalog v3 (src/cluster/su_cluster.py --v3): fetch the 12-min windows (16 v3 stations), then features. |

## runs/coherence

| File | What |
|---|---|
| `run.sh` | Station coherence + near-station P/S for all catalog v3 events (src/stations/coherence.py). Resumable. |

## runs/event_net

| File | What |
|---|---|
| `run.sh` | event-level classifier (src/retrain/event_net.py); resumable: fetch skips existing npz; delete a partial picks.csv before rerun |

## runs/event_net_summit

| File | What |
|---|---|
| `rerun_snr.sh` | rerun qxn (new 2 s RMS SNR) on train/test A and summit B, then fair; old qxn.csv kept as qxn_peakmed.csv |
| `run.sh` | test B of the fair evaluation (event_net.py fair); resumable; delete a partial picks.csv before rerun |

## runs/event_net_v3

| File | What |
|---|---|
| `run.sh` | old model (v3) through the same event-level pipeline, for the comparison dashboard |

## runs/fmwfix

| File | What |
|---|---|
| `run.sh` | FMW 2025: 39 days that were 'insufficient' in the GPU run but are complete in the shared IRIS cache now (24 Nov 2026). |

## runs/helens

| File | What |
|---|---|
| `run_2025.sh` | After the IRIS prefetch: detection on Feb-Nov 2025 from the cache, then events and the stack. |
| `run_cached.sh` | Detection on the 2023 - Jan 2025 station-days already in the IRIS cache (prefetch); 2025 waits for IRIS's daily quota. |
| `run_detect.sh` | v13 as a detector on the St Helens core stations, only on the needed days (station lists in /data/wsd01/ak287/helens/lists). Resumable. |
| `run_retry.sh` | Retry of the 2023-25 station-days IRIS refused for rate limiting (run 1 used 8 I/O threads). Resumable. |

## runs/helicorder

| File | What |
|---|---|
| `make_station_lists.py` | Station lists for the helicorder week, the same way daily_detection_dynamic.fetch_active_stations builds them |
| `prefetch.py` | Download every station-day of the helicorder week (?H? channels, EarthScope token) into iris_cache/NET.STA/DATE.mseed. |

## runs/helicorder_sel

| File | What |
|---|---|
| `run_relabel.sh` |  |
| `run_v5.sh` | Helicorder week on the 17-station network with UW.LON on HH: association -> split -> dedup -> stage 2 (17 stations) -> export. |
| `run_v6.sh` | Helicorder week on the 16-station network (GNOB dropped 24 Nov, Wes): association -> split -> dedup -> stage 2 (16) -> export. |

## runs/locate

| File | What |
|---|---|
| `run_2023.sh` | Catalog locations for 2023-2025 (IRIS reads via relabel_stream, shared iris_cache), su/px only (ids_supx_2023_2025.csv |
| `run_extract.sh` | Stage 1 of the catalog locations (src/locate/extract.py) for 2010-2022 (pnwstore); IDS=<csv> keeps only those events (su/px). |
| `run_follow.sh` | Stages 2 (xcor.py, enveloc env) and 3 (locate.py, surface env) behind the extraction: every 20 min, on every day |
| `run_redo.sh` | Catalog locations for 2023-2025 (IRIS reads via relabel_stream, shared iris_cache), su/px only (ids_supx_redo203.csv |

## runs/locate/uncert

| File | What |
|---|---|
| `run_full.sh` | Location uncertainty (src/locate/uncert.py boot, 50 draws, no new enveloc XCOR) for every located event, 2010-2025. |
| `run_ref.sh` | Location uncertainty (src/locate/uncert.py) for the reference events (PNSN su/px and ESEC matched to the catalog, |
| `run_ref_boot.sh` | Rerun only the boot stage for the reference events (after the combo / NaN-draw fix), then calibrate. |

## runs/locate_v3

| File | What |
|---|---|
| `run.sh` | Locations for catalog v3 (558,236 events, every label), same methods as the v2 catalog locations (src/locate: |

## runs/locate_v3fix

| File | What |
|---|---|
| `test.sh` | Window-timing fix test (2 Dec 2026): ESEC days + 2025-08-11, same setup as locate_v3/run.sh plus the fix options. |

## runs/locate_v3fix_loud

| File | What |
|---|---|
| `test.sh` | Window-timing fix test (2 Dec 2026): ESEC days + 2025-08-11, same setup as locate_v3/run.sh plus the fix options. |

## runs/lonfix

| File | What |
|---|---|
| `run.sh` | UW.LON on HH (the station lists chose ENZ, an accelerometer, from mid-2019): detection + envelopes, then swapped in. |
| `run2.sh` | Retry the LON days that hit the EarthScope rate limit, from the shared token-fetched cache; then swap LON into the |

## runs/other_volcanoes

| File | What |
|---|---|
| `run.sh` | other_volcanoes.py pipeline; resumable (fetch skips wave/<id>.npz, qxn skips qxn/<id>.csv) |

## runs/pick_summit

| File | What |
|---|---|
| `run.sh` |  |

## runs/pick_train

| File | What |
|---|---|
| `run.sh` |  |

## runs/regen_2026-11-10

| File | What |
|---|---|
| `run.sh` | Regenerate everything downstream of the 2026-11-10 station QC (gain_low / gain_high / excess rules, src/retrain/station_qc.py): |
| `run2.sh` | Second pass for the 147 days added by the QC bridge rule (redo_days_2026-11-10b.txt): waits for run.sh (REGEN_DONE), |
| `sizes_early.sh` | station history (usable days under the new QC) then event sizes, ahead of the location step; marks STEP3_DONE. |

## runs/relabel

| File | What |
|---|---|
| `full_run.sh` | Full relabel of catalog_v2 (src/retrain/relabel_stream.py). Resumable: rerun this script; finished days are skipped. |
| `test_day.sh` | 1-day test of src/retrain/relabel_stream.py: stream the day, then rerun 60 of its events through the old |
| `test_day2.sh` | 1-day test of src/retrain/relabel_stream.py: stream the day, then rerun 60 of its events through the old |

## runs/relabel_v3

| File | What |
|---|---|
| `run.sh` | Stage 2 for catalog v3, split rebuilt 25 Nov with --mode best --tau 15 (16 stations; GNOB dropped, LON on HH): stream every v3 event (only t |

## runs/relabel_v3_first12

| File | What |
|---|---|
| `label.sh` |  |
| `run.sh` | Stage 2 for catalog v3 (16 stations; GNOB dropped, LON on HH): stream every v3 event (only the 16 stations are read), |

## runs/summit_su

| File | What |
|---|---|
| `build.sh` |  |
| `run.sh` |  |

## runs/tiers_2024_08

| File | What |
|---|---|
| `run.sh` | August 2024 on two networks: s17 (selected 17) and c8 (8 core stations, 2010-2025); association -> split -> dedup. |

## runs/tiers_2024_10

| File | What |
|---|---|
| `run.sh` | October 2024 on two networks: s17 (selected 17) and c8 (8 core stations, 2010-2025); association -> split -> dedup. |

## runs/trends

| File | What |
|---|---|
| `noise_days_run.sh` |  |

## runs/trends/det_v13

| File | What |
|---|---|
| `run.sh` | v13 as a continuous detector (velocity input) on 16 sample days, all stations; compare with data/detection_gpu (v3) |

## runs/trends/fixed_loc

| File | What |
|---|---|
| `run.sh` | Fixed-station (2010 set) relocation of the old-rule events (src/trends/fixed_loc.py). Resumable. |

## runs/trends/lo2_lowfreq

| File | What |
|---|---|
| `run.sh` |  |
| `run_eqpx.sh` | does a 2 Hz high-pass keep PNSN eq (<= 20 km, 1200 random) and px (any distance, all) recognisable at RCS/LO2? |

## runs/trends/old_labels

| File | What |
|---|---|
| `run.sh` | Step 3: Z-only old-site labels (src/trends/old_labels.py) for every event >= 3 old sites detected, then labels.csv. |

## runs/trends/v13_probe

| File | What |
|---|---|
| `run.sh` |  |

## src

| File | What |
|---|---|
| `amploc_pnw.py` | amploc CLI with the PNWstore wave_source adapter installed. |
| `amploc_pnwstore.py` | PNWstore wave_source adapter for amploc. |
| `amploc_results.py` | amploc_results.py -- Phase 6/7: pull Amploc locations back out and compare |
| `app.py` | app.py |
| `associate_catalog.py` | associate_catalog.py |
| `bench_detection_gpu.py` | Check that daily_detection_gpu.py reproduces the original CPU annotate, and time both, on a few station-days. |
| `build_catalog.py` | build_catalog.py |
| `check_missed_events_v2.py` | check_missed_events_v2.py |
| `check_missed_recovery.py` | check_missed_recovery.py |
| `compare_detection_gpu.py` | Compare daily_detection_gpu.py output with the original logs for the same days. |
| `custom_daily_detection.py` | daily_detection.py |
| `custom_generate_common_events.py` |  |
| `daily_detection_dynamic.py` | daily_detection_dynamic.py |
| `daily_detection_gpu.py` | daily_detection_gpu.py |
| `detect.py` | we want to smoothen out the probabilities here. |
| `envelope_pass.py` | envelope_pass.py |
| `gen_com_events_v3.py` | gen_com_events_v3.py |
| `load_model.py` | load_model.py |
| `locate_events.py` | locate_events.py |
| `make_completeness_dashboard.py` | make_completeness_dashboard.py |
| `make_network_map.py` | make_network_map.py |
| `quakexnet.py` |  |
| `relabel_ties.py` | relabel_ties.py |
| `response.py` | Instrument response removal to ground velocity, shared by the retraining set builders and the detector. |
| `run_amploc_batch.py` | run_amploc_batch.py -- batch Amploc amplitude locations over a QuakeXNet catalog. |
| `run_calc_catalog_chunked.py` | Segfault-resistant driver for `amploc calc-catalog`. |
| `run_catalog_v2_after_env.sh` | Waits for envelope_pass.py to finish, then builds the merge catalog and validates it. |
| `run_common_dets.sh` |  |
| `run_detection_sequential.py` | run_detection_sequential.py |
| `run_full_sweep.sh` | FULL CATALOG SNR-threshold sweep: all 128,541 enveloc-located events. |
| `run_phase5.sh` | Phase 5: full su-class batch. Detached; resumable (re-run to continue). |
| `run_pipeline.sh` | Detached Amploc pipeline: Phase 3 (finish) -> Phase 4 -> optional Phase 5. |
| `run_snr_sweep.py` | Locate every event at SEVERAL signal-to-noise thresholds and store all of them. |
| `run_stage_chan.sh` | Loose + channel-history fix, on the PRE-2018 events only (the half the loose |
| `run_stage_d100.sh` | Stage D at n=100 instead of n=5. |
| `run_stage_d369.sh` | Stage D at n=400 with freq = [3, 6, 9]. |
| `run_stage_d400.sh` | Stage D at n=400 with the 2026-09-07 fixes applied. |
| `run_stage_gapfix.sh` | Verification run for the data-gap fix (amp_processing.get_processed_stream now |
| `run_stage_loose.sh` | Loose / no-gate run: an amploc location for EVERY enveloc-located event. |
| `run_stage_nogate.sh` | Loose + channel-history fix, on the PRE-2018 events only (the half the loose |
| `run_stage_sta.sh` | Loose + channel-history fix, on the PRE-2018 events only (the half the loose |
| `run_stage_sweep.sh` | SNR-threshold sweep on the 400-event sample, all optimizations on. |
| `run_su_features.py` | Extract physical waveform features for Mount Rainier `su` events. |
| `run_year.py` |  |
| `spearman_network_test.py` | spearman_network_test.py |
| `su_crosscorr.py` | Waveform cross-correlation validation for Mount Rainier `su` clusters. |
| `su_describe_k2.py` | Describe the k=2 partition of the physical `su` feature space. |
| `su_features.py` | Physical waveform features for Mount Rainier surface (`su`) events. |
| `su_k2_context.py` | Context for the k=2 `su` partition: what the two clusters look like, where and |
| `su_sweep_k.py` | Sweep the number of clusters k for the physical `su` feature space. |
| `su_waveforms.py` | Waveform fetching and cleaning for Mount Rainier surface (`su`) events. |
| `validate_catalog.py` | validate_catalog.py |

## src/catalog

| File | What |
|---|---|
| `final_catalog.py` | The final Mount Rainier event catalog, 2010-2025: one row per event with time, label and confidence, network, |
| `validate_v3_pnsn.py` | catalog_v3 against PNSN (3 Dec 2026): the same check as the final (v2) catalog (scratchpad v1pnsn/pnsn_match.py, ch10 |

## src/cluster

| File | What |
|---|---|
| `redundancy_v3.py` | What are the surface events? Step 3 (catalog v3): do the k=4 boxes survive when every idea gets one vote? |
| `su_cluster.py` | What are the surface events? Step 1: physical features for a large, honest sample of catalog su (plus eq and noise |
| `sweep_v3.py` | What are the surface events? Step 2 (catalog v3): choose k on the physical features of su_cluster.py --v3. |

## src/helens

| File | What |
|---|---|
| `helens.py` | Precursors of big surface events at Mount St Helens: the Rainier test (src/precursors) repeated at a second volcano. |

## src/locate

| File | What |
|---|---|
| `a4.py` | The surface-event picker a4 (surfcat SuSpecPicker, seeds 0-2) as surfcat's ESEC location test runs it |
| `amploc_fast.py` | Fast, standalone reproduction of AmpLoc's corrected station amplitudes and grid location. |
| `amploc_fast_verify.py` | Verify amploc_fast against AmpLoc on the surfcat ESEC Rainier events. |
| `enveloc_tune.py` | Can ENVELOC locate surface events better? Test the factors we control, without fooling ourselves (ledger C84). |
| `envmethods.py` | Envelope-based location inputs, as surfcat's ESEC test computes them (scripts/esec_enveloc.py envelopes, |
| `esec_check.py` | Check the catalog location pipeline against surfcat's ESEC location test (49 events with a reference location). |
| `esec_truth.py` | Surface-event location accuracy against ESEC (independently located Rainier mass movements, 2010-2025), every |
| `extract.py` | Location inputs for catalog events, one day at a time (stage 1 of the catalog locations; locate.py is stage 2). |
| `fix_check.py` | Window-timing fix (extract.py AMP_GRID=dense, ENV_PRE=40; locate.py windows from the envelope onset): old v3 run vs the |
| `grid_snap.py` | How much of ENVELOC's error is the grid? Measured on the real reference events, not random points. |
| `locate.py` | Every location of every catalog event extract.py and xcor.py prepared (stage 2), one day at a time. |
| `locators.py` | Locators of surfcat's ESEC location test (/home/ak287/surfcat/scripts), wrapped for catalog events. The grid |
| `uncert.py` | Location uncertainty of every method for the catalog locations locate.py wrote (stage 3b), one day at a time. |
| `xcor.py` | env-loc (enveloc XCOR) locations from the envelopes extract.py saved (days/<date>/env.npz), one day at a time. |

## src/magnitude

| File | What |
|---|---|
| `magnitude.py` | A magnitude for every catalog event that does not slide with the network. |
| `magnitude_v3.py` | Magnitudes for catalog v3, with the calibration of magnitude.py (coefs.json, fitted on the v2 catalog) applied unchanged. |

## src/precursors

| File | What |
|---|---|
| `export_dash.py` | Flat tables for the precursors dashboard (Rainier Precursors, a Data artifact) from data/precursors/stack.json. |
| `precursor_detect.py` | Is the precursory rise real, or do we just hear tiny events better near an active source? (open item 2) |
| `precursor_mags.py` | Precursors with magnitudes (magnitude/magnitudes.parquet): the precursors.py targets, near the source (< R_NEAR km). |
| `precursor_storm.py` | Is the build-up before big Rainier failures a shared weather trigger (storm, rain, freeze-thaw) rather than a slope |
| `precursor_weather.py` | Does hourly weather explain the precursor rise before big Rainier rock & ice failures? (follow-up to C67, C68) |
| `precursor_where.py` | What else rises before big Rainier rock & ice failures, and where? (follow-up to precursor_storm.py, ledger C67) |
| `precursors.py` | Precursors of big surface events at Mount Rainier: are small events more frequent in the hours to weeks before a |

## src/retrain

| File | What |
|---|---|
| `add_lon_hh.py` | Add UW.LON to the detecting stations of catalog_v2 events from 2019-06-20, from the detection rerun on its HH |
| `bench.py` | Rainier benchmark: eq / px / su / noise traces at Rainier stations, 2021-2022 (no model trained on them), each |
| `bench_relabel_cost.py` | How long would relabelling catalog_v2 (2010-2025) with the event-level model take? Times each stage on real data. |
| `build_dataset.py` | Build the QuakeXNet retraining set: long traces with known onsets, so training windows can put the onset anywhere. |
| `comp_shortcut.py` | Component shortcut test: training su has E/N only ~41% of the time vs px ~71%, so "3-comp -> px" is learnable. |
| `coverage_diag.py` | Does training-set coverage fix the event model's weak eq/px -> su errors? Diagnostic, not a deployment. |
| `dash_data.py` | CSV tables for the model report-card dashboard (old v3 vs new event-level classifier), from the fair-eval |
| `deep_score.py` | p_deep: how much a summit su looks like a PNSN earthquake below sea level. A ranking score for review, not a label. |
| `esec_onsets.py` | Onsets for the extra ESEC surface events (curated_esec_catalog_for_retraining.csv) with the locked surfcat v4 |
| `eval_snr.py` | su/px confusion vs SNR on the held-out test split: each test event window is buried in PNWML noise |
| `evaluate.py` | Compare the deployed QuakeXNet v3 with a retrained model on the held-out test split (2021-2022 events). |
| `event_net.py` | Event-level (network) classifier: QuakeXNet per-station probabilities + picker + amplitude + time features over |
| `export_cause_waveforms.py` | Waveforms for the "root cause" chapter (Oct 29-30) of the progress report (dashboard/association): how px_diag.py |
| `export_testsets.py` | Numbers for the "Test datasets" box of the progress report (dashboard/association): what each QuakeXNet test |
| `export_training_data.py` | Numbers for the training-data page of the event-level classifier (dashboard/training_data): what the deployed model |
| `export_waveforms.py` | Example waveforms for the "Checks before deploying" chapter of the progress report (dashboard/association): one |
| `final_labels.py` | Final catalog labels: the deployed event model's labels (live labels) with the px clean-up applied (px_clean.py, |
| `gate_compare.py` | Summit gate: px share px/(px+su) and su counts per station, over the station-days every run covers. |
| `label_qc_test.py` | Before adding label-only station QC: how many final labels change if a degraded station is left out of the event |
| `lf_flag.py` | Which summit su could be low-frequency earthquakes? A flag, not a relabel. |
| `lf_score.py` | p_lf: how much a summit su looks like the PNSN summit earthquakes the deployed model calls su (lf_flag.py). |
| `noise_clean.py` | Flag noise windows (PNWML noise.h5 and Rainier rainier_noise.h5) that are not clean noise; see noise_diag.py. |
| `noise_diag.py` | Why does Rainier noise (rainier_noise.py) make v8 worse than v6? Diagnostics, no training. |
| `other_volcanoes.py` | Transfer test: the per-station QuakeXNet (v13, and the old production v3) on surface events at Cascade volcanoes other |
| `pick_analyse.py` | Analyse pick_summit.py output: picker probabilities, S-P times and moveout for summit px / su / eq vs training px / su / eq. |
| `pick_summit.py` | How do phase pickers behave on summit "px" (v3 called px, located <= 5 km from the summit), summit su, and PNSN |
| `px_clean.py` | Which catalog px are blasts? A blast-vs-not score inside the px label (px_review.py: most non-blast px are noise or |
| `px_diag.py` | Why does the model call summit su px? Physical features (su_features.py, Z only) on four populations: |
| `px_diag_report.py` | Report for px_diag.py: which physical features separate training px from su, and where the summit detections |
| `px_feats.py` | Event features (event_net.event_feats v13) of every catalog px, for the px clean-up tests (px_review.py findings). |
| `px_review.py` | What are the catalog px that are not blasts? Waveforms and spectrograms for a by-eye review (validate_final.py: by the |
| `rainier_noise.py` | Real Mt. Rainier noise for training (step 3, v8 onward). |
| `relabel_check.py` | Does relabel_stream.py give the same per-station values, features and labels as the per-event path |
| `relabel_stream.py` | Relabel catalog_v2 with the event-level classifier (QuakeXNet v13 + amplitude + pickers, event_net.py), one day |
| `station_qc.py` | Station QC over the relabel run (relabel_stream.py days/<date>/qxn.csv): find station-periods whose data are not |
| `station_set_test.py` | Do the six CC stations added within 22 km in 2020-21 (CRBN, GTWY, KAUT, OPCH, PARA, VOIT) make the final event label |
| `strength_diag.py` | Is the event model's eq -> su confusion a strength shortcut? Diagnostic, not a deployment. |
| `summit_depth.py` | Can our own picks put a depth on summit events, so deep small earthquakes are not called su? Diagnostic. |
| `summit_eq_review.py` | Waveforms and spectrograms of the summit PNSN earthquakes the deployed model calls su, next to summit eq it gets |
| `summit_eq_su_check.py` | Is the new event-level model (v13 + amplitude + pickers) confusing eq and su at the summit? Two checks against PNSN: |
| `summit_eqt.py` | EQTransformer on the summit review events (summit_eq_review.py): per station, the maximum detection, P and S |
| `summit_pick_diag.py` | Do picker P/S probabilities and moveout separate summit-area earthquakes from surface events? Diagnostic. |
| `summit_su.py` | Curated summit su training set (step 1 of the summit-px fix, see pick_analyse.py): v3 catalog events located |
| `summit_su_build.py` | The curated summit su traces (summit_su.py curated.csv) in the training format, plus their physical features. |
| `summit_su_confirm.py` | Picker-based check of the summit_su.py labels, using measures the label rule does not use: P moveout (apparent |
| `summit_su_gbm.py` | Cheap root-cause test before any QuakeXNet retrain: does adding the curated summit su (summit_su_build.py) to the |
| `train.py` | Retrain QuakeXNet with the onset anywhere in the window. |
| `validate_export.py` | Tables for the validation dashboard, from validate_final.py's matches and the final labels. |
| `validate_final.py` | Validate the final relabelled catalog (final_labels.py: deployed event model + px clean-up, 2010-2025) against every independent list |
| `weak_eq_exp.py` |  |

## src/review

| File | What |
|---|---|
| `azimuth_split_test.py` | Review section 6.2 -- validate the azimuth-independence assumption. |
| `gate_corrections.py` | Review section 6.3 -- minimum-N gate on station corrections. |
| `make_stage_d_sample.py` | Build a stratified random sample of su events for a Stage-D validation run. |
| `set_method_key.py` | Write the method_key produced by calc-corrections back into the config. |
| `station_nev.py` | Per-station, per-frequency event counts (Nev) behind the coda corrections. |

## src/review/px_waveform_comparison

| File | What |
|---|---|
| `fetch.py` |  |
| `fetch_200.py` |  |
| `fetch_E.py` |  |
| `pick_200.py` | Groups A-E at N=200 (A-D as in pick_events.py, E as in pick_E.py). Uses final_class from relabel_ties.py. |
| `pick_E.py` | Group E: near-summit px+su vote ties that relabel_ties.py turned into su. |
| `pick_events.py` |  |
| `plot.py` |  |
| `plot_200.py` |  |
| `plot_E.py` |  |
| `season_hour.py` | Season and time-of-day of near-summit groups (full pools, not the waveform sample). |
| `season_hour_plot.py` |  |

## src/review/shift_test

| File | What |
|---|---|
| `shift_test.py` | Onset-position shift test for the deployed QuakeXNet (v3). |

## src/source

| File | What |
|---|---|
| `approach_test.py` | PhD physics lab, E3b (5 Dec 2026): is the late high-frequency gain of avalanches a moving-source signature? |
| `aval_clusters.py` | Do avalanches (snow + rock-ice) fall into distinct groups by their seismic character? (9 Dec 2026) |
| `catalog_columns.py` | Source-type columns for the v3 catalogue su: no hard rockfall / avalanche label (the seismic shape cannot tell them |
| `class_profiles.py` | What do we know about each kind of surface event? Class-weighted profiles of the su sample (8 Dec 2026). |
| `cluster_validity.py` | Source characterisation, step 5: are the k = 4 source clusters (source_cluster.py --no-impacts) different sources, or |
| `continuum_grid.py` | Audit of the 'one cloud' claim (7 Dec 2026): are the catalog su discrete in the physics features? |
| `env_store.py` | PhD physics lab, E0 (5 Dec 2026): one store of velocity band envelopes for every whole-network event. |
| `envelope_templates.py` | Envelope template matching: can known snow avalanches find other avalanches by the shape of their multi-station |
| `esec_alps.py` | ESEC rock falls and rock/ice avalanches in the European Alps: 3-comp waveforms from EIDA, for the theory test (8 Dec 2026). |
| `esec_nps_sep.py` | Falls vs avalanches on curated labels only (ESEC + NPS), seismic features and infrasound (7 Dec 2026). |
| `esec_world.py` | Test the two-axis theory on ESEC mass movements away from Rainier, gated by waveform similarity to Rainier (8 Dec 2026). |
| `export_cluster_explorer.py` | Data for the interactive clustering explorer (7 Dec 2026): a random sample of catalog su and all reference events, |
| `fall_flow.py` | Fall vs flow flag for mass-movement-like su, 2020+ (4 Dec 2026). |
| `fetch3c.py` | Three-component waveforms at the nearest 3-component stations, for proper P/S picking (7 Dec 2026). |
| `forward_impacts.py` | Forward model: does PhaseNet onset P measure impulsiveness (few large impacts) rather than rise time? (8 Dec 2026) |
| `four_class.py` | Four-class test on the references: icequake, summit LF, fall (rock + ice), snow avalanche (7 Dec 2026). |
| `full_network_features.py` | Re-measure the rockfall-vs-avalanche features with the whole network (2 Dec 2026). ref_matched_clusters.py: the |
| `geometry_test.py` | Is the low onset P of avalanches a source property or a geometry effect (front approaching the station)? (9 Dec 2026) |
| `heard_similarity.py` | Tier A/B su heard on infrasound: how many, and which reference group do they resemble seismically? (7 Dec 2026) |
| `helens_test.py` | Transfer test of the fall-vs-avalanche features to Mount St Helens ESEC events (8 Dec 2026). |
| `hv_features.py` | Horizontal-to-vertical energy ratio (H/V) of the event signal, from the 3-component records (7 Dec 2026). |
| `impact_catalog.py` | High-frequency impact signals in the catalog su (2 Dec 2026). physics_features.py hf: the 20-45 Hz impact rate at the |
| `impulse_features.py` | Impulsiveness and P/S features from the raw nearest-station waveforms (7 Dec 2026). |
| `infra_check.py` | Independent check of the source features and the source clusters with the infrasound arrival rule (C79). |
| `infra_dur_cluster.py` | Clustering of 2020+ su on infrasound + duration (4 Dec 2026): do new groups appear? |
| `infra_precision.py` | How well does infrasound tell mass movements from quakes? Precision, recall and likelihood ratios (8 Dec 2026). |
| `invert_source.py` | Invert su / reference waveforms for effective source parameters of the impact model (8-9 Dec 2026). |
| `kind_patterns.py` | Where and when do the kinds of su happen, and do they change over the years? Uses catalog_columns.parquet. |
| `label_su.py` | Label the sampled su with the two-step model and look for season / location / year patterns (7 Dec 2026). |
| `lp_check.py` | PhD physics lab, E6 (5 Dec 2026): do the largest mass movements carry long-period (10-30 s) signal for a force inversion? |
| `mm_subset_clusters.py` | Do the mass-movement-like su form clusters once quake-like / LF-like su are removed? (7 Dec 2026) |
| `moving_source.py` | PhD forward model, test 1 (5 Dec 2026): does a source moving down the glacier explain the Nisqually 2011 envelopes? |
| `near_check.py` | Why are near sources (0-4 km) predicted too loud at 4-8 Hz? Source step 1 follow-up (30 Nov 2026). |
| `nps_check.py` | Check the windows of the NPS geologic-event database references (src/subtype/mora_check.py windows): is the chosen |
| `nps_realign.py` | Re-centre the windows of the NPS geologic-event references on their seismic onset (nps_check.py, 30 Nov 2026). |
| `nwac_fetch.py` | NWAC avalanche observations (avalanche.org obs API, public) near Mount Rainier (8 Dec 2026). |
| `p0_check.py` | Is the 'P probability ~ 0' group of good-SNR su real or an artifact? (8 Dec 2026) |
| `panh_check.py` | Why is CC.PANH too quiet for su (and not for earthquakes)? Source step 1 follow-up (30 Nov 2026). |
| `path_site.py` | Source characterisation, step 1: a path + site model, so later features describe the source, not the station. |
| `physics_catalog.py` | PhD physics lab, E5 (5 Dec 2026): what are the su? Physics features on the 34k clustering sample. |
| `physics_classify.py` | PhD physics lab, E4 (5 Dec 2026): reference separability on whole-network, velocity, station-reduced features. |
| `physics_features.py` | Physics-based rockfall vs snow-avalanche features (2 Dec 2026). A rockfall is a series of hard, elastic impacts (short |
| `physics_lab.py` | PhD physics lab, E1 + E2 (5 Dec 2026), on the velocity envelope store (env_store.py). |
| `picker_compare.py` | Which deep-learning picker separates falls, avalanches and quakes best? (9 Dec 2026) |
| `pmax_check.py` | Robustness of the PhaseNet P-probability difference between falls and avalanches (7 Dec 2026). |
| `pn3c.py` | PhaseNet P/S on true three-component records (7 Dec 2026), replacing the Z-only run of impulse_features.py. |
| `pn3c_ids.py` | Run pn3c.one (3-component PhaseNet onset features) for a list of su ids (7 Dec 2026). |
| `pn_nearest.py` | Does the onset-sharpness difference survive without the far stations? (8 Dec 2026) |
| `pn_wide.py` | PhaseNet P probability without trusting the onset pick (8 Dec 2026). |
| `pn_wide_ids.py` | Run pn_wide.one (PhaseNet P from first arrival to peak, per station) for an id list (8 Dec 2026). |
| `propagation_test.py` | PhD phase 1, observational propagation test (4 Dec 2026): how do waveform features of one source change with distance? |
| `ref_matched_clusters.py` | Cluster only catalog su recorded like the reference mass movements (2 Dec 2026). top_tier_clusters.py found no discrete |
| `ref_separability.py` | How well do the reference classes separate, and which source features do it? (4 Dec 2026) |
| `rock_aval_clean.py` | Rockfall vs snow avalanche on a cleaned reference set with three by-eye features (4 Dec 2026). |
| `scan_window.py` | Scan continuous data for the largest network-wide emergent events in a time window (8 Dec 2026). |
| `season_deconfound.py` | Is the fall-vs-flow (rock fall vs avalanche) separation real, or season? (7 Dec 2026) |
| `size_test.py` | Does onset P depend on event size? (8 Dec 2026) |
| `snow_location.py` | Snow-condition and location tests: the seismic shape finds the fall family but cannot tell an avalanche from a rockfall |
| `source_blind.py` | Blind test of the source features on the NPS geologic-event database events (morageology.com, timed ones). |
| `source_cluster.py` | Source characterisation, step 4: cluster the sample su on the source features that passed the tests. |
| `source_features.py` | Source characterisation, step 2: source features from path- and site-corrected data, and two tests. |
| `source_scoring.py` | Supervised source scores with per-event uncertainty for the clustering sample su (2 Dec 2026). Clustering found one |
| `source_tests.py` | Source characterisation, step 3: an honest test of the step-2 source features on the Rainier reference events. |
| `station_terms.py` | PhD phase 1b: station terms for the propagation features, from point sources (4 Dec 2026). |
| `synth_lab.py` | PhD physics lab, E3 (5 Dec 2026): synthetic sources through the empirical path -> do the features behave like the data? |
| `theory_label.py` | Label the tier A+B su sample with the two-axis theory, with probabilities, and check the labels two independent ways (8 Dec 2026). |
| `theory_test.py` | Test of the two-axis theory (8 Dec 2026): |
| `three_class_pn.py` | Quake / fall / avalanche with the onset (PhaseNet, 3-component) features added (7 Dec 2026). |
| `top_tier_clusters.py` | Do discrete su source types appear when only the best-recorded events are clustered? (2 Dec 2026) |
| `two_stage.py` | Two-step naming of su: quake (icequake + summit LF) vs mass movement, then fall vs avalanche (7 Dec 2026). |
| `wes_blind.py` | Blind test of the two-axis theory on Wes Thelen's Oct-Nov 2026 Rainier labels (8 Dec 2026). |

## src/stations

| File | What |
|---|---|
| `coherence.py` | Station coherence and near-station P/S check for every catalog v3 event (12 Dec 2026, Wes feedback 11 Dec: |
| `event_split.py` | One event per group (Wes Thelen, 23 Nov 2026): inside each associated group, find the transient most stations share, |
| `match2.py` | Wes labels vs. the week's events: all 33 stations vs. the selected 17. Shifted-time null for each. |
| `match3.py` | Wes labels vs. sub-events after splitting: is n_core (stations sharing the dominant transient within 12 s) a better cut than n_sta? |
| `multi_review.py` | Review set for the user (12 Dec 2026): are the "multi" windows of coherence.py two events, or one event in surges? |
| `ps_review.py` | Review set for the user (13 Dec 2026): are the su that coherence.py calls quake-like (S prob >= 0.7 at RCS/STAR/RCM) real |
| `split_catalog.py` | Catalog of the sub-events found by event_split.py (one row per sub-event with >= 3 core stations), in the column layout |
| `split_check.py` |  |
| `stage2_subset_eval.py` | Stage 2 (event classifier, qxn+amp+pick) fitted and tested on the 30-station features vs. the 17-station network |
| `station_noise.py` | Station selection for the Rainier catalog (Wes Thelen's feedback, 23 Nov 2026): every CC/UW Z station within R_KM of |
| `tier_breakdown.py` | Where do the published catalog's events of one month go under the new rules (17-station network, one event per 12 s |
| `tier_d.py` | Tier D of catalog v3: association groups (>= 3 of 16 stations with a detection peak inside the 80 s window) that the |
| `v3_tiers.py` | Catalog v3 tiers per event and per year, from the split catalog of the 17-station run (catalog_v3/run.sh). |

## src/subtype

| File | What |
|---|---|
| `acoustic_latent.py` | Acoustic share before 2020 from the seismic shape, fitted directly to the infrasound observation instead of to |
| `acoustic_score.py` | Acoustic share of su, 2010-2025, from the seismic shape alone, trained on the infrasound labels (infra_labels). |
| `acoustic_templates.py` | Can multi-station envelope templates make the seismic estimate of the acoustic share sensitive enough for a |
| `apply.py` | Type the biggest unlabelled Rainier surface events with the feasibility model, for outside checks (ledger C73 next). |
| `aval_blind.py` | Blind labelling round for the storm-avalanche score (C145), 11 Dec 2026. |
| `aval_false_alarm.py` | How often is a catalog event the model calls "snow avalanche" really something else? (ledger C81) |
| `aval_review.py` | Events for the Avalanche Review page: catalog su with a high storm-avalanche probability (C145) next to low-P controls (11 Dec 2026). |
| `aval_score.py` | Per-event storm-avalanche probability for su, and a blind check against NWAC avalanche observations (11 Dec 2026). |
| `catalog_infra.py` | How many catalog su since mid 2020 are rock/ice falls? The infrasound arrival rule (C79) on a magnitude-stratified sample. |
| `das_check.py` | Does the 2025 Rainier OptoDAS record the heard su, and does it track local weather? (10 Dec 2026) |
| `decay_shape.py` | Envelope shape of the reference events: do rockfalls decay faster ("triangular") than snow avalanches ("spindle")? |
| `direct_shares.py` | Direct shares of acoustic and repeating su, 2020-2025, from the observations themselves (no seismic-shape model): |
| `eq_control.py` | Negative control for C144: do earthquake durations also get longer after fresh snow? (10 Dec 2026) |
| `eq_more.py` | More winter earthquakes for the C144 negative control (eq_control.py had only ~90 fresh-snow vs ~90 no-new-snow eq). |
| `export_dash.py` | Tables for the surface-event-types dashboard (ledger C70-C73) -> data/subtype/dash/ |
| `fall_flow_witness.py` | Rockfall vs avalanche with three independent witnesses (10 Dec 2026). |
| `feasibility.py` | Can surface events be told apart by type (rockfall, ice fall, snow avalanche, debris flow, icequake)? Feasibility test. |
| `heard_profile.py` | Profile of the acoustic ("heard") su, 2020-07 to 2025: when, where, what size, and under which weather (9 Dec 2026). |
| `heard_triggers.py` | Weather triggers of the well-recorded (infrasound-heard) su, 2020-07 to 2025 (10 Dec 2026). |
| `infra_band.py` | Which infrasound band hears su best? (4 Dec 2026). The detection rule (infrasound.py: per site, the 2-s RMS envelope peak |
| `infra_bisl.py` | BISL pilot (13 Dec 2026, Wes 11 Dec): do infrasound locations still pull W/NW once the array geometry is handled by |
| `infra_fstat.py` | Array (Fisher F-statistic) infrasound detection with infrapy (4 Dec 2026). The peak rule (infrasound.py) uses one sensor |
| `infra_geometry.py` | Is the infrasound-fall pattern (S/SW/W flanks, high elevation, near the summit) real, or made by where the arrays are? |
| `infra_labels.py` | Infrasound as labels: can the seismic source features tell an su that was heard in the air from one that, with good |
| `infra_scan.py` | Infrasound arrival rule (C79) on every catalog_v3 su since 14 Jul 2020: located, within CAND_KM of the summit, |
| `infrasound.py` | Does infrasound separate surface rock/ice falls from icequakes and summit LF earthquakes? (ledger C78 follow-up) |
| `joint_loc.py` | Joint seismic + infrasound location of the heard su (loud8), 10 Dec 2026. |
| `long_su.py` | Long su: the sampled su whose network envelope duration exceeds DUR_S, with waveforms for the gallery page (10 Dec 2026). |
| `loud_infra.py` | The loudest acoustic su: located with infrasound and shown in a gallery (10 Dec 2026). |
| `mora_check.py` | Blind test of the frozen typing model on timed Mount Rainier events from the NPS geologic event database |
| `qs_check.py` | Checks of the two inputs of the direct acoustic share a = (F - Q) / (S - Q) (direct_shares), which gave 21% with the |
| `rebuild_refs.py` | Rebuild the rockfall and ice-fall references (ledger C77 follow-up). |
| `redpy_check.py` | Are the su that score below even the "silent" class (acoustic_score) REDPy repeaters, i.e. the repeating summit |
| `ref_aval_check.py` | Decisive check for C145: do the known Rainier avalanches score high when measured exactly like the catalog sample? (11 Dec 2026) |
| `rockfall_terrain.py` | Do heard su (rockfall candidates) come from steep, exposed, low-snow slopes? Infrasound fixes taken as the true |
| `s1_check.py` | Sentinel-1 radar before/after check of surface events (10 Dec 2026; follows the failed Sentinel-2 check C75). |
| `satellite.py` | Satellite check of surface-event types: Sentinel-2 before/after images (ledger C74 next step). |
| `summit_quakes.py` | Are some PNSN summit earthquakes surface mass movements? 8 of the 85 summit LF references (PNSN earthquakes within |
| `tag_catalog.py` | Tag high-confidence snow avalanches in the catalog (ledger C82, from C81). |
| `three_class.py` | Three kinds of su from two independent label sources: acoustic (heard on infrasound), repeating (PNSN REDPy) and |
| `wes_blind.py` | Blind labelling set for Wes (11 Dec 2026): 100 su from 2020-2025 (infrasound era), M < 3, chosen where his labels |

## src/trends

| File | What |
|---|---|
| `basins.py` | River basins around Rainier from the NPS 2021 glacier outlines, and a test of how often our locations land in the same |
| `climate.py` | Weather and the surface-event rate: can snow and temperature explain the year-to-year swings of the old-network su |
| `climate_clean.py` | What drives the surface-event rate, and how much should 15 years of warming have changed it? On the cleaned RCS + LO2 |
| `climate_lag.py` | Slow weather drivers: does a hot summer (more melt) raise the surface-event rate in the months and years after it? |
| `decline_when.py` | When, and in which season, did the RCS + LO2 su count drop, and does PNSN see it? |
| `det_compare.py` | v3 (the production detector) against v13 run as a continuous detector (daily_detection_gpu.py --weights v13 |
| `drift_network.py` | Did the RCS + LO2 labels drift in 2022? The same counted pair events (drift_review.events) labelled three ways: |
| `drift_review.py` | Check 2 for the sensor-stable trend: does the labeller drift over the years? |
| `drift_score.py` | Score the blind labeller-drift review (dashboard/drift_review) against the hidden key. |
| `extra_events.py` | Where do the 2022-25 RCS + LO2 events come from? The counted pair events (drift_review.events) per usable pair day, |
| `final_subset.py` | Does the Sep 2022 network growth change the final event labels? The final classifier (relabel_stream.label: |
| `fixed_loc.py` | Locations from the 2010 station set only, for the sector (glacier-group) counts of the trend work. |
| `gather_amps.py` | Every event-station amplitude of the relabelled catalog in one table, for event sizes (sizes.py). |
| `lo2_lowfreq.py` | Why does v13 at UW.LO2 (and RCS in 2024Q1) call PNSN analyst su "su" less often from 2022Q3? Two tests on PNSN su |
| `lo2_noise_days.py` | Daily 1-2 Hz background noise at UW.LO2 (and UW.RCS), to mark the days on which v13 labelling at LO2 is degraded |
| `lo2_noisy_recount.py` | Recount the RCS + LO2 su trend without the days on which LO2's 1-2 Hz background noise is raised (C44: v13 at LO2 |
| `loc_stability.py` | Is the side pattern of C56 (more su S / summit, fewer N / W / far) real, or do the fixed-network locations drift? |
| `magnitude_explain.py` | Data for the "how the magnitude is computed" section of the trends page (dashboard/trends): one worked example and |
| `old_labels.py` | Step 3 of the trend work: event labels from the four old sites only, vertical channel only, so the label input is |
| `old_trend.py` | Step 3 of the trend work: the old-network counts of sizes.py, recounted with the Z-only old-site labels of |
| `pair_raw.py` | Does the 2022 su step survive without the network association and the v13 relabel? Counts straight from the |
| `pair_swap.py` | Is the 2022 su step an RCS effect? The pair count of pair_trend.py repeated for other station pairs, and the RCS |
| `pair_trace.py` | Where does the catalog lose the 2022-25 su that the raw detector still sees? The RCS + LO2 raw detection pairs |
| `pair_trend.py` | The trend counted with the two old sites whose sensors never changed: UW.RCS and UW.LO2 (both single-component EHZ, |
| `rcs_px.py` | What are the extra px detections at UW.RCS (Camp Muir) after its 2021-22 repair? From the v3 detector output |
| `rcs_spectral.py` | Did RCS's sensor change at its 2021-22 repair in a way the metadata does not show? Spectral ratios on the same |
| `robust_check.py` | Check 3 for the sensor-stable trend: is the 15-year factor carried by one or two years? |
| `sectors.py` | Surface-event counts by sector around the summit (glacier groups): can rises on some glaciers cancel falls on others? |
| `sensitivity.py` | Why the old-network rule catches more PNSN earthquakes in later years (0.72 in 2010, 0.95 in 2023-24): sensors, |
| `seven_station_trend.py` | 15-year su trend from seven long-running stations with station-epoch fixed effects (TODO of 19 Nov, "option 2"). |
| `side_shares.py` | Side pattern without the number-of-days effect: each side's share of located su per year (slide ch12 4_sides). |
| `sizes.py` | Event sizes, completeness and the positive controls of the trend test (step 2 of the trend analysis). |
| `small_review.py` | Blind review of the events the two labellers disagree on: are the 2022-25 "disagreements" surface events? |
| `snout_events.py` | Surface events by elevation band, with a network that did not change: do events low on the glaciers (near the |
| `south_flank.py` | Which flank su went missing after 2022? The counted RCS + LO2 su (drift_review.events) with a location |
| `station_history.py` | Station history of the detection network, 2010-2025: which station ran on which day, for how many hours, and whether |
| `su_budget.py` | Budget of the post-2022 su drop: remove each known effect in turn and see how much of the drop is left. |
| `su_subsets.py` | Is there a su trend in any part of the data once the measurement effects are out (su_budget.py step 3: no v13 |
| `v13_bury.py` | Causal test of an SNR shortcut: does v13 call 2022-25 events su less often because they arrive with a higher SNR? |
| `v13_features.py` | What changed in the waveforms of the detector-su events that v13 calls su less often after 2022? The same 346 |
| `v13_occlude.py` | Ask v13 which part of its input makes it call the 2022-25 RCS + LO2 events px rather than su. The 400 random |
| `v13_probe.py` | What does v13 see differently after 2022? The traced RCS + LO2 pairs that the raw detector calls su at both |
| `v13_recall.py` | Is v13 equally good in every year on events it never saw? PNSN analyst events within 20 km of the summit that are |
| `v13_repeat.py` | Are the 2022-25 events v13 calls px (raw v3: su at RCS and LO2; reviewers: mostly su) a repeating source, such as one |
| `v13_tref.py` | Does the network growth of Sep 2022 (about a dozen new CC stations) move the event reference time v13 cuts its |
| `v14_compare.py` | v13 (linear min-max spectrogram input) against v14 (the same training with a dB input, --logspec; C51) at RCS and |
| `vote_months.py` | When does v13 start calling su less often, station by station? For every station within 22 km (the final-label |

## utils

| File | What |
|---|---|
| `alert_slack.py` |  |
| `generate_common_events.py` |  |
| `upload_to_gsheets.py` | ── load today's CSV ──────────────────────────────────────── |
