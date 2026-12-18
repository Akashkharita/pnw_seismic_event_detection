# Reproducing the Mt Rainier surface-event work

This branch (`research`) keeps all the code behind the Mt Rainier catalog (RC3) and the analyses built on it. That covers detection, the two-stage classifier, location, magnitude, station QC, trends, surface-event subtypes, infrasound, clustering and the dashboards.

The `main` branch is the cleaned-up hand-off for PNSN. It contains stage 1, stage 2 and QuakeXNet v13 retraining, with notebooks. Start there if you only want to run the classifier.

**What is in git and what is not.**

* In git: code, run scripts, environment specs and docs.
* Not in git:
  * waveforms, catalogs, features, labels and logs;
  * the hand-labelled event lists (from Wes Thelen, NPS/MORA and ESEC).

## Names

Models and catalogs both used to be called "v1/v2/v3". The catalogs are now **RC1–RC3** (Rainier Catalog); the model names stay as they are.

| Name | What it is | Old name / folder on the server |
|---|---|---|
| **QuakeXNet v3** | The original single-station model (3-component counts, 50 Hz). Stage 1 detection uses it | `base.pt.v3` |
| **QuakeXNet v13** | The retrained model (ground velocity; PNW ML + ESEC + Rainier summit surface events). Stage 2 uses it | `base.pt.v13`, `models/quakexnet_v13` |
| **RC1** | First catalog: start-keyed association, majority vote | "catalog v1", `master_catalog.parquet` |
| **RC2** | GPU detection rerun, peak association with ghost-group merge | "catalog v2", `data/catalog_v2` |
| **RC3** | Final catalog: 16 stations within ~20 km of the summit, one event per window, tiers A/B/C, labels from stage 2 | "catalog v3", `catalog_v3`, `relabel_v3`, `locate_v3` |
| **Stage 1 / stage 2** | Per-station detection (QuakeXNet v3) / event-level relabel (QuakeXNet v13 + pickers + gradient boosting) | |
| **Tier A/B/C** | RC3 confidence tiers, by number of stations | |

Folder and script names on the server and in the code (`catalog_v3`, `v3_tiers.py`, `--v3`) keep the old names; read "v3" there as RC3. The old notebook `quakexnet_diagnostic.ipynb` also has a "V3 catalog" (`mt_rainier_common_detections_v3`): that was an early re-association test, not RC3.

Inputs and outputs live on the UW server under `/data/wsd01/ak287/` (outputs) and are read from `pnwstore` (UW waveform archive). Each section below names the folders. The QuakeXNet v13 training set is public on Zenodo: [doi:10.5281/zenodo.25262174](https://doi.org/10.5281/zenodo.25262174).

## Layout

| Folder | What |
|---|---|
| `src/` | Pipeline code: detection, association, envelopes, catalog building |
| `src/retrain/` | QuakeXNet retraining (v4–v13), evaluation, stage-2 relabelling (`relabel_stream.py`), summit surface-event set, other volcanoes |
| `src/stations/` | Event splitting, catalog tiers, station coherence QC, P/S review |
| `src/locate/` | Pickers, ENVELOC/AmpLoc/cross-correlation location, bootstrap uncertainty |
| `src/magnitude/` | Amplitude magnitude (station terms fitted on PNSN earthquakes) |
| `src/trends/` | 15-year rate trends, station drift, budget of the 2022 step, climate checks |
| `src/subtype/` | Rockfall vs avalanche: reference sets, avalanche score, infrasound (incl. BISL), satellite/snow checks |
| `src/source/` | Source features, path/site correction, physics lab, picker comparison, clustering tests |
| `src/cluster/` | Surface-event feature extraction and clustering sweeps |
| `src/precursors/` | Precursor stacks, weather and storms |
| `src/catalog/` | Final catalog assembly and PNSN validation |
| `src/review/` | Location-method review helpers |
| `runs/` | Shell scripts that ran each production job, copied from `/data/wsd01/ak287/<same path>`; the folder name matches the output folder on the server |
| `analysis/oneoff/` | One-off check scripts (parity tests, benchmarks, single-figure checks) written while answering specific questions; most have no docstring |
| `dashboard/` | Builders (`build.py` + `template.html`) for the review pages and dashboards. Built pages and their data are not in git |
| `envs/` | `conda env export` of the five environments used (see below) |
| `notebooks/` | Older notebooks (location, ENVELOC, pickers) |

[`FILE_INDEX.md`](FILE_INDEX.md) lists every script with the first line of its docstring.

## Environments

| Env | Used for | File |
|---|---|---|
| `surface` | Almost everything (detection, association, features, trends, magnitude, dashboards) | `envs/surface.yml` |
| `seisbench-310` | PhaseNet / a4 surface-event picker steps (stage 2, location picks, coherence P/S) | `envs/seisbench-310.yml` |
| `enveloc` | ENVELOC location and cross-correlation | `envs/enveloc.yml` |
| `amploc` | AmpLoc location | `envs/amploc.yml` |
| `infrapy` | Infrasound array processing | `envs/infrapy.yml` |

Create one with `mamba env create -f envs/<name>.yml`.

Packages that do not come from PyPI or conda:

* **pnwstore** (UW waveform archive reader). It needs access to the UW server.
* **surfcat** (the a4 surface-event onset picker, `github.com/Denolle-Lab/surfcat`, branch `research`). It is installed in editable mode from `~/surfcat`, and the runs set `PYTHONPATH=~/surfcat/src`.
* **amploc** (USGS, `code.usgs.gov/vsc/seis/tools/amploc`).
* **enveloc** (`github.com/awech/enveloc`).
* **infrapy** (LANL).

`runs/*.sh` also put `/data/wsd01/ak287/relabel/pylib` on `PYTHONPATH`. That folder holds `texttable.py` (install it with `pip install texttable`) and a copy of `pnwstore` for the `seisbench-310` environment.

Waveforms come from IRIS. Large pulls use an EarthScope token read from `~/.earthscope_token`, which is optional; without it the limit is 50 GiB/day per IP.

## The pipeline, in order

Paths in the run scripts are absolute (`/home/ak287/...`, `/data/wsd01/ak287/...`). Change them to your own before running.

1. **Detection (stage 1, per station).** Run `src/daily_detection_gpu.py` over every station-day. It produces QuakeXNet v3 probabilities and detections in `/data/wsd01/ak287/detection_gpu`.
2. **Envelopes.** Run `src/envelope_pass.py`.
3. **Association, RC2.** Run `src/associate_catalog.py`. It merges peaks at ≥3 stations and removes ghost groups, writing `data/catalog_v2`.
4. **Event split and tiers.**
   * `src/stations/event_split.py` cuts the catalog on envelope onsets.
   * `src/stations/split_catalog.py` and `v3_tiers.py` assign the tiers.
   * Run with `runs/catalog_v3/run.sh` and `run_best15.sh`.
5. **Stage 2 relabel, RC3.** Run `src/retrain/relabel_stream.py`, which does the pickers, the per-station QuakeXNet v13 call and the gradient boosting. Run with `runs/relabel_v3/run.sh`, output in `/data/wsd01/ak287/relabel_v3`. The cleaned single-file version is `src/stage2.py` on `main`.
6. **Location.**
   * `src/locate/extract.py` makes the picks.
   * `src/locate/xcor.py` and `src/locate/locate.py` do the location.
   * Run with `runs/locate_v3/run.sh`.
   * Uncertainty: `src/locate/uncert.py`, run with `runs/locate/uncert/run_*.sh`.
7. **Magnitude.** Run `src/magnitude/magnitude.py` and `magnitude_v3.py`. Station terms are fitted on PNSN earthquakes and pinned to LO2.
8. **Station QC.** `src/stations/coherence.py` produces the per-event coherence and P/S flags (`runs/coherence/run.sh`). `src/retrain/station_qc.py` produces the bad spans.
9. **Final catalog.** Run `src/catalog/final_catalog.py`. Validate against PNSN with `src/catalog/validate_v3_pnsn.py`.

## Analyses built on the catalog

| Question | Main scripts | Run script / output |
|---|---|---|
| Retraining QuakeXNet v13 | `src/retrain/build_dataset.py`, `summit_su_build.py`, `train.py`, `eval_snr.py` | `runs/v13_run.sh` → `models/quakexnet_v13` |
| QuakeXNet v13 at other Cascade volcanoes | `src/retrain/other_volcanoes.py` | `runs/other_volcanoes/run.sh` |
| 15-year trends, 2022 step budget | `src/trends/*` (`su_budget.py`, `seven_station_trend.py`, `side_shares.py`, `station_history.py`, `climate*.py`) | `runs/trends/*` |
| Rockfall vs avalanche, avalanche score | `src/subtype/aval_score.py`, `ref_aval_check.py`, `mora_check.py`, `wes_blind.py`, `aval_blind.py` | `/data/wsd01/ak287/subtype` |
| Infrasound (heard vs silent, BISL) | `src/subtype/infra_scan.py`, `infra_bisl.py`, `infra_fstat.py`, `catalog_infra.py`, `heard_profile.py` | `/data/wsd01/ak287/subtype/infra_scan` |
| Fresh snow and duration | `src/subtype/aval_*`, `analysis/oneoff/aval_storm.py`; `src/source/path_site.py` | |
| Source features, path/site correction, physics lab | `src/source/physics_*.py`, `path_site.py`, `forward_impacts.py`, `ref_separability.py`, `fall_flow.py` | `/data/wsd01/ak287/source` |
| Picker comparison | `src/source/picker_compare.py` | `/data/wsd01/ak287/source/epoch/audit/pickers` |
| Clustering of surface events | `src/cluster/su_cluster.py`, `sweep_v3.py`; `src/su_features.py`, `su_sweep_k.py` | `runs/cluster_v3/run.sh` |
| Precursors | `src/precursors/*` | `/data/wsd01/ak287/precursors` |
| Helicorder page for Wes | `runs/helicorder/*.py`, `dashboard/helicorder` | `/data/wsd01/ak287/helicorder` |

## Known gaps

* **Hard-coded server paths.** Most scripts read from `/data/wsd01/ak287/...`. They need the UW server, or the same folder layout copied elsewhere.
* **Data and labels are not public yet.** That includes the catalog, features and the hand-labelled reference events. They are to go on Zenodo together with the paper.
* **surfcat.** The a4 picker code lives in the separate `Denolle-Lab/surfcat` repo. Use its `research` branch: it has all the picker work used here, which is not merged into `main` yet.
* **`analysis/oneoff/` inputs and outputs.** These scripts used to read and write files in a temporary working folder. They now use `analysis/oneoff/` itself (and `src/review/px_waveform_comparison/work/`), which git ignores except for code. Several are figure fragments that another script runs with `exec(...)`, so run the parent script (named in the fragment's first comment).
