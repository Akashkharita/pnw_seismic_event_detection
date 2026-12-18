# QuakeXNet · Mt. Rainier Surface Event Catalog (2010–2025)

End-to-end pipeline for building a 15-year catalog of surface seismic events near Mt. Rainier. The workflow runs the **QuakeXNet** deep-learning detector on continuous waveforms from stations within 50 km of the volcano, aggregates detections across the network, locates them with **ENVELOC**, and validates the results against the PNSN and ESEC catalogs.

| | |
|---|---|
| **Surface events (SU)** | 114,775 |
| **Explosions (PX)** | 13,766 |
| **Total located** | 128,541 |
| **Period** | Jan 2010 – Dec 2025 |

## Names used here

| Name | What it is |
|---|---|
| **QuakeXNet v3** | Original single-station model (`base.pt.v3`); stage 1 detection |
| **QuakeXNet v13** | Retrained model (`base.pt.v13`); stage 2 labels |
| **RC1 / RC2 / RC3** | Rainier catalogs, first to final (formerly "catalog v1/v2/v3"). RC3 is the current one: 16 stations, tiers A/B/C, stage 2 labels |

"v3" and "v13" on their own always mean the model. Folder names such as `data/catalog_v2` keep the old catalog names.

## Start here (PNSN): which repo, which notebook

This repository is the one to use both to **classify events / update the event classifier** and to **run the classifier on continuous data as a detector**. You do not need any of my other repositories:

| Repository | Role | Needed? |
|---|---|---|
| **pnw_seismic_event_detection** (this one) | Latest model weights, event classification, continuous detection, association, Tillicum job template | **Yes** |
| PNW_Seismic_Event_Classification | Earlier study comparing feature-based ML and the first CNNs; its training notebooks read the PNW ML dataset from UW server paths | No |
| Surface_Event_Detection, real_time_seismic_event_classification, quakexnet-explorer | Earlier prototypes, superseded by this repo (real_time_seismic_event_classification holds older QuakeXNet weights) | No |

### The notebooks

| Notebook | Use it to | First step |
|---|---|---|
| [`notebooks/01_classify_and_update_event_classifier.ipynb`](notebooks/01_classify_and_update_event_classifier.ipynb) | Classify events (eq / px / su / noise) from a station and an onset time; fine-tune the model on your own labelled events and save new weights | Run the first cell; it loads `src/models/quakexnet/base.pt.v13` |
| [`notebooks/02_continuous_detection_and_tillicum.ipynb`](notebooks/02_continuous_detection_and_tillicum.ipynb) | Run the model on continuous data, apply the detection rule, associate stations into events; command-line version for whole days; how to run it on Tillicum | Run the first cell; step 1 downloads 4 h of Rainier data from IRIS |
| [`notebooks/03_stage2_event_classifier.ipynb`](notebooks/03_stage2_event_classifier.ipynb) | Stage 2: classify events again using all stations together (QuakeXNet + PhaseNet + surface-event picker, 21 features, gradient-boosted trees); a whole day through stage 1 and stage 2 | Run the first cell; it loads all models and fits the classifier |

### Is it self-contained?

**Yes, for all three notebooks and the scripts they call.** The repo includes:

* model code: `src/quakexnet.py`, `src/load_model.py`
* weights: `src/models/quakexnet/base.pt.v13` (latest) and `base.pt.v3`
* training: `src/train_quakexnet.py`; the training data is shared separately (`DATASET.md`)
* classification: `src/event_classifier.py`
* stage 2: `src/stage2.py`, `src/su_picker.py` + weights `src/models/su_picker/a4_s{0,1,2}`, training features `data/stage2/train_features.csv`, station QC `data/stage2/bad_spans.csv` (PhaseNet weights are downloaded by SeisBench on first use)
* detection: `src/daily_detection_gpu.py`, `src/detect.py`
* instrument response removal: `src/response.py`
* association: `src/associate_catalog.py`
* station list: `src/stations_rainier16.json`
* sample data: `data/pnsn_sample_events.csv`, `data/pnsn_events_20200728.csv`

**External requirements:**

* Internet access to IRIS FDSN, for waveforms and StationXML. StationXML is cached in `~/.cache/quakexnet/stationxml`; set `QXN_STATIONXML_CACHE` to move it.
* Optional: a CUDA GPU. Everything also runs on CPU.
* Optional, UW only: `pnwstore`, for fast reads from the UW archive.

**Not included, and not needed for the notebooks:**

* The scripts that built the v13 training set. They read UW-internal storage. The finished training set is shared instead (see *Retraining v13 from scratch*).
* The envelope-based onset picking the catalog used before stage 2 (`event_split`). `stage2.py` takes the association time minus 25 s, or onsets you provide.
* The merge step of the association, which needs continuous envelopes. Run it with `--no_merge`.
* The location and analysis notebooks further down this README. They read UW-internal paths.

### Setup

```bash
git clone https://github.com/Akashkharita/pnw_seismic_event_detection.git
cd pnw_seismic_event_detection
conda env create -f environment.yml          # creates the "quakexnet" environment
conda activate quakexnet
python -m ipykernel install --user --name quakexnet
cd notebooks && jupyter lab                   # open 01_... or 02_..., kernel "quakexnet"
```

If `conda env create` sits at "Solving environment" for many minutes (older conda with the classic solver), use `mamba env create -f environment.yml` or `conda env create --solver=libmamba -f environment.yml` instead. On a CPU-only machine you can install the smaller PyTorch build: `pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu`. `requirements.yml` is the larger environment for the location and analysis parts of this repo.

### Models

| File | Input | Trained | Used in the Rainier catalog for |
|---|---|---|---|
| `src/models/quakexnet/base.pt.v13` (latest) | 3-component ground velocity (response removed), 50 Hz, 100 s, 1–20 Hz spectrogram | PNW ML dataset + ESEC + Rainier summit surface events; onset anywhere from 30 s before to 90 s into the window; noise burial; test years 2021–2022 held out (`train_config.v13.json`) | Event labels (stage 2) |
| `src/models/quakexnet/base.pt.v3` | 3-component counts, 50 Hz, 100 s, 1–20 Hz spectrogram | PNW ML dataset | Continuous detection (stage 1) |

Both output probabilities in the order `eq, px, no, su`. With the detector, pass `--velocity` whenever you use v13 or weights fine-tuned from it.

### Stage 2 (event-level classifier)

Stage 1 labels an event by a vote of station probabilities. Stage 2 classifies each event again using all stations together, in three steps:

1. Per station: QuakeXNet v13, PhaseNet P/S picks, and a surface-event onset picker.
2. From those, 21 event features (S phases, S−P, slowness, amplitude decay, ...).
3. A gradient-boosted tree classifier fitted on 2,619 labelled events from before 2021.

```bash
cd src
python stage2.py --events ../outputs/det/catalog/events.csv --out ../outputs/stage2   # onset = t - 25 s
```

It writes `labels.csv`, `features.csv`, `qxn.csv` and `picks.csv`.

On the 121 Rainier-catalog events of 28 Jul 2020 it reproduces the catalog's stage-2 labels (121/121), with probabilities within 0.033, using IRIS data. It is trained on the 16 Rainier stations, and some features are measured from the summit, so other volcanoes need refitting (notebook 03, section 3). It needs scikit-learn 1.6.1: version 1.9 changed the probabilities by up to 0.3 on the same features.

### Retraining v13 from scratch

Notebook 01 *fine-tunes* v13 on a few labelled events. To *retrain* the whole model:

1. Download the v13 training set (about 5.8 GB) from Zenodo: [doi:10.5281/zenodo.25262174](https://doi.org/10.5281/zenodo.25262174). [`DATASET.md`](DATASET.md) describes its format and how to add your own events.
2. Run the training script:

```bash
cd src
python train_quakexnet.py --data /path/to/quakexnet_v13_data --out ../outputs/retrain_v13
```

The defaults are v13's settings (`src/models/quakexnet/train_config.v13.json`). It needs a CUDA GPU. On a UW server (RTX 3090), a fresh-clone run took 15.8 min, peaked at 9.7 GB of RAM and about 15.7 GB of GPU memory, and reached a best validation score of 0.792 (v13: 0.785). The script writes `best.pt`, `log.csv` and `config.json`. Use the new weights with `event_classifier.load("v13", weights="../outputs/retrain_v13/best.pt")`, or in the detector with `--weights ... --velocity`.

### Command line (whole days)

```bash
cd src
python daily_detection_gpu.py --start 2020-07-28 --end 2020-07-31 --out ../outputs/det --station_file stations_rainier16.json
python associate_catalog.py --det ../outputs/det --out ../outputs/det/catalog --no_merge
```

`--station_file` takes any JSON list of `{"net", "sta", "chn"}`, so other volcanoes or the whole network work the same way. Detections go to `<out>/<year>/NET.STA_<day>_events.csv`, with columns class, start, end, peak, max_prob and snr. The association writes `events.csv`, one row per event with time, n_sta, label and score.

### Tillicum

See section 7 of notebook 02 and `tillicum/run_detection.slurm`. **Not yet tested on Tillicum:** the Slurm account, partition and GPU-request lines are placeholders to check against the Tillicum documentation.

---

The rest of this README describes the original Rainier catalog (RC1) pipeline and its analysis notebooks.

## Catalog Overview

![Catalog overview – event locations, monthly counts, and distance distribution](data/catalog_overview.png)

> **Interactive dashboard** – explore the full catalog at [**akashkharita.github.io/pnw_seismic_event_detection/data/enveloc_dashboard.html**](https://akashkharita.github.io/pnw_seismic_event_detection/data/enveloc_dashboard.html): heatmap / point-cloud toggle, time-series, distance histogram, and per-class / per-station-count filters.

---

## Repository Structure

```
src/          Detection and location scripts
notebooks/    Analysis, validation, and exploration notebooks
data/         Catalog outputs and dashboard
utils/        Station metadata
```

---

## Notebooks

### Detection & Pipeline

| Notebook | What it shows |
|---|---|
| [`plotting_commonly_detected_events.ipynb`](notebooks/plotting_commonly_detected_events.ipynb) | Gathers per-station daily detections, finds events seen at ≥ 4 stations, and plots waveforms + probability curves for network-level events |
| [`walking_through_generate_common_events.ipynb`](notebooks/walking_through_generate_common_events.ipynb) | Step-by-step walkthrough of the common-event aggregation logic (time-alignment, grouping, station-count filtering) |
| [`creating_station_json_file_for_the_detector.ipynb`](notebooks/creating_station_json_file_for_the_detector.ipynb) | Builds the `stations.json` configuration used by the detector |

### Location

| Notebook | What it shows |
|---|---|
| [`enveloc_location_for_detected_events.ipynb`](notebooks/enveloc_location_for_detected_events.ipynb) | Runs ENVELOC on network-level detections; benchmarks sequential vs. parallel waveform downloading |
| [`combining_all_the_locations_into_single_file.ipynb`](notebooks/combining_all_the_locations_into_single_file.ipynb) | Merges per-day ENVELOC outputs into the master catalog CSV |
| [`testing_location_using_enveloc.ipynb`](notebooks/testing_location_using_enveloc.ipynb) | Tests and tunes ENVELOC hyperparameters on a subset of events |

### Catalog Validation & Diagnostics

| Notebook | What it shows |
|---|---|
| [`quakexnet_diagnostic.ipynb`](notebooks/quakexnet_diagnostic.ipynb) | Comprehensive diagnostic: PNSN recall analysis, missed-event classification (confused / ambiguous / missed), single-event trace-through, co-association check, and RC1 vs an early re-association test (`common_detections_v3`, not RC3) |
| [`comparing_with_pnsn_catalog.ipynb`](notebooks/comparing_with_pnsn_catalog.ipynb) | Matches QuakeXNet detections to the PNSN catalog by distance and time tolerance; computes precision/recall |
| [`validating_enveloc_locations_for_esec_events.ipynb`](notebooks/validating_enveloc_locations_for_esec_events.ipynb) | Cross-checks located events against the ESEC documented surface-event catalog (quality score 1–5) |
| [`analyzing_quakexnet_15_years_detection_results.ipynb`](notebooks/analyzing_quakexnet_15_years_detection_results.ipynb) | Bulk analysis of the full 15-year detection run: class distributions, temporal trends, and PNSN comparison |

### Surface Event Characterization

| Notebook | What it shows |
|---|---|
| [`su_clustering_new_new.ipynb`](notebooks/su_clustering_new_new.ipynb) | Clusters surface events by source type using 128-dim QuakeXNet embeddings (best-window extraction → UMAP → HDBSCAN), with spectrogram visualization per cluster |
| [`single_event_analysis.ipynb`](notebooks/single_event_analysis.ipynb) | Deep-dive on a single icefall event: compares STA/LTA, deep-learning, and kurtosis pickers, motivating the need for ENVELOC |
| [`single_event_infrasound_analysis.ipynb`](notebooks/single_event_infrasound_analysis.ipynb) | Infrasound analysis for individual surface events |
| [`visualizing_infrasound_data_for_mt_rainier_surface_events.ipynb`](notebooks/visualizing_infrasound_data_for_mt_rainier_surface_events.ipynb) | Surveys infrasound signatures across the catalog to identify event types with strong infrasound expression |
| [`plotting_the_infrasound_location_with_original_one.ipynb`](notebooks/plotting_the_infrasound_location_with_original_one.ipynb) | Compares ENVELOC seismic locations against infrasound-derived locations |

### Model Diagnostics

| Notebook | What it shows |
|---|---|
| [`quakexnet_diagnostic.ipynb`](notebooks/quakexnet_diagnostic.ipynb) | (see Validation above) |
| [`testing_surface_event_pickers.ipynb`](notebooks/testing_surface_event_pickers.ipynb) | Benchmarks different onset-picking strategies on surface event waveforms |

---

## Using the trained QuakeXNet model

The trained weights (`src/models/quakexnet/base.pt.v3`) and the model definition
(`src/quakexnet.py`) both live in this repo, so no download or SeisBench
patching is required. SeisBench itself is still needed — `QuakeXNet` subclasses
`seisbench.models.base.WaveformModel` and inherits `annotate()` from it.

### Quick start (recommended)

```python
from load_model import load_quakexnet   # run from the src/ directory

model = load_quakexnet()
probs = model.annotate(stream, stride=500)   # stream = 3-component ObsPy Stream
```

`annotate()` returns four traces — `QuakeXNet_eq`, `QuakeXNet_px`,
`QuakeXNet_no`, `QuakeXNet_su`. `px` is the explosion class; `no` is noise and is
ignored by the detection scripts. Resampling to the model's 50 Hz is handled by
SeisBench.

### Alternative: register the model inside SeisBench

Needed only if you want `sbm.QuakeXNet.from_pretrained(...)` to work, e.g. to
share the model across projects.

1. Copy the model definition into the SeisBench package:

   ```bash
   cp src/quakexnet.py "$(python -c 'import seisbench, os; print(os.path.join(os.path.dirname(seisbench.__file__), "models"))')/quakexnet.py"
   ```

2. Add to `seisbench/models/__init__.py`:

   ```python
   from .quakexnet import QuakeXNet
   ```

3. Copy the weights into the SeisBench cache. Note that the cache root is *not*
   always `~/.seisbench` — it can be overridden by `SEISBENCH_CACHE_ROOT`:

   ```bash
   CACHE=$(python -c 'import seisbench; print(seisbench.cache_root)')
   mkdir -p "$CACHE/models/v3/quakexnet"
   cp src/models/quakexnet/base.pt.v3 "$CACHE/models/v3/quakexnet/base.pt.v3"
   echo '{}' > "$CACHE/models/v3/quakexnet/base.json.v3"
   ```

4. Then:

   ```python
   import seisbench.models as sbm
   model = sbm.QuakeXNet.from_pretrained("base", version_str="3")
   ```

---

## Detection Pipeline

### `src/custom_daily_detection.py`

Runs QuakeXNet on continuous waveform data for each station and logs per-station event detections.

**Workflow:**
1. Loads the pre-trained QuakeXNet model and station list from `stations.json`
2. Downloads waveform data from IRIS via ObsPy for each station
3. Runs model inference with a 100 s window and 10 s stride, producing per-window probabilities for `eq`, `px`, and `su`
4. Smooths probability curves with a 5-sample moving average (~50 s)
5. Detects events: start ≥ 0.15, end < 0.15, kept only if max probability ≥ 0.5

**Output** — one CSV per station:

| station | network | class | auc  | mean_prob | max_prob | start_time           | end_time             |
|---------|---------|-------|------|-----------|----------|----------------------|----------------------|
| PARA    | CC      | eq    | 3.37 | 0.35      | 0.54     | 2025-12-13T14:44:22Z | 2025-12-13T14:45:52Z |

---

### `src/custom_generate_common_events.py`

Aggregates per-station detections into network-level common events.

**Workflow:**
1. Merges all per-station CSVs for the chosen date range
2. Rounds start times to the nearest 10 s to align slightly offset detections
3. Groups by rounded start time; computes `num_stations`, `most_common_class`, `mean_auc/max/prob`
4. Keeps only events detected at ≥ 4 stations (default)

**Output** — one CSV per day:

| rounded_start             | num_stations | stations                        | most_common_class | mean_auc |
|---------------------------|--------------|---------------------------------|-------------------|----------|
| 2025-08-03 20:03:30+00:00 | 4            | ['RCM', 'RER', 'STAR', 'OBSR']  | su                | 4.72     |
