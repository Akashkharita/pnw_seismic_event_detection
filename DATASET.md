# QuakeXNet v13 training set

The data `src/train_quakexnet.py` trains on. With it, v13 can be retrained from scratch, or retrained with your own events added in the same format. **Download:** Zenodo, [doi:10.5281/zenodo.25262174](https://doi.org/10.5281/zenodo.25262174) (about 5.8 GB; `SHA256SUMS` lists the checksums).

The scripts that built this set read the UW waveform archive (pnwstore) and UW server copies of the PNW ML dataset, so they are not part of this repo. You do not need them to retrain.

## Files

| File | Traces | Content |
|---|---|---|
| `events.h5` / `events.csv` | 46,420 | PNW ML dataset (Ni et al. 2023): ComCat earthquakes (24,726) and explosions (13,379), exotic-catalog surface events (8,315); 2002–2022; one station per row, analyst onset pick |
| `esec.h5` / `esec.csv` | 340 | Surface events from ESEC, the Exotic Seismic Events Catalog of documented landslides, avalanches and rock/ice falls, with onsets picked on the waveforms; 2002–2021 |
| `summit_su.h5` / `summit_su.csv` | 8,204 | Mt Rainier summit surface events, 2010–2022, curated from the Rainier detector output: located at the summit (no blasting there), not earthquake-like on the phase pickers, at least 3 stations agree. `group` = the detector's original call (`v3_px` 4,368, `v3_su` 3,836); all are labelled `su` |
| `noise.h5` / `noise.csv` | 24,829 | PNW ML noise traces, 2002–2022 |

## Arrays

* Event files: `X` has shape (N, 3, 14000) and dtype float16. It holds 280 s at 50 Hz, components E, N, Z, as **ground velocity** (instrument response removed). Each trace is scaled by its max |x|. The onset sits at sample 5500 (110 s).
* Event files also hold `env` (N, 280) float32: the 1 s mean-square envelope of the Z trace, 1–20 Hz, used to measure SNR and to bury events in noise.
* `noise.h5`: `X` (M, 3, 7500) float16, 150 s, same preprocessing.
* Preprocessing up to the window step matches the detector: location choice, 100 Hz, gap merge, response removal, zero-phase 25 Hz low-pass, decimation to 50 Hz.
* Row *i* of a CSV describes row *i* of its `X`. `cls` is the label (`eq`, `px`, `su`); `onset` is the onset time at that station (UTC). `valid_lo` / `valid_hi`, where present, give the samples that hold real data.

## Splits (made by `train_quakexnet.py`, not stored)

* **test:** onset year 2021 or later.
* **val:** 15% of the remaining events, chosen by a hash of `event_id`.
* **train:** the rest.

Noise traces are split the same way by their start time. For v13 the training log reported:

| Split | eq | px | su | noise |
|---|---|---|---|---|
| train | 18,357 | 9,681 | 11,413 | 18,386 |
| val | 3,166 | 1,652 | 2,130 | 3,173 |
| test | 3,203 | 2,046 | 3,316 | 3,270 |

## Adding your own events

Append rows to `events.csv` with the same columns (`event_id, cls, station_network_code, station_code, station_channel_code, onset, ...`), and the matching traces to `events.h5` `X` and `env`, preprocessed as above. `src/event_classifier.station_velocity` gives this (3, 14000) velocity array, already scaled to peak 1, for a station and an onset. `env` is the 1 s mean square of the 1–20 Hz Z trace.
