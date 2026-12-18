# Surface event (`su`) clustering — where things stand

A plain-language record of what we tried, what broke, and what we're doing about it.
Written 2026-09-19.

---

## 1. What we were trying to do

We have a pile of "su" events at Mount Rainier — the rumbly surface stuff.
Avalanches, rockfalls, icequakes, that kind of thing.

The goal: **sort them into a few piles, then check whether the piles mean anything real.**
Ideally "this pile is avalanches, that pile is rockfalls."

---

## 2. Where the 2,639 number came from

Short answer: **2,639 was never your dataset. It was a prototype sample.**

Here's the actual ladder, all of it measured from `data/master_catalog.parquet`:

| what | how many |
|---|---|
| all detections in the master catalog | **1,412,270** |
| classified `su` by majority vote | **735,092** |
| "clean su" pool (the filter the notebook used) | **181,685** |
| stratified sample actually drawn | ~3,200 |
| survived waveform download | **2,639** |

The "clean su" filter, from `su_clustering_new_new.ipynb`:

```python
su_clean = df[
    (df['most_common_class'] == 'su') &
    (df['frac_su'] >= 0.67) &      # at least 2/3 of stations voted su
    (df['frac_eq'] < 0.1) &        # almost no station said earthquake
    (df['high_confidence'] | df['unanimous'])
]
```

Then it drew **~200 events per year**, evenly across 2010–2025, so the dense recent
years wouldn't swamp the sparse early ones. 16 years × ~200 = ~3,200 requested.
232 downloads failed, so **2,639 made it through**.

The notebook comment says it out loud: `# ~3200 events total — adjust based on patience`.

**So you weren't wrong to expect 100k+.** You have 181,685 clean su events available.
The embedding run was a prototype that was never scaled up — and it's easy to miss,
because 2,639 is what every downstream file inherited.

---

## 3. What went wrong with the clustering

### The fingerprints were bad

To sort events you need to describe each one with numbers. We used QuakeXNet's
"embedding" — 128 numbers per event, like a fingerprint.

Those 128 numbers only carried about **3–4 numbers' worth** of real information.

**Why?** QuakeXNet was trained to answer *one* question: *"is this an earthquake, a
surface event, or noise?"* That's its whole job. So it learned to describe the
difference between those big types, and nothing else.

Then we handed it a box where **everything is already a surface event**. All the
fingerprints look nearly identical. It's like asking someone who only knows
"cat vs dog" to tell you the dog's breed — that's not what they learned.

**And worse:** the second-biggest chunk of those numbers (about a fifth) turned out to
be the computer reporting *its own confidence* that this was a surface event. That's
the model talking about itself, not about the rock or the ice.

### So the piles didn't hold up

Three checks, all bad:

- **No natural number of piles.** Every measure said there's no good place to cut.
- **The piles don't hold still.** Shake the data slightly, re-sort, get completely
  different piles. Scored ~0.37 where you need ~0.75.
- **One "great" answer was fake.** One method scored well by putting **12 events** in
  one pile and **2,627** in the other. That's not sorting.

### And they didn't mean anything physical

| question | answer |
|---|---|
| Do the piles differ in distance from the summit? | ❌ No (p = 0.84) |
| Do they happen in different seasons? | ❌ Barely (p = 0.046, basically noise) |
| Do they differ in number of stations that heard them? | ✅ **Strongly** (p = 1e-34) |

That last one looks exciting but it's the disappointing one. "How many stations heard
it" just means **how loud it was**. The piles were mostly sorting loud from quiet.

Allstadt & Malone (2014) found real seasonal patterns. We didn't reproduce that.

### One hopeful bit

The piles aren't pure garbage. If they were random, you could guess an event's pile
from its date and station count alone — you mostly can't (only +3.5 points over
baseline guessing). So they contain *something* about the waveform. Just weak,
wobbly, and not lined up with anything physical.

---

## 4. The fix: describe events by what they actually do

Instead of numbers from a model trained on the wrong question, **measure things you
can name** — the same axes Allstadt & Malone discriminate on.

New code, all in `src/`:

| file | what it does |
|---|---|
| `su_waveforms.py` | fetches and cleans waveforms (lifted out of the old notebook) |
| `su_features.py` | measures the 22 physical features |
| `run_su_features.py` | runs it over the catalog, resumable and parallel |
| `su_crosscorr.py` | the decisive cross-correlation test |

**None of this uses location** — we still don't have locations for everything, so
nothing here depends on them.

### The 22 features

**Shape in time** — separates a short sharp icequake from a long emergent rockfall:

- `duration_s` — how long it shakes
- `rise_time_s` / `decay_time_s` / `rise_ratio` — build-up vs fade-out
- `onset_sharpness` — sudden snap, or slow swell?
- `coda_decay_rate` — how fast it dies away
- `env_kurtosis`, `env_skew`, `env_rms_ratio` — spiky, or sustained and cigar-shaped?
- `crest_factor` — peak relative to typical amplitude

**Shape in frequency** — high-pitched vs low-pitched:

- `peak_freq_hz`, `spec_centroid_hz`, `spec_bandwidth_hz`, `spec_rolloff85_hz`
- `freq_index` — the standard volcano-seismology high/low energy ratio
- `spec_flatness` — pure tone, or broadband hiss?
- `band_ratio_1_3`, `band_ratio_3_6`, `band_ratio_6_10`, `band_ratio_10_20`

**Drift** — does the pitch fall as the event runs? Debris flows do this. Stick-slip
icequakes don't:

- `centroid_drift_hz`, `centroid_ratio_late_early`

### Proof they work

Fed two synthetic signals through:

| feature | short sharp event | long emergent event |
|---|---|---|
| `duration_s` | 5.2 | 53.6 |
| `onset_sharpness` | 10.5 | 0.9 |
| `freq_index` | +1.20 | −1.42 |

Clean separation on exactly the axes we care about.

---

## 5. Three bugs found along the way

All three were real and all three are fixed. Bug 2 matters for anything in this repo
that uses event times; Bug 3 was mine and I reported its wrong conclusion to you before
catching it.

### Bug 1: duration was measuring the whole recording

The first version measured duration from a cumulative-energy curve. That quietly
integrates the pre-event and post-event **noise** too, so it reported ~65 s — the
full analysis window — for basically every event.

Fixed by measuring the noise floor from the quiet stretch before the event, then
timing only the stretch that rises above it. Duration now comes out at a sensible
**~6 s median** on real data.

### Bug 2: the catalog event time is ~40 seconds early

This one is worth knowing about generally.

Turns out `rounded_start` in the master catalog is **not** when the event happens. It's
the start of a detection cluster, and the actual shaking arrives a median of **~40
seconds later**. Some events were off by 69 s.

Measuring features at `rounded_start` mostly measures **silence**.

Fixed by adding an STA/LTA onset detector that finds the event itself, then anchoring
every measurement to that.

**And it independently checks out.** QuakeXNet's own peak time — computed a completely
different way, by the neural net — sits a median **40.0 s** after `rounded_start`.
Our detector says **38.9 s**. Two unrelated methods, same answer. The detector is
finding real events.

### Bug 3: my own detection gate was throwing away good events

**This one was mine, and it was worse than the two above.** Recording it here because
the earlier version of this document repeated the wrong conclusion.

I first built the gate as: *signal* = 20 s after the detected onset, *noise* = 30 s to
5 s **before** it. Anything under 6 dB was dropped as junk. On that rule **44% of the
catalog got rejected**, and I reported that 44% as "near-noise detections."

That was wrong. The rejected events have real signal in them:

| measure, on 25 rejected events | value |
|---|---|
| max STA/LTA | median **8.64** (gate needed 3.0) |
| best-window SNR | median **9.87 dB** (gate needed 6.0) |
| would pass STA/LTA alone | **96%** |

They were also statistically indistinguishable from accepted events on the catalog's
own numbers — same `frac_su` (1.00), same `mean_prob` (0.41 vs 0.43).

**Why the gate failed:** it assumed the 30 s before an event is quiet. Rainier surface
events often run for tens of seconds, so that "noise" window landed *inside the event*.
Loud ÷ loud ≈ 1 → SNR ≈ 0 dB → rejected. The diagnostics showed flatly impossible
combinations:

```
MR0489444 RCS   STA/LTA = 19.4   SNR = -2.0 dB
MR0009918 RCS   STA/LTA = 13.0   SNR = -0.4 dB
```

A STA/LTA of 19 means a big amplitude jump; −2 dB means it was *quieter* after the pick
than before. Both can't hold unless the noise window is sitting on the event.

**The gate was biased against precisely the long emergent rockfalls that matter most.**
Short impulsive events have quiet lead-ins and sailed through; long ones were eaten.

**Fix:** the noise level is now the **20th percentile of a sliding-RMS profile over the
whole record**, not a fixed pre-event window. An event cannot hide the noise floor from
a percentile unless it fills most of the record. Detection rate went from 56% to
**100%** on a validation sample.

**The model was not detecting bullshit.** That conclusion was an artefact of this bug.

---

## 6. The decisive test (`su_crosscorr.py`)

This is the honest test that was never run.

**Plain version:** take two events from the same pile and lay their squiggles on top of
each other. Do they match? Now compare against events from *different* piles.

- If same-pile events match better → the piles are real.
- If they don't → the fingerprints are worthless, throw them out.

Two similarity measures, because surface events aren't all one kind:

- **`cc_waveform`** — matches the actual wiggles. This is the Allstadt & Malone
  measure, right for repeating icequakes that share a source and share a waveform.
- **`cc_envelope`** — matches the overall shape. Rockfalls never repeat wiggle-for-wiggle,
  but two similar rockfalls do share a shape. Waveform matching alone would wrongly
  call them dissimilar.

Significance comes from shuffling the pile labels 1,000 times and checking whether the
real separation beats the shuffled ones. Shuffling *labels* rather than pairs keeps the
pile sizes intact, so the only thing destroyed is the link between label and waveform.

The script scores **both** the old embedding labels and the new physical-feature
labels, so they're directly comparable on the same events.

---

## 7. The result

**The physical features work. The test is passed.**

Extraction finished over 4,800 sampled events: **2,872 passed the detection gate** (60%),
1,927 rejected, 1 no-data, 0 errors. 21 of the 22 features have 100% coverage.

Then the decisive test — correlate 150,000 event pairs, split into same-cluster and
different-cluster, and permute the labels 1,000 times to get a null.

### Head to head, same 879 events, same waveforms

| labels | `cc_waveform` separation | z | `cc_envelope` separation | z |
|---|---|---|---|---|
| **physical features** | **+0.0442** | 26.4 | **+0.0375** | 10.0 |
| old QuakeXNet embedding | +0.0092 | 6.3 | +0.0124 | 3.8 |

Physical features separate **~5x better** on the Allstadt & Malone waveform measure and
**~3x better** on envelope shape. Both at p = 0.001 (the floor for 1,000 permutations).

On the full 2,871-event set the physical result is slightly stronger still (+0.0482,
z = 40.9), but the 879-event comparison above is the honest one: same events, same
pairs, only the labelling differs.

### Three honest caveats

**The old embedding was not worthless.** It scores small but real (z = 6.3, p = 0.001).
The earlier draft's suspicion that it might carry *no* source information was too harsh
— it carries a little. The fair criticism is that it was too weak and too unstable to
cluster on, not that it was empty.

**The effect is moderate, not dramatic.** Same-cluster waveform CC of 0.23 vs 0.18
across clusters means a real tendency, not tight families. A&M's repeating stick-slip
icequakes correlate at 0.8+; nothing here is close to that. The very large z reflects
150,000 pairs, not a large effect — with that many pairs, small differences become
overwhelmingly significant.

**A leak was caught and removed.** The first physical run accidentally clustered on
`n_vertical`, `n_cand`, `n_agree` and `onset_spread_s` — detectability properties, the
exact contamination that made `num_stations` the only strong separator in the original
study. Removing them moved the result from +0.0482 to +0.0442, so the leak was real but
minor. The numbers above are the clean ones.

### What this licenses, and what it does not

Licensed: the physical feature space is a better basis for `su` clustering than the
QuakeXNet embedding, by a factor of about five, measured directly on waveforms.

Not licensed: calling the six clusters event types. That still needs the clusters to
line up with something physical, and the CC effect size says they will be fuzzy
categories at best.

---

## 8. Still open

- **Scale up.** 4,800 of 181,685 have been processed. The run resumes, so a larger
  `--per-year` extends rather than restarts.
- **Choose k honestly.** k=6 was inherited from the embedding work for comparability,
  not selected. Run the separation test across k to see where it peaks.
- **The detection gate biases toward well-recorded events** — 48% pass at 3 stations vs
  77% at 7 (§5). Rejections are almost entirely "one station saw it, nobody
  corroborated" (1,800 of 1,927), not empty waveforms. Every row now records
  `n_vertical`, `n_cand`, `n_agree`, `onset_spread_s` so this can be measured.
- **Mild year trend.** 2010-2018 pass at 48-64%, 2019-2025 at 57-74%. Seasonal results
  are safe; a claimed long-term *rate* change would need correcting for this.
- **The locatable-only question.** Restricting to enveloc-located events (41,031 of
  181,685) would target large events but delete the small repeating icequakes that were
  A&M's headline result. Worth running both ways and comparing.


---

## 9. The one-paragraph version

The clustering never failed because the clustering was wrong — the input numbers were.
A classifier's fingerprint cannot describe variation *within* the one class it was
trained to isolate. Replacing it with 22 direct physical measurements of the waveform
produces clusters that are about five times better at grouping genuinely similar
waveforms, confirmed by cross-correlation against a permutation null. Along the way:
the catalog's event times run ~40 s early, and three successive versions of my own
detection gate were wrong before one passed its consistency check.
