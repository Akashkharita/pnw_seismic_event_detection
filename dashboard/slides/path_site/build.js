// Slides: source plan step 1 (path + site model), from dashboard/cluster_explainer/data/pathsite.json
// (built by dashboard/cluster_explainer/build_pathsite.py from src/source/path_site.py outputs).
//   cd dashboard/slides/path_site && node build.js   ->  path_site_step1.pptx
const pptxgen = require("pptxgenjs");
const path = require("path");
const fs = require("fs");
const { applyTheme } = require("/home/ak287/.claude/skills/synced/6853caf9-6a9e-486c-ad95-9b375995fb72_5d7c25e2-ce18-420d-b12d-69502894a028/pptx/scripts/apply_theme.js");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "../../cluster_explainer/data/pathsite.json"), "utf8"));
const THEME = {
  name: "Rainier source", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "13212B", lt1: "FFFFFF", dk2: "44535E", lt2: "EEF3F4", accent1: "D48A00", accent2: "0072B2",
            accent3: "1F7A4A", accent4: "B2402A", accent5: "A7B3BA", accent6: "009E73", hlink: "0072B2", folHlink: "44535E" } };
const HEX = THEME.colors, INK = HEX.dk1, MUTED = "75848E", GRID = "D3DDE1";
const BANDS = ["1-2", "2-4", "4-8", "8-16"], BN = { "1-2": "1–2 Hz", "2-4": "2–4 Hz", "4-8": "4–8 Hz", "8-16": "8–16 Hz" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";                 // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Cleaning the sound: removing the road and the room";
const C = pres.SchemeColor;

pres.defineSlideMaster({ title: "TITLE_DARK", background: { color: INK },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: 0.6, y: 1.35, w: 8.8, h: 0.4, fontSize: 12, color: "A7B3BA", charSpacing: 3, bold: true }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.8, w: 8.8, h: 1.5, fontSize: 40, bold: true, color: "FFFFFF", valign: "top" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.45, w: 8.8, h: 1.2, fontSize: 18, color: "D3DDE1", valign: "top" }, text: "" } },
  ] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: 0.5, y: 0.28, w: 9, h: 0.3, fontSize: 11, color: MUTED, charSpacing: 3, bold: true }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.55, w: 9, h: 0.7, fontSize: 28, bold: true, color: INK, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.5, y: 1.22, w: 9, h: 0.5, fontSize: 15, color: HEX.dk2, valign: "top" }, text: "" } },
    { text: { text: "Mt. Rainier · catalog v3 su · source plan, step 1", options: { x: 0.5, y: 5.25, w: 6, h: 0.25, fontSize: 9, color: MUTED } } },
  ],
  slideNumber: { x: 9.0, y: 5.25, w: 0.5, h: 0.25, fontSize: 9, color: MUTED } });

const chartBase = () => ({
  catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontSize: 10, valAxisLabelFontSize: 10,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", valGridLine: { color: GRID, size: 0.5 }, catGridLine: { style: "none" }, catAxisLineShow: false,
  valAxisLineShow: false, dataLabelColor: INK, dataLabelFontSize: 10 });
const content = (eyebrow, title, body) => {
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(eyebrow, { placeholder: "eyebrow" }); s.addText(title, { placeholder: "title" });
  if (body) s.addText(body, { placeholder: "body" });
  return s;
};
const label = (s, text, o) => s.addText(text, { isTextBox: true, margin: 0, fontSize: 12, color: INK, ...o });

// 1. title
let s = pres.addSlide({ masterName: "TITLE_DARK" });
s.addText("SOURCE PLAN · STEP 1", { placeholder: "eyebrow" });
s.addText("Cleaning the sound: removing the road and the room", { placeholder: "title" });
s.addText(`Path + site model for ${D.n_spectra.toLocaleString("en-US")} catalog v3 su events, so that later features describe the source`, { placeholder: "body" });
s.addNotes("Goal of step 1: a station does not hear the source directly. Before measuring source features (rise time, source duration, moving source, radiation), the distance effect (road) and the ground under each station (room) have to be removed.");

// 2. idea diagram
s = content("THE IDEA", "Station = source × road × room", "We want only the source, so the road and the room have to come out first.");
s.addShape(pres.shapes.ISOSCELES_TRIANGLE, { x: 0.6, y: 2.1, w: 3.0, h: 2.6, fill: { color: "E3EAED" }, line: { type: "none" }, objectName: "mountain" });
s.addShape(pres.shapes.OVAL, { x: 1.95, y: 2.25, w: 0.3, h: 0.3, fill: { color: C.accent1 }, line: { type: "none" }, objectName: "source" });
[0.6, 1.0, 1.4].forEach((r, i) => s.addShape(pres.shapes.OVAL, { x: 2.1 - r / 2, y: 2.4 - r / 2, w: r, h: r, fill: { type: "none" }, line: { color: C.accent1, width: 1.5, transparency: 30 + i * 20 }, objectName: `wave${i}` }));
label(s, "SOURCE\nwhat we want", { x: 0.6, y: 4.75, w: 3.0, h: 0.45, align: "center", bold: true });
const station = (x, nm, room) => {
  s.addShape(pres.shapes.ISOSCELES_TRIANGLE, { x: x + 0.3, y: 3.75, w: 0.4, h: 0.4, fill: { color: INK }, line: { type: "none" }, objectName: nm + " station" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 4.15, w: 1.0, h: 0.28, rectRadius: 0.05, fill: { color: room ? C.accent6 : C.accent5, transparency: 40 }, line: { type: "none" }, objectName: nm + " ground" });
  label(s, nm, { x: x - 0.3, y: 4.5, w: 1.6, h: 0.3, align: "center", fontSize: 11, color: MUTED });
};
station(4.6, "near station", false); station(8.0, "far station", true);
s.addShape(pres.shapes.LINE, { x: 2.3, y: 2.45, w: 2.5, h: 1.35, line: { color: INK, width: 1.25, dashType: "dash" } });
s.addShape(pres.shapes.LINE, { x: 2.3, y: 2.4, w: 5.9, h: 1.4, line: { color: INK, width: 1.25, dashType: "dash" } });
label(s, [{ text: "ROAD ", options: { bold: true } }, { text: "fades with distance: spreading + rock soaking it up (more at high pitch)" }], { x: 4.4, y: 1.95, w: 5.1, h: 0.55 });
label(s, [{ text: "ROOM ", options: { bold: true } }, { text: "soft ground under a station = louder" }], { x: 6.9, y: 4.85, w: 2.6, h: 0.35, fontSize: 11 });
s.addNotes("Every station reading mixes three things. Road: geometric spreading plus anelastic attenuation, stronger at high frequency. Room: site amplification under each station. We fit a model log A = source + site - N log R - K R for each band (1-2, 2-4, 4-8, 8-16 Hz) and keep the source term.");

// 3. reason 1: distance ranges
s = content("WHY THE FIRST FIT FAILED", "Each station sees one distance", "Most su are near the summit: is LON quiet because it is far, or because of its ground? The fit cannot tell.");
const st = D.stations.slice().reverse();
s.addChart(pres.charts.BAR, [
  { name: "start", labels: st.map(x => x.sta), values: st.map(x => x.p10) },
  { name: "middle 80% of distances", labels: st.map(x => x.sta), values: st.map(x => +(x.p90 - x.p10).toFixed(1)) }],
  { ...chartBase(), x: 0.5, y: 1.75, w: 6.0, h: 3.4, barDir: "bar", barGrouping: "stacked", chartColors: ["FFFFFF", HEX.accent2],
    valAxisMinVal: 0, valAxisMaxVal: 16, valAxisMajorUnit: 4, showValAxisTitle: true, valAxisTitle: "km from the su to the station",
    valAxisTitleColor: MUTED, valAxisTitleFontSize: 10, valAxisTitleFontFace: "+mn-lt", showLegend: false, barGapWidthPct: 60 });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.85, y: 1.9, w: 2.65, h: 2.9, rectRadius: 0.08, fill: { color: C.background2 }, line: { type: "none" }, objectName: "first fit card" });
label(s, "First fit: attenuation", { x: 7.05, y: 2.05, w: 2.3, h: 0.3, fontSize: 12, color: MUTED });
BANDS.forEach((b, i) => { const k = D.first_K[b];
  label(s, [{ text: BN[b] + "  ", options: { bold: true } }, { text: k > 0 ? "positive" : "NEGATIVE", options: { color: k > 0 ? HEX.accent3 : HEX.accent4, bold: k <= 0 } }],
    { x: 7.05, y: 2.45 + i * 0.42, w: 2.3, h: 0.35, fontSize: 14 }); });
label(s, "Negative = shaking grows with distance: impossible", { x: 7.05, y: 4.15, w: 2.3, h: 0.55, fontSize: 11, color: MUTED });
s.addNotes("Bars show the 10th to 90th percentile of source-station distance for su with a catalog location (4-8 Hz rows). Because each station sees a narrow distance range, the station term and the distance terms trade off. The first joint fit gave negative K (attenuation) at 1-2 and 8-16 Hz, which is unphysical.");

// 4. reason 2: weak far readings dropped
s = content("WHY THE FIRST FIT FAILED", "Weak far readings were dropped", `Readings under ${D.snr_min} dB were dropped, so far stations kept only loud events and looked too loud.`);
const bl = D.cens.bins.slice(0, -1).map((a, i) => `${a}–${D.cens.bins[i + 1]} km`);
s.addChart(pres.charts.BAR, [
  { name: "1–2 Hz", labels: bl, values: D.cens.share["1-2"].map(v => +(100 * v).toFixed(0)) },
  { name: "8–16 Hz", labels: bl, values: D.cens.share["8-16"].map(v => +(100 * v).toFixed(0)) }],
  { ...chartBase(), x: 0.5, y: 1.75, w: 6.0, h: 3.4, barDir: "col", chartColors: [HEX.accent5, HEX.accent4], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: '0"%"', valAxisMinVal: 0, valAxisMaxVal: 60, valAxisMajorUnit: 20,
    valAxisLabelFormatCode: '0"%"', showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: INK, barGapWidthPct: 50,
    showValAxisTitle: true, valAxisTitle: "readings too weak", valAxisTitleColor: MUTED, valAxisTitleFontSize: 10, valAxisTitleFontFace: "+mn-lt" });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.85, y: 1.9, w: 2.65, h: 2.9, rectRadius: 0.08, fill: { color: C.background2 }, line: { type: "none" }, objectName: "fix card" });
label(s, "The fix", { x: 7.05, y: 2.05, w: 2.3, h: 0.3, fontSize: 12, color: MUTED });
label(s, "Keep weak readings as “at most this loud”", { x: 7.05, y: 2.4, w: 2.3, h: 0.8, fontSize: 16, bold: true });
label(s, `A censored fit uses them as upper limits instead of dropping them (${D.fit2["8-16"].n_cens.toLocaleString("en-US")} such readings at 8–16 Hz).`, { x: 7.05, y: 3.3, w: 2.3, h: 1.3, fontSize: 12, color: HEX.dk2 });
s.addNotes("Share of su station readings with band SNR below 10 dB by distance. At 8-16 Hz, 40-50% of readings beyond 6 km are too weak. Dropping them biases far amplitudes upward and flattens the apparent decay. Fit2 keeps them as upper limits (censored normal, EM).");

// 5. fix: coda site terms
s = content("THE FIX", "The room, from earthquake echoes", `Late echoes (coda, ${D.coda.win[0]}–${D.coda.win[1]} s after the first peak) spread evenly, so station differences are the ground only.`);
const cs = Object.entries(D.coda.site["4-8"]).map(([k, v]) => [k.split(".")[1], v]).sort((a, b) => a[1] - b[1]);
s.addChart(pres.charts.BAR, [{ name: "site term 4–8 Hz", labels: cs.map(x => x[0]), values: cs.map(x => +x[1].toFixed(2)) }],
  { ...chartBase(), x: 0.5, y: 1.75, w: 6.0, h: 3.4, barDir: "bar", chartColors: [HEX.accent2], invertedColors: [HEX.accent1],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.00;-0.00;0.00", valAxisMinVal: -0.4, valAxisMaxVal: 0.4, valAxisMajorUnit: 0.2,
    valAxisLabelFormatCode: "+0.0;-0.0;0", showLegend: false, barGapWidthPct: 45,
    showValAxisTitle: true, valAxisTitle: "log10 amplification (0.3 ≈ 2× louder)", valAxisTitleColor: MUTED, valAxisTitleFontSize: 10, valAxisTitleFontFace: "+mn-lt" });
[["quieter ground", HEX.accent1, 1.75], ["louder ground", HEX.accent2, 4.8]].forEach(([t, c, x]) => label(s, t, { x, y: 1.72, w: 1.5, h: 0.25, fontSize: 10, color: c, bold: true }));
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.85, y: 1.9, w: 2.65, h: 2.9, rectRadius: 0.08, fill: { color: C.background2 }, line: { type: "none" }, objectName: "coda card" });
label(s, "Local earthquakes used", { x: 7.05, y: 2.05, w: 2.3, h: 0.3, fontSize: 12, color: MUTED });
BANDS.forEach((b, i) => label(s, [{ text: BN[b] + "  ", options: { bold: true } }, { text: D.coda.n_eq[b].toLocaleString("en-US") }], { x: 7.05, y: 2.45 + i * 0.42, w: 2.3, h: 0.35, fontSize: 14 }));
label(s, "Then only the road is fitted on su", { x: 7.05, y: 4.15, w: 2.3, h: 0.55, fontSize: 11, color: MUTED });
s.addNotes("Coda normalisation: the coda RMS 20-40 s after the earliest station peak of each local earthquake anchor; event + station least squares, station terms averaging to zero. Shown for 4-8 Hz. These site terms are held fixed in the su path fit, which breaks the trade-off between site and distance.");

// 6. the test: before / after, 2x2
s = content("THE TEST", "Distance should stop mattering", [{ text: "Held-out events, every station clear; median leftover per distance bin (log10).  " },
  { text: "▬ before  ", options: { color: HEX.accent5, bold: true } }, { text: "▬ after  ", options: { color: INK, bold: true } }, { text: "▬ flat zone ±0.1", options: { color: HEX.accent3, bold: true } }]);
BANDS.forEach((b, i) => {
  const c = D.check[b], x = 0.5 + (i % 2) * 4.55, y = 1.75 + Math.floor(i / 2) * 1.72, lab = c.raw.map(p => p.r.toFixed(1));
  s.addChart(pres.charts.LINE, [
    { name: "+0.1", labels: lab, values: lab.map(() => 0.1) }, { name: "−0.1", labels: lab, values: lab.map(() => -0.1) },
    { name: "before", labels: lab, values: c.raw.map(p => p.med) }, { name: "after", labels: lab, values: c.after.map(p => p.med) }],
    { ...chartBase(), x, y, w: 4.4, h: 1.65, chartColors: [HEX.accent3, HEX.accent3, HEX.accent5, INK], lineSize: 2, lineDataSymbol: "none",
      valAxisMinVal: -0.4, valAxisMaxVal: 0.4, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "+0.0;-0.0;0", showLegend: false,
      showTitle: true, title: `${BN[b]}  ·  spread ${c.std_raw} → ${c.std_after}`, titleFontSize: 11, titleColor: INK,
      catAxisLabelFontSize: 8, valAxisLabelFontSize: 8, showCatAxisTitle: i >= 2, catAxisTitle: "km from source", catAxisTitleFontSize: 8, catAxisTitleColor: MUTED, catAxisTitleFontFace: "+mn-lt" });
});
s.addNotes("Gray = raw readings, demeaned per event (no correction). Black = after removing the coda site terms, spreading R^-0.5 and attenuation K fitted on the other half of the events. Only held-out events whose every station is above 10 dB (no censoring) with at least 4 stations. 1-2 and 2-4 Hz are flat within 0.1; 4-8 Hz reaches +0.11 at 17 km; 8-16 Hz is not flat (-0.07 near, +0.15 far).");

// 7. report card
s = content("RESULT", "Report card: 1–2 and 2–4 Hz pass", "4–8 Hz just misses at far stations; 8–16 Hz is not clean yet.");
BANDS.forEach((b, i) => {
  const c = D.check[b], f = D.fit2[b], flat = c.after.every(p => Math.abs(p.med) <= 0.1), maxd = Math.max(...c.after.map(p => Math.abs(p.med)));
  const x = 0.5 + i * 2.3, ok = flat;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.9, w: 2.1, h: 3.1, rectRadius: 0.1, fill: { color: ok ? "E2F3E9" : "F8E6E1" }, line: { type: "none" }, objectName: `card ${b}` });
  label(s, BN[b], { x: x + 0.2, y: 2.05, w: 1.7, h: 0.4, fontSize: 20, bold: true, fontFace: "Cambria" });
  label(s, ok ? "PASS" : (maxd < 0.12 ? "JUST MISSES" : "NOT YET"), { x: x + 0.2, y: 2.5, w: 1.7, h: 0.3, fontSize: 12, bold: true, color: ok ? HEX.accent3 : HEX.accent4 });
  const row = (y, good, t) => label(s, [{ text: good ? "✓ " : "✗ ", options: { color: good ? HEX.accent3 : HEX.accent4, bold: true } }, { text: t }], { x: x + 0.2, y, w: 1.8, h: 0.5, fontSize: 12 });
  row(2.95, f.K > 0, "fades with distance");
  row(3.45, flat, flat ? "flat after cleaning" : `off by up to ${maxd.toFixed(2)}`);
  row(3.95, c.std_after < c.std_raw, `spread ${c.std_raw} → ${c.std_after}`);
  label(s, `${c.n_events.toLocaleString("en-US")} test events`, { x: x + 0.2, y: 4.55, w: 1.8, h: 0.3, fontSize: 10, color: MUTED });
});
s.addNotes("Pass = attenuation positive, held-out leftover within +-0.1 log10 at every distance bin, and leftover scatter lower than raw. Use 1-8 Hz corrected source levels for step 2, 1-4 Hz with most confidence.");

// 8. leftovers by station
s = content("NOT CLEAN YET", "Some stations stay too quiet for su", "PANH and PARA (south side) stay quieter than the earthquake echoes predict. Different ground for surface sources, or the direction the shaking leaves the source?");
const lb = Object.entries(D.check["4-8"].by_station).sort((a, b) => a[1] - b[1]);
s.addChart(pres.charts.BAR, [{ name: "leftover 4–8 Hz", labels: lb.map(x => x[0]), values: lb.map(x => +x[1].toFixed(2)) }],
  { ...chartBase(), x: 0.5, y: 1.95, w: 6.0, h: 3.2, barDir: "bar", chartColors: [HEX.accent2], invertedColors: [HEX.accent1],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.00;-0.00;0.00", valAxisMinVal: -0.4, valAxisMaxVal: 0.4, valAxisMajorUnit: 0.2,
    valAxisLabelFormatCode: "+0.0;-0.0;0", showLegend: false, barGapWidthPct: 45,
    showValAxisTitle: true, valAxisTitle: "median leftover, log10 (−0.3 ≈ half as loud)", valAxisTitleColor: MUTED, valAxisTitleFontSize: 10, valAxisTitleFontFace: "+mn-lt" });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.85, y: 2.1, w: 2.65, h: 2.7, rectRadius: 0.08, fill: { color: C.background2 }, line: { type: "none" }, objectName: "leftover card" });
label(s, "Also left over", { x: 7.05, y: 2.25, w: 2.3, h: 0.3, fontSize: 12, color: MUTED });
label(s, "One station reading still varies about 2× after cleaning", { x: 7.05, y: 2.6, w: 2.3, h: 0.9, fontSize: 15, bold: true });
label(s, "So source features should combine several stations, never trust one.", { x: 7.05, y: 3.6, w: 2.3, h: 1.0, fontSize: 12, color: HEX.dk2 });
s.addNotes("Median held-out leftover per station at 4-8 Hz after the coda site terms. PANH and PARA -0.25 to -0.29, RCS +0.15. Untested: either su-specific site response (surface sources, topography) or a directional source effect; it may become a radiation-pattern feature in step 2. Leftover scatter per reading is about 0.33-0.37 log10 (factor ~2).");

// 9. Q trade-off
s = content("A WARNING", "Cleaning works; Q is not a result", "Both rows clean the data equally well (same leftover spread) but give very different Q, so the model is a correction only.");
const rows = [[{ text: "Band", options: { bold: true, color: "FFFFFF", fill: { color: INK } } },
  { text: "Spreading 0.5 (surface waves)", options: { bold: true, color: "FFFFFF", fill: { color: INK } } },
  { text: "Spreading 1.0 (body waves)", options: { bold: true, color: "FFFFFF", fill: { color: INK } } }]];
BANDS.forEach(b => { const [a, c] = D.trade[b]; const cell = x => (x.Q ? `Q ${x.Q}` : "Q impossible (K < 0)") + `\nleftover spread ${x.std}`;
  rows.push([{ text: BN[b], options: { bold: true } }, { text: cell(a) }, { text: cell(c) }]); });
s.addTable(rows, { x: 0.5, y: 1.85, w: 9.0, colW: [1.4, 3.8, 3.8], fontSize: 13, color: INK, border: { type: "solid", pt: 0.75, color: GRID }, rowH: 0.5, valign: "middle", margin: 0.08 });
s.addNotes("Held-out complete events, coda site terms fixed. Geometric spreading N and attenuation K trade off over the 1-25 km range: N=0.5 gives Q 35-123, N=1.0 gives Q 112-292 (and an impossible K<0 at 1-2 Hz), with the same residual scatter. Do not quote Q from this model; it is a correction only. V = 2 km/s assumed for Q.");

// 10. takeaway
s = pres.addSlide({ masterName: "TITLE_DARK" });
s.addText("WHAT WE CAN USE", { placeholder: "eyebrow" });
s.addText("A clean source level for 34,383 events, 1–8 Hz", { placeholder: "title" });
s.addText("Next, step 2: source features from these clean levels: spectrum shape, source duration (distance → 0), rise time at the nearest station, number of impacts, speed of a moving source.", { placeholder: "body" });
s.addNotes("Output: /data/wsd01/ak287/source/source_spectra.parquet (event source level per band). Code: src/source/path_site.py (steps amps, coda, fit2). Open items: 8-16 Hz far-distance misfit, PANH/PARA leftover, N-Q trade-off.");

(async () => {
  const out = path.join(__dirname, "path_site_step1.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
