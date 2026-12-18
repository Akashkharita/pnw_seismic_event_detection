// Slides for the 12 Dec 2026 meeting with Wes Thelen: su clustering -> rockfall vs avalanche.
// Figures from figs.py (figs/*.png, figs/numbers.json); numbers in the charts are from eq_control/summary.txt and
// aval_blind/labels_joined.csv (claims C144-C146).
//   cd dashboard/slides/wes_clustering && NODE_PATH=../path_site/node_modules node build.js  ->  wes_clustering.pptx
const pptxgen = require("pptxgenjs");
const path = require("path");
const fs = require("fs");
const { applyTheme } = require("/home/ak287/.claude/skills/synced/6853caf9-6a9e-486c-ad95-9b375995fb72_5d7c25e2-ce18-420d-b12d-69502894a028/pptx/scripts/apply_theme.js");

const FIG = p => path.join(__dirname, "figs", p);
const N = JSON.parse(fs.readFileSync(FIG("numbers.json"), "utf8"));
const THEME = {
  name: "Rainier source", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "13212B", lt1: "FFFFFF", dk2: "44535E", lt2: "EEF3F4", accent1: "0072B2", accent2: "B2402A",
            accent3: "D48A00", accent4: "75848E", accent5: "1F7A4A", accent6: "A7B3BA", hlink: "0072B2", folHlink: "44535E" } };
const HEX = THEME.colors, INK = HEX.dk1, MUTED = "75848E", GRID = "D3DDE1";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";                 // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Rockfall or avalanche? From clusters to physics";
const C = pres.SchemeColor;

pres.defineSlideMaster({ title: "TITLE_DARK", background: { color: INK },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: 0.6, y: 1.25, w: 8.8, h: 0.4, fontSize: 12, color: "A7B3BA", charSpacing: 3, bold: true }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.7, w: 8.8, h: 1.5, fontSize: 38, bold: true, color: "FFFFFF", valign: "top" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.35, w: 8.8, h: 1.6, fontSize: 17, color: "D3DDE1", valign: "top" }, text: "" } },
  ] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: 0.5, y: 0.25, w: 9, h: 0.3, fontSize: 11, color: MUTED, charSpacing: 3, bold: true }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.5, w: 9, h: 0.6, fontSize: 24, bold: true, color: INK, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.5, y: 1.08, w: 9, h: 0.45, fontSize: 13, color: HEX.dk2, valign: "top" }, text: "" } },
    { text: { text: "Mt. Rainier su catalog · rockfall vs avalanche · Dec 2026", options: { x: 0.5, y: 5.3, w: 6, h: 0.22, fontSize: 9, color: MUTED } } },
  ],
  slideNumber: { x: 9.0, y: 5.3, w: 0.5, h: 0.22, fontSize: 9, color: MUTED } });

const content = (eyebrow, title, body) => {
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(eyebrow, { placeholder: "eyebrow" }); s.addText(title, { placeholder: "title" });
  if (body) s.addText(body, { placeholder: "body" });
  return s;
};
// image that fits a box keeping its aspect (all figures are 10 x 5.6 or 12 x 6.2 in at 200 dpi)
const img = (s, file, ar, x, y, w, h, name) => {
  let W = w, H = w / ar; if (H > h) { H = h; W = h * ar; }
  s.addImage({ path: FIG(file), x: x + (w - W) / 2, y, w: W, h: H, objectName: name, altText: name });
};
const chartBase = () => ({
  catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontSize: 12, valAxisLabelFontSize: 10,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", valGridLine: { color: GRID, size: 0.5 }, catGridLine: { style: "none" }, catAxisLineShow: false,
  valAxisLineShow: false, dataLabelColor: INK, dataLabelFontSize: 11 });

// 1. title
let s = pres.addSlide({ masterName: "TITLE_DARK" });
s.addText("SU CLUSTERING", { placeholder: "eyebrow" });
s.addText("Rockfall or avalanche? From clusters to physics", { placeholder: "title" });
s.addText("No discrete clusters in the su, but duration at equal size separates falls from flows, and the catalog shows it after fresh snow.", { placeholder: "body" });
s.addNotes("Question from the committee: can su be clustered into rockfall, avalanche, serac fall and noise? Short answer: unsupervised clustering finds no discrete groups; a physics-guided feature (how long an event lasts for its size) does separate rockfalls from snow avalanches, and the catalog shows the expected snow signal. Then three checks: earthquake control, references measured like the catalog, and blind labels.");

// 2. continuum
s = content("CLUSTERING", "No discrete clusters: the su form one continuum",
  "7 path- and site-corrected source features; the references spread along the same cloud. Only tight groups: REDPy repeaters (≥ 4.6% of su).");
img(s, "continuum.png", 2000 / 1120, 0.5, 1.55, 9, 3.7, "Continuum of catalog su with references");
s.addNotes(`Grey: ${N.continuum.n_su.toLocaleString("en-US")} catalog su from the physics-catalog sample, principal components of the 7 reduced features (log durations, rise time, spectral ratios, spectral evolution). PC1 (${Math.round(N.continuum.ev1 * 100)}%) runs from short impulsive events to long emergent ones; icequakes and summit LF sit on the short side, rockfalls and ice falls in the middle, snow avalanches at the long end. Cluster-validity metrics found no discrete groups with QuakeXNet embeddings (collapse to ~3.7 dimensions), physical A&M features, source-corrected features or full-network features. The only tight groups are REDPy repeating families (>= 4.6% of su, ~1,560 families), which fits your point that repeaters are glacial.`);

// 3. duration
s = content("FALL VS FLOW", "At equal size, avalanches last longer than rockfalls",
  "Leave-one-out AUC, rockfall vs snow avalanche: duration 0.80 → + size 0.86 → + size + distance 0.92.");
img(s, "duration.png", 2000 / 1120, 0.5, 1.55, 9, 3.7, "Duration vs size for Rainier references");
s.addNotes("Rainier references only (14 rockfall, 14 snow avalanche; ESEC, flow log, NPS). Rockfalls are bigger and shorter; avalanches are smaller and longer. A flow runs down a long path, so for the same energy it lasts longer than a fall. Other physics features (impacts, spectral evolution, PhaseNet P) did not separate them; only time-spread did.");

// 4. earthquake control (native chart)
s = content("CATALOG TEST", "After fresh snow, su run long; earthquakes do not",
  "Share of events lasting > 1.6× what their size, distance and SNR predict; winter only, same windows, envelopes and ERA5 snow rule.");
s.addChart(pres.charts.BAR, [
  { name: "no new snow (72 h)", labels: ["su", "earthquakes"], values: [11.6, 20.1] },
  { name: "fresh snow (≥ 17 cm in 72 h)", labels: ["su", "earthquakes"], values: [21.8, 21.2] },
], { x: 0.5, y: 1.6, w: 5.6, h: 3.6, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.accent6, HEX.accent1],
     showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.0"%"', valAxisMaxVal: 30, valAxisMinVal: 0,
     valAxisLabelFormatCode: '0"%"', showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: INK, ...chartBase() });
s.addText([{ text: "×1.88", options: { fontSize: 40, bold: true, color: C.accent1, breakLine: true } },
           { text: "su, 95% CI 1.63–2.16 (n 2,767 / 2,650)", options: { fontSize: 12, color: C.text2 } }],
  { isTextBox: true, x: 6.4, y: 1.8, w: 3.1, h: 1.3, margin: 0, objectName: "su ratio" });
s.addText([{ text: "×1.05", options: { fontSize: 40, bold: true, color: C.accent4, breakLine: true } },
           { text: "earthquakes, 95% CI 0.82–1.34 (n 712 / 646)", options: { fontSize: 12, color: C.text2 } }],
  { isTextBox: true, x: 6.4, y: 3.3, w: 3.1, h: 1.3, margin: 0, objectName: "eq ratio" });
s.addNotes("C144. Earthquakes are the negative control: storm noise or snow cover changing site response would lengthen them too. They do not. Also: the su effect rises with snowfall (11% -> 24% across snow72 quintiles), survives after the storm ends (x1.41), holds in every SNR tercile, is stronger for M > 0.5, and windy summer days vs calm summer days show nothing (x0.91). Roughly half of the extra long su after fresh snow should be snow avalanches. Limits: ERA5 is a grid value, not the slope; the 0.2 cut is a choice.");

// 5. references measured like the catalog
s = content("REFERENCE CHECK", "Known avalanches land in the long tail",
  "39 Rainier references through the catalog pipeline: AUC 0.89 vs rock + ice falls. No reference was used to build the score.");
img(s, "refs_scored.png", 2000 / 1120, 0.5, 1.55, 9, 3.7, "Excess duration of references on the catalog scale");
s.addNotes("C145. Each reference matched to its catalog v3 event (median 5 s apart), fetched with the same 8 stations and measured exactly like the sample. Snow avalanches: median excess +0.63 (99th percentile of catalog su), 13/14 in the long tail; rock + ice falls +0.06, 5/25. The four large NPS avalanches get P(avalanche) 0.51-0.78. Misses: a small 3-station avalanche (esec179), one winter ice fall scores high (esec82), and P is zero by construction on days without new snow. The NWAC day-level test was flat (mostly small D1-2 slides near Paradise, fuzzy dates), so it neither confirms nor refutes.");

// 6. worked example
s = content("WHAT THE SCORE SEES", "One high score, one low score",
  "Left: emergent build-up, ~100 s, nothing on infrasound. Right: impulsive bursts with clear arrivals, a few seconds long.");
img(s, "example.png", 2400 / 1240, 0.5, 1.55, 9, 3.7, "Record sections of B25 and B12");
s.addNotes(`Both from the blind set, both winter. B25: P ${N.example.B25.p.toFixed(2)}, M ${N.example.B25.M.toFixed(2)}, ${Math.pow(10, N.example.B25.ex).toFixed(1)}x the expected duration, labelled avalanche. B12: P ${N.example.B12.p.toFixed(2)}, M ${N.example.B12.M.toFixed(2)}, ${Math.pow(10, N.example.B12.ex).toFixed(1)}x expected, labelled earthquake/icequake. Vertical 1-20 Hz, nearest 8 stations; pink = infrasound (first sensor per array, 1-10 Hz, scaled to 5x pre-event noise).`);

// 7. blind labels (native stacked bar)
s = content("BLIND TEST", "Blind labels agree with the score",
  "40 winter su (2020–25) under codes, score and group hidden; one labeller (me). AUC of the score for my avalanche label: 0.91.");
const B = N.blind, cats = ["high score (P > 0.5)", "middle (0.2–0.5)", "low (P < 0.05)", "heard on infrasound"];
s.addChart(pres.charts.BAR, [
  { name: "avalanche", labels: cats, values: B["avalanche"] },
  { name: "rock / ice fall", labels: cats, values: B["rock / ice fall"] },
  { name: "earthquake / icequake", labels: cats, values: B["earthquake / icequake"] },
  { name: "other / can't tell", labels: cats, values: B["other"].map((v, i) => v + B["can't tell"][i]) },
], { x: 0.5, y: 1.6, w: 9, h: 3.6, barDir: "bar", barGrouping: "stacked", barGapWidthPct: 45,
     chartColors: [HEX.accent1, HEX.accent2, HEX.accent4, HEX.accent6], showValue: true, dataLabelPosition: "ctr",
     dataLabelColor: "FFFFFF", catAxisOrientation: "maxMin", valAxisHidden: true, showLegend: true, legendPos: "b",
     legendFontSize: 11, legendColor: INK, ...chartBase(), dataLabelColor: "FFFFFF" });
s.addNotes("C146. High vs low: 10/12 vs 0/10 avalanche (Fisher p = 1e-4). Heard su: 0/8 avalanche (3 rockfall, 1 ice fall), consistent with snow avalanches being acoustically quiet (0/13 snow-avalanche references heard). Caveat: I know the cues the score uses (long and silent), so this shows the score matches an expert reading, not ground truth. That is why an independent labeller matters (ask on the last slide).");

// 8. what did not work
s = content("HONEST LIST", "What did not work", "");
const rows = [["Check", "Result"],
  ["NWAC avalanche days (2023–25)", "Flat: 1.01 [0.70–1.40]; small slides near Paradise, dates ± 2 days"],
  ["Sentinel-1 radar change", "Fails its own positive control (ESEC events 7/38, chance 21%)"],
  ["Sentinel-2 optical", "Fails its positive control (C75)"],
  ["Weather triggers for heard su", "None: wind and rain patterns are infrasound detectability, not triggering"],
  ["DAS (Todas Way, 2025)", "Faint: 10/47 heard su visible above noise"],
  ["Discrete clusters", "None in any feature set; 3-class shares from heard/silent fail"]];
s.addTable(rows.map((r, i) => r.map(t => ({ text: t, options: { bold: i === 0, color: i === 0 ? "FFFFFF" : INK, fill: { color: i === 0 ? INK : (i % 2 ? "FFFFFF" : HEX.lt2) } } }))),
  { x: 0.5, y: 1.25, w: 9, colW: [3.1, 5.9], fontSize: 13, fontFace: "Calibri", border: { type: "none" }, rowH: 0.5, valign: "middle", margin: 0.08 });
s.addNotes("These are reported so the positive results are read in context. Independent evidence beyond seismic and infrasound is still missing at the event level.");

// 9. asks
s = pres.addSlide({ masterName: "TITLE_DARK" });
s.addText("ASKS", { placeholder: "eyebrow" });
s.addText("What would make this solid", { placeholder: "title" });
s.addText([
  { text: "Label the same 40 events blind: an independent check of the score", options: { bullet: { type: "number" }, breakLine: true } },
  { text: "Your Oct–Nov hand labels as a scorecard", options: { bullet: { type: "number" }, breakLine: true } },
  { text: "Catalog ships soft P(avalanche) and flags, not hard classes", options: { bullet: { type: "number" }, breakLine: true } },
  { text: "Ice falls overlap both ends: separate class, or part of 'fall'?", options: { bullet: { type: "number" } } },
], { placeholder: "body" });
s.addNotes("The blind page keeps a separate copy for each labeller, so labels do not mix. Soft probabilities fit the catalog-as-community-resource goal: users choose their own threshold.");

pres.writeFile({ fileName: path.join(__dirname, "wes_clustering.pptx") })
  .then(f => applyTheme(f, THEME)).then(() => console.log("SLIDES_DONE"));
