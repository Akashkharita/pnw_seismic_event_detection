// Slides for the 18 Dec 2026 meeting with Wes Thelen: catalog QC (station coherence, near-station P/S, multi-transient windows).
// Figures from figs.py (figs/surges.png, figs/numbers.json); numbers from coherence.parquet and the two blind review pages
// (claims C147, C148).
//   cd dashboard/slides/wes_qc && NODE_PATH=../path_site/node_modules node build.js  ->  wes_qc.pptx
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
pres.title = "Catalog QC: do the stations agree?";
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
    { text: { text: "Mt. Rainier su catalog · station QC · Dec 2026", options: { x: 0.5, y: 5.3, w: 6, h: 0.22, fontSize: 9, color: MUTED } } },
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
s.addText("CATALOG QC", { placeholder: "eyebrow" });
s.addText("Do the stations agree on each event?", { placeholder: "title" });
s.addText(`Three checks on all ${N.n_events.toLocaleString("en-US")} v3 events: station coherence, an S wave at the summit stations, and second transients in the window.`, { placeholder: "body" });
s.addNotes(`Your 11 Dec question: are the events in the catalog real single events seen coherently across the network? Each event: 1-8 Hz envelopes of stations with SNR >= 5, aligned with 2 km/s moveout from the catalog location, each station cross-correlated with the median of the others. ${Math.round(N.tested * 100)}% of events have >= 3 such stations and can be tested (tier A ${Math.round(N.tiers.A.qc_tested * 100)}%, C ${Math.round(N.tiers.C.qc_tested * 100)}%). Results go into the catalog as columns and flags, not cuts.`);

// 2. bad stations
s = content("STATION COHERENCE", "Disagreeing stations are a few sites, not the network",
  "Share of event-stations whose envelope is off by > 10 s or does not correlate with the others (corr < 0.3).");
const bs = Object.entries(N.bad_sta);
s.addChart(pres.charts.BAR, [{ name: "bad", labels: bs.map(r => r[0]), values: bs.map(r => Math.round(r[1] * 1000) / 10) }],
  { x: 0.5, y: 1.6, w: 9, h: 3.6, barDir: "col", barGapWidthPct: 40, chartColors: [HEX.accent2], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: '0"%"', dataLabelFontSize: 10, valAxisHidden: true, valAxisMinVal: 0,
    showLegend: false, ...chartBase(), catAxisLabelFontSize: 10 });
s.addNotes(`OPCH ${Math.round(N.bad_sta.OPCH * 100)}%, then RER, FMW, PR04 (~23-26%); best MILD and COPP (~4%). Per event, at least one station disagrees in ${Math.round(N.tiers.A.qc_bad_sta * 100)}% of tier A, ${Math.round(N.tiers.B.qc_bad_sta * 100)}% of B and ${Math.round(N.tiers.C.qc_bad_sta * 100)}% of C tested events. The column bad_sta lists which station, so a user can drop that station rather than the event. Tier A located su are off in only 1-2.5% of station picks.`);

// 3. quake-like
s = content("S WAVE AT THE SUMMIT", "A picker S on a surface event is usually noise",
  "EQTransformer S ≥ 0.7 at RCS/STAR/RCM: 73% of PNSN quakes, 8% of PNSN su, but 28% of catalog su. Blind look at 28 events:");
const P = N.ps, pc = ["flagged su (20)", "PNSN-type quakes (4)", "su with no S (4)"], pk = ["flagged", "eq", "clean_su"];
s.addChart(pres.charts.BAR, [
  { name: "earthquake (P and S)", labels: pc, values: pk.map(k => P[k].quake) },
  { name: "surface event", labels: pc, values: pk.map(k => P[k].su) },
  { name: "noise / can't tell", labels: pc, values: pk.map(k => P[k].noise + P[k].unsure) },
], { x: 0.5, y: 1.6, w: 9, h: 3.6, barDir: "bar", barGrouping: "stacked", barGapWidthPct: 45,
     chartColors: [HEX.accent4, HEX.accent1, HEX.accent6], showValue: true, dataLabelPosition: "ctr",
     catAxisOrientation: "maxMin", valAxisHidden: true, showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: INK,
     ...chartBase(), dataLabelColor: "FFFFFF" });
s.addNotes("C147. Validation on 216 days with PNSN events: S probability separates PNSN quakes (<= 22 km) from PNSN su with AUC 0.88 (tier A 0.93, C 0.71). But on the bulk catalog the flag fires on 28% of su, more for small events and in 2010-14, which points to noise picks. Blind tier-A check (one labeller, me): 1 of 20 flagged su is a quake; controls behave (3/4 quakes called quakes, 3/4 clean su called su). Inside the flagged set the S probability does not rank the quake higher (0.74 vs 0.85-0.87 for su). So s_near_max ships as a column, not a cut.");

// 4. multi example
s = content("SECOND TRANSIENTS", "Surges of one event, or two events?",
  "13% of su windows have a second transient at most stations ≥ 15 s from the peak; half of high avalanche-score su do.");
img(s, "surges.png", 2400 / 1240, 0.5, 1.55, 9, 3.7, "Record sections of M20 and M31");
s.addNotes("Left: M20, high P(avalanche), labelled one event in surges: the record never drops back to noise and every burst keeps the same station order. Right: M31, P = 0, labelled separate events: the record returns to noise between a burst at ~5 s and another at ~80 s. Vertical 1-20 Hz, nearest 8 stations.");

// 5. multi labels
s = content("SECOND TRANSIENTS", "On high-score su, the second transient is a surge",
  "40 su under codes, group hidden; one labeller (me). The avalanche long-tail result does not come from merged events.");
const M = N.multi, mc = ["high score, flagged (24)", "low score, flagged (8)", "high score, not flagged (8)"], mk = ["high_multi", "low_multi", "high_single"];
s.addChart(pres.charts.BAR, [
  { name: "one event, surges", labels: mc, values: mk.map(k => M[k].surges) },
  { name: "one event, one pulse", labels: mc, values: mk.map(k => M[k].single) },
  { name: "separate events", labels: mc, values: mk.map(k => M[k].separate) },
], { x: 0.5, y: 1.6, w: 9, h: 3.6, barDir: "bar", barGrouping: "stacked", barGapWidthPct: 45,
     chartColors: [HEX.accent1, HEX.accent6, HEX.accent2], showValue: true, dataLabelPosition: "ctr",
     catAxisOrientation: "maxMin", valAxisHidden: true, showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: INK,
     ...chartBase(), dataLabelColor: "FFFFFF" });
s.addNotes("C148. High-score flagged: 24/24 surges, all 'sure'. Low-score flagged: 3/8 separate, all with the second burst ~70 s later, so on low-score su the flag sometimes does catch two events. The flag also misses surges (4/8 high-score unflagged events surge). Fresh-snow long-tail ratio without any flagged events: x1.77 (x1.87 with them). Caveat: one labeller who knew the hypothesis and had seen 12 of these events before; the 12 new ones agree.");

// 6. asks
s = pres.addSlide({ masterName: "TITLE_DARK" });
s.addText("FOR THE CATALOG", { placeholder: "eyebrow" });
s.addText("Columns and flags, not cuts", { placeholder: "title" });
s.addText([
  { text: "bad_sta, multi, s_near_max ship as columns", options: { bullet: { type: "number" }, breakLine: true } },
  { text: "Would you label 10 of the multi windows blind?", options: { bullet: { type: "number" }, breakLine: true } },
  { text: "OPCH, RER, FMW: known site problems?", options: { bullet: { type: "number" } } },
], { placeholder: "body" });
s.addNotes("A second labeller is the missing piece for both blind checks. The station question: OPCH disagrees in more than half of its event-stations; is that a known site or timing issue?");

pres.writeFile({ fileName: path.join(__dirname, "wes_qc.pptx") })
  .then(f => applyTheme(f, THEME)).then(() => console.log("SLIDES_DONE"));
