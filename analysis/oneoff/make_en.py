"""Build dash_page_en.html from dash_page.html: English body block + targeted JS string edits."""
import os
SP = os.path.dirname(os.path.abspath(__file__))
D = "/home/ak287/pnw_seismic_event_detection/dashboard/model_report_card"
src = open(os.path.join(D, "dash_page.html")).read()
lines = src.split("\n")
# lines 60..257 (1-indexed) are the HTML body block
assert lines[59].startswith('<div class="rc page">') and lines[256] == "</div>", (lines[59], lines[256])
body = open(os.path.join(SP, "body_en.html")).read().rstrip("\n").split("\n")
out = "\n".join(lines[:59] + body + lines[257:])

EN_MAP = """  // display-only English names for raw CSV values (CSV values and comparisons stay unchanged)
  const EN = {
    Purana: 'Old', Naya: 'New', Kul: 'All', Kamzor: 'Weak', Madhyam: 'Mid', Strong: 'Strong',
    'Kamzor (≤3 stations)': 'Weak (≤3 stations)', 'Madhyam (4–7)': 'Mid (4–7)',
    'Raat (8pm–6am)': 'Night (8pm–6am)', 'Din (6am–8pm)': 'Day (6am–8pm)',
    '22 km se door': 'Beyond 22 km', 'Rainier ke 22 km ke andar': 'Within 22 km of Rainier',
    'Station average (purana tareeka)': 'Station average (old method)', 'Bina QuakeXNet': 'Without QuakeXNet',
    'S−P samay': 'S−P time', 'Detect karne wale stations': 'Detecting stations',
    'Amplitude–doori sambandh': 'Amplitude–distance correlation',
    'Sabse tez stations ki summit se doori': 'Distance of strongest stations from summit',
    'QuakeXNet su (top 3 tez stations)': 'QuakeXNet su (top 3 strongest stations)',
    'QuakeXNet px (top 3 tez stations)': 'QuakeXNet px (top 3 strongest stations)',
  };
  window.rcEn = (s) => (s in EN ? EN[s] : s);

"""

R = [
    ("  const OLD = 'var(--cds-chart-muted)';\n\n", "  const OLD = 'var(--cds-chart-muted)';\n" + EN_MAP),
    # ladder
    ("tip.show(ev, ['Bina QuakeXNet (amplitude + pickers + time)', fmtV(ref.v)])",
     "tip.show(ev, ['Without QuakeXNet (amplitude + pickers + time)', fmtV(ref.v)])"),
    ("tip.show(ev, [p.set, `${s.name}: ${fmtV(p.v)}`])", "tip.show(ev, [rcEn(p.set), `${s.name}: ${fmtV(p.v)}`])"),
    # confusion
    (".text('Model ne kaha →');", ".text('Predicted →');"),
    (".text('Asli ↓');", ".text('True ↓');"),
    ("[`Asli ${r.t} → model ${r.p}`", "[`True ${r.t} → predicted ${r.p}`"),
    # split
    ("map((s) => ({ key: s, lines: s.replace(')', '').split(' (') }));",
     "map((s) => ({ key: s, lines: rcEn(s).replace(')', '').split(' (') }));"),
    ("rcBars(el, cats, [{ name: 'Purana', color: OLD, get: get('Purana') }, { name: 'Naya', color: dash.colors[0], get: get('Naya') }],\n      d3.format('.1%'), yMax, (c) => c.key);",
     "rcBars(el, cats, [{ name: rcEn('Purana'), color: OLD, get: get('Purana') }, { name: rcEn('Naya'), color: dash.colors[0], get: get('Naya') }],\n      d3.format('.1%'), yMax, (c) => rcEn(c.key));"),
    # astrength
    ("return { key: s, lines: [s.split(' (')[0], `n=${d3.format(',')(n)}`] };",
     "return { key: s, lines: [rcEn(s).split(' (')[0], `n=${d3.format(',')(n)}`] };"),
    ("rcBars(el, cats, [{ name: 'Purana', color: OLD, get: get('Purana') }, { name: 'Naya', color: dash.colors[0], get: get('Naya') }],\n      d3.format('.2f'), 1, (c) => c.key);",
     "rcBars(el, cats, [{ name: rcEn('Purana'), color: OLD, get: get('Purana') }, { name: rcEn('Naya'), color: dash.colors[0], get: get('Naya') }],\n      d3.format('.2f'), 1, (c) => rcEn(c.key));"),
    # eqdist
    (".sort().reverse().map((s) => ({ key: s, lines: [s] }));", ".sort().reverse().map((s) => ({ key: s, lines: [rcEn(s)] }));"),
    ("      name: s, color: cols[i],", "      name: rcEn(s), color: cols[i],"),
    ("rcBars(el, cats, series, d3.format('.0%'), 1, (c) => c.key);", "rcBars(el, cats, series, d3.format('.0%'), 1, (c) => rcEn(c.key));"),
    ("sp.append(sw, s); lg.appendChild(sp);", "sp.append(sw, rcEn(s)); lg.appendChild(sp);"),
    # importance
    ("({ label: r.label, group: r.group, v: Number(r.f1_drop) })", "({ label: rcEn(r.label), group: r.group, v: Number(r.f1_drop) })"),
    ("`${r.group}: F1 ${fmt(r.v)} girta hai`", "`${r.group}: F1 drops by ${fmt(r.v)}`"),
    # summitpx
    ("label: 'Purana model (v3 station average)'", "label: 'Old model (v3 station average)'"),
    ("label: 'Aaj ka catalog label (v3 vote)'", "label: 'Current catalog label (v3 vote)'"),
    ("label: 'Naya model'", "label: 'New model'"),
    # pxfate
    ("const SL = { Strong: 'Strong (≥8 stations)', Madhyam: 'Madhyam (4–7)', Kamzor: 'Kamzor (≤3)', Kul: 'Kul' };",
     "const SL = { Strong: 'Strong (≥8 stations)', Madhyam: 'Mid (4–7)', Kamzor: 'Weak (≤3)', Kul: 'All' };"),
    ("t: 'px (sahi)' }", "t: 'px (correct)' }"),
    ("const lab = (r) => (narrow ? r.s : SL[r.s]) + ' · ' + r.m;", "const lab = (r) => (narrow ? rcEn(r.s) : SL[r.s]) + ' · ' + rcEn(r.m);"),
    ("[`${SL[r.s]}, ${r.m} (n=${r.n})`", "[`${SL[r.s]}, ${rcEn(r.m)} (n=${r.n})`"),
    ("S.map((s) => `${s} ${rows.find((r) => r.s === s).n}`).join(', ') + '. Kamzor mein sirf 13 events hain, wo number kachcha hai.';",
     "S.map((s) => `${rcEn(s)} ${rows.find((r) => r.s === s).n}`).join(', ') + '. Weak has only 13 events, so that number is rough.';"),
]
for a, b in R:
    c = out.count(a)
    assert c == 1, (c, a)
    out = out.replace(a, b)
open(os.path.join(D, "dash_page_en.html"), "w").write(out)
print("wrote dash_page_en.html", len(out))
