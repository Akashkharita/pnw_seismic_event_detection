"""Add the 'Checks' band (v1 vs PNSN, why few located, px clock) to the Rainier atlas page."""
SP = "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad"
P = "/home/ak287/pnw_seismic_event_detection/dashboard/rainier_atlas.html"
s = open(P).read()
def rep(old, new, n=1):
    global s
    c = s.count(old); assert c == n, (c, old[:90]); s = s.replace(old, new)
chk = open(f"{SP}/v1pnsn/checks.json").read()
rep('<div class="wrap">\n  <header class="top">', f'<script type="application/json" id="d-chk">{chk}</script>\n<div class="wrap">\n  <header class="top">')
rep(".ampnote {", ".ctab { width: 100%; border-collapse: collapse; font: 12.5px var(--f-mono) }\n"
    ".ctab th, .ctab td { text-align: left; padding: 6px 8px; border-top: 1px solid var(--line) }\n"
    ".ctab th { font: 600 11px var(--f-mono); color: var(--muted); letter-spacing: .04em }\n"
    ".ctab td.n { text-align: right; font-variant-numeric: tabular-nums }\n"
    ".ctab tr.ref td { color: var(--good) }\n.ctab tr.bad td { color: var(--bad) }\n.ampnote {")
rep("""  <section class="band" id="b-sta">""", """  <section class="band" id="b-chk">
    <div class="band-head"><h2>Checks</h2><p>How v1 compares with the PNSN catalog, why so few events got a location, and whether its explosions behave like blasts.</p></div>
    <div class="grid2">
      <div class="chart wide"><h3>v1 against the PNSN catalog</h3><div class="note">For each PNSN class: the share v1 found, and how v1 labelled the ones it found</div><div class="keys" id="k-pnsn"></div><div id="c-pnsn"></div><div class="note" id="n-pnsn"></div></div>
      <div class="chart"><h3>Why only 16% of su and 12% of px have a location</h3><div class="note">Share located, by the number of stations that detected the event</div><div class="keys" id="k-why"></div><div id="c-why"></div></div>
      <div class="chart"><h3>Most events are seen by few stations</h3><div class="note">Share of events by number of detecting stations</div><div class="keys" id="k-why2"></div><div id="c-why2"></div></div>
      <div class="chart wide"><div class="note" id="n-why" style="font-size:13px;color:var(--ink)"></div></div>
      <div class="chart wide"><h3>Do v1 explosions behave like blasts?</h3><div class="note">Share of events per local (Pacific) hour. Blasts are set off in working hours on weekdays.</div><div class="keys" id="k-clock"></div><div id="c-clock"></div>
        <div class="tablewrap" style="margin-top:10px"><table class="ctab" id="t-clock"></table></div><div class="stat-row" id="s-pxloc" style="margin-top:10px"></div></div>
    </div>
  </section>

  <section class="band" id="b-sta">""")
# funnel: shares of su and px, not of all detections
rep("['env', 'ENVELOC located', S.env_total, S.total, `${fmt(S.env_su)} su · ${fmt(S.env_px)} px`],",
    "['env', 'ENVELOC located', S.env_total, S.total, `${fmt(S.env_su)} su (${pct(S.env_su / S.su_total)} of su) · ${fmt(S.env_px)} px (${pct(S.env_px / S.det_year.px.reduce((a, b) => a + b))} of px)`],")
# pct is defined later; move a copy before the funnel
rep("/* ---------- funnel ---------- */", "/* ---------- funnel ---------- */\nconst pct0 = v => (v * 100).toFixed(v < 0.1 ? 1 : 0) + '%';")
rep("`${fmt(S.env_su)} su (${pct(S.env_su / S.su_total)} of su) · ${fmt(S.env_px)} px (${pct(S.env_px / S.det_year.px.reduce((a, b) => a + b))} of px)`",
    "`${fmt(S.env_su)} su (${pct0(S.env_su / S.su_total)} of su) · ${fmt(S.env_px)} px (${pct0(S.env_px / S.det_year.px.reduce((a, b) => a + b))} of px)`")
# render
rep("  $('#ampEdge').textContent = `${fmt(S.amp_edge)} of ${fmt(S.amp_events)}`;", r"""  $('#ampEdge').textContent = `${fmt(S.amp_edge)} of ${fmt(S.amp_events)}`;
  checks();
}
function checks() {
  const K = JSON.parse(document.getElementById('d-chk').textContent);
  const cE = 'var(--env)', cP = 'var(--px)', cQ = 'var(--muted)', p0 = v => Math.round(v * 100) + '%';
  // v1 vs PNSN
  {
    const name = { eq: 'earthquakes', su: 'surface events', px: 'explosions' };
    const w = 1200, L = 330, fw = 300, gx = L + fw + 70, gw = w - gx - 60, rh = 44; let g = '';
    g += `<text x="${L}" y="12" style="font-weight:600">found by v1</text><text x="${gx}" y="12" style="font-weight:600">labelled by v1 as</text>`;
    K.pnsn.forEach((r, j) => {
      const y = 24 + j * rh;
      g += `<text x="0" y="${y + 17}" style="fill:var(--ink)">PNSN ${name[r.cls]}, ${r.band} (${fmt(r.n)})</text>`;
      g += `<rect x="${L}" y="${y + 4}" width="${fw}" height="18" fill="var(--line)" opacity=".5"/><rect x="${L}" y="${y + 4}" width="${fw * r.found}" height="18" fill="var(--ink)" data-tip="v1 found ${p0(r.found)} of ${fmt(r.n)} PNSN ${name[r.cls]} (after removing chance matches, ${p0(r.chance)})"/>`;
      g += `<text x="${L + fw + 8}" y="${y + 18}" style="fill:var(--ink);font-weight:600">${p0(r.found)}</text>`;
      let x = gx;
      for (const [k, col] of [['su', cE], ['eq', cQ], ['px', cP]]) {
        const v = r.labelled[k]; if (v <= 0) continue;
        g += `<rect x="${x}" y="${y + 4}" width="${gw * v}" height="18" fill="${col}" data-tip="PNSN ${name[r.cls]} labelled ${k} by v1: ${p0(v)}"/>`;
        if (v >= 0.06) g += `<text x="${x + 5}" y="${y + 17}" style="fill:#fff;font-weight:600">${k} ${p0(v)}</text>`;
        x += gw * v;
      }
    });
    $('#c-pnsn').innerHTML = `<svg viewBox="0 0 ${w} ${24 + K.pnsn.length * rh}" role="img" aria-label="v1 against PNSN">${g}</svg>`;
    $('#k-pnsn').innerHTML = `<span><i class="sw" style="background:var(--env)"></i>su</span><span><i class="sw" style="background:var(--muted)"></i>eq</span><span><i class="sw" style="background:var(--px)"></i>px</span>`;
    $('#n-pnsn').innerHTML = `A PNSN event counts as found when a v1 event starts up to 110 s before its arrival (v1 times are the start of a 100 s detection window). v1 is dense, so 30–40% of random times also land on a v1 event; both shares above subtract these chance matches, estimated by shifting every PNSN time by ±30 and ±60 min. The same method on v2 reproduces the v2 validation (85% of PNSN surface events in 2021–25). Most PNSN su and px were in the classifier's training data, so their label shares are partly in-sample. v1 holds ${fmt(S.su_total)} su; PNSN lists ${fmt(K.pnsn_su_n)} within 20 km of the summit in the same years.`;
  }
  // why so few located
  {
    const labs = ['3', '4', '5', '6', '7', '8+'];
    bars('#c-why', { labels: labs, h: 230, yfmt: v => Math.round(v * 100) + '%', series: [{ name: 'su', values: K.why.by_nsta.su, color: cE }, { name: 'px', values: K.why.by_nsta.px, color: cP }],
      tipfmt: j => `${labs[j]} stations: su ${p0(K.why.by_nsta.su[j])} located · px ${p0(K.why.by_nsta.px[j])} located` });
    bars('#c-why2', { labels: labs, h: 230, yfmt: v => Math.round(v * 100) + '%', series: [{ name: 'su', values: K.why.nsta_share.su, color: cE }, { name: 'px', values: K.why.nsta_share.px, color: cP }],
      tipfmt: j => `${labs[j]} stations: ${p0(K.why.nsta_share.su[j])} of su · ${p0(K.why.nsta_share.px[j])} of px` });
    const k2 = `<span><i class="sw" style="background:var(--env)"></i>su</span><span><i class="sw" style="background:var(--px)"></i>px</span>`;
    $('#k-why').innerHTML = k2; $('#k-why2').innerHTML = k2;
    $('#n-why').innerHTML = `<b>Why:</b> ENVELOC in v1 used only the stations that detected the event, dropped any station with a data gap or with an envelope peak under 5 times its median, and needed 3 stations left. ${p0(K.why.nsta_share.su[0] + K.why.nsta_share.su[1])} of su were detected by only 3 or 4 stations, so losing one or two left too few: ${p0(K.why.fail_su.lt3)} of the su that failed ended with fewer than 3 stations, and the rest had 3 or more but ENVELOC returned no location. Only ${p0(K.why.by_nsta.su[0])} of 3-station su were located, against ${p0(K.why.by_nsta.su[5])} with 8 or more.`;
  }
  // explosion clock
  {
    const c = K.clocks;
    lines('#c-clock', { x: [...Array(24).keys()], xticks: [0, 3, 6, 9, 12, 15, 18, 21], xfmt: v => String(v).padStart(2, '0') + 'h', yfmt: v => (v * 100).toFixed(0) + '%', w: 1200, h: 240,
      series: [{ name: 'PNSN explosions', values: c.pnsn_px.hour, color: 'var(--good)' }, { name: 'v1 px', values: c.v1_px.hour, color: cP }, { name: 'v1 px within 5 km of summit', values: c.v1_px_summit.hour, color: 'var(--amp)' }] });
    $('#k-clock').innerHTML = `<span><i class="sw" style="background:var(--good)"></i>PNSN explosions (analyst-confirmed blasts)</span><span><i class="sw" style="background:var(--px)"></i>v1 px, all</span><span><i class="sw" style="background:var(--amp)"></i>v1 px located within 5 km of the summit</span>`;
    const row = (cls, lab, r) => `<tr class="${cls}"><td>${lab}</td><td class="n">${fmt(r.n)}</td><td class="n">${p0(r.day)}</td><td class="n">${p0(r.weekday)}</td></tr>`;
    $('#t-clock').innerHTML = `<thead><tr><th>Events</th><th style="text-align:right">n</th><th style="text-align:right">8 am – 6 pm</th><th style="text-align:right">Mon – Fri</th></tr></thead><tbody>`
      + row('ref', 'PNSN explosions (real blasts)', c.pnsn_px) + row('bad', 'v1 px, all', c.v1_px) + row('bad', 'v1 px within 5 km of the summit', c.v1_px_summit)
      + row('', 'v1 su, for comparison', c.v1_su) + `<tr><td>No clock at all (random times)</td><td class="n">–</td><td class="n">42%</td><td class="n">71%</td></tr></tbody>`;
    const L = K.px_loc;
    $('#s-pxloc').innerHTML = `<span><b>${fmt(L.within5)}</b> of ${fmt(L.n)} located px (${p0(L.within5 / L.n)}) sit within 5 km of the summit, where nobody blasts; median ${L.median} km. Set <b>Event class → Explosion (px)</b> above to see them on the map.</span>`;
  }""")
open(P, "w").write(s)
print("ok")
