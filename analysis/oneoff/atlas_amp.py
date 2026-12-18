"""Put the first-run AmpLoc locations (already in the atlas data blob) back on the Rainier atlas page."""
import sys
P = "/home/ak287/pnw_seismic_event_detection/dashboard/rainier_atlas.html"
s = open(P).read()
def rep(old, new, n=1):
    global s
    c = s.count(old)
    assert c == n, (c, old[:80])
    s = s.replace(old, new)

# ---- css ----
rep(".funnel { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));",
    ".funnel { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));")
rep(".stage.env .bar i { background: var(--env) }",
    ".stage.env .bar i { background: var(--env) }\n.stage.amp .bar i { background: var(--amp) }\n"
    ".toggle.sub { padding-left: 22px; font-size: 13px; color: var(--muted) }\n"
    ".ampnote { font-size: 12.5px; color: var(--muted); line-height: 1.45; border-left: 3px solid var(--amp); padding: 2px 0 2px 10px; margin: 0 }")

# ---- header, layers, footer ----
rep('located with ENVELOC (envelope cross-correlation).</p>',
    'located with ENVELOC (envelope cross-correlation) and with the first AmpLoc run (amplitude decay).</p>')
rep('<div class="mono muted" style="font-size:12px" id="asof">ENVELOC locations · 2010–2025</div>',
    '<div class="mono muted" style="font-size:12px" id="asof">ENVELOC + AmpLoc (first run) · 2010–2025</div>')
rep('ENVELOC locations<span class="n" id="nEnv"></span></label>',
    'ENVELOC locations<span class="n" id="nEnv"></span></label>\n'
    '        <label class="toggle"><input type="checkbox" id="lyAmp" checked><span class="dot" style="background:var(--amp)"></span>AmpLoc locations (first run)<span class="n" id="nAmp"></span></label>\n'
    '        <label class="toggle sub"><input type="checkbox" id="lyGood" checked>Only fits with ≥ 5 stations and gap ≤ 200°</label>')
rep('<p class="empty">Click an event or a station on the map. Lines show which stations ENVELOC used.</p>\n      </div>',
    '<p class="empty">Click an event or a station on the map. Lines show which stations each method used.</p>\n      </div>')
rep('<div class="band-head"><h2>Location</h2><p>ENVELOC locations for su and px events.</p></div>',
    '<div class="band-head"><h2>Location</h2><p>ENVELOC and first-run AmpLoc locations for su and px events.</p></div>\n'
    '    <p class="ampnote" style="margin-bottom:14px">These AmpLoc locations are the <b>first run</b>, before the fixes on the AmpLoc page: one 15 s window that mostly measured the noise before the event, no signal-to-noise gate, and the better of 3 and 6 Hz. '
    'A quarter of them (<span id="ampEdge"></span>) sit on the edge of AmpLoc\'s 30 × 30 km grid, a sign that the fit found nothing. The catalog never used them.</p>')
rep('<div class="chart"><h3>Located events per year</h3><div class="note">ENVELOC-located su and px events</div><div id="c-locyear"></div></div>\n    </div>',
    '<div class="chart"><h3>Located events per year</h3><div class="note">su and px events located by each method</div><div id="c-locyear"></div></div>\n'
    '      <div class="chart wide"><h3>How far apart are the two methods?</h3><div class="note">Distance between the ENVELOC and the AmpLoc location of the same event</div><div id="c-sep"></div><div class="stat-row" id="s-sep"></div></div>\n    </div>')
rep('<span class="mono">data/catalog_output/enveloc_located_all.csv</span>.</div>',
    '<span class="mono">data/catalog_output/enveloc_located_all.csv</span>, <span class="mono">src/amploc-1.0.0/data/rainier/amp_rainier.db</span> (amp_method_id 120, the first full sweep).</div>')

# ---- decode ----
rep("const elat = new Float32Array(N), elon = new Float32Array(N);",
    "const elat = new Float32Array(N), elon = new Float32Array(N);\n"
    "const AX = new Float32Array(N), AY = new Float32Array(N), alat = new Float32Array(N), alon = new Float32Array(N);\n"
    "const GOOD = new Uint8Array(N);")
rep("  EX[i] = mx(elon[i]); EY[i] = my(elat[i]);",
    "  EX[i] = mx(elon[i]); EY[i] = my(elat[i]);\n"
    "  if (C.has[i]) { alat[i] = SLAT + C.alat[i] / 1e4; alon[i] = SLON + C.alon[i] / 1e4; AX[i] = mx(alon[i]); AY[i] = my(alat[i]); GOOD[i] = C.ans[i] >= 5 && C.gap[i] <= 200 ? 1 : 0; }")

# ---- funnel ----
rep("  ['env', 'ENVELOC located', S.env_total, S.total, `${fmt(S.env_su)} su · ${fmt(S.env_px)} px`],\n];",
    "  ['env', 'ENVELOC located', S.env_total, S.total, `${fmt(S.env_su)} su · ${fmt(S.env_px)} px`],\n"
    "  ['amp', 'AmpLoc located (first run)', S.amp_events, S.total, `${fmt(S.amp_good)} with ≥ 5 stations, gap ≤ 200°`],\n];")

# ---- state + filter ----
rep("  env: true, sta: true, ring: true,", "  env: true, amp: true, good: true, sta: true, ring: true,")
rep("const envOn = new Uint8Array(N), baseOn = new Uint8Array(N);\nlet nEnvOn = 0;",
    "const envOn = new Uint8Array(N), baseOn = new Uint8Array(N), ampOn = new Uint8Array(N), ampBase = new Uint8Array(N);\nlet nEnvOn = 0, nAmpOn = 0;\n"
    "const counts = () => { $('#nEnv').textContent = fmt(nEnvOn); $('#nAmp').textContent = fmt(nAmpOn);\n"
    "  $('#showing').textContent = `${fmt((state.env ? nEnvOn : 0) + (state.amp ? nAmpOn : 0))} locations`; };")
rep("""  nEnvOn = 0;
  const lo = C.em_lo, hi = C.em_hi;
  for (let i = 0; i < N; i++) {
    const ok = (s.cls === 'all' || (s.cls === 'px') === (C.c[i] === 1)) && C.ns[i] >= s.minNs && (!s.month || MO[i] === s.month)
      && (s.station < 0 || bit(lo, hi, i, s.station));
    baseOn[i] = ok ? 1 : 0;
    envOn[i] = ok && DAY[i] >= s.d0 && DAY[i] < s.d1 ? 1 : 0;
    nEnvOn += envOn[i];
  }
  $('#nEnv').textContent = fmt(nEnvOn);
  $('#showing').textContent = `${fmt(state.env ? nEnvOn : 0)} locations`;
}""", """  nEnvOn = 0; nAmpOn = 0;
  const lo = C.em_lo, hi = C.em_hi;
  for (let i = 0; i < N; i++) {
    const ok0 = (s.cls === 'all' || (s.cls === 'px') === (C.c[i] === 1)) && C.ns[i] >= s.minNs && (!s.month || MO[i] === s.month);
    const ok = ok0 && (s.station < 0 || bit(lo, hi, i, s.station));
    const inT = DAY[i] >= s.d0 && DAY[i] < s.d1;
    baseOn[i] = ok ? 1 : 0;
    envOn[i] = ok && inT ? 1 : 0;
    nEnvOn += envOn[i];
    ampBase[i] = ok0 && C.has[i] && (!s.good || GOOD[i]) && (s.station < 0 || bit(C.am_lo, C.am_hi, i, s.station)) ? 1 : 0;
    ampOn[i] = ampBase[i] && inT ? 1 : 0;
    nAmpOn += ampOn[i];
  }
  counts();
}""")
rep("""  nEnvOn = 0; const d0 = state.d0, d1 = state.d1;
  for (let i = 0; i < N; i++) { envOn[i] = DAY[i] >= d0 && DAY[i] < d1 && baseOn[i] ? 1 : 0; nEnvOn += envOn[i]; }
  $('#nEnv').textContent = fmt(nEnvOn);
  $('#showing').textContent = `${fmt(state.env ? nEnvOn : 0)} locations`;
}""", """  nEnvOn = 0; nAmpOn = 0; const d0 = state.d0, d1 = state.d1;
  for (let i = 0; i < N; i++) { const inT = DAY[i] >= d0 && DAY[i] < d1; envOn[i] = inT && baseOn[i] ? 1 : 0; nEnvOn += envOn[i]; ampOn[i] = inT && ampBase[i] ? 1 : 0; nAmpOn += ampOn[i]; }
  counts();
}""")

# ---- render ----
rep("  const env = css('--env'), sta = css('--sta'), px = css('--px'),",
    "  const env = css('--env'), amp = css('--amp'), sta = css('--sta'), px = css('--px'),")
rep("  if (state.mode === 'dens') drawDensity(env);", "  if (state.mode === 'dens') drawDensity(env, amp);")
rep("""    if (state.env) layers.push([envOn, EX, EY, env]);
    const total = state.env ? nEnvOn : 0;""", """    if (state.env) layers.push([envOn, EX, EY, env]);
    if (state.amp) layers.push([ampOn, AX, AY, amp]);
    const total = (state.env ? nEnvOn : 0) + (state.amp ? nAmpOn : 0);""")
rep("""    const ex = sx(EX[i]), ey = sy(EY[i]);
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = env; for (const k of stationsOf(C.em_lo, C.em_hi, i)) { ctx.beginPath(); ctx.moveTo(ex, ey); ctx.lineTo(sx(SX[k]), sy(SY[k])); ctx.stroke(); }
    marker(ex, ey, env, ink);""", """    const ex = sx(EX[i]), ey = sy(EY[i]);
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = env; for (const k of stationsOf(C.em_lo, C.em_hi, i)) { ctx.beginPath(); ctx.moveTo(ex, ey); ctx.lineTo(sx(SX[k]), sy(SY[k])); ctx.stroke(); }
    if (C.has[i]) {
      const ax = sx(AX[i]), ay = sy(AY[i]);
      ctx.strokeStyle = amp; ctx.setLineDash([3, 3]); for (const k of stationsOf(C.am_lo, C.am_hi, i)) { ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(sx(SX[k]), sy(SY[k])); ctx.stroke(); }
      ctx.setLineDash([]); ctx.lineWidth = 2.5; ctx.strokeStyle = ink; ctx.beginPath(); ctx.moveTo(ex, ey); ctx.lineTo(ax, ay); ctx.stroke(); ctx.lineWidth = 1.2;
      marker(ax, ay, amp, ink);
    }
    marker(ex, ey, env, ink);""")
rep("""function drawDensity(env) {
  const cell = 5, gw = Math.ceil(W / cell), gh = Math.ceil(H / cell);
  const layers = [];
  if (state.env) layers.push([envOn, EX, EY, env]);""", """function drawDensity(env, amp) {
  const cell = 5, gw = Math.ceil(W / cell), gh = Math.ceil(H / cell);
  const layers = [];
  if (state.env) layers.push([envOn, EX, EY, env]);
  if (state.amp) layers.push([ampOn, AX, AY, amp]);""")
rep("""  if (state.env) items.push(`<div class="row"><span class="dot" style="background:var(--env)"></span>ENVELOC${state.colorby === 'method' ? '' : ' (su)'}</div>`);""",
    """  if (state.env) items.push(`<div class="row"><span class="dot" style="background:var(--env)"></span>ENVELOC${state.colorby === 'method' ? '' : ' (su)'}</div>`);
  if (state.amp) items.push(`<div class="row"><span class="dot" style="background:var(--amp)"></span>AmpLoc, first run${state.colorby === 'method' ? '' : ' (su)'}</div>`);""")

# ---- pick, hover, detail ----
rep("    const layers = []; if (state.env) layers.push([envOn, EX, EY, 'env']);",
    "    const layers = []; if (state.env) layers.push([envOn, EX, EY, 'env']); if (state.amp) layers.push([ampOn, AX, AY, 'amp']);")
rep("""tip.innerHTML = `<b>MR${String(C.id[p.i]).padStart(7, '0')}</b> · ${C.c[p.i] ? 'px' : 'su'}<br>""",
    """tip.innerHTML = `<b>MR${String(C.id[p.i]).padStart(7, '0')}</b> · ${C.c[p.i] ? 'px' : 'su'} · ${p.m === 'amp' ? 'AmpLoc' : 'ENVELOC'}<br>""")
rep("""el.innerHTML = '<h3>Selection</h3><p class="empty">Click an event or a station on the map. Lines show which stations ENVELOC used.</p>'; return; }""",
    """el.innerHTML = '<h3>Selection</h3><p class="empty">Click an event or a station on the map. Lines show which stations each method used.</p>'; return; }""")
rep("""<dt>su detections</dt><dd>${fmt(ST.nsu[k])}</dd><dt>Used by ENVELOC</dt><dd>${fmt(ST.nenv[k])}</dd></dl>""",
    """<dt>su detections</dt><dd>${fmt(ST.nsu[k])}</dd><dt>Used by ENVELOC</dt><dd>${fmt(ST.nenv[k])}</dd><dt>Used by AmpLoc</dt><dd>${fmt(ST.namp[k])}</dd></dl>""")
rep("""<dt>Detecting stations</dt><dd>${C.ns[i]}</dd><dt>Stations</dt><dd class="chips">${es.map(staChip).join('')}</dd></dl>`;""",
    """<dt>Detecting stations</dt><dd>${C.ns[i]}</dd><dt>Stations</dt><dd class="chips">${es.map(staChip).join('')}</dd></dl>`
  + (C.has[i] ? `<div class="sec"><span class="dot" style="background:var(--amp)"></span>AmpLoc, first run</div>
  <dl class="kv"><dt>Lat, lon</dt><dd>${alat[i].toFixed(4)}, ${alon[i].toFixed(4)}</dd><dt>From summit</dt><dd>${hav(SLAT, SLON, alat[i], alon[i]).toFixed(1)} km</dd>
  <dt>From ENVELOC</dt><dd><b>${hav(elat[i], elon[i], alat[i], alon[i]).toFixed(1)} km</b></dd><dt>Fit</dt><dd>${C.ans[i]} stations · gap ${C.gap[i]}° · R² ${(C.r2[i] / 100).toFixed(2)} · ${C.f[i]} Hz</dd>
  ${C.edge[i] ? '<dt>Warning</dt><dd style="color:var(--bad)">on the grid edge</dd>' : ''}${GOOD[i] ? '' : '<dt>Quality</dt><dd style="color:var(--warn)">fewer than 5 stations or gap over 200°</dd>'}
  <dt>Stations</dt><dd class="chips">${stationsOf(C.am_lo, C.am_hi, i).map(staChip).join('')}</dd></dl>` : `<div class="sec"><span class="dot" style="background:var(--amp)"></span>AmpLoc, first run</div><p class="empty">No AmpLoc location for this event.</p>`);""")

# ---- controls ----
rep("for (const [id, key] of [['#lyEnv', 'env'], ['#lySta', 'sta'], ['#lyRing', 'ring']])",
    "for (const [id, key] of [['#lyEnv', 'env'], ['#lyAmp', 'amp'], ['#lyGood', 'good'], ['#lySta', 'sta'], ['#lyRing', 'ring']])")

# ---- charts ----
rep("  const cE = 'var(--env)', cP = 'var(--px)', cQ = 'var(--muted)';",
    "  const cE = 'var(--env)', cA = 'var(--amp)', cP = 'var(--px)', cQ = 'var(--muted)';")
rep("""series: [{ name: 'ENVELOC', values: S.dist_env, color: cE }] });
  $('#s-dist').innerHTML = `<span>median <b>${S.dist_med[0]} km</b></span>`;""",
    """series: [{ name: 'ENVELOC', values: S.dist_env, color: cE }, { name: 'AmpLoc', values: S.dist_amp, color: cA }] });
  $('#s-dist').innerHTML = `<span><i class="sw" style="background:var(--env)"></i>ENVELOC median <b>${S.dist_med[0]} km</b></span><span><i class="sw" style="background:var(--amp)"></i>AmpLoc median <b>${S.dist_med[1]} km</b></span>`;""")
rep("""  bars('#c-locyear', { labels: S.years.map(y => "'" + String(y).slice(2)), series: [{ name: 'ENVELOC', values: S.years.map((_, j) => S.env_year.su[j] + S.env_year.px[j]), color: cE }], tipfmt: j => `${S.years[j]}: ${fmt(S.env_year.su[j] + S.env_year.px[j])} (su ${fmt(S.env_year.su[j])} · px ${fmt(S.env_year.px[j])})` });""",
    """  bars('#c-locyear', { labels: S.years.map(y => "'" + String(y).slice(2)), series: [{ name: 'ENVELOC', values: S.years.map((_, j) => S.env_year.su[j] + S.env_year.px[j]), color: cE }, { name: 'AmpLoc', values: S.amp_year, color: cA }, { name: 'AmpLoc ≥ 5 sta, gap ≤ 200°', values: S.amp_good_year, color: 'var(--warn)' }],
    tipfmt: j => `${S.years[j]}: ENVELOC ${fmt(S.env_year.su[j] + S.env_year.px[j])} · AmpLoc ${fmt(S.amp_year[j])} (${fmt(S.amp_good_year[j])} with ≥ 5 stations, gap ≤ 200°)` });
  $('#c-locyear').insertAdjacentHTML('beforebegin', `<div class="keys"><span><i class="sw" style="background:var(--env)"></i>ENVELOC</span><span><i class="sw" style="background:var(--amp)"></i>AmpLoc, all</span><span><i class="sw" style="background:var(--warn)"></i>AmpLoc, ≥ 5 stations and gap ≤ 200°</span></div>`);
  const sb = S.sep_bins;
  lines('#c-sep', { x: sb.slice(0, -1).map(v => v + .5), xticks: [0.5, 5.5, 10.5, 15.5, 20.5, 25.5, 29.5], xfmt: v => Math.floor(v) + (v > 29 ? '+' : '') + ' km', yfmt: fmtK, w: 1200, h: 230,
    series: [{ name: 'all AmpLoc', values: S.sep_all, color: cA }, { name: '≥ 5 stations, gap ≤ 200°', values: S.sep_good, color: 'var(--warn)' }] });
  $('#s-sep').innerHTML = `<span><i class="sw" style="background:var(--amp)"></i>all: median <b>${S.sep_q.all[1]} km</b>, ${S.sep_q.all[3]}% within 5 km</span><span><i class="sw" style="background:var(--warn)"></i>≥ 5 stations, gap ≤ 200°: median <b>${S.sep_q.good[1]} km</b>, ${S.sep_q.good[3]}% within 5 km</span>`;
  $('#ampEdge').textContent = `${fmt(S.amp_edge)} of ${fmt(S.amp_events)}`;""")

# ---- station table ----
rep("['nsu', 'su'], ['nenv', 'ENVELOC']];", "['nsu', 'su'], ['nenv', 'ENVELOC'], ['namp', 'AmpLoc']];")
rep("<td>${fmt(ST.nsu[k])}</td><td>${fmt(ST.nenv[k])}</td></tr>`",
    "<td>${fmt(ST.nsu[k])}</td><td>${fmt(ST.nenv[k])}</td><td>${fmt(ST.namp[k])}</td></tr>`")

# initial count fix: amp toggle text
open(P, "w").write(s)
print("patched")
