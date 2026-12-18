P = "dashboard/association/report_template.html"
T = open(P).read()

HTML = r'''
    <div class="panel tests stack" id="tests">
      <p class="eyebrow">Test datasets</p>
      <h3 style="font-size:20px">How every version from v4 to v13 was scored</h3>
      <p class="prose">Each version went through the same tests. They were split by <b>year</b>: the model trains only on events before 2021 and is tested on 2021–22, so no test event was ever seen in training. Each test catches a different failure. v4 passed the first test and still failed at the summit, which is why the gate exists.</p>

      <div class="tcards">
        <div class="tcard"><span class="tn">1</span><b>Held-out test split</b><span>Analyst-labelled PNW events, 2021–22. Run two ways: onset shifted through the window, and event buried in noise.</span><a href="#t1">↓ details</a></div>
        <div class="tcard"><span class="tn">2</span><b>Summit gate</b><span>96 station-days of continuous summit data. No labels: any px there is an error.</span><a href="#t2">↓ details</a></div>
        <div class="tcard"><span class="tn">3</span><b>Tests A and B</b><span>Event-level, Rainier only, 2021–22. Used from v13 on, for the final classifier.</span><a href="#event">→ Oct 30 chapter</a></div>
      </div>

      <h3>Where the data come from, by year</h3>
      <div class="chart" id="ch-years"></div>
      <div class="legend"><span><i style="background:var(--eq)"></i>eq</span><span><i style="background:var(--px)"></i>px</span><span><i style="background:var(--su)"></i>su</span><span>shaded = held out for testing</span></div>
      <p class="cap">Traces per onset year in the retraining set (PNWML: ComCat eq and px, "exotic" su, all with analyst picks). Training and validation use events before 2021 (validation = a fixed 15% of events, chosen by event ID hash). Test = every 2021–22 event. The exotic su catalog has no 2022 events, so all test su are from 2021. The markers show where the summit gate weeks and Tests A and B sit in time.</p>

      <h3 id="t1" style="scroll-margin-top:16px">Test 1 · the held-out test split</h3>
      <div class="two">
        <div class="stack">
          <p>What is in it: <b class="num" id="t1-n"></b>. They come from <b id="t1-sta"></b> stations across the Pacific Northwest, plus <b id="t1-noise"></b> noise traces from the same years. The darker part of each bar is at Rainier stations.</p>
          <div class="chart" id="ch-t1comp"></div>
          <p class="cap">Only about one trace in six is at a Rainier station, and these events are analyst-picked, so mostly clear and strong. That is the blind spot: the small, short summit su that the catalog mislabels are almost absent.</p>
        </div>
        <div class="stack">
          <p><b>1a · Onset shift</b> (<code>evaluate.py</code>). Every test trace is cut 25 times, with the onset from −30 s to +90 s in 5 s steps. v3 was trained with the onset only at 5–40 s, so outside that range it called most blasts su.</p>
          <div class="chart" id="ch-shift"></div>
          <p class="cap">Share of true px called su, by where the onset sits in the 100 s window. Shaded = v3's training range. Macro F1 over all positions: v3 <span id="sh-f3"></span>, v4 <span id="sh-f4"></span>.</p>
        </div>
      </div>
      <div class="stack">
        <p><b>1b · Burial in noise</b> (<code>eval_snr.py</code>). The same windows are mixed into real noise traces at a fixed SNR of 5, 8, 12, 16, 20 or 30 dB, which turns strong analyst events into weak ones. This was added after v4: it measures how often a weak su is called px, the error the gate saw at the summit.</p>
        <div class="seg" role="group" aria-label="Models shown" id="snr-seg"></div>
        <div class="two">
          <div class="stack"><p class="eyebrow">su called px (lower is better)</p><div class="chart" id="ch-snr-supx"></div></div>
          <div class="stack"><p class="eyebrow">px called su (lower is better)</p><div class="chart" id="ch-snr-pxsu"></div></div>
        </div>
        <p class="cap">v3 rarely calls weak su px, but calls a quarter of blasts su. v4 fixed the blasts, but half of weak su at 12 dB became px. v4 and v5 were scored on the counts version of the data, v6 onward on velocity (instrument response removed). The test events are the same.</p>
      </div>

      <h3 id="t2" style="scroll-margin-top:16px">Test 2 · the summit gate</h3>
      <div class="two">
        <div class="stack">
          <p>Five summit stations (OBSR, RCS, STAR, RCM, PR04) over three weeks in different seasons and years: <b>15–22 Jan 2014</b>, <b>1–8 Jun 2016</b>, <b>1–8 Jul 2019</b>. Each model runs the full detection pipeline on the continuous data, as in production. There are no labels. Rainier's summit has no quarries, so every px detection is an error, and we score the <b>px share of px + su detections</b>.</p>
          <p>Why this test matters: it is the only one that looks like the catalog. It covers every detection, weak or strong, at the stations where the error lives.</p>
          <p class="cap">Two limits. (1) The gate does not check eq, so a model could pass by calling everything su. That is why the su count is tracked alongside, and why Tests A and B come later. (2) PR04 has only 8 days and few su.</p>
        </div>
        <div class="stack">
          <div class="seg" role="group" aria-label="Model" id="gate-seg"></div>
          <div class="chart" id="ch-gategrid"></div>
          <div class="legend" id="gate-legend"></div>
          <p class="cap" id="gate-cap"></p>
        </div>
      </div>

      <h3>The tests side by side</h3>
      <div class="tw"><table>
        <thead><tr><th>Test</th><th>Data</th><th>Labels from</th><th>Catches</th><th>Misses</th></tr></thead>
        <tbody>
          <tr><td><b>1a</b> onset shift</td><td>2021–22 test split, 5,723 traces</td><td>PNSN analysts</td><td>The onset-position shortcut (px coda → su)</td><td>Weak events, the summit</td></tr>
          <tr><td><b>1b</b> noise burial</td><td>Same traces at 5–30 dB</td><td>PNSN analysts</td><td>"Weak means px" (su → px at low SNR)</td><td>Real summit su are shorter than buried test su</td></tr>
          <tr><td><b>2</b> summit gate</td><td>96 station-days, 5 summit stations</td><td>None (px impossible)</td><td>The catalog's actual error, on continuous data</td><td>eq accuracy; any accuracy away from the summit</td></tr>
          <tr><td><b>A</b> analyst events</td><td>748 PNSN events at Rainier, 2021–22</td><td>PNSN analysts</td><td>Accuracy at Rainier, all three classes</td><td>Weak events (analysts label few)</td></tr>
          <tr><td><b>B</b> summit events</td><td>1,000 random catalog events ≤ 5 km of the summit, 2021–22</td><td>None (px impossible)</td><td>Summit px at event level, weak events included</td><td>eq vs su</td></tr>
        </tbody>
      </table></div>
    </div>
'''
anchor = '''      <p>We then tried one fix per version and scored each on a <b>summit gate</b>: 96 station-days of continuous data at summit stations, measuring the px share of px + su detections. Summit px should be near zero.</p>
    </div>
'''
assert anchor in T
T = T.replace(anchor, anchor.replace("Summit px should be near zero.</p>", 'Summit px should be near zero. The box below explains each test.</p>') + HTML, 1)

CSS = """/* test datasets box */
.tests h3{margin-top:10px}
.tcards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}
.tcard{border:1px solid var(--line);border-radius:8px;padding:12px 14px;display:grid;gap:4px;align-content:start;font-size:14px;color:var(--ink2)}
.tcard b{color:var(--ink);font-size:15px}
.tcard .tn{font:700 13px/1 var(--f-mono);color:var(--accent);border:1.5px solid var(--accent);border-radius:999px;width:24px;height:24px;display:grid;place-items:center}
.tcard a{font-size:13px}
.seg{display:flex;flex-wrap:wrap;gap:6px}
.seg button{font:500 12.5px var(--f-mono);padding:4px 10px;border-radius:999px;border:1px solid var(--line);background:var(--panel);color:var(--ink2);cursor:pointer}
.seg button[aria-pressed="true"]{background:var(--accentbg);border-color:var(--accent);color:var(--ink)}
.seg button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
"""
T = T.replace("</style>", CSS + "</style>", 1)

JS = r'''
// test datasets box
(function(){
  const X=D.tests, C={eq:"var(--eq)",px:"var(--px)",su:"var(--su)"};
  // data by year: stacked columns, test years shaded, gate weeks and Tests A/B marked
  {
    const Y=X.split.per_year, w=900, h=250, x0=48, x1=w-10, y0=34, y1=h-26, bw=(x1-x0)/Y.length;
    const mx=Math.max(...Y.map(r=>r.eq+r.px+r.su)), top=Math.ceil(mx/1000)*1000, sy=v=>y1-(y1-y0)*v/top;
    const s=svg($("#ch-years"),w,h);
    const ti=Y.findIndex(r=>r.year>=2021);
    el("rect",{x:x0+ti*bw,y:y0-30,width:(Y.length-ti)*bw,height:y1-y0+30,fill:"var(--accentbg)"},s);
    el("text",{x:x0+ti*bw+6,y:y0-16,class:"val"},s,"TEST");
    el("text",{x:x0+ti*bw-6,y:y0-16,"text-anchor":"end",class:"tick"},s,"← train + validation");
    for(let v=0;v<=top;v+=1000){el("line",{x1:x0,x2:x1,y1:sy(v),y2:sy(v),class:"gridl"},s);el("text",{x:x0-6,y:sy(v)+4,"text-anchor":"end",class:"tick"},s,v?(v/1000)+"k":"0")}
    Y.forEach((r,i)=>{
      let acc=0; const g=el("g",{},s), x=x0+i*bw+2;
      ["eq","px","su"].forEach(c=>{const v=r[c]; if(v){el("rect",{x,y:sy(acc+v)+1,width:bw-4,height:Math.max(0,sy(acc)-sy(acc+v)-2),fill:C[c],rx:1.5},g)} acc+=v});
      el("rect",{x:x0+i*bw,y:y0,width:bw,height:y1-y0,fill:"transparent"},g);
      tip(g,`${r.year}: eq ${r.eq.toLocaleString()} · px ${r.px.toLocaleString()} · su ${r.su.toLocaleString()} traces${r.year>=2021?" (test)":""}`);
      if(r.year%2===0||r.year===2021)el("text",{x:x0+i*bw+bw/2,y:h-8,"text-anchor":"middle",class:"tick"},s,r.year);
    });
    const mark=(yr,label)=>{const i=Y.findIndex(r=>r.year===yr), cx=x0+i*bw+bw/2;
      el("path",{d:`M${cx-5},${y0-12} L${cx+5},${y0-12} L${cx},${y0-4} Z`,fill:"var(--ink)"},s);
      el("text",{x:cx,y:y0-16,"text-anchor":"middle",class:"tick"},s,label)};
    mark(2014,"gate");mark(2016,"gate");mark(2019,"gate");
    el("text",{x:x0+(ti+1)*bw,y:y0+12,"text-anchor":"middle",class:"tick"},s,"Tests A, B");
  }
  // test 1 composition
  {
    const R=X.split.test, tot=R.reduce((a,r)=>a+r.traces,0), ev=R.reduce((a,r)=>a+r.events,0);
    $("#t1-n").textContent=`${tot.toLocaleString()} traces from ${ev.toLocaleString()} events`;
    $("#t1-sta").textContent=X.split.stations; $("#t1-noise").textContent=X.split.noise_test.toLocaleString();
    const w=460, rowH=46, h=R.length*rowH+24, x0=40, x1=w-120, mx=Math.max(...R.map(r=>r.traces)), sx=v=>x0+(x1-x0)*v/mx;
    const s=svg($("#ch-t1comp"),w,h);
    R.forEach((r,i)=>{
      const y=i*rowH+8, g=el("g",{},s);
      el("text",{x:x0-8,y:y+15,"text-anchor":"end","font-weight":"600"},s,r.cls);
      el("rect",{x:x0,y,width:sx(r.traces)-x0,height:20,rx:3,fill:C[r.cls],opacity:.35},g);
      el("rect",{x:x0,y,width:Math.max(2,sx(r.rainier_traces)-x0),height:20,rx:3,fill:C[r.cls]},g);
      el("text",{x:sx(r.traces)+6,y:y+15,class:"val"},g,r.traces.toLocaleString());
      el("text",{x:x0,y:y+35,class:"tick"},g,`${r.events.toLocaleString()} events · at Rainier: ${r.rainier_traces} traces, ${r.rainier_events} events`);
      el("rect",{x:0,y,width:w,height:rowH,fill:"transparent"},g);
      tip(g,`${r.cls}: ${r.traces} traces (${r.events} events); at Rainier stations ${r.rainier_traces} traces (${r.rainier_events} events)`);
    });
  }
  // line chart over categorical x. series: {name, color, dash, width, values}
  function lines(host,xs,series,{w=460,h=230,lo=0,hi=1,ticks=[0,.25,.5,.75,1],fmt=v=>pct(v,0),band=null,xlab=""}){
    const x0=40,x1=w-46,y0=10,y1=h-40,sx=i=>x0+(x1-x0)*i/(xs.length-1),sy=v=>y1-(y1-y0)*(v-lo)/(hi-lo);
    const s=svg(host,w,h);
    if(band)el("rect",{x:sx(band[0]),y:y0,width:sx(band[1])-sx(band[0]),height:y1-y0,fill:"var(--accentbg)"},s);
    ticks.forEach(t=>{el("line",{x1:x0,x2:x1,y1:sy(t),y2:sy(t),class:"gridl"},s);el("text",{x:x0-6,y:sy(t)+4,"text-anchor":"end",class:"tick"},s,fmt(t))});
    const every=Math.ceil(xs.length/8);
    xs.forEach((x,i)=>{if(i%every===0||i===xs.length-1)el("text",{x:sx(i),y:y1+16,"text-anchor":"middle",class:"tick"},s,x)});
    el("text",{x:(x0+x1)/2,y:h-4,"text-anchor":"middle",class:"tick"},s,xlab);
    series.forEach(r=>{
      el("path",{d:r.values.map((v,i)=>(i?"L":"M")+sx(i)+","+sy(v)).join(""),fill:"none",stroke:r.color,"stroke-width":r.width||2,"stroke-dasharray":r.dash||"","stroke-linejoin":"round"},s);
      const n=r.values.length-1; el("text",{x:sx(n)+6,y:sy(r.values[n])+4,class:"val"},s,r.name);
    });
    // hover: nearest x shows every series' value
    const hl=el("line",{y1:y0,y2:y1,stroke:"var(--muted)","stroke-width":1,opacity:0},s);
    xs.forEach((x,i)=>{const g=el("rect",{x:sx(i)-(x1-x0)/(xs.length-1)/2,y:y0,width:(x1-x0)/(xs.length-1),height:y1-y0,fill:"transparent"},s);
      tip(g,`${x}${xlab?" ("+xlab+")":""}\n`+series.map(r=>`${r.name}: ${fmt(r.values[i])}`).join("\n"));
      g.addEventListener("mouseenter",()=>{hl.setAttribute("x1",sx(i));hl.setAttribute("x2",sx(i));hl.setAttribute("opacity",.6)});
      g.addEventListener("mouseleave",()=>hl.setAttribute("opacity",0))});
  }
  const MS={v3:{color:"var(--old)",width:2.5},v4:{color:"var(--ink2)",dash:"6 4"},v5:{color:"var(--ink2)",dash:"2 3"},v6:{color:"var(--accent)",dash:"6 4"},
            v7:{color:"var(--muted)",dash:"1 3"},v8:{color:"var(--muted)",dash:"4 2"},v9:{color:"var(--muted)",dash:"8 3 2 3"},v10:{color:"var(--muted)",dash:"3 3"},
            v11:{color:"var(--muted)",dash:"10 4"},v12:{color:"var(--muted)",dash:"2 2"},v13:{color:"var(--accent)",width:3}};
  // 1a onset shift
  {
    const pos=Object.keys(X.shift.v3.by_pos).map(Number).sort((a,b)=>a-b);
    lines($("#ch-shift"),pos.map(p=>p+" s"),["v3","v4"].map(m=>({name:m,...MS[m],values:pos.map(p=>X.shift[m].by_pos[p])})),
      {band:[pos.indexOf(5),pos.indexOf(40)],xlab:"onset position in window",hi:.8,ticks:[0,.2,.4,.6,.8]});
    $("#sh-f3").textContent=X.shift.v3.macro_f1.toFixed(2); $("#sh-f4").textContent=X.shift.v4.macro_f1.toFixed(2);
  }
  // 1b SNR burial, model chips
  {
    const order=["5","8","12","16","20","30","clean"], models=["v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13"];
    const val=(m,k,sn)=>{const r=X.snr.find(r=>r.model===m&&String(parseFloat(r.snr)||r.snr)===sn); return r?r[k]:null};
    let on=new Set(["v3","v4","v6","v13"]);
    const seg=$("#snr-seg");
    const draw=()=>{
      const ser=k=>models.filter(m=>on.has(m)).map(m=>({name:m,...MS[m],values:order.map(o=>val(m,k,o))})).filter(r=>r.values.every(v=>v!=null));
      const xs=order.map(o=>o==="clean"?"clean":o+" dB");
      lines($("#ch-snr-supx"),xs,ser("su_px"),{xlab:"SNR after burial",hi:.8,ticks:[0,.2,.4,.6,.8]});
      lines($("#ch-snr-pxsu"),xs,ser("px_su"),{xlab:"SNR after burial",hi:.8,ticks:[0,.2,.4,.6,.8]});
    };
    models.forEach(m=>{const b=document.createElement("button");b.textContent=m;b.setAttribute("aria-pressed",on.has(m));
      b.onclick=()=>{on.has(m)?on.delete(m):on.add(m);b.setAttribute("aria-pressed",on.has(m));draw()};seg.appendChild(b)});
    draw();
  }
  // 2 summit gate: station x day grid, cell = px share, for the chosen model
  {
    const models=["v3","v5","v6","v7","v8","v9","v10","v11","v12","v13"], stas=["OBSR","RCS","STAR","RCM","PR04"];
    const days=[...new Set(X.gate.v13.map(r=>r.day))].sort();
    const seg=$("#gate-seg"); let cur="v3";
    const w=470, cw=(w-60)/days.length, ch=30, h=stas.length*ch+58;
    const col=v=>`color-mix(in oklab, var(--px) ${Math.round(8+92*v)}%, var(--panel))`;
    function draw(){
      const s=svg($("#ch-gategrid"),w,h), M={}; X.gate[cur].forEach(r=>M[r.sta+r.day]=r);
      let gap=0;
      days.forEach((d,j)=>{
        if(j&&d.slice(0,4)!==days[j-1].slice(0,4))gap+=8;
        const x=52+j*cw+gap-(gap?0:0);
        if(j===0||d.slice(0,4)!==days[j-1].slice(0,4))el("text",{x,y:h-28,class:"tick"},s,{"2014":"Jan 2014","2016":"Jun 2016","2019":"Jul 2019"}[d.slice(0,4)]);
        stas.forEach((st,i)=>{const r=M[st+d], y=i*ch+4;
          if(!r){el("rect",{x:x+1,y:y+1,width:cw-6,height:ch-4,rx:2,fill:"none",stroke:"var(--grid)"},s);return}
          const sh=r.px/Math.max(1,r.px+r.su), g=el("g",{},s);
          el("rect",{x:x+1,y:y+1,width:cw-6,height:ch-4,rx:2,fill:col(sh)},g);
          tip(g,`${cur} · ${st} · ${d.slice(0,4)}-${d.slice(4,6)}-${d.slice(6)}\npx ${r.px}, su ${r.su}, eq ${r.eq}\npx share ${pct(sh,0)}`)});
      });
      stas.forEach((st,i)=>el("text",{x:46,y:i*ch+22,"text-anchor":"end",class:"tick"},s,st));
      const px=X.gate[cur].reduce((a,r)=>a+r.px,0), su=X.gate[cur].reduce((a,r)=>a+r.su,0);
      el("text",{x:52,y:h-8,class:"val"},s,`${cur}: px share ${pct(px/(px+su),0)} · ${su.toLocaleString()} su, ${px.toLocaleString()} px detections`);
      $("#gate-cap").textContent="Each cell is one station-day; darker = more of the px + su detections called px. Empty cells = no data that day. Hover a cell for counts. v3 is the model the catalog was built with; v13 is the one that passed.";
    }
    $("#gate-legend").innerHTML=[0,.25,.5,.75,1].map(v=>`<span><i style="background:${col(v)};border:1px solid var(--line)"></i>${pct(v,0)}</span>`).join("")+"<span>px share</span>";
    models.forEach(m=>{const b=document.createElement("button");b.textContent=m;b.setAttribute("aria-pressed",m===cur);
      b.onclick=()=>{cur=m;seg.querySelectorAll("button").forEach(x=>x.setAttribute("aria-pressed",x===b));draw()};seg.appendChild(b)});
    draw();
  }
})();
'''
i = T.index("// retrain gate")
T = T[:i] + JS.lstrip("\n") + "\n" + T[i:]
open(P, "w").write(T); print("ok")
