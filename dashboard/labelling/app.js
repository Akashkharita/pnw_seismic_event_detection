// QuakeXNet labelling explainer. All figures are SVG built from SUM (catalog-wide numbers) and EX (re-run examples).
const NS="http://www.w3.org/2000/svg", CL=['eq','px','su'], CL4=['eq','px','su','no'];
const NAME={eq:'earthquake',px:'explosion',su:'surface event',no:'noise'};
const RM=matchMedia('(prefers-reduced-motion: reduce)').matches;
const A=SUM.cal.a, B=SUM.cal.b, pOK=s=>1/(1+Math.exp(-(A+B*s)));
const T0=-60, T1=200;                              // display range, s from catalog time
const tip=document.getElementById('tip');
function showTip(e,h){tip.innerHTML=h;tip.hidden=false;const w=tip.offsetWidth,hh=tip.offsetHeight;let x=e.clientX+14,y=e.clientY+14;if(x+w>innerWidth-8)x=e.clientX-w-14;if(y+hh>innerHeight-8)y=e.clientY-hh-14;tip.style.left=x+'px';tip.style.top=y+'px'}
function hideTip(){tip.hidden=true}
function el(n,a,p){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
function txt(p,x,y,s,a={}){const t=el('text',Object.assign({x,y},a),p);t.textContent=s;return t}
function svg(id,W,H,aria){const host=typeof id==='string'?document.getElementById(id):id;host.innerHTML='';return el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':aria},host)}
function ticks(lo,hi,n){const st=(hi-lo)/n,m=Math.pow(10,Math.floor(Math.log10(st)));const s=[1,2,2.5,5,10].map(k=>k*m).find(k=>k>=st);const o=[];for(let v=Math.ceil(lo/s)*s;v<=hi+1e-9;v+=s)o.push(+v.toFixed(6));return o}
function hover(g,h){g.addEventListener('mousemove',e=>showTip(e,typeof h==='function'?h():h));g.addEventListener('mouseleave',hideTip)}
const f2=v=>v.toFixed(2), pc=v=>(v*100).toFixed(0)+'%';
function animate(dur,fn,done){if(RM){fn(1);done&&done();return()=>{}}let t0=null,stop=false;function f(t){if(stop)return;t0??=t;const k=Math.min(1,(t-t0)/dur);fn(k);if(k<1)requestAnimationFrame(f);else done&&done()}requestAnimationFrame(f);return()=>{stop=true}}
function onFirstView(id,fn){if(RM)return;const o=new IntersectionObserver(es=>{if(es[0].isIntersecting){o.disconnect();fn()}},{threshold:.35});o.observe(document.getElementById(id))}

// ---------- event-level logic, shared by every stage
function associate(ev){
  const dets=[];ev.traces.forEach(t=>t.dets.forEach(d=>{if(d.start>=T0&&d.start<=T1)dets.push({...d,sta:t.sta})}));
  dets.sort((a,b)=>a.start-b.start);
  if(!dets.length)return null;
  const a=dets[0].start,lo=a-20,hi=a+120;
  dets.forEach(d=>d.inWin=d.start>=lo&&d.start<=hi);
  const best={};dets.filter(d=>d.inWin).forEach(d=>{if(!best[d.sta]||d.max_prob>best[d.sta].max_prob)best[d.sta]=d});
  dets.forEach(d=>d.kept=d.inWin&&best[d.sta]===d);
  const per={};dets.filter(d=>d.inWin).forEach(d=>{per[d.sta]??={};per[d.sta][d.cls]=Math.max(per[d.sta][d.cls]||0,d.max_prob)});
  return {dets,anchor:a,lo,hi,best,per};
}
function labelFrom(per){
  const stas=Object.keys(per),n=stas.length,sums={eq:0,px:0,su:0},votes={eq:0,px:0,su:0};
  stas.forEach(s=>{CL.forEach(c=>sums[c]+=per[s][c]||0);const top=CL.reduce((b,c)=>(per[s][c]||0)>(per[s][b]||0)?c:b,'eq');votes[top]++});
  const ord=CL.slice().sort((a,b)=>sums[b]-sums[a]),gap=sums[ord[0]]-sums[ord[1]],score=n?gap/Math.sqrt(n):0,p=pOK(score);
  return {n,sums,votes,ord,label:ord[0],gap,score,p,u:1-p};
}

// ---------- shared drawing: one envelope row
function envPath(env,X,y0,h){
  if(!env)return '';const up=[],dn=[];
  env.mx.forEach((v,i)=>{const t=env.t0+i*env.dt;if(t<T0||t>T1)return;up.push(X(t).toFixed(1)+','+(y0-v*h).toFixed(1));dn.push(X(t).toFixed(1)+','+(y0-env.mn[i]*h).toFixed(1))});
  return up.length?'M'+up.join('L')+'L'+dn.reverse().join('L')+'Z':'';
}
function peakTime(env){let k=0;env.mx.forEach((v,i)=>{if(v-env.mn[i]>env.mx[k]-env.mn[k])k=i});return env.t0+k*env.dt}
function staTop(per,s){if(!per[s])return null;return CL.reduce((b,c)=>(per[s][c]||0)>(per[s][b]||0)?c:b,'eq')}

const DEMO=EX.find(e=>e.kind==='demo'), TIE=EX.find(e=>e.kind==='tie');
const DA=associate(DEMO), DL=labelFrom(DA.per);
const demoTr=DEMO.traces.filter(t=>t.env).sort((a,b)=>peakTime(a.env)-peakTime(b.env));

// ---------- hero
(function(){
  const W=700,rh=34,L=56,R=10,Tp=8,B=26,H=Tp+demoTr.length*rh+B;
  const s=svg('heroStack',W,H,'Waveforms of the demo event at each station');
  const X=t=>L+(t-T0)/(T1-T0)*(W-L-R);
  ticks(T0,T1,6).forEach(t=>{el('line',{x1:X(t),x2:X(t),y1:Tp,y2:H-B,class:'gl'},s);txt(s,X(t),H-B+16,t,{'text-anchor':'middle'})});
  demoTr.forEach((t,i)=>{const y=Tp+i*rh+rh/2,top=staTop(DA.per,t.sta);
    txt(s,L-8,y+4,t.sta,{'text-anchor':'end',style:'fill:var(--ink)'});
    if(top)el('circle',{cx:8,cy:y,r:4,fill:`var(--${top})`},s);
    el('path',{d:envPath(t.env,X,y,rh*0.46),fill:'var(--trace)'},s)});
})();
(function(){
  const all={};EX.forEach(e=>e.traces.forEach(t=>{all[t.sta]={lat:t.lat,lon:t.lon}}));
  const lats=Object.values(all).map(v=>v.lat),lons=Object.values(all).map(v=>v.lon);
  const la0=Math.min(...lats)-.02,la1=Math.max(...lats)+.02,lo0=Math.min(...lons)-.02,lo1=Math.max(...lons)+.02,k=Math.cos(46.85*Math.PI/180);
  const W=360,H=Math.round(W*(la1-la0)/((lo1-lo0)*k)),P=10;
  const s=svg('heroMap',W+2*P,H+2*P,'Map of stations around Mount Rainier');
  const X=lo=>P+(lo-lo0)/(lo1-lo0)*W,Y=la=>P+(la1-la)/(la1-la0)*H;
  el('rect',{x:P,y:P,width:W,height:H,fill:'none',stroke:'var(--line)',rx:6},s);
  const sx=X(-121.7604),sy=Y(46.8529);
  [5,10,20].forEach(km=>{const r=km/111/(la1-la0)*H;el('circle',{cx:sx,cy:sy,r,fill:'none',stroke:'var(--grid)','stroke-dasharray':'3 3'},s);txt(s,sx+r*0.71+3,sy-r*0.71-3,km+' km',{style:'font-size:9px;fill:var(--muted)'})});
  Object.entries(all).forEach(([st,v])=>{const top=staTop(DA.per,st),g=el('g',{},s);
    el('circle',{cx:X(v.lon),cy:Y(v.lat),r:top?6:3.5,fill:top?`var(--${top})`:'var(--panel)',stroke:top?'var(--panel)':'var(--muted)','stroke-width':top?2:1.2},g);
    if(top)txt(g,X(v.lon)+8,Y(v.lat)+4,st,{style:'font-size:10px;fill:var(--ink)'});
    hover(g,`<b>${st}</b><br>${v.lat.toFixed(3)}, ${v.lon.toFixed(3)}${top?`<br>top class here: ${top}`:'<br>did not detect the demo event'}`)});
  el('path',{d:`M${sx},${sy-8}L${sx+2.4},${sy-2.5}L${sx+7.6},${sy-2.5}L${sx+3.4},${sy+1}L${sx+5},${sy+6.5}L${sx},${sy+3.2}L${sx-5},${sy+6.5}L${sx-3.4},${sy+1}L${sx-7.6},${sy-2.5}L${sx-2.4},${sy-2.5}Z`,fill:'var(--ink)'},s);
})();

// ---------- stage 1: streams with a sweeping playhead
(function(){
  const W=1000,rh=44,L=64,R=12,Tp=8,B=28,H=Tp+demoTr.length*rh+B;
  const s=svg('s1stack',W,H,'Station streams of the demo event');
  const X=t=>L+(t-T0)/(T1-T0)*(W-L-R);
  const clip=el('clipPath',{id:'s1clip'},el('defs',{},s));const cr=el('rect',{x:0,y:0,width:W,height:H},clip);
  ticks(T0,T1,10).forEach(t=>{el('line',{x1:X(t),x2:X(t),y1:Tp,y2:H-B,class:'gl'},s);txt(s,X(t),H-B+16,t+' s',{'text-anchor':'middle'})});
  const G=el('g',{'clip-path':'url(#s1clip)'},s);
  demoTr.forEach((t,i)=>{const y=Tp+i*rh+rh/2;txt(s,L-8,y+4,t.sta,{'text-anchor':'end',style:'fill:var(--ink)'});
    txt(s,L-8,y+15,`${t.net} ${t.chn}`,{'text-anchor':'end',style:'font-size:9px;fill:var(--muted)'});
    el('path',{d:envPath(t.env,X,y,rh*0.45),fill:'var(--trace)'},G)});
  const ph=el('line',{x1:X(T1),x2:X(T1),y1:Tp,y2:H-B,stroke:'var(--accent)','stroke-width':2,visibility:'hidden'},s);
  const clock=document.getElementById('s1clock');
  function play(){animate(6000,k=>{const t=T0+k*(T1-T0);cr.setAttribute('width',X(t));ph.setAttribute('x1',X(t));ph.setAttribute('x2',X(t));ph.setAttribute('visibility',k<1?'visible':'hidden');clock.textContent=`t = ${t.toFixed(0)} s`},()=>{clock.textContent=''})}
  document.getElementById('s1play').onclick=play;onFirstView('s1',play);
})();

// ---------- stage 2 + 3 share a station picker
const s2Stations=demoTr.filter(t=>t.probs&&t.probs.t);
let s2sta=s2Stations.slice().sort((a,b)=>Math.max(...b.probs.su)-Math.max(...a.probs.su))[0].sta;
function chips(id,list,cur,fn){const box=document.getElementById(id);box.innerHTML='';list.forEach(v=>{const b=document.createElement('button');b.textContent=v;b.setAttribute('aria-pressed',v===cur);b.onclick=()=>fn(v);box.appendChild(b)})}
const S2={};
function drawS2(){
  const tr=s2Stations.find(t=>t.sta===s2sta),P=tr.probs;
  const idx=P.t.map((t,i)=>i).filter(i=>P.t[i]>=T0-1&&P.t[i]<=T1+1);
  const W=1000,L=48,R=12,X=t=>L+(t-T0)/(T1-T0)*(W-L-R);
  // trace with window box
  const H1=110,s1=svg('s2trace',W,H1,'Trace with the sliding 100 s window');
  ticks(T0,T1,10).forEach(t=>{el('line',{x1:X(t),x2:X(t),y1:4,y2:H1-22,class:'gl'},s1);txt(s1,X(t),H1-6,t+' s',{'text-anchor':'middle'})});
  const clipId='s2c';const cp=el('clipPath',{id:clipId},el('defs',{},s1));el('rect',{x:L,y:0,width:W-L-R,height:H1},cp);
  const win=el('rect',{y:4,height:H1-28,fill:'var(--accentbg)',stroke:'var(--accent)','stroke-width':1.5,rx:4,'clip-path':`url(#${clipId})`},s1);
  el('path',{d:envPath(tr.env,X,(H1-22)/2+2,(H1-30)/2),fill:'var(--trace)'},s1);
  const cen=el('line',{y1:4,y2:H1-24,stroke:'var(--accent)','stroke-dasharray':'3 3'},s1);
  const wl=txt(s1,0,16,'100 s window',{style:'fill:var(--accent);font-size:11px','text-anchor':'middle'});
  // probability curves
  const H2=230,Tp=8,Bt=26,s2=svg('s2probs',W,H2,'QuakeXNet probabilities over time');const Y=v=>Tp+(1-v)*(H2-Tp-Bt);
  [0,.25,.5,.75,1].forEach(v=>{el('line',{x1:L,x2:W-R,y1:Y(v),y2:Y(v),class:'gl'},s2);txt(s2,L-6,Y(v)+4,v,{'text-anchor':'end'})});
  ticks(T0,T1,10).forEach(t=>txt(s2,X(t),H2-8,t+' s',{'text-anchor':'middle'}));
  const paths={};CL4.forEach(c=>paths[c]=el('path',{fill:'none',stroke:`var(--${c})`,'stroke-width':c==='no'?1.5:2.2,'stroke-linejoin':'round'},s2));
  const dots={};CL4.forEach(c=>dots[c]=el('circle',{r:4,fill:`var(--${c})`,stroke:'var(--panel)','stroke-width':2},s2));
  const hit=el('rect',{x:L,y:Tp,width:W-L-R,height:H2-Tp-Bt,fill:'transparent'},s2);
  hit.addEventListener('mousemove',e=>{const r=s2.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*W,t=T0+(x-L)/(W-L-R)*(T1-T0);let k=idx[0];idx.forEach(i=>{if(Math.abs(P.t[i]-t)<Math.abs(P.t[k]-t))k=i});
    showTip(e,`<b>window centred at ${P.t[k].toFixed(0)} s</b><br>`+CL4.map(c=>`${c}: ${f2(P[c][k])}`).join('<br>'))});hit.addEventListener('mouseleave',hideTip);
  // bars for the current step
  const H3=230,s3=svg('s2bars',300,H3,'Probabilities for the current window');const bw=50,gx=(300-4*bw)/5,Yb=v=>Tp+(1-v)*(H3-Tp-Bt);
  const bars={},vals={};CL4.forEach((c,j)=>{const x=gx+j*(bw+gx);bars[c]=el('rect',{x,width:bw,rx:4,fill:`var(--${c})`},s3);vals[c]=txt(s3,x+bw/2,0,'',{'text-anchor':'middle',style:'fill:var(--ink);font-size:12px'});txt(s3,x+bw/2,H3-8,c,{'text-anchor':'middle',style:'fill:var(--ink)'})});
  el('line',{x1:0,x2:300,y1:Yb(0),y2:Yb(0),class:'ax'},s3);
  const step=document.getElementById('s2step');step.max=idx.length-1;
  function setStep(j){const i=idx[j],t=P.t[i];
    win.setAttribute('x',X(t-50));win.setAttribute('width',X(t+50)-X(t-50));cen.setAttribute('x1',X(t));cen.setAttribute('x2',X(t));wl.setAttribute('x',Math.min(Math.max(X(t),L+40),W-R-40));
    CL4.forEach(c=>{const pts=idx.slice(0,j+1).map(q=>X(P.t[q]).toFixed(1)+','+Y(P[c][q]).toFixed(1));paths[c].setAttribute('d','M'+pts.join('L'));dots[c].setAttribute('cx',X(t));dots[c].setAttribute('cy',Y(P[c][i]));
      bars[c].setAttribute('y',Yb(P[c][i]));bars[c].setAttribute('height',Yb(0)-Yb(P[c][i]));vals[c].setAttribute('y',Yb(P[c][i])-5);vals[c].textContent=f2(P[c][i])});
    step.value=j;document.getElementById('s2clock').textContent=`window ${(t-50).toFixed(0)} to ${(t+50).toFixed(0)} s`}
  S2.set=setStep;S2.n=idx.length;setStep(idx.length-1);
  step.oninput=()=>{S2.stop&&S2.stop();setStep(+step.value)};
}
function playS2(){S2.stop&&S2.stop();let last=-1;S2.stop=animate(S2.n*450,k=>{const j=Math.min(S2.n-1,Math.floor(k*S2.n));if(j!==last){last=j;S2.set(j)}})}
function setS2(v){s2sta=v;chips('s2sta',s2Stations.map(t=>t.sta),s2sta,setS2);drawS2();drawS3()}
document.getElementById('s2play').onclick=playS2;onFirstView('s2',playS2);

// ---------- stage 3: smoothing and detection
let S3stop=null;
function drawS3(play){
  chips('s3sta',s2Stations.map(t=>t.sta),s2sta,setS2);
  const tr=s2Stations.find(t=>t.sta===s2sta),P=tr.probs,idx=P.t.map((t,i)=>i).filter(i=>P.t[i]>=T0-1&&P.t[i]<=T1+1);
  const W=1000,H=300,L=48,R=12,Tp=10,Bt=28,X=t=>L+(t-T0)/(T1-T0)*(W-L-R),Y=v=>Tp+(1-v)*(H-Tp-Bt);
  const s=svg('s3chart',W,H,'Raw and smoothed probabilities with detection thresholds');
  [0,.25,.5,.75,1].forEach(v=>{el('line',{x1:L,x2:W-R,y1:Y(v),y2:Y(v),class:'gl'},s);txt(s,L-6,Y(v)+4,v,{'text-anchor':'end'})});
  ticks(T0,T1,10).forEach(t=>txt(s,X(t),H-8,t+' s',{'text-anchor':'middle'}));
  const dets=tr.dets.filter(d=>d.end>=T0&&d.start<=T1);
  const boxes=dets.map(d=>{const g=el('g',{opacity:0},s);el('rect',{x:X(Math.max(d.start,T0)),width:X(Math.min(d.end,T1))-X(Math.max(d.start,T0)),y:Tp,height:H-Tp-Bt,fill:'var(--accentbg)',stroke:`var(--${d.cls})`,'stroke-dasharray':'4 3',rx:4},g);
    txt(g,X(Math.max(d.start,T0))+6,Tp+14,`${d.cls} · peak ${f2(d.max_prob)}`,{style:`fill:var(--ink);font-weight:500`});hover(g,`<b>${d.cls} detection</b><br>${d.start.toFixed(0)} to ${d.end.toFixed(0)} s<br>peak ${f2(d.max_prob)} · mean ${f2(d.mean_prob)} · area ${d.auc}`);return g});
  [[.15,'0.15 open / close'],[.5,'0.5 peak needed']].forEach(([v,l])=>{el('line',{x1:L,x2:W-R,y1:Y(v),y2:Y(v),stroke:'var(--accent)','stroke-dasharray':'6 4'},s);txt(s,W-R-4,Y(v)-5,l,{'text-anchor':'end',style:'fill:var(--accent)'})});
  CL.forEach(c=>el('path',{d:'M'+idx.map(i=>X(P.t[i]).toFixed(1)+','+Y(P[c][i]).toFixed(1)).join('L'),fill:'none',stroke:`var(--${c})`,'stroke-width':1,opacity:.55},s));
  const sm=CL.map(c=>el('path',{fill:'none',stroke:`var(--${c})`,'stroke-width':3,'stroke-linejoin':'round'},s));
  function frame(k){CL.forEach((c,j)=>{const m=Math.max(1,Math.round(k*idx.length));sm[j].setAttribute('d','M'+idx.slice(0,m).map(i=>X(P.t[i]).toFixed(1)+','+Y(P[c+'_s'][i]).toFixed(1)).join('L'))});
    boxes.forEach((g,j)=>{const d=dets[j];g.setAttribute('opacity',k>=1||(T0+k*(T1-T0))>=d.end?1:0)})}
  S3stop&&S3stop();if(play)S3stop=animate(3500,frame);else frame(1);
  document.querySelector('#s3tab tbody').innerHTML=dets.length?dets.map(d=>`<tr><td><span class="pill ${d.cls}">${d.cls}</span></td><td class="num">${d.start.toFixed(0)}</td><td class="num">${d.end.toFixed(0)}</td><td class="num">${f2(d.max_prob)}</td><td class="num">${f2(d.mean_prob)}</td><td class="num">${d.auc}</td></tr>`).join(''):'<tr><td colspan="6">No detection at this station in this time range.</td></tr>';
}
document.getElementById('s3play').onclick=()=>drawS3(true);
setS2(s2sta);onFirstView('s3',()=>drawS3(true));

// ---------- stage 4: association
(function(){
  const stas=demoTr.map(t=>t.sta),W=1000,rh=34,L=64,R=12,Tp=26,Bt=28,H=Tp+stas.length*rh+Bt,X=t=>L+(t-T0)/(T1-T0)*(W-L-R);
  const s=svg('s4chart',W,H,'Detections grouped into an event');
  ticks(T0,T1,10).forEach(t=>{el('line',{x1:X(t),x2:X(t),y1:Tp,y2:H-Bt,class:'gl'},s);txt(s,X(t),H-8,t+' s',{'text-anchor':'middle'})});
  const win=el('rect',{y:Tp-6,height:H-Tp-Bt+12,fill:'var(--accentbg)',stroke:'var(--accent)','stroke-width':1.5,rx:6,opacity:0},s);
  const wlab=txt(s,0,Tp-10,'',{style:'fill:var(--accent);font-weight:500'});
  const anc=el('line',{y1:Tp-6,y2:H-Bt+6,stroke:'var(--accent)','stroke-width':2.5,opacity:0},s);
  const items=[];
  stas.forEach((st,i)=>{const y=Tp+i*rh;txt(s,L-8,y+rh/2+4,st,{'text-anchor':'end',style:'fill:var(--ink)'});
    DA.dets.filter(d=>d.sta===st).forEach((d,j,arr)=>{const g=el('g',{},s),h=rh/arr.length-4,yy=y+2+j*(h+2);
      el('rect',{x:X(d.start),y:yy,width:Math.max(4,X(Math.min(d.end,T1))-X(d.start)),height:h,rx:3,fill:`var(--${d.cls})`},g);
      txt(g,X(d.start)+5,yy+h/2+4,`${d.cls} ${f2(d.max_prob)}`,{style:'fill:var(--panel);font-weight:500;font-size:10.5px'});
      hover(g,()=>`<b>${st} · ${d.cls}</b><br>start ${d.start.toFixed(0)} s · peak ${f2(d.max_prob)}<br>${!d.inWin?'outside the event window':d.kept?'kept: strongest at this station':'dropped: weaker duplicate at this station'}`);
      items.push({g,d})})});
  const msg=document.getElementById('s4msg');
  function frame(k){
    // 0-0.25 anchor appears; 0.25-0.6 window opens; 0.6-1 fade non-members
    const a=X(DA.anchor);anc.setAttribute('x1',a);anc.setAttribute('x2',a);anc.setAttribute('opacity',Math.min(1,k/0.2));
    const w=Math.max(0,Math.min(1,(k-0.25)/0.35)),lo=X(DA.anchor-20*w),hi=X(DA.anchor+120*w);
    win.setAttribute('x',lo);win.setAttribute('width',hi-lo);win.setAttribute('opacity',w>0?1:0);
    wlab.setAttribute('x',lo+6);wlab.textContent=w>0?`anchor −20 s … +120 s`:'';
    const f=Math.max(0,Math.min(1,(k-0.6)/0.3));items.forEach(({g,d})=>g.setAttribute('opacity',d.kept?1:1-0.8*f));
    msg.textContent=k<0.25?'Earliest detection becomes the anchor':k<0.6?'Fixed window opens around it':`${Object.keys(DA.best).length} stations in the window: an event (3 or more needed)`;
  }
  frame(1);
  const play=()=>animate(4200,frame);document.getElementById('s4play').onclick=play;onFirstView('s4',play);
})();

// ---------- stage 5: per-station grid and class totals
(function(){
  const stas=Object.keys(DA.per).sort((a,b)=>Math.max(...CL.map(c=>DA.per[b][c]||0))-Math.max(...CL.map(c=>DA.per[a][c]||0)));
  const W=460,rh=30,L=60,Tp=24,H=Tp+stas.length*rh+6,cw=(W-L)/3;
  const s=svg('s5grid',W,H,'Peak probability per station and class');
  CL.forEach((c,j)=>txt(s,L+j*cw+cw/2,14,c,{'text-anchor':'middle',style:'fill:var(--ink);font-weight:500'}));
  const cells=[];
  stas.forEach((st,i)=>{const y=Tp+i*rh;txt(s,L-8,y+rh/2+4,st,{'text-anchor':'end',style:'fill:var(--ink)'});
    const top=staTop(DA.per,st);
    CL.forEach((c,j)=>{const v=DA.per[st][c]||0,x=L+j*cw+4,g=el('g',{},s);
      el('rect',{x,y:y+3,width:cw-8,height:rh-6,rx:4,fill:'var(--grid)'},g);
      const r=el('rect',{x,y:y+3,width:(cw-8)*v,height:rh-6,rx:4,fill:`var(--${c})`},g);
      if(v)txt(g,x+6,y+rh/2+4,f2(v),{style:`fill:var(--ink);font-weight:${c===top?600:400}`});
      if(c===top)el('rect',{x:x-2,y:y+1,width:cw-4,height:rh-2,rx:5,fill:'none',stroke:'var(--ink)','stroke-width':1.5},g);
      hover(g,`<b>${st}</b> · ${c}: ${v?f2(v):'not detected'}${c===top?'<br>this station’s vote':''}`);cells.push({r,v,x,cw})})});
  // sums: stacked segments per station
  const Ws=460,Hs=150,Ls=40,Rs=60,max=Math.max(...CL.map(c=>DL.sums[c]),1),Xs=v=>Ls+v/Math.ceil(max)*(Ws-Ls-Rs);
  const s2=svg('s5sums',Ws,Hs,'Class totals of peak probabilities');
  ticks(0,Math.ceil(max),4).forEach(t=>{el('line',{x1:Xs(t),x2:Xs(t),y1:4,y2:Hs-22,class:'gl'},s2);txt(s2,Xs(t),Hs-6,t,{'text-anchor':'middle'})});
  const segs=[];
  CL.forEach((c,j)=>{const y=8+j*40;txt(s2,Ls-8,y+19,c,{'text-anchor':'end',style:'fill:var(--ink);font-weight:500'});let acc=0;
    stas.forEach(st=>{const v=DA.per[st][c]||0;if(!v)return;const r=el('rect',{x:Xs(acc)+1,y,width:Math.max(0,Xs(acc+v)-Xs(acc)-2),height:28,rx:3,fill:`var(--${c})`},s2);hover(r,`<b>${st}</b> adds ${f2(v)} to ${c}`);segs.push({r,i:segs.length});acc+=v});
    txt(s2,Xs(acc)+6,y+19,f2(acc),{style:'fill:var(--ink);font-weight:600'})});
  const v=document.getElementById('s5votes');
  v.innerHTML=`<div class="kv"><dt>Votes (old rule)</dt><dd>${CL.map(c=>`${c} ${DL.votes[c]}`).join(' · ')}</dd><dt>sum_prob label</dt><dd><span class="pill ${DL.label}">${DL.label}</span> ${NAME[DL.label]}</dd><dt>Gap to runner-up</dt><dd>${f2(DL.sums[DL.ord[0]])} − ${f2(DL.sums[DL.ord[1]])} = ${f2(DL.gap)}</dd><dt>PNSN label</dt><dd><span class="pill ${DEMO.pnsn}">${DEMO.pnsn}</span></dd></div>`;
  function frame(k){segs.forEach(({r,i})=>r.setAttribute('opacity',k*segs.length>=i+0.5?1:0.08))}
  frame(1);const play=()=>animate(2600,frame);document.getElementById('s5play').onclick=play;onFirstView('s5',play);
})();

// ---------- stage 6: uncertainty
(function(){
  document.getElementById('s6formula').innerHTML=
   `score = (top total − runner-up total) / √stations<br>P(label right) = 1 / (1 + e<sup>−(${A.toFixed(3)} + ${B.toFixed(3)} · score)</sup>)<br><b>uncertainty = 1 − P(label right)</b><br><span style="color:var(--ink2)">demo event: (${f2(DL.sums[DL.ord[0]])} − ${f2(DL.sums[DL.ord[1]])}) / √${DL.n} = ${f2(DL.score)} → P = ${f2(DL.p)} → uncertainty ${f2(DL.u)}</span>`;
  const W=460,H=230,L=40,R=12,Tp=10,Bt=30,smax=4,X=v=>L+v/smax*(W-L-R),Y=v=>Tp+(1-v)*(H-Tp-Bt);
  const s=svg('s6curve',W,H,'Uncertainty as a function of the score');
  const Yu=u=>Tp+(1-u/0.6)*(H-Tp-Bt);
  [0,.1,.2,.3,.4,.5,.6].forEach(v=>{el('line',{x1:L,x2:W-R,y1:Yu(v),y2:Yu(v),class:'gl'},s);txt(s,L-6,Yu(v)+4,v,{'text-anchor':'end'})});
  [0,1,2,3,4].forEach(v=>txt(s,X(v),H-14,v,{'text-anchor':'middle'}));txt(s,(L+W)/2,H-1,'score',{'text-anchor':'middle'});
  const pts=[];for(let v=0;v<=smax;v+=0.05)pts.push(X(v).toFixed(1)+','+Yu(1-pOK(v)).toFixed(1));
  el('path',{d:'M'+pts.join('L'),fill:'none',stroke:'var(--accent)','stroke-width':2.5},s);
  const dm=el('path',{d:'',fill:'var(--su)',stroke:'var(--panel)','stroke-width':2},s);
  const dx=X(Math.min(DL.score,smax)),dy=Yu(DL.u);dm.setAttribute('d',`M${dx},${dy-7}L${dx+7},${dy}L${dx},${dy+7}L${dx-7},${dy}Z`);hover(dm,`<b>demo event</b><br>score ${f2(DL.score)} · uncertainty ${f2(DL.u)}`);
  const me=el('circle',{r:7,fill:'var(--ink)',stroke:'var(--panel)','stroke-width':2},s);
  const n=document.getElementById('s6n'),m=document.getElementById('s6m');
  function upd(){const nn=+n.value,mm=+m.value/100,sc=mm*Math.sqrt(nn),p=pOK(sc);
    document.getElementById('s6nv').textContent=nn;document.getElementById('s6mv').textContent=mm.toFixed(2);
    document.getElementById('s6score').textContent=sc.toFixed(2);document.getElementById('s6p').textContent=p.toFixed(2);document.getElementById('s6u').textContent=(1-p).toFixed(2);
    me.setAttribute('cx',X(Math.min(sc,smax)));me.setAttribute('cy',Yu(1-p))}
  n.oninput=upd;m.oninput=upd;upd();
  // reliability by decile
  const Wr=460,Hr=240,Lr=44,Rr=12,Tr=10,Br=34,mx=0.5,Xr=v=>Lr+v/mx*(Wr-Lr-Rr),Yr=v=>Tr+(1-v/mx)*(Hr-Tr-Br);
  const r=svg('s6rel',Wr,Hr,'Predicted uncertainty against observed error rate');
  [0,.1,.2,.3,.4,.5].forEach(v=>{el('line',{x1:Lr,x2:Wr-Rr,y1:Yr(v),y2:Yr(v),class:'gl'},r);txt(r,Lr-6,Yr(v)+4,pc(v),{'text-anchor':'end'});txt(r,Xr(v),Hr-18,v,{'text-anchor':'middle'})});
  txt(r,(Lr+Wr)/2,Hr-2,'mean uncertainty in group',{'text-anchor':'middle'});
  el('line',{x1:Xr(0),y1:Yr(0),x2:Xr(mx),y2:Yr(mx),stroke:'var(--muted)','stroke-dasharray':'4 4'},r);
  el('path',{d:'M'+SUM.dec.map(d=>Xr(d[0])+','+Yr(d[1])).join('L'),fill:'none',stroke:'var(--accent)','stroke-width':2},r);
  SUM.dec.forEach(d=>{const c=el('circle',{cx:Xr(d[0]),cy:Yr(d[1]),r:5,fill:'var(--accent)',stroke:'var(--panel)','stroke-width':2},r);hover(c,`mean uncertainty ${f2(d[0])}<br>observed error rate ${pc(d[1])}<br>n = ${d[2].toLocaleString()}`)});
  txt(r,Xr(0)+6,Yr(0.47),'observed error rate',{style:'fill:var(--muted)'});
  // histogram small multiples
  const groups=Object.keys(SUM.hist).filter(k=>k!=='edges'),E=SUM.hist.edges,Wh=460,hh=46,Lh=50,Hh=groups.length*hh+26;
  const h=svg('s6hist',Wh,Hh,'Uncertainty distribution by station count');const Xh=v=>Lh+v/0.6*(Wh-Lh-12);
  groups.forEach((g,i)=>{const cnt=SUM.hist[g],tot=cnt.reduce((a,b)=>a+b,0),mxc=Math.max(...cnt),y0=i*hh+hh-4;txt(h,Lh-8,y0-10,g,{'text-anchor':'end',style:'fill:var(--ink)'});
    cnt.forEach((c,j)=>{const x=Xh(E[j]),w=Xh(E[j+1])-x-1,hgt=c/mxc*(hh-10);const b=el('rect',{x,y:y0-hgt,width:w,height:hgt,rx:1.5,fill:'var(--accent)',opacity:.8},h);hover(b,`${g} stations<br>uncertainty ${E[j]}–${E[j+1]}: ${pc(c/tot)} of events`)});
    el('line',{x1:Lh,x2:Wh-12,y1:y0,y2:y0,class:'ax'},h)});
  [0,.1,.2,.3,.4,.5,.6].forEach(v=>txt(h,Xh(v),Hh-8,v,{'text-anchor':'middle'}));
})();

// ---------- stage 7: ties
(function(){
  const sc=TIE.station_scores,stas=Object.keys(sc),per={};stas.forEach(s=>per[s]=sc[s]);
  const lab=labelFrom(per),v=lab.votes,tied=CL.filter(c=>v[c]===Math.max(...CL.map(k=>v[k])));
  const maxOf=c=>Math.max(...stas.map(s=>(per[s][c]||0)));
  const mp=tied.slice().sort((a,b)=>maxOf(b)-maxOf(a))[0];
  document.getElementById('s7real').innerHTML=`
   <div class="tablewrap"><table><thead><tr><th>Station</th>${CL.map(c=>`<th class="num">${c}</th>`).join('')}<th>Vote</th></tr></thead><tbody>
   ${stas.map(s=>{const t=staTop(per,s);return `<tr><td>${s}</td>${CL.map(c=>`<td class="num">${per[s][c]?f2(per[s][c]):'—'}</td>`).join('')}<td><span class="pill ${t}">${t}</span></td></tr>`}).join('')}</tbody></table></div>
   <div class="kv"><dt>Votes</dt><dd>${CL.map(c=>`${c} ${v[c]}`).join(' · ')}: a ${tied.join('/')} tie</dd>
   <dt>Old rule (alphabetical)</dt><dd><span class="pill ${tied.slice().sort()[0]}">${tied.slice().sort()[0]}</span> because “${tied.slice().sort()[0]}” sorts first</dd>
   <dt>Max-prob tie-break</dt><dd><span class="pill ${mp}">${mp}</span> highest single station ${f2(maxOf(mp))}</dd>
   <dt>sum_prob</dt><dd><span class="pill ${lab.label}">${lab.label}</span> ${CL.map(c=>`${c} ${f2(lab.sums[c])}`).join(' · ')}</dd>
   <dt>Uncertainty</dt><dd><b>${f2(lab.u)}</b> (gap ${f2(lab.gap)} over ${lab.n} stations: close to a coin flip)</dd>
   <dt>PNSN label</dt><dd><span class="pill ${TIE.pnsn}">${TIE.pnsn}</span> located ${TIE.depth<0?Math.abs(TIE.depth).toFixed(1)+' km above':TIE.depth+' km below'} sea level, ${TIE.dist.toFixed(1)} km from the summit</dd></div>
   <p class="note">Here all three rules agree with PNSN. The point is the uncertainty: a 2–2 split is reported with uncertainty ${f2(lab.u)} instead of being presented as a confident label.</p>`;
  // toy
  const toy=document.getElementById('s7toy'),init=[['A','px',72],['B','px',58],['C','su',66],['D','su',61]];
  toy.innerHTML=init.map(([n,c,v],i)=>`<label for="t${i}"><span class="dot" style="background:var(--${c})"></span>Station ${n} (${c}) <input type="range" id="t${i}" min="50" max="99" value="${v}"><span class="mono" id="t${i}v"></span></label>`).join('');
  function upd(){const ps=init.map((x,i)=>+document.getElementById('t'+i).value/100);ps.forEach((p,i)=>document.getElementById('t'+i+'v').textContent=p.toFixed(2));
    const px=ps[0]+ps[1],su=ps[2]+ps[3],lab=px>su?'px':'su',gap=Math.abs(px-su),score=gap/2,p=pOK(score),alpha='px',mpx=Math.max(ps[0],ps[1]),msu=Math.max(ps[2],ps[3]);
    document.getElementById('s7toyout').innerHTML=`<div class="kv"><dt>Votes</dt><dd>px 2 · su 2 (tie)</dd><dt>Alphabetical</dt><dd><span class="pill px">px</span> always</dd><dt>Max-prob tie-break</dt><dd><span class="pill ${mpx>=msu?'px':'su'}">${mpx>=msu?'px':'su'}</span></dd><dt>sum_prob</dt><dd><span class="pill ${lab}">${lab}</span> px ${px.toFixed(2)} vs su ${su.toFixed(2)}</dd><dt>Uncertainty</dt><dd><b>${(1-p).toFixed(2)}</b></dd></div>`}
  init.forEach((x,i)=>document.getElementById('t'+i).oninput=upd);upd();
})();

// ---------- stage 8: mislabels
(function(){
  const HINT={'eq->su':'Many are PNSN “earthquakes” located above sea level, in the ice: possibly icequakes or ice falls','eq->px':'Half fall in weekday work hours: possibly blasts labelled eq','px->su':'Mostly in blasting hours, ~90 km away: PNSN probably right','su->px':'Near the summit, at night: PNSN probably right','px->eq':'Few; check individually','su->eq':'Few; check individually'};
  document.getElementById('s8sum').innerHTML=SUM.summ.sort((a,b)=>b[2]-a[2]).map(([a,b,n,hi])=>`<tr><td><span class="dot" style="background:var(--${a})"></span>${a} → <span class="dot" style="background:var(--${b})"></span>${b}</td><td class="num">${n}</td><td class="num">${hi}</td><td style="font-size:13px;color:var(--ink2)">${HINT[a+'->'+b]||''}</td></tr>`).join('');
  // histogram of mislabel scores
  const R=SUM.rows,edges=[];for(let v=0.4;v<=1.0001;v+=0.025)edges.push(+v.toFixed(3));
  const cnt=edges.slice(0,-1).map((e,i)=>R.filter(r=>r[4]>=e&&(r[4]<edges[i+1]||(i===edges.length-2&&r[4]<=1))).length);
  const W=460,H=200,L=40,Rt=10,Tp=10,Bt=30,mx=Math.max(...cnt),X=v=>L+(v-0.4)/0.6*(W-L-Rt),Y=v=>Tp+(1-v/mx)*(H-Tp-Bt);
  const s=svg('s8hist',W,H,'Distribution of mislabel scores');
  ticks(0,mx,4).forEach(t=>{el('line',{x1:L,x2:W-Rt,y1:Y(t),y2:Y(t),class:'gl'},s);txt(s,L-6,Y(t)+4,t,{'text-anchor':'end'})});
  [0.4,0.5,0.6,0.7,0.8,0.9,1].forEach(v=>txt(s,X(v),H-14,v,{'text-anchor':'middle'}));txt(s,(L+W)/2,H-1,'mislabel score',{'text-anchor':'middle'});
  cnt.forEach((c,i)=>{const b=el('rect',{x:X(edges[i])+1,y:Y(c),width:X(edges[i+1])-X(edges[i])-2,height:Y(0)-Y(c),rx:2,fill:edges[i]>=0.9?'var(--accent)':'var(--muted)',opacity:edges[i]>=0.9?1:.5},s);hover(b,`score ${edges[i]}–${edges[i+1]}: ${c} events`)});
  const nhi=R.filter(r=>r[4]>=0.9).length;document.getElementById('s8histcap').textContent=`${nhi} of ${R.length} disagreements have a mislabel score of 0.9 or more (blue): the classifier is at least 90% likely to be right on those.`;
  // waveform viewer
  const picks=EX.filter(e=>e.kind==='mis'||e.kind==='ref_eq'||e.kind==='demo');
  let cur=picks.find(e=>e.kind==='mis').key;
  function label(e){return e.kind==='mis'?`${e.pnsn} → ${e.pred} · ${e.t.slice(0,10)}`:e.kind==='demo'?`reference su · ${e.t.slice(0,10)}`:`reference eq · ${e.t.slice(0,10)}`}
  function pick(k){cur=k;const box=document.getElementById('s8pick');box.innerHTML='';picks.forEach(e=>{const b=document.createElement('button');b.innerHTML=`<span class="dot" style="background:var(--${e.pnsn})"></span>${label(e)}`;b.setAttribute('aria-pressed',e.key===k);b.onclick=()=>pick(e.key);box.appendChild(b)});draw()}
  function draw(){
    const e=EX.find(x=>x.key===cur),as=associate(e),lab=as?labelFrom(as.per):null;
    const row=SUM.rows.find(r=>r[0]===e.lid);
    const clue=row?row[11]:'';
    document.getElementById('s8head').innerHTML=`<div class="statrow">
      <div><span class="k">PNSN label</span><span><span class="pill ${e.pnsn}">${e.pnsn}</span> ${NAME[e.pnsn]}</span></div>
      <div><span class="k">Classifier (catalog run)</span><span><span class="pill ${e.pred}">${e.pred}</span> ${NAME[e.pred]}</span></div>
      <div><span class="k">${e.kind==='mis'?'Mislabel score':'P(label right)'}</span><span class="mono">${f2(e.p_correct)}</span></div>
      <div><span class="k">Local time</span><span class="mono">${e.local_time}</span></div>
      <div><span class="k">Where</span><span class="mono">${e.dist.toFixed(1)} km from summit${e.depth!=null?`, depth ${e.depth.toFixed(1)} km`:''}${e.mag!=null?`, M${e.mag.toFixed(2)}`:''}</span></div>
      <div><span class="k">Catalog entry</span><a href="https://earthquake.usgs.gov/earthquakes/eventpage/${e.evid.startsWith('uw')?e.evid:'uw'+e.evid}" target="_blank" rel="noopener">${e.evid}</a></div></div>
      ${clue?`<p class="note">Clue: ${clue}.</p>`:''}${lab?`<p class="cap">Fresh model run on these waveforms: ${lab.n} stations, totals ${CL.map(c=>`${c} ${f2(lab.sums[c])}`).join(' · ')}, uncertainty ${f2(lab.u)}.</p>`:''}`;
    const tr=e.traces.filter(t=>t.env).sort((a,b)=>peakTime(a.env)-peakTime(b.env));
    const W=1000,rh=40,L=64,Rr=12,Tp=6,Bt=26,H=Tp+tr.length*rh+Bt,X=t=>L+(t-T0)/(T1-T0)*(W-L-Rr);
    const s=svg('s8wave',W,H,'Waveforms and probability ribbons for the selected event');
    ticks(T0,T1,10).forEach(t=>{el('line',{x1:X(t),x2:X(t),y1:Tp,y2:H-Bt,class:'gl'},s);txt(s,X(t),H-8,t+' s',{'text-anchor':'middle'})});
    tr.forEach((t,i)=>{const y=Tp+i*rh,top=as?staTop(as.per,t.sta):null;
      if(top)el('circle',{cx:10,cy:y+13,r:4.5,fill:`var(--${top})`},s);
      txt(s,L-8,y+17,t.sta,{'text-anchor':'end',style:'fill:var(--ink)'});
      el('path',{d:envPath(t.env,X,y+14,12),fill:'var(--trace)'},s);
      const P=t.probs;if(!P||!P.t)return;const yb=y+29,hb=8;
      P.t.forEach((tt,k)=>{if(tt+5<T0||tt-5>T1)return;let acc=0;const x0=X(Math.max(T0,tt-5)),x1=X(Math.min(T1,tt+5));
        CL4.forEach(c=>{const v=P[c][k];el('rect',{x:x0,width:Math.max(0,x1-x0),y:yb+acc*hb,height:v*hb,fill:`var(--${c})`},s);acc+=v})});
      const hit=el('rect',{x:L,y,width:W-L-Rr,height:rh,fill:'transparent'},s);
      hit.addEventListener('mousemove',ev=>{const r=s.getBoundingClientRect(),xx=(ev.clientX-r.left)/r.width*W,tt=T0+(xx-L)/(W-L-Rr)*(T1-T0);let k=0;P.t.forEach((q,j)=>{if(Math.abs(q-tt)<Math.abs(P.t[k]-tt))k=j});
        showTip(ev,`<b>${t.sta}</b> (${t.net} ${t.chn}) · window at ${P.t[k].toFixed(0)} s<br>`+CL4.map(c=>`${c} ${f2(P[c][k])}`).join(' · ')+(as&&as.per[t.sta]?`<br>event peaks: ${CL.filter(c=>as.per[t.sta][c]).map(c=>`${c} ${f2(as.per[t.sta][c])}`).join(', ')}`:''))});
      hit.addEventListener('mouseleave',hideTip)});
  }
  pick(cur);
  // ranked table
  const types=['all',...new Set(R.map(r=>r[2]+'->'+r[3]))];let ft='all';
  const mn=document.getElementById('s8min');
  function tab(){const box=document.getElementById('s8filter');box.innerHTML='';types.forEach(t=>{const b=document.createElement('button');b.textContent=t==='all'?'All types':t.replace('->',' → ');b.setAttribute('aria-pressed',t===ft);b.onclick=()=>{ft=t;tab()};box.appendChild(b)});
    const m=+mn.value/100;document.getElementById('s8minv').textContent=m.toFixed(2);
    const rows=R.filter(r=>(ft==='all'||r[2]+'->'+r[3]===ft)&&r[4]>=m);document.getElementById('s8count').textContent=`${rows.length} events`;
    document.querySelector('#s8tab tbody').innerHTML=rows.slice(0,600).map(r=>`<tr><td><span class="dot" style="background:var(--${r[2]})"></span>${r[2]} → <span class="dot" style="background:var(--${r[3]})"></span>${r[3]}</td><td class="num"><b>${f2(r[4])}</b></td><td class="mono"><a href="https://earthquake.usgs.gov/earthquakes/eventpage/${r[1]}" target="_blank" rel="noopener">${r[1]}</a></td><td class="mono" style="white-space:nowrap">${r[7]}</td><td class="num">${r[5]}</td><td class="num">${r[8]??'—'}</td><td class="num">${r[9]??'—'}</td><td class="num">${r[10]??'—'}</td><td class="mono" style="font-size:12px">${r[12]||''}</td><td style="font-size:12.5px;color:var(--good)">${r[11]}</td></tr>`).join('')+(rows.length>600?`<tr><td colspan="10" class="cap">Showing the top 600. The full list is in the CSV.</td></tr>`:'')}
  mn.oninput=tab;tab();
})();

// ---- 4b: start-keyed vs peak-keyed grouping on one real blast (data: ASSOC, from export_assoc_example.py) ----
(function(){
  const D=ASSOC, X0=-160, X1=260;
  const NARR={
    start:{t:'Old rule: grouped by start time',l:[
      'The earliest detection is a <b>eq</b> at RCM that starts 90 s before the origin. It is background, not the blast.',
      'It becomes the anchor, so the window covers start times from −110 s to +50 s.',
      'The <b>su</b> detections at PR02, PR04, PR05 and OBSR began before the blast, so they join too.',
      'At RCM the early eq (0.94) beats the blast’s px (0.70), because each station keeps only its strongest detection.',
      'su has the largest total, so the event is labelled su. Wrong.']},
    peak:{t:'New rule: grouped by peak time',l:[
      'Each detection is placed at its peak instead of its start.',
      'The blast’s detections peak together at 40–60 s. The earlier chatter peaks between −50 and +10 s and falls into a separate group.',
      'The window opens at the first peak (40 s) and covers 60 s, plus 20 s of slack on each side.',
      'RCM, PR05 and RCS now vote px, because their early eq and su detections are no longer in this group.',
      'px wins clearly. Right.']},
    snr:{t:'New rule + SNR weight',l:[
      'The group is the same as with the peak rule.',
      'Each vote is multiplied by a weight from the station’s SNR: 1 at SNR ≥ 10, 0 at SNR 1, log-scaled between.',
      'OBSR and PR02 (SNR about 3) vote su, and their votes shrink to under half.',
      'LON, FMW, PR05 and RCS have clean signals, so their px votes stay nearly whole.',
      'px wins by a wider margin, and that margin feeds the uncertainty score in stage 6.']}
  };
  const rec=Object.fromEntries(D.recs.map(r=>[r.sta,r]));
  // detection end = first sample after the peak where the class curve drops below 0.15
  const dets=D.dets.filter(d=>{
    const r=rec[d.sta]; if(!r) return false;
    const c=r[d.cls]; let i=r.t.findIndex(t=>t>=d.tp); if(i<0) return false;
    if(d.tp<X0){ if(c[0]<.15) return false; i=0 }
    let j=i; while(j<c.length-1&&c[j]>=.15) j++; d.te=r.t[j]; return true });
  const stas=[...new Set(dets.map(d=>d.sta))].sort(), lanes={};
  stas.forEach(s=>{const L=[];dets.filter(d=>d.sta===s).sort((a,b)=>a.ts-b.ts).forEach(d=>{
    let k=L.findIndex(e=>e+4<=Math.max(d.ts,X0)); if(k<0){k=L.length;L.push(0)} L[k]=d.te; d.lane=k}); lanes[s]=L.length});
  let mode='start';
  function draw(){
    const M=D.modes[mode], key=mode==='start'?'ts':'tp', showC=document.getElementById('s4bcurves').checked;
    const L=56,R=150,W=980,laneH=12,pad=11,top=30, rowH=s=>Math.max(lanes[s],1)*laneH+pad*2;
    const H=top+stas.reduce((a,s)=>a+rowH(s),0)+28;
    const x=t=>L+(Math.max(X0,Math.min(X1,t))-X0)/(X1-X0)*(W-L-R);
    const s=svg('s4bchart',W,H,'Detections per station for event 30148 with the grouping window');
    el('rect',{x:x(M.lo),y:top-6,width:x(M.hi)-x(M.lo),height:H-top-22,rx:4,fill:'var(--accentbg)',stroke:'var(--accent)','stroke-dasharray':'4 3'},s);
    txt(s,x(M.lo)+6,top-11,`window on ${mode==='start'?'start':'peak'} time: ${M.lo} to ${M.hi} s`,{style:'fill:var(--accent)'});
    for(let t=-150;t<=250;t+=50){ el('line',{x1:x(t),x2:x(t),y1:top-4,y2:H-24,class:'gl','stroke-width':t===0?2:1},s);
      txt(s,x(t),H-8,(t>0?'+':'')+t+' s',{'text-anchor':'middle'}) }
    txt(s,x(0)+4,H-28,'PNSN origin',{style:'font-size:10px;fill:var(--muted)'});
    txt(s,W-R+14,top-11,'station vote');
    let y=top;
    stas.forEach(st=>{
      const h=rowH(st), r=rec[st]; let vote=null;
      el('line',{x1:0,x2:W,y1:y+h,y2:y+h,class:'ax'},s);
      txt(s,2,y+h/2+4,st,{style:'fill:var(--ink);font-weight:500'});
      if(showC) CL.forEach(c=>el('polyline',{points:r.t.map((t,i)=>`${x(t)},${y+h-4-r[c][i]*(h-8)}`).join(' '),fill:'none',style:`stroke:var(--${c})`,'stroke-width':1.2,opacity:.5},s));
      dets.filter(d=>d.sta===st).forEach(d=>{
        const inG=M.incluster.includes(d.id), ch=d.id in M.chosen, yy=y+pad+d.lane*laneH;
        const g=el('g',{tabindex:0},s), x0=x(d.ts), x1=Math.max(x(d.te),x0+6);
        el('rect',{x:x0,y:yy+1,width:x1-x0,height:laneH-3,rx:4,style:`fill:var(--${inG?d.cls:'no'})`,opacity:ch?1:inG?.35:.5,stroke:ch?'var(--ink)':'none','stroke-width':ch?1.5:0},g);
        if(d.ts<X0) txt(g,x0+3,yy+laneH-3,'◀',{style:'font-size:9px;fill:var(--panel)'});
        const kx=x(d[key]), cy=yy+laneH/2-.5, big=ch||inG;
        if(mode==='start'){ if(d.ts>=X0) el('circle',{cx:kx,cy,r:big?5:3.5,fill:'var(--panel)',stroke:'var(--ink)','stroke-width':2},g) }
        else if(d.tp>=X0){ const k=big?6:4; el('path',{d:`M${kx} ${cy-k}L${kx+k} ${cy}L${kx} ${cy+k}L${kx-k} ${cy}Z`,fill:'var(--ink)',stroke:'var(--panel)','stroke-width':1.5},g) }
        if(ch) vote={d,w:M.chosen[d.id]};
        const state=ch?'<b>casts this station’s vote</b>':inG?'in the group, but a stronger detection at this station wins':'not in this group';
        const h2=`<b>${d.sta} · ${d.cls}</b><br>start ${d.ts} s · peak ${d.tp} s<br>peak prob ${f2(d.mx)} · SNR ${d.snr??'–'}<br>${state}`;
        hover(g,h2); g.addEventListener('focus',()=>{const b=g.getBoundingClientRect();showTip({clientX:b.right,clientY:b.top},h2)}); g.addEventListener('blur',hideTip);
      });
      const vx=W-R+14, vy=y+h/2+4;
      if(vote){ const v=vote.d, t=txt(s,vx,vy,'');
        el('tspan',{style:`fill:var(--${v.cls});font-weight:600`},t).textContent=v.cls+' ';
        el('tspan',{style:'fill:var(--ink)'},t).textContent=mode==='snr'?`${f2(v.mx)}×${f2(vote.w)}=${f2(v.mx*vote.w)}`:f2(v.mx);
      } else txt(s,vx,vy,'—');
      y+=h;
    });
    const N=NARR[mode]; document.getElementById('s4bnt').textContent=N.t;
    document.getElementById('s4bnl').innerHTML=N.l.map(v=>`<li>${v}</li>`).join('');
    const mx=Math.max(...D.modes.start.sums,...D.modes.peak.sums);
    document.getElementById('s4btally').innerHTML=CL.map((c,i)=>`<div style="display:grid;grid-template-columns:30px 1fr 44px;gap:8px;align-items:center" class="mono"><span>${c}</span><div style="height:14px;background:var(--grid);border-radius:4px;overflow:hidden"><div style="height:100%;width:${M.sums[i]/mx*100}%;background:var(--${c});border-radius:0 4px 4px 0;transition:width .35s"></div></div><span style="text-align:right">${f2(M.sums[i])}</span></div>`).join('');
    const ok=M.label==='px';
    document.getElementById('s4bverdict').innerHTML=`Classifier <span class="pill ${M.label}">${M.label}</span> · PNSN <span class="pill px">px</span> · <b style="color:var(${ok?'--good':'--warn'})">${ok?'✓ match':'✗ mismatch'}</b>`;
  }
  document.querySelectorAll('#s4b [data-mode]').forEach(b=>b.addEventListener('click',()=>{
    mode=b.dataset.mode; document.querySelectorAll('#s4b [data-mode]').forEach(o=>o.setAttribute('aria-pressed',o===b)); draw()}));
  document.getElementById('s4bcurves').addEventListener('change',draw);
  draw();
})();

// ---------- 4d: GPU re-run of detection (data/label_rules/export_gpu_rerun.py)
(function(){
  const fmt=n=>n.toLocaleString('en-US'), hm=s=>{s=Math.round(s);return String(Math.floor(s/3600)).padStart(2,'0')+':'+String(Math.floor(s%3600/60)).padStart(2,'0')};
  const hms=s=>hm(s)+':'+String(Math.round(s)%60).padStart(2,'0');
  // progress
  const R=GPU.run, fr=R.done/R.total, etaH=(R.total-R.done)*R.rate/3600;
  document.getElementById('s4dsnap').textContent='as of '+R.snapshot;
  const bar=document.getElementById('s4dbar'); bar.firstElementChild.style.width=Math.max(fr*100,.6)+'%';
  bar.setAttribute('aria-valuenow',(fr*100).toFixed(1)); bar.setAttribute('aria-valuemin',0); bar.setAttribute('aria-valuemax',100);
  const ld=R.last_day, done=R.done>=R.total, nf=Object.values(R.failed||{}).reduce((a,b)=>a+b,0);
  document.getElementById('s4dstats').innerHTML=(done?[
    [fmt(R.ok),'station-days with data'],
    [fmt(R.detections),'detections'],
    [fmt(nf),'station-days without usable data'],
    [R.rate.toFixed(2)+' s','per station-day, wall clock'],
    ['2010-01-01 – '+ld.slice(0,4)+'-'+ld.slice(4,6)+'-'+ld.slice(6),'covered (started '+R.started+')']
  ]:[
    [fmt(R.done)+' / '+fmt(R.total),'station-days done ('+(fr*100).toFixed(1)+'%)'],
    [fmt(R.detections),'detections so far'],
    [R.rate.toFixed(2)+' s','per station-day'],
    ['~'+Math.round(etaH)+' h','left at this pace'],
    [ld.slice(0,4)+'-'+ld.slice(4,6)+'-'+ld.slice(6),'reached so far (started '+R.started+')']
  ]).map(([v,k])=>`<div><span class="bigstat" style="font-size:24px">${v}</span><span class="k">${k}</span></div>`).join('');
  if(done){document.getElementById('s4dsnap').textContent='finished '+R.snapshot;
    const F=R.failed||{};
    document.getElementById('s4druncap').innerHTML=`All ${fmt(R.total)} station-days are done. ${fmt(F.fetch_error||0)} could not be read from the archive and ${fmt(F.insufficient||0)} had too little data, so they have no detections. Output is in <code>data/detection_gpu/&lt;year&gt;/</code>, one file per station-day, plus the 10 s probability curves.`}

  // check 1: curves
  const C=GPU.curves; let cls='su';
  document.getElementById('s4dcurvecap').innerHTML=`${C.sta}, ${C.day}, the busiest 3 hours of the day. The two lines lie on top of each other. Over the whole day and all four classes the largest gap is <b class="mono">${C.maxdiff.toExponential(1)}</b>, far below anything that could change a detection. The table times one station-day of model work only; reading the data adds about 0.5 to 9 s.`;
  function drawCurve(){
    chips('s4dcls',CL,cls,v=>{cls=v;drawCurve()});
    const W=760,H=210,L=40,Rr=12,T=10,B=26, n=C.cpu[cls].length;
    const s=svg('s4dcurve',W,H,`QuakeXNet ${cls} probability, CPU and GPU, ${C.sta}`);
    const X=i=>L+i/(n-1)*(W-L-Rr), Y=p=>T+(1-p)*(H-T-B);
    [0,.5,1].forEach(p=>{el('line',{x1:L,x2:W-Rr,y1:Y(p),y2:Y(p),class:'gl'},s);txt(s,L-6,Y(p)+4,p,{'text-anchor':'end'})});
    for(let h=Math.ceil(C.t0_s/3600);h*3600<=C.t0_s+(n-1)*C.dt;h++){const i=(h*3600-C.t0_s)/C.dt;txt(s,X(i),H-8,hm(h*3600)+' UTC',{'text-anchor':'middle'})}
    const path=a=>'M'+a.map((p,i)=>X(i).toFixed(1)+','+Y(p).toFixed(1)).join('L');
    el('path',{d:path(C.cpu[cls]),fill:'none',stroke:'var(--ink2)','stroke-opacity':.35,'stroke-width':7,'stroke-linejoin':'round'},s);
    el('path',{d:path(C.gpu[cls]),fill:'none',stroke:'var(--ink)','stroke-width':1.5,'stroke-linejoin':'round'},s);
    const cur=el('line',{y1:T,y2:H-B,stroke:'var(--muted)','stroke-dasharray':'3 3',visibility:'hidden'},s);
    const hit=el('rect',{x:L,y:T,width:W-L-Rr,height:H-T-B,fill:'transparent'},s);
    hit.addEventListener('mousemove',e=>{const b=s.getBoundingClientRect(),x=(e.clientX-b.left)/b.width*W,i=Math.max(0,Math.min(n-1,Math.round((x-L)/(W-L-Rr)*(n-1))));
      cur.setAttribute('x1',X(i));cur.setAttribute('x2',X(i));cur.setAttribute('visibility','visible');
      showTip(e,`<b>${hms(C.t0_s+i*C.dt)} UTC · ${cls}</b><br>CPU ${C.cpu[cls][i].toFixed(4)}<br>GPU ${C.gpu[cls][i].toFixed(4)}`)});
    hit.addEventListener('mouseleave',()=>{cur.setAttribute('visibility','hidden');hideTip()});
  }
  drawCurve();

  // match table
  const M=GPU.match, m1=M['2026-04-07'], m2=M['2026-04-19'];
  document.getElementById('s4dm1').textContent=(m1.n_match/m1.n_old*100).toFixed(0)+'% of '+fmt(m1.n_old);
  document.getElementById('s4dm2').textContent=(m2.n_match/m2.n_old*100).toFixed(1)+'% of '+fmt(m2.n_old);
  const all=Object.values(M).reduce((a,v)=>[a[0]+v.n_match,a[1]+v.n_new],[0,0]);
  document.getElementById('s4dall').textContent=(all[0]/all[1]*100).toFixed(0)+'%';

  // check 2: strips
  const ST=GPU.strips, DEF={'CC.OBSR':0,'UW.RER':6.5}; let sta=ST[0].sta, w0=0;
  const winIn=document.getElementById('s4dwin');
  const key=r=>r[0]+'|'+r[1]+'|'+r[2];
  function drawStrip(){
    chips('s4dsta',ST.map(d=>d.sta),sta,v=>{sta=v;w0=DEF[v];winIn.value=w0;drawStrip()});
    const D=ST.find(d=>d.sta===sta), so=new Set(D.old.map(key)), sn=new Set(D.new.map(key));
    document.getElementById('s4dwinv').textContent=hm(w0*3600)+'–'+hm((w0+2)*3600)+' UTC';
    const W=760,L=92,Rr=12,ovH=14,laneH=26,gap=8,T=4, H=T+2*(ovH+4)+18+2*(laneH+gap)+24;
    const s=svg('s4dstrip',W,H,`Old-log and GPU detections at ${D.sta} on 1 July 2019`);
    // 24 h overview
    const Xo=t=>L+t/86400*(W-L-Rr);
    [['old log',D.old],['GPU',D.new]].forEach(([lab,rows],j)=>{const y=T+j*(ovH+4);
      txt(s,L-8,y+ovH-3,lab,{'text-anchor':'end'});
      el('rect',{x:L,y,width:W-L-Rr,height:ovH,fill:'var(--grid)'},s);
      rows.forEach(r=>el('rect',{x:Xo(r[1]),y,width:Math.max(Xo(r[2])-Xo(r[1]),1),height:ovH,fill:`var(--${r[0]})`},s))});
    const yo=T+2*(ovH+4);
    [0,6,12,18,24].forEach(h=>txt(s,Xo(h*3600),yo+11,h===24?'24 h':h,{'text-anchor':'middle'}));
    el('rect',{x:Xo(w0*3600),y:T-2,width:Xo((w0+2)*3600)-Xo(w0*3600),height:2*(ovH+4),fill:'none',stroke:'var(--ink)','stroke-width':1.5,rx:2},s);
    // zoom
    const a=w0*3600,b=a+7200, X=t=>L+(t-a)/7200*(W-L-Rr), y0=yo+18;
    for(let t=a;t<=b;t+=1200){el('line',{x1:X(t),x2:X(t),y1:y0,y2:y0+2*(laneH+gap),class:'gl'},s);txt(s,X(t),y0+2*(laneH+gap)+14,hm(t),{'text-anchor':'middle'})}
    [['old log',D.old,sn],['GPU re-run',D.new,so]].forEach(([lab,rows,other],j)=>{const y=y0+j*(laneH+gap);
      txt(s,L-8,y+laneH/2+4,lab,{'text-anchor':'end',style:'fill:var(--ink)'});
      rows.filter(r=>r[2]>=a&&r[1]<=b).forEach(r=>{const same=other.has(key(r)), x0=Math.max(X(r[1]),L), x1=Math.min(Math.max(X(r[2]),x0+3),W-Rr);
        const g=el('g',{tabindex:0},s);
        el('rect',{x:x0,y:y+2,width:x1-x0,height:laneH-4,rx:3,fill:`var(--${r[0]})`,stroke:same?'var(--ink)':'var(--panel)','stroke-width':same?1.5:1},g);
        const h=`<b>${lab} · ${r[0]}</b><br>${hms(r[1])}–${hms(r[2])} UTC<br>peak prob ${r[3].toFixed(2)}<br>${same?'identical in the other row':'no identical detection in the other row'}`;
        hover(g,h); g.addEventListener('focus',()=>{const bb=g.getBoundingClientRect();showTip({clientX:bb.right,clientY:bb.top},h)}); g.addEventListener('blur',hideTip)})});
    const lastOld=Math.max(...D.old.map(r=>r[2]));
    document.getElementById('s4dstripcap').innerHTML = D.sta==='CC.OBSR'
      ? `Old log written ${D.old_date}, by the code from before 8 April. Both runs find the same events, but the start and end times often sit 10 to 30 s apart and the probabilities differ a little. Only <b>${D.exact} of ${D.old.length}</b> old detections are identical. Hover a box for its times.`
      : `Old log written ${D.old_date}, by the code with the first-segment bug. The station's data has a gap, so the old log <b>stops at ${hm(lastOld)} UTC</b> and the rest of the day was never looked at. Everything it did find is identical (<b>${D.exact} of ${D.old.length}</b>); the GPU run adds <b>${D.new.length-D.exact}</b> detections from the part that was skipped. Move the window past ${hm(lastOld)} to see it.`;
  }
  winIn.addEventListener('input',()=>{w0=+winIn.value;drawStrip()});
  drawStrip();

  // years
  (function(){
    const Y=Object.entries(GPU.years), W=760,H=240,L=52,Rr=10,T=12,B=28, mx=Math.max(...Y.map(([,v])=>v[0]+v[1]+v[2]));
    const s=svg('s4dyears',W,H,'Production log files per year, by the code version that wrote them');
    const top=ticks(0,mx,4).at(-1)<mx?mx:ticks(0,mx,4).at(-1), Yp=v=>T+(1-v/top)*(H-T-B), bw=(W-L-Rr)/Y.length;
    ticks(0,top,4).forEach(v=>{el('line',{x1:L,x2:W-Rr,y1:Yp(v),y2:Yp(v),class:'gl'},s);txt(s,L-6,Yp(v)+4,v>=1000?v/1000+'k':v,{'text-anchor':'end'})});
    const V=['v1','v2','v3'], NM=['before 8 Apr','8–23 Apr (first-segment bug)','current code'];
    Y.forEach(([yr,v],i)=>{const x=L+i*bw+bw*.18,w=bw*.64; let acc=0; const g=el('g',{tabindex:0},s);
      v.forEach((c,k)=>{if(!c)return; const y1=Yp(acc),y2=Yp(acc+c); el('rect',{x,y:y2,width:w,height:Math.max(y1-y2-2,1),fill:`var(--${V[k]})`,rx:k===2||!v.slice(k+1).some(Boolean)?3:0},g); acc+=c});
      txt(s,x+w/2,H-10,"'"+yr.slice(2),{'text-anchor':'middle'});
      const tot=v[0]+v[1]+v[2], h=`<b>${yr}</b> · ${fmt(tot)} station-day files<br>`+v.map((c,k)=>`${NM[k]}: ${fmt(c)} (${(c/tot*100).toFixed(0)}%)`).join('<br>');
      el('rect',{x:L+i*bw,y:T,width:bw,height:H-T-B,fill:'transparent'},g);
      hover(g,h); g.addEventListener('focus',()=>{const bb=g.getBoundingClientRect();showTip({clientX:bb.right,clientY:bb.top},h)}); g.addEventListener('blur',hideTip)});
    const S=Y.reduce((a,[,v])=>a.map((x,k)=>x+v[k]),[0,0,0]), tot=S[0]+S[1]+S[2];
    document.getElementById('s4dyearcap').innerHTML=`Files in <code>logs/mt_rainier_detections</code>, grouped by the date each file was last written. Of ${fmt(tot)} station-day files, <b>${fmt(S[0])}</b> (${(S[0]/tot*100).toFixed(0)}%) come from the code before 8 April and <b>${fmt(S[1])}</b> (${(S[1]/tot*100).toFixed(0)}%) from the code with the first-segment bug. That bug only matters on days with a data gap. Only ${fmt(S[2])} files (${(S[2]/tot*100).toFixed(0)}%) were written by today's code. The GPU re-run replaces all of them with one consistent version.`;
  })();
})();

// ---------- 9: the new catalog (data/label_rules/export_catalog_v2.py)
(function(){
  const fmt=n=>n.toLocaleString('en-US'), V=CAT.val, G=CAT.ghost;
  const tot=CL.map((c,k)=>Object.values(CAT.years).reduce((a,v)=>a+v[k],0));
  document.getElementById('s9built').textContent='built '+CAT.built;
  document.getElementById('s9stats').innerHTML=[
    [fmt(CAT.n),'events, 2010 to 1 Jan 2026'],
    ...CL.map((c,k)=>[fmt(tot[k]),`<span class="dot" style="background:var(--${c})"></span>${NAME[c]}s (${c}, ${pc(tot[k]/CAT.n)})`]),
    [fmt(CAT.n_merged),`events that absorbed at least one ghost group (${fmt(CAT.n_merges)} joins)`]
  ].map(([v,k])=>`<div><span class="bigstat" style="font-size:24px">${v}</span><span class="k">${k}</span></div>`).join('');

  // events per year, stacked by label, with station-days as a line
  (function(){
    const Y=Object.entries(CAT.years).filter(([y])=>+y<=2025), W=760,H=260,L=52,Rr=52,T=12,B=28;
    const mx=Math.max(...Y.map(([,v])=>v[0]+v[1]+v[2])), sd=Y.map(([y])=>CAT.sta_days[y]||0), mxs=Math.max(...sd);
    const tk=ticks(0,mx,4), top=tk.at(-1)<mx?mx:tk.at(-1), Yp=v=>T+(1-v/top)*(H-T-B), bw=(W-L-Rr)/Y.length;
    const tks=ticks(0,mxs,4), tops=tks.at(-1)<mxs?mxs:tks.at(-1), Ys=v=>T+(1-v/tops)*(H-T-B);
    const s=svg('s9years',W,H,'Catalog events per year by label, and station-days with data');
    ticks(0,top,4).forEach(v=>{el('line',{x1:L,x2:W-Rr,y1:Yp(v),y2:Yp(v),class:'gl'},s);txt(s,L-6,Yp(v)+4,v>=1000?v/1000+'k':v,{'text-anchor':'end'})});
    ticks(0,tops,4).forEach(v=>txt(s,W-Rr+6,Ys(v)+4,v>=1000?v/1000+'k':v));
    Y.forEach(([yr,v],i)=>{const x=L+i*bw+bw*.18,w=bw*.64; let acc=0; const g=el('g',{tabindex:0},s);
      v.forEach((c,k)=>{const y1=Yp(acc),y2=Yp(acc+c); el('rect',{x,y:y2,width:w,height:Math.max(y1-y2-2,1),fill:`var(--${CL[k]})`,rx:k===2?3:0},g); acc+=c});
      txt(s,x+w/2,H-10,"'"+yr.slice(2),{'text-anchor':'middle'});
      const t=v[0]+v[1]+v[2], h=`<b>${yr}</b> · ${fmt(t)} events · ${fmt(sd[i])} station-days<br>`+CL.map((c,k)=>`${c}: ${fmt(v[k])} (${pc(v[k]/t)})`).join('<br>');
      el('rect',{x:L+i*bw,y:T,width:bw,height:H-T-B,fill:'transparent'},g);
      hover(g,h); g.addEventListener('focus',()=>{const bb=g.getBoundingClientRect();showTip({clientX:bb.right,clientY:bb.top},h)}); g.addEventListener('blur',hideTip)});
    el('path',{d:'M'+sd.map((v,i)=>(L+(i+.5)*bw).toFixed(1)+','+Ys(v).toFixed(1)).join('L'),fill:'none',stroke:'var(--ink)','stroke-width':2,'pointer-events':'none'},s);
    sd.forEach((v,i)=>el('circle',{cx:L+(i+.5)*bw,cy:Ys(v),r:3,fill:'var(--ink)','pointer-events':'none'},s));
    const ev=y=>CAT.years[y].reduce((a,b)=>a+b,0);
    document.getElementById('s9yearcap').innerHTML=`Events per year follow the number of stations running: from about ${fmt(CAT.sta_days['2012'])} station-days a year before 2018 to ${fmt(CAT.sta_days['2025'])} in 2025, while events went from ${fmt(ev('2012'))} to ${fmt(ev('2025'))}. More stations means more small events reach the 3-station minimum, so the counts are not a measure of activity. The run ends on 1 Jan 2026 (${fmt(ev('2026'))} events, not shown).`;
  })();

  // validation
  const rows=[['phase2_test','Phase 2 test set, 2018–22'],['usable_2018_25','All usable, 2018–25'],['usable_2010_17','All usable, 2010–17']];
  document.getElementById('s9val').innerHTML=rows.map(([k,n])=>{const r=V[k];return `<tr><td>${n}</td><td class="num">${fmt(r.n)}</td><td class="num"><b>${f2(r.f1)}</b></td>${CL.map(c=>`<td class="num">${pc(r.recall[c])}</td>`).join('')}<td class="num">${pc(r.none)}</td></tr>`}).join('');

  // merge check
  const ci=k=>V[k].dF1_vs_base_ci.map(v=>(v>=0?'+':'')+v.toFixed(4)).join(' to ');
  document.getElementById('s9merge').innerHTML=[
    ['Events',`${fmt(CAT.n_base)} → ${fmt(CAT.n)}`],
    ['F1 gain, usable 2018–25',ci('usable_2018_25')],
    ['F1 gain, Phase 2 test',ci('phase2_test')],
    ['Extra events near a PNSN event',`${G.near_base.toFixed(3)} → ${G.near.toFixed(3)}`],
    ['Same, in a control window',`${G.ctrl_base.toFixed(3)} → ${G.ctrl.toFixed(3)}`],
    ['Real events wrongly joined',`${G.collapsed} of ${G.pairs} close pairs`]
  ].map(([k,v])=>`<dt>${k}</dt><dd>${v}</dd>`).join('');
  document.getElementById('s9mergecap').innerHTML=`F1 gains are 95% bootstrap intervals against the same catalog without the join. On all usable 2018–25 events the gain is small and above zero; on the smaller Phase 2 test set the interval includes zero. Near ${fmt(G.n_pnsn)} PNSN events (−100 to +200 s), the extra events per PNSN event fall by ${pc((G.near_base-G.near)/G.near_base)}, against ${pc((G.ctrl_base-G.ctrl)/G.ctrl_base)} in a quiet window before them (−340 to −140 s, scaled to the same length). Of ${G.pairs} pairs of real PNSN events less than 150 s apart, the join merged ${G.collapsed} into one event.`;

  // confusion 2018-25 (outer key = catalog label, inner = PNSN class)
  const C=V.confusion_usable_2018_25, cols=['eq','px','su','none'];
  document.getElementById('s9conf').innerHTML=CL.map(p=>{const n=cols.reduce((a,c)=>a+((C[c]||{})[p]||0),0);
    return `<tr><td><span class="pill ${p}">${p}</span></td>${cols.map(c=>{const v=(C[c]||{})[p]||0;return `<td class="num"${c===p?' style="font-weight:700"':''}>${fmt(v)} <span class="cap">${pc(v/n)}</span></td>`}).join('')}</tr>`}).join('');
  const pxsu=(C.su||{}).px||0, pxn=cols.reduce((a,c)=>a+((C[c]||{}).px||0),0), eqmiss=(C.none||{}).eq||0, eqn=cols.reduce((a,c)=>a+((C[c]||{}).eq||0),0);
  document.getElementById('s9confcap').innerHTML=`Rows are the PNSN class and columns the catalog label. The biggest errors are earthquakes that the catalog misses (${fmt(eqmiss)}, ${pc(eqmiss/eqn)}) or calls su, and blasts called su (${fmt(pxsu)} of ${fmt(pxn)}, ${pc(pxsu/pxn)}), the same blast-to-surface confusion as in <a href="#s4c">4c</a>.`;

  // calibration
  const K=V.calibration;
  document.getElementById('s9cal').innerHTML=`P(correct) = logistic(<b>${K.a.toFixed(3)}</b> + <b>${K.b.toFixed(3)}</b> · score)`;
  document.getElementById('s9calcap').innerHTML=`Score = (top total − runner-up total) / √stations, as in <a href="#s6">6</a>, refitted on matched 2010–17 events of this catalog. On 2018+ events the expected calibration error is <b>${f2(K.test_ece)}</b>: when the model says 80% sure, it is right about 80% of the time. The 2010–17 rows in the table are weaker. Fewer stations were running then, so more events miss the 3-station minimum, and even detected events get the right label less often (F1 on detected events only: ${f2(V.usable_2010_17.f1_detected)} against ${f2(V.usable_2018_25.f1_detected)} for 2018–25).`;
})();

// ---------- 10: onset-position shift test (data/label_rules/export_shift_test.py)
(function(){
  const S=SHIFT, Tr=S.training, O=S.offsets, NM=['eq','px','su','no'], col=n=>n==='no'?'var(--muted)':`var(--${n})`;
  const share=(k,i,n)=>S.table[k][i][n], bl=b=>b[0]<0?`${-b[0]} to ${-b[1]} s after (coda only)`:`${b[1]}–${b[0]} s`;
  const tr=S.bins.findIndex(b=>b[0]===40), co=S.bins.findIndex(b=>b[0]===-1);
  document.getElementById('s10built').textContent='built '+S.built;
  document.getElementById('s10stats').innerHTML=[
    [`${Tr.onset_lo}–${Tr.onset_hi} s`,'where the onset always sat in a 100 s training window'],
    [pc(share('su',co,'su')),'of surface-event windows still called su with coda only: su was trained on long, decaying signals'],
    [pc(share('px',tr,'px')),'of blast windows called px when the onset is where training put it'],
    [pc(share('px',co,'su')),'of blast windows called su when the window holds only the coda']
  ].map(([v,k])=>`<div><span class="bigstat" style="font-size:24px">${v}</span><span class="k">${k}</span></div>`).join('');

  // three panels: mean softmax vs onset position (x axis runs from late onset to coda only)
  const W=780,H=250,pw=228,gap=24,L=34,T=22,B=40, s=svg('s10curves',W,H,'Mean class probability against onset position, for true blasts, earthquakes and surface events');
  ['px','eq','su'].forEach((k,pi)=>{
    const x0=L+pi*(pw+gap), X=v=>x0+(O[0]-v)/(O[0]-O.at(-1))*pw, Y=v=>T+(1-v)*(H-T-B);
    el('rect',{x:X(Tr.onset_hi),y:T,width:X(Tr.onset_lo)-X(Tr.onset_hi),height:H-T-B,fill:'var(--grid)'},s);
    [0,.5,1].forEach(v=>{el('line',{x1:x0,x2:x0+pw,y1:Y(v),y2:Y(v),class:'gl'},s); if(pi===0)txt(s,x0-6,Y(v)+4,v,{'text-anchor':'end'})});
    [100,50,0,-50].forEach(v=>txt(s,X(v),H-B+16,v,{'text-anchor':'middle'}));
    el('line',{x1:X(0),x2:X(0),y1:T,y2:H-B,stroke:'var(--muted)','stroke-dasharray':'3 3'},s);
    NM.forEach(n=>el('path',{d:'M'+S.curves[k][n].map((v,i)=>X(O[i]).toFixed(1)+','+Y(v).toFixed(1)).join('L'),fill:'none',stroke:col(n),'stroke-width':n===k?2.6:1.6},s));
    txt(s,x0,T-8,`true ${k} · n=${S.n[k]}`+'',{style:'font-weight:600'});
    const hit=el('rect',{x:x0,y:T,width:pw,height:H-T-B,fill:'transparent'},s);
    hit.addEventListener('mousemove',e=>{const bb=s.getBoundingClientRect(),sx=(e.clientX-bb.left)/bb.width*W,
      i=Math.max(0,Math.min(O.length-1,Math.round((sx-x0)/pw*(O.length-1))));
      showTip(e,`<b>true ${k}</b>, onset ${O[i]>=0?O[i]+' s into':(-O[i])+' s before'} the window<br>`+NM.map(n=>`${n}: ${f2(S.curves[k][n][i])}`).join('<br>'))});
    hit.addEventListener('mouseleave',hideTip);
  });
  txt(s,W/2,H-6,'onset position inside the 100 s window (s) · below 0 the window starts after the onset',{'text-anchor':'middle',style:'fill:var(--muted)'});
  const eqco=share('eq',co,'no');
  document.getElementById('s10cap').innerHTML=`Each line is the mean probability over all traces of that class (deployed v3 model, window slid in 1 s steps). Blasts are called px only inside the shaded range. Move the onset later or cut it out and su takes over: with coda alone, su wins ${pc(share('px',co,'su'))} of blast windows and px only ${pc(share('px',co,'px'))}. Earthquakes treated the same way mostly fall to noise (${pc(eqco)}), so this is not general drift. Surface events stay su almost everywhere, including coda only.`;

  // table with a class picker
  let cur='px';
  function draw(){
    chips('s10pick',['px','eq','su'],cur,v=>{cur=v;draw()});
    document.getElementById('s10tab').innerHTML=S.bins.map((b,i)=>{const r=S.table[cur][i], top=NM.reduce((a,n)=>r[n]>r[a]?n:a,'eq');
      return `<tr${i===tr?' style="background:var(--grid)"':''}><td>${bl(b)}${i===tr?' <span class="pill n">training</span>':''}</td>${NM.map(n=>`<td class="num"${n===top?' style="font-weight:700"':''}>${pc(r[n])}</td>`).join('')}</tr>`}).join('');
  }
  draw();
})();
