import html
P = "dashboard/association/report_template.html"
T = open(P).read()
EX, PX, LB, MR = "explainer_en.html", "../px_review/index.html", "../labelling/index.html", "../model_report_card/index_en.html"
NAME = {EX: "Association explainer, 25–27 Oct", PX: "Summit px review, 3 Oct", LB: "Labelling walkthrough, 3–27 Oct", MR: "Model report card, 1 Nov"}
tl = lambda a, b: f"#story ol.tl>li:nth-child(n+{a}):nth-child(-n+{b})"
B = {
 "labels": [
  (EX, tl(1, 4), "How the puzzle started: summit px, their waveforms, the tie bug, and the voting rules (timeline steps 1–4)"),
  (PX, "body>section:nth-of-type(-n+5)", "Evidence that summit px are small surface events: groups A–E, event size, waveform shape, timing"),
  (PX, "#rules,#general,#unanimous,#uncertainty,#review,body>section:nth-last-of-type(-n+3)", "Experiments: other labelling rules, a location-free label, an uncertainty score, the confident-but-wrong list"),
  (LB, "#s5,#s6,#s7", "Turning station opinions into one label: class totals, the uncertainty score, and how ties are broken"),
 ],
 "assoc": [
  (LB, "#s1,#s2,#s3,#s4,#s4b,#s4c", "From continuous data to events: sliding window, detections, grouping by start time vs peak time, SNR without the origin"),
  (EX, tl(5, 7), "Phases 1–3 of the association work (timeline steps 5–7)"),
  (EX, "#a,#sim,#recipe", "One detection, the 13-station simulator, and the full peak-key W60 recipe"),
  (EX, "#why,#totals,#snrsec,#res", "What changed between the three methods, class totals, SNR weighting, and the result on 1,659 test events"),
 ],
 "gpu": [
  (LB, "#s4d", "GPU re-run: status, GPU vs CPU check, and why the new detections differ from the old logs"),
  (EX, tl(8, 8), "Timeline step 8: GPU re-run"),
 ],
 "v2": [
  (EX, tl(9, 10), "Ghost groups and the merge fixes (timeline steps 9–10)"),
  (EX, "#ghost,#fix1,#next", "Group A: real event or a ghost of the blast? Fix 1 (station overlap) and Fix 2 (overlap + energy)"),
  (LB, "#s8,#s9", "Using the classifier to find mislabelled events, and catalog v2 (2010–2025)"),
 ],
 "why": [
  (LB, "#s10", "Why blasts turn into surface events: where the onset sits in the window (shift test)"),
 ],
 "event": [
  (MR, "#kya-hai,#imtihaan", "What the new model does, and the two tests whose labels do not come from the pickers"),
  (MR, "#layers,#confusion", "Where the gain comes from, and the confusion tables (Test A)"),
 ],
 "checks": [
  (MR, "#bharosa,#px-fate,#strength-weakness", "Why we trust it, what it says about real blasts, strengths and weaknesses"),
 ],
}
def block(src, keep, title):
    return (f'<details class="orig" open><summary><span class="eyebrow">Original figure · {html.escape(NAME[src])}</span>'
            f'<span class="t">{html.escape(title)}</span></summary>'
            f'<div class="frame" data-src="{src}" data-keep="{html.escape(keep)}"></div>'
            f'<a class="full" href="{src}" target="_blank" rel="noopener">Open the full page ↗</a></details>\n')
for ch, items in B.items():
    i = T.index(f'<section class="chapter" id="{ch}"')
    j = T.index("</section>", i)
    T = T[:j] + '<div class="origs">\n' + "".join(block(*x) for x in items) + "</div>\n" + T[j:]
CSS = """/* original figures: the earlier dashboards, embedded section by section (same-origin iframes, trimmed to the kept parts) */
.origs{grid-column:1/-1;display:grid;gap:14px}
.orig{background:var(--panel);border:1px solid var(--line);border-radius:10px;min-width:0}
.orig summary{cursor:pointer;display:grid;gap:2px;padding:12px 18px;list-style:none;position:relative;padding-right:44px}
.orig summary::-webkit-details-marker{display:none}
.orig summary::after{content:"▾";position:absolute;right:18px;top:14px;color:var(--muted);transition:transform .15s}
.orig:not([open]) summary::after{transform:rotate(-90deg)}
.orig summary .t{font-weight:600;color:var(--ink)}
.orig .frame{border-top:1px solid var(--line)}
.orig iframe{display:block;width:100%;height:600px;border:0;border-radius:0 0 10px 10px;background:transparent}
.orig .full{display:inline-block;margin:8px 18px 12px;font-size:13px}
"""
T = T.replace("</style>", CSS + "</style>", 1)
JS = r"""<script>
// Embed the earlier dashboards: load each page in an iframe, hide everything except the kept sections, size the frame to them.
(function(){
  function isolate(doc, keep){
    const need=new Set();
    keep.forEach(el=>{for(let e=el;e&&e!==doc.documentElement;e=e.parentElement)need.add(e)});
    need.forEach(e=>{const p=e.parentElement; if(!p||keep.some(k=>k!==e&&k.contains(e)))return;
      for(const c of p.children) if(!need.has(c)&&!/^(SCRIPT|STYLE|LINK|META)$/.test(c.tagName)) c.style.setProperty("display","none","important")});
    doc.documentElement.style.overflow="hidden";
    doc.body.style.setProperty("padding-top","16px","important"); doc.body.style.setProperty("margin-top","0","important");
    doc.body.style.setProperty("min-height","0","important"); doc.documentElement.style.setProperty("min-height","0","important");
  }
  function mount(box){
    if(box.dataset.on)return; box.dataset.on=1;
    const f=document.createElement("iframe"); f.loading="lazy"; f.title=box.closest(".orig").querySelector(".t").textContent;
    f.addEventListener("load",()=>{
      let doc; try{doc=f.contentDocument; doc.body;}catch(e){doc=null}
      if(!doc){f.style.height="80vh";return}            // not same-origin: leave the whole page, scrollable
      const sels=box.dataset.keep.split(",").map(s=>s.trim());
      const keep=sels.flatMap(s=>[...doc.querySelectorAll(s)]);
      if(!keep.length){f.style.height="80vh";return}
      const th=document.documentElement.dataset.theme; if(th)doc.documentElement.dataset.theme=th;
      isolate(doc,keep);
      const fit=()=>{const w=f.contentWindow; const b=Math.max(...keep.map(k=>k.getBoundingClientRect().bottom+w.scrollY));
        const h=Math.ceil(b+24)+"px"; if(f.style.height!==h)f.style.height=h};
      fit(); new f.contentWindow.ResizeObserver(fit).observe(doc.body); keep.forEach(k=>new f.contentWindow.ResizeObserver(fit).observe(k));
      // keep in-page links (e.g. "simulator ↓") from scrolling the frame
      doc.addEventListener("click",ev=>{const a=ev.target.closest&&ev.target.closest('a[href^="#"]'); if(a)ev.preventDefault()},true);
    });
    f.src=box.dataset.src; box.appendChild(f);
  }
  document.querySelectorAll(".orig").forEach(d=>{const box=d.querySelector(".frame"); if(d.open)mount(box); d.addEventListener("toggle",()=>{if(d.open)mount(box)})});
})();
</script>
"""
T = T.rstrip() + "\n" + JS
# old pointer to the Hinglish explainer
T = T.replace('The step-by-step association explainer with the interactive blast example is kept at <a href="explainer.html">explainer.html</a> (Hinglish).',
              'The full association explainer with the interactive blast example is at <a href="explainer_en.html">explainer_en.html</a> (Hinglish original: <a href="explainer.html">explainer.html</a>).')
open(P, "w").write(T); print("ok", len(T))
