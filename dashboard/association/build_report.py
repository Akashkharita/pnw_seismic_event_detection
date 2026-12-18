# Assemble the progress report (2 Oct - now) into dashboard/association/index.html: report_template.html + numbers
# from the report-card tables (src/retrain/dash_data.py) + a live snapshot of the relabel run in /data/wsd01/ak287/relabel.
# The older association explainer is built separately by build.py into explainer.html. Run from the repo root
# with the surface env:  ~/miniconda3/envs/surface/bin/python dashboard/association/build_report.py
import os, re, json, glob, base64, datetime
import pandas as pd

RC = "dashboard/model_report_card/data"
RELABEL = "/data/wsd01/ak287/relabel"

lad = pd.read_csv(f"{RC}/ladder.csv")
lad = lad[lad.model.isin(["v3", "v13"]) & (lad.step <= 3)]
# the tables now use English labels (old/new, All/Weak/Mid/Strong); the Hindi names are still accepted for older copies
conf = pd.read_csv(f"{RC}/confusion.csv").replace({"Purana": "old", "Naya": "new"})
pxf = pd.read_csv(f"{RC}/px_fate.csv").replace({"Purana": "old", "Naya": "new", "Kul": "All", "Kamzor": "Weak (n10 ≤ 3)",
                                                "Weak": "Weak (n10 ≤ 3)", "Madhyam": "Mid (4–7)", "Mid": "Mid (4–7)",
                                                "Strong": "Strong (≥ 8)"})

# relabel run: days finished per year against days with catalog events
cat = pd.read_csv("data/catalog_v2/events.csv", usecols=["t"])
day = (pd.to_datetime(cat.t, utc=True, format="ISO8601") - pd.Timedelta(25, "s")).dt.strftime("%Y-%m-%d")
per_day = day.value_counts()
done = {os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{RELABEL}/days/*/DONE")}
yrs = sorted({d[:4] for d in per_day.index})
prog = []
for y in yrs:
    ds = [d for d in per_day.index if d.startswith(y)]
    prog.append(dict(year=y, days=len(ds), done=sum(d in done for d in ds), events=int(per_day[ds].sum()),
                     events_done=int(sum(per_day[d] for d in ds if d in done))))
log = open(f"{RELABEL}/full_run.log").read()
D = dict(
    built=datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
    ladder=lad.to_dict("records"), conf=conf.to_dict("records"), pxfate=pxf.to_dict("records"),
    progress=prog, crashes=log.count("CRASH"), running=os.system("pgrep -f full_run.sh > /dev/null") == 0,
    tests=json.load(open("dashboard/association/data/testsets.json")),  # src/retrain/export_testsets.py
    waves=json.load(open("dashboard/association/data/waveforms.json")),  # src/retrain/export_waveforms.py
    qc=json.load(open("dashboard/association/data/station_qc.json")),  # src/retrain/station_qc.py
    qc_effect=json.load(open("dashboard/association/data/qc_effect.json")),  # tests with no drop / RUSH only / all QC spans
    cause=json.load(open("dashboard/association/data/cause_waveforms.json")),  # src/retrain/export_cause_waveforms.py
)
# the older pages, stored inside the report and shown as srcdoc frames: each trims itself to the sections named in the
# frame's name and posts its height to the report. Inline, not separate files, because Jupyter serves HTML sandboxed,
# and a sandboxed page's frames are fetched without the login cookie (they get the Shibboleth page instead).
EMBED = r"""<script>(function(){
  const q=window.name; if(!q||parent===window)return;
  const run=()=>{
    const keep=q.split(",").flatMap(s=>[...document.querySelectorAll(s.trim())]); if(!keep.length)return;
    const need=new Set(); keep.forEach(el=>{for(let e=el;e&&e!==document.documentElement;e=e.parentElement)need.add(e)});
    need.forEach(e=>{const p=e.parentElement; if(!p||keep.some(k=>k!==e&&k.contains(e)))return;
      for(const c of p.children) if(!need.has(c)&&!/^(SCRIPT|STYLE|LINK|META)$/.test(c.tagName)) c.style.setProperty("display","none","important")});
    const de=document.documentElement, b=document.body; de.style.overflow="hidden";
    for(const [k,v] of [["padding-top","16px"],["margin-top","0"],["min-height","0"]]) b.style.setProperty(k,v,"important");
    de.style.setProperty("min-height","0","important");
    let last=0; const fit=()=>{const h=Math.max(...keep.map(k=>k.getBoundingClientRect().bottom+scrollY))+24; if(Math.abs(h-last)>1){last=h; parent.postMessage({embedH:h},"*")}};
    fit(); const ro=new ResizeObserver(fit); ro.observe(b); keep.forEach(k=>ro.observe(k));
    document.addEventListener("click",ev=>{const a=ev.target.closest&&ev.target.closest('a[href^="#"]'); if(a)ev.preventDefault()},true);
  };
  if(document.readyState==="complete")run(); else addEventListener("load",run);
})();</script>"""
PAGES = {}
for src, name in [("association/explainer_en.html", "explainer"), ("labelling/index.html", "labelling"),
                  ("px_review/index.html", "pxreview"), ("model_report_card/index_en.html", "reportcard")]:
    s = open(f"dashboard/{src}").read()
    if name == "pxreview":  # its PNGs, as data URIs
        s = re.sub(r'src="([\w.-]+\.png)"', lambda m: 'src="data:image/png;base64,' + base64.b64encode(
            open(f"dashboard/px_review/{m.group(1)}", "rb").read()).decode() + '"', s)
    k = s.rfind("</body>")
    PAGES[name] = s[:k] + EMBED + s[k:] if k >= 0 else s + EMBED
T = open("dashboard/association/report_template.html").read()
html = T.replace("/*__DATA__*/", json.dumps(D, separators=(",", ":"))).replace(
    "/*__PAGES__*/", json.dumps(PAGES, separators=(",", ":")).replace("<", "\\u003c"))
open("dashboard/association/index.html", "w").write(html)
print(len(html), "bytes;", sum(p["done"] for p in prog), "of", sum(p["days"] for p in prog), "days done")
