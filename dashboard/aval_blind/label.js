<script>
(function(){
"use strict";
const OPTS = [["avalanche", "Snow avalanche"], ["rockfall", "Rockfall"], ["icefall", "Ice fall"], ["quake", "Earthquake / icequake"], ["noise", "Noise / other"], ["unsure", "Can't tell"]];
const $ = id => document.getElementById(id), labels = {}, IDS = window.REF.events.map(e => e.id);
let ref = null, canWrite = false, cur = null;
const style = document.createElement("style"); document.head.appendChild(style);
function marks(){ style.textContent = Object.entries(labels).map(([k, v]) =>
  `.row[data-id="${CSS.escape(k)}"]::after{content:"${String(v.label).replace(/[^a-z ]/g, "")}";font-size:11px;font-weight:600;opacity:.7;margin-left:6px}`).join("\n"); }
function render(){
  $("lcode").textContent = cur || "–";
  const L = labels[cur]; const box = $("lbtns"); box.replaceChildren();
  OPTS.forEach(([v, t], i) => { const b = document.createElement("button"); b.className = "lbtn"; b.type = "button";
    b.textContent = (i + 1) + " · " + t; b.setAttribute("aria-pressed", String(!!L && L.label === v)); b.disabled = !canWrite || !cur;
    b.addEventListener("click", () => save(v)); box.appendChild(b); });
  if (document.activeElement !== $("lnote")) $("lnote").value = L && L.note ? L.note : "";
  const n = IDS.filter(k => labels[k]).length; if (ref) $("lstat").textContent = `${n} of ${IDS.length} labelled`;
}
function save(v){
  if (!ref || !cur) return; const id = cur, d = { label: v, note: $("lnote").value.slice(0, 500), at: new Date().toISOString() };
  labels[id] = d; marks(); render(); $("lstat").textContent = "Saving…";
  ref.doc(id).set(d).then(() => { render(); next(id); }).catch(e => { $("lstat").textContent = "Not saved (" + (e && e.code || "error") + ")"; });
}
function next(id){
  const rows = [...document.querySelectorAll(".row[data-id]")].map(r => r.dataset.id), i = rows.indexOf(id);
  const n = rows.slice(i + 1).concat(rows.slice(0, i)).find(k => !labels[k]);
  if (n) { const r = document.querySelector(`.row[data-id="${CSS.escape(n)}"]`); if (r) r.click(); }
}
setInterval(() => { const h = decodeURIComponent(location.hash.slice(1)); if (h && h !== cur && IDS.includes(h)) { cur = h; render(); } }, 250);
document.addEventListener("keydown", ev => { if (ev.target.closest("input,select,textarea")) return; const k = +ev.key; if (k >= 1 && k <= OPTS.length && canWrite) save(OPTS[k - 1][0]); });
$("lnote").addEventListener("change", () => { if (ref && cur && labels[cur]) { labels[cur].note = $("lnote").value.slice(0, 500); ref.doc(cur).set(labels[cur]).catch(() => {}); } });
render();
(async () => {
  let db = null; try { db = window.claude ? await window.claude.use("db") : null; } catch (e) {}
  if (!db) { $("lstat").textContent = "Labels can't be saved in this view. Open the page on claude.ai while signed in."; return; }
  canWrite = true;
  try { const user = await window.claude.use("user"); const w = user ? await user.can("data.write") : null; if (w === false) canWrite = false; } catch (e) {}
  ref = db.collection("labels");
  ref.onSnapshot(snap => { Object.keys(labels).forEach(k => delete labels[k]); snap.docs.forEach(d => labels[d.id] = d.data()); marks(); render(); },
    e => { $("lstat").textContent = "Labels could not load (" + (e && e.code || "error") + ")"; });
  render();
})();
})();
</script>
