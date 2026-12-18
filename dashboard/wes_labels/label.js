<script>
(function(){
"use strict";
const OPTS = [["aval_channel", "Snow avalanche, channelized (long tail)"], ["aval_short", "Snow avalanche, short"], ["rockfall", "Rockfall"],
  ["icefall", "Ice / serac fall"], ["rock_ice", "Mixed rock–ice avalanche"], ["quake", "Earthquake / icequake"],
  ["noise", "Noise / other"], ["unsure", "Can't tell"]];
const CONF = [["sure", "Sure"], ["probably", "Probably"], ["guess", "Guess"]];
const FLAGS = [["multi", "More than one event in the window"], ["infra", "Infrasound arrival visible"], ["bad_sta", "Some stations show a different signal"]];
const QS = [
  "Can a short (not channelized) snow avalanche be told apart from a rock or ice fall in these records at all? If yes, what do you look at?",
  "Our avalanche score finds events that last long for their size. Is \"channelized avalanche\" the right name for what it finds, and should the catalog call it that?",
  "For events heard on many infrasound arrays: is there anything in the seismic or infrasound that separates rockfall from ice / serac fall?",
  "Season: is it fair to use the month as a prior (rock frozen in from about November to April), or should season stay a separate flag in the catalog?",
  "Long events in summer and fall, with no fresh snow: what do you expect them to be (wet-snow avalanche, serac cascade, debris flow, something else)?",
  "For a community catalog, which surface-event labels would you trust enough to publish, and which should stay as flags or probabilities?"];
const $ = id => document.getElementById(id), labels = {}, answers = {}, IDS = window.REF.events.map(e => e.id);
let lref = null, aref = null, canWrite = false, cur = null, conf = "probably";
const style = document.createElement("style"); document.head.appendChild(style);
const short = {aval_channel: "aval-ch", aval_short: "aval-short", rockfall: "rock", icefall: "ice", rock_ice: "rock-ice", quake: "quake", noise: "noise", unsure: "?"};
function marks(){ style.textContent = Object.entries(labels).map(([k, v]) =>
  `.row[data-id="${CSS.escape(k)}"]::after{content:"${(short[v.label] || "").replace(/[^a-z?-]/g, "")}";font-size:11px;font-weight:600;opacity:.7;margin-left:6px}`).join("\n"); }
function btn(text, pressed, onClick){ const b = document.createElement("button"); b.className = "lbtn"; b.type = "button"; b.textContent = text;
  b.setAttribute("aria-pressed", String(pressed)); b.disabled = !canWrite || !cur; b.addEventListener("click", onClick); return b; }
function render(){
  $("lcode").textContent = cur || "–"; const L = labels[cur];
  if (L && L.conf) conf = L.conf;
  $("lbtns").replaceChildren(...OPTS.map(([v, t], i) => btn((i + 1) + " · " + t, !!L && L.label === v, () => save({label: v}, true))));
  $("lconf").replaceChildren(...CONF.map(([v, t]) => btn(t, conf === v, () => { conf = v; if (L) save({conf: v}); else render(); })));
  $("lflags").replaceChildren(...FLAGS.map(([v, t]) => { const w = document.createElement("label"); w.className = "fl";
    const c = document.createElement("input"); c.type = "checkbox"; c.checked = !!(L && L.flags && L.flags.includes(v)); c.disabled = !canWrite || !cur;
    c.addEventListener("change", () => { const f = new Set((labels[cur] && labels[cur].flags) || []); c.checked ? f.add(v) : f.delete(v); save({flags: [...f]}); });
    w.append(c, document.createTextNode(t)); return w; }));
  if (document.activeElement !== $("lnote")) $("lnote").value = L && L.note ? L.note : "";
  $("lnote").disabled = !canWrite || !cur;
  const n = IDS.filter(k => labels[k] && labels[k].label).length; $("tprog").textContent = n;
  $("qprog").textContent = QS.filter((_, i) => answers["q" + (i + 1)] && answers["q" + (i + 1)].text).length;
  if (lref) $("lstat").textContent = `${n} of ${IDS.length} labelled`;
}
function save(patch, advance){
  if (!lref || !cur) return; const id = cur, prev = labels[id] || {};
  const d = Object.assign({label: null, conf: conf, flags: [], note: ""}, prev, patch, {at: new Date().toISOString()});
  if (document.activeElement === $("lnote") || patch.label) d.note = $("lnote").value.slice(0, 2000);
  labels[id] = d; marks(); render(); $("lstat").textContent = "Saving…";
  lref.doc(id).set(d).then(() => { render(); if (advance) next(id); }).catch(e => { $("lstat").textContent = "Not saved (" + (e && e.code || "error") + ")"; });
}
function next(id){
  const rows = [...document.querySelectorAll(".row[data-id]")].map(r => r.dataset.id), i = rows.indexOf(id);
  const n = rows.slice(i + 1).concat(rows.slice(0, Math.max(i, 0))).find(k => !(labels[k] && labels[k].label));
  if (n) { const r = document.querySelector(`.row[data-id="${CSS.escape(n)}"]`); if (r) r.click(); }
}
function questions(){
  $("qlist").replaceChildren(...QS.map((q, i) => { const k = "q" + (i + 1), w = document.createElement("div"); w.className = "q";
    const p = document.createElement("p"); p.textContent = (i + 1) + ". " + q;
    const t = document.createElement("textarea"); t.id = "ans_" + k; t.setAttribute("aria-label", "Answer to question " + (i + 1));
    t.value = answers[k] && answers[k].text || ""; t.disabled = !canWrite;
    t.addEventListener("change", () => { if (!aref) return; answers[k] = {text: t.value.slice(0, 4000), at: new Date().toISOString()};
      aref.doc(k).set(answers[k]).then(render).catch(() => { $("lstat").textContent = "Answer not saved"; }); });
    w.append(p, t); return w; }));
}
setInterval(() => { const h = decodeURIComponent(location.hash.slice(1)); if (h && h !== cur && IDS.includes(h)) { cur = h; render(); } }, 250);
document.addEventListener("keydown", ev => { if (ev.target.closest("input,select,textarea")) return; const k = +ev.key;
  if (k >= 1 && k <= OPTS.length && canWrite && cur) save({label: OPTS[k - 1][0]}, true); });
$("lnote").addEventListener("change", () => { if (lref && cur) save({note: $("lnote").value.slice(0, 2000)}); });
$("lnext").addEventListener("click", () => next(cur || IDS[0]));
questions(); render();
(async () => {
  let db = null; try { db = window.claude ? await window.claude.use("db") : null; } catch (e) {}
  if (!db) { $("lstat").textContent = "Labels can't be saved in this view. Open the page on claude.ai while signed in."; return; }
  canWrite = true;
  try { const user = await window.claude.use("user"); const w = user ? await user.can("data.write") : null; if (w === false) canWrite = false; } catch (e) {}
  if (!canWrite) $("lstat").textContent = "View only: ask the page owner for edit access to save labels.";
  lref = db.collection("labels"); aref = db.collection("answers");
  lref.onSnapshot(snap => { Object.keys(labels).forEach(k => delete labels[k]); snap.docs.forEach(d => labels[d.id] = d.data()); marks(); render(); },
    e => { $("lstat").textContent = "Labels could not load (" + (e && e.code || "error") + ")"; });
  aref.onSnapshot(snap => { snap.docs.forEach(d => answers[d.id] = d.data());
    QS.forEach((_, i) => { const t = $("ans_q" + (i + 1)); if (t && document.activeElement !== t && answers["q" + (i + 1)]) t.value = answers["q" + (i + 1)].text || ""; t && (t.disabled = !canWrite); });
    render(); }, () => {});
  render();
})();
})();
</script>
