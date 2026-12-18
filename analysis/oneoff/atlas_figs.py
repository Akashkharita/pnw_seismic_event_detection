import base64, io
from PIL import Image
P = "/home/ak287/pnw_seismic_event_detection/dashboard/rainier_atlas.html"
F = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/v1_vs_pnsn"
s = open(P).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:80]; s = s.replace(old, new)
caps = [("1_matching.png", "1 · How a PNSN event is matched to a v1 event"), ("2_chance.png", "2 · Subtracting luck matches"),
        ("3_scores.png", "3 · Label scores on the events v1 found"), ("4_distance.png", "4 · Performance with distance"), ("5_magnitude.png", "5 · Earthquakes found, by magnitude")]
imgs = ""
for f, c in caps:
    im = Image.open(f"{F}/{f}").convert("RGB"); im = im.resize((1440, 810), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "PNG", optimize=True)
    imgs += f'<figure class="slidefig"><img alt="{c}" src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}"><figcaption>{c} · <span class="mono">dashboard/book/figures/v1_vs_pnsn/{f}</span></figcaption></figure>\n'
start = s.index('      <div class="chart wide"><h3>v1 against the PNSN catalog</h3>')
end = s.index('</div>\n', s.index('<div class="note" id="n-pnsn"></div>')) + len('</div>\n')
s = s[:start] + ('      <div class="chart wide"><h3>v1 against the PNSN catalog</h3><div class="note">Five figures for slides (1920 × 1080 PNG files at the path under each). '
                 'PNSN events 2010–2025: earthquakes within 75 km, surface events within 20 km, explosions within 100 km of the summit.</div>\n'
                 f'<div class="figs">{imgs}</div></div>\n') + s[end:]
js0 = s.index("  // v1 vs PNSN\n  {"); js1 = s.index("  // why so few located")
s = s[:js0] + s[js1:]
rep(".ctab { width: 100%;", ".figs { display: grid; gap: 18px; margin-top: 10px }\n.slidefig { margin: 0; border: 1px solid var(--line); border-radius: 6px; overflow: hidden; background: #fff }\n"
    ".slidefig img { display: block; width: 100%; height: auto }\n.slidefig figcaption { font-size: 12px; color: var(--muted); padding: 6px 10px; background: var(--surface); border-top: 1px solid var(--line) }\n.ctab { width: 100%;")
rep("row('ref', 'PNSN explosions (real blasts)', c.pnsn_px)", "row('ref', 'PNSN explosions, any distance (real blasts)', c.pnsn_px)")
open(P, "w").write(s)
print("ok", len(s) / 1e6)
