import base64, io, re
from PIL import Image
P = "/home/ak287/pnw_seismic_event_detection/dashboard/rainier_atlas.html"
FB = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures"
s = open(P).read()
def figs(folder, caps):
    out = ""
    for f, c in caps:
        im = Image.open(f"{FB}/{folder}/{f}").convert("RGB").resize((1280, 720), Image.LANCZOS)
        b = io.BytesIO(); im.save(b, "JPEG", quality=76, optimize=True)
        out += f'<figure class="slidefig"><img alt="{c}" src="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}"><figcaption>{c} · <span class="mono">dashboard/book/figures/{folder}/{f}</span></figcaption></figure>\n'
    return out
c1 = [("1_matching.png", "1 · How a PNSN event is matched to a v1 event"), ("2_chance.png", "2 · Subtracting luck matches"),
      ("3_scores.png", "3 · Label scores on the events v1 found"), ("4_distance.png", "4 · Performance with distance"), ("5_magnitude.png", "5 · Earthquakes found, by magnitude")]
c2 = [("1_envloc_map.png", "1 · Where v1 ENVELOC put the surface events"), ("2_why_few.png", "2 · Why only 16% got an ENVELOC location"),
      ("3_amploc.png", "3 · AmpLoc v1: run only on ENVELOC's events, mostly weak fits"), ("4_disagree.png", "4 · ENVELOC and AmpLoc disagree"),
      ("5_vs_pnsn.png", "5 · Both against PNSN reference locations")]
a = s.index('<div class="figs">'); b = s.index('</div></div>\n', a)
s = s[:a] + '<div class="figs">' + figs("v1_vs_pnsn", c1) + s[b:]
anchor = '      <div class="chart wide"><div class="note" id="n-why"'
i = s.index(anchor); j = s.index("</div>\n", s.index("</div>", i) + 6) + len("</div>\n")
card = ('      <div class="chart wide"><h3>v1 locations: ENVELOC, AmpLoc and PNSN</h3><div class="note">Five figures for slides (1920 × 1080 PNG files at the path under each).</div>\n'
        f'<div class="figs">{figs("v1_locations", c2)}</div></div>\n')
s = s[:j] + card + s[j:]
open(P, "w").write(s); print(round(len(s) / 1e6, 2), "MB", s.count('class="slidefig"'))
