"""Build dashboard/training_data/index.html: template.html + data.json (src/retrain/export_training_data.py) + the
feature-group ladder and Test A confusion of the deployed model (event_net.py fair report) + a hillshade basemap
cropped around the 22 km station ring (dashboard/web/basemap_*.jpg, web mercator z11).

    ~/miniconda3/envs/surface/bin/python dashboard/training_data/build.py
"""
import os, io, re, json, math, base64, datetime
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "..", "web")
FAIR = "/data/wsd01/ak287/event_net/fair_v13.txt"
SUMMIT = (46.85194, -121.76009)
BOX = dict(lon0=-122.45, lon1=-121.05, lat0=46.45, lat1=47.25)     # dashboard/build_data.py, the full basemap
CROP = dict(lon0=-122.16, lon1=-121.36, lat0=46.6, lat1=47.1)      # the 22 km ring plus a margin
Z = 11

tx = lambda lon: (lon + 180) / 360 * 2 ** Z * 256
ty = lambda lat: (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * 2 ** Z * 256
ox, oy = int(tx(BOX["lon0"]) / 256) * 256, int(ty(BOX["lat1"]) / 256) * 256        # basemap origin (whole tiles)
x0, x1, y0, y1 = int(tx(CROP["lon0"])), int(tx(CROP["lon1"])), int(ty(CROP["lat1"])), int(ty(CROP["lat0"]))
bm = {}
for name in ["light", "dark"]:
    im = Image.open(os.path.join(WEB, f"basemap_{name}.jpg")).crop((x0 - ox, y0 - oy, x1 - ox, y1 - oy))
    b = io.BytesIO(); im.save(b, "JPEG", quality=72, optimize=True, progressive=True)
    bm[name] = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
bm["geo"] = dict(z=Z, px0=x0, py0=y0, w=x1 - x0, h=y1 - y0, summit=SUMMIT)

# feature-group ladder and Test A confusion, from the fair report of the deployed model
rows = {}
lines = open(FAIR).read().splitlines()
hdr = next(l for l in lines if l.startswith("set "))
cols = [c.strip() for c in re.split(r"\s{2,}", hdr.strip())][1:]
for l in lines[lines.index(hdr) + 1:]:
    p = re.split(r"\s{2,}", l.strip())
    if len(p) == len(cols) + 1:
        rows[p[0]] = dict(zip(cols, [float(v) if v != "NaN" else None for v in p[1:]]))
STEPS = [("baseline: mean qxn prob", "Station average (v13)"), ("qxn only", "QuakeXNet, event-level"),
         ("qxn+amp", "+ amplitude"), ("qxn+amp+pick", "+ pickers (deployed)")]
ladder = [dict(set=l, A=rows["A_macro_f1"][k], B=rows["B px"][k]) for k, l in STEPS]
n = dict(re.findall(r"'(\w+)': (\d+)", next(l for l in lines if l.startswith("A: PNSN"))))
conf = {t: dict({p: rows[f"A {t}->{p}"]["qxn+amp+pick"] for p in ["eq", "px", "su"]}, n=int(n[t])) for t in ["eq", "px", "su"]}

D = json.load(open(os.path.join(HERE, "data.json")))
D.update(ladder=ladder, conf=conf, built=datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"))
html = open(os.path.join(HERE, "template.html")).read()
html = html.replace("/*__DATA__*/", json.dumps(D, separators=(",", ":"))).replace("/*__BASEMAP__*/", json.dumps(bm))
open(os.path.join(HERE, "index.html"), "w").write(html)
print(len(html), "bytes;", ladder, conf)
