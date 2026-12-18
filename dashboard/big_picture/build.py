# Assemble the big-picture page: template.html + data/big_picture.json (export_data.py) + the basemap crops, inlined
# so the page is one file (Jupyter serves HTML sandboxed). Run from the repo root:
#     ~/miniconda3/envs/surface/bin/python dashboard/big_picture/build.py
import json, base64, datetime

B = "dashboard/big_picture"
D = json.load(open(f"{B}/data/big_picture.json"))
D["built"] = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
D["bm"] = {k: "data:image/jpeg;base64," + base64.b64encode(open(f"{B}/data/basemap_{k}.jpg", "rb").read()).decode()
           for k in ("light", "dark")}
D["hyps"] = json.load(open(f"{B}/data/hypsometry.json"))  # export_hypsometry.py
D["gl"] = json.load(open(f"{B}/data/glaciers.json"))  # export_glaciers.py
D["glbm"] = {k: "data:image/jpeg;base64," + base64.b64encode(open(f"{B}/data/gl_basemap_{k}.jpg", "rb").read()).decode()
             for k in ("light", "dark")}
html = open(f"{B}/template.html").read().replace("/*__DATA__*/", json.dumps(D, separators=(",", ":")))
open(f"{B}/index.html", "w").write(html)
print(len(html), "bytes")
