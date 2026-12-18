import os, json, base64, numpy as np, pandas as pd
from PIL import Image
R = "/data/wsd01/ak287/summit_eq_review"; OUT = os.path.dirname(os.path.abspath(__file__))
E = pd.read_csv(os.path.join(R, "events.csv"))
for i in E.id:
    Image.open(os.path.join(R, "fig", i + ".png")).convert("RGB").save(os.path.join(OUT, "img", i + ".jpg"), quality=72)
S = np.load(os.path.join(R, "spectra.npy"), allow_pickle=True).item()
fr = np.fft.rfftfreq(2048, 1 / 100)
k = (fr >= 0.8) & (fr <= 25)
spec = {g: np.median(v, 0)[k].tolist() for g, v in S.items() if len(v)}
ev = []
for r in E.itertuples():
    ev.append(dict(id=r.id, g=r.group, evid=r.evid, t=str(r.t0)[:16], mag=r.mag, dep=r.depth, dist=round(r.dist, 1),
                   peq=r.p_eq, psu=r.p_su, fi=None if pd.isna(r.FI) else round(r.FI, 2), nE=int(r.nE), ps=round(r.ps_share, 2),
                   nS=int(r.nS), nP=int(r.nP), n10=int(r.n_snr10), hr=int(r.local_hour),
                   img="data:image/jpeg;base64," + base64.b64encode(open(os.path.join(OUT, "img", r.id + ".jpg"), "rb").read()).decode()))
D = dict(ev=ev, f=fr[k].round(2).tolist(), spec={g: [round(x, 6) for x in v] for g, v in spec.items()})
h = open(os.path.join(OUT, "template.html")).read().replace("/*__DATA__*/null", json.dumps(D))
open(os.path.join(OUT, "index.html"), "w").write(h)
print(len(h), E.groupby("group")[["mag", "depth", "FI", "nE", "ps_share", "local_hour"]].median().round(2))
