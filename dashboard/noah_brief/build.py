"""Meeting brief for Noah Harper (PNSN/CVO): real-time use of the Rainier event classifier.

Collects the numbers the page shows and inlines them into template.html -> index.html.
Run: ~/miniconda3/envs/surface/bin/python dashboard/noah_brief/build.py
"""
import os, json, gzip, base64
import numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
HELI = os.path.join(H, "../helicorder/data")
CAT = "/data/wsd01/ak287/catalog_v3/catalog_v3.csv"
VAL = "/data/wsd01/ak287/validate/v3_pnsn.json"
STAS = ["UW.RCS", "CC.OBSR", "CC.PARA", "UW.FMW", "CC.PR04"]   # summit to 19 km
BIN = 2                                                       # seconds per helicorder sample (source is 0.5 s)


def heli():
    m = json.load(open(f"{HELI}/meta.json"))
    nb_day = int(86400 / float(m["bin"]))
    k = int(BIN / float(m["bin"]))
    tr = {}
    for s in STAS:
        q = np.frombuffer(gzip.decompress(base64.b64decode(open(f"{HELI}/{s}.txt", "rb").read())), np.int8)
        q = q[: len(m["days"]) * nb_day].reshape(-1, k).max(1)          # max |x| per 2 s; -1 stays -1 when all bins lack data
        tr[s] = base64.b64encode(gzip.compress(q.astype(np.int8).tobytes(), 9)).decode()
    st = {s["id"]: dict(d=s["d_summit"], s=s["s"]) for s in m["stations"] if s["id"] in STAS}
    ev = []
    for e in m["events"]:
        lab = e["l2"] or e["l1"]
        ev.append(dict(a=e["a"], b=e["b"], l=lab, l1=e["l1"], p=e["p"], n=e["n"],
                       m=[[x[0], x[1], x[2]] for x in e["m"]]))
    pn = [dict(t=p["t"], ty=p["type"], mag=p["mag"], d=p["d"]) for p in m["pnsn"]]
    return dict(days=m["days"], bin=BIN, dyn=float(m["dyn"]), stations=STAS, st=st, tr=tr, ev=ev, pnsn=pn,
                wes=[dict(t=w["t"], l=w["l"]) for w in m["wes"]])


def catalog():
    c = pd.read_csv(CAT, usecols=["onset_utc", "tier", "label"])
    c["year"] = c.onset_utc.str[:4].astype(int)
    g = c.groupby(["year", "tier", "label"]).size()
    out = {}
    for (y, t, l), n in g.items():
        out.setdefault(str(y), {}).setdefault(t, {})[l] = int(n)
    return dict(n=len(c), by_year=out, label=c.label.value_counts().to_dict(), tier=c.tier.value_counts().to_dict())


def validation():
    v = json.load(open(VAL))["main"]["v3"]
    return {k: dict(n=r["n"], found=r["found"], right=r["right"], as_=r["as_"]) for k, r in v.items()}


# Per-volcano su/eq recall of the v13 station model on PNSN analyst labels
# (/data/wsd01/ak287/other_volcanoes/report.txt, sum_prob rule; Rainier = PNSN 2021-22 reference block).
TRANSFER = [
    dict(v="Rainier", su=[212, 248], eq=[390, 428], su_as_px=32 / 248),
    dict(v="St Helens", su=[545, 600], eq=[559, 600], su_as_px=5 / 600),
    dict(v="Hood", su=[374, 422], eq=[564, 600], su_as_px=28 / 422),
    dict(v="Baker", su=[118, 391], eq=[28, 45], su_as_px=273 / 391),
]

def impl():
    """Numbers for the implementation section: measured latency (bench_latency.py -> latency.csv) and one real day."""
    L = pd.read_csv(f"{H}/latency.csv")
    hist = {c: np.histogram(L[c].clip(0, 600), bins=np.arange(0, 610, 10))[0].tolist() for c in ["wait", "fixed"]}
    q = {c: [float(v) for v in np.percentile(L[c], [10, 50, 90, 99])] for c in ["wait", "fixed"]}
    c = pd.read_csv(CAT)
    d = c[c.onset_utc.str.startswith("2020-07-28")].copy()
    d["h"] = d.onset_utc.str[11:13].astype(int)
    hours = {k: d[d.label == k].groupby("h").size().reindex(range(24), fill_value=0).tolist() for k in ["su", "eq", "px"]}
    top = d.sort_values("M", ascending=False).head(5)[["event_id", "onset_utc", "tier", "label", "p_su", "p_eq", "p_px", "n_sta", "lat", "lon", "M"]]
    ex = c[c.event_id == 287550].iloc[0].to_dict()
    qc = pd.read_parquet("/data/wsd01/ak287/coherence/coherence.parquet", columns=["event_id", "qc_multi", "qc_bad_sta", "qc_quake_like", "bad_sta"])
    ex.update(qc[qc.event_id == 287550].iloc[0].drop("event_id").to_dict())
    ex = {k: (None if isinstance(v, float) and np.isnan(v) else (bool(v) if isinstance(v, (np.bool_,)) else v)) for k, v in ex.items()}
    return dict(n=len(L), hist=hist, q=q, day=dict(date="2020-07-28", n=len(d), by=d.groupby(["label", "tier"]).size().unstack(fill_value=0).to_dict(),
                hours=hours, top=json.loads(top.to_json(orient="records"))), row=ex)


if __name__ == "__main__":
    D = dict(cat=catalog(), val=validation(), transfer=TRANSFER, ex=json.load(open(f"{H}/examples.json")), assoc=json.load(open(f"{H}/assoc.json")), stage2=json.load(open(f"{H}/stage2.json")), impl=impl())
    js = json.dumps(D, separators=(",", ":")).replace("<", "\\u003c")
    html = open(f"{H}/template.html").read().replace("/*__DATA__*/null", js)
    open(f"{H}/index.html", "w").write(html)
    print(f"index.html {len(html)/1e6:.2f} MB; catalog {D['cat']['n']}")
    print(D["cat"]["label"], D["cat"]["tier"])
