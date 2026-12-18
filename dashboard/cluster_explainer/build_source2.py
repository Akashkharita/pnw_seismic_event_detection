"""Data for the book chapter 16 slides 14+ and the explainer: full response, sensor-epoch site terms, step-2 source
features, their honest tests and the source-feature clustering -> data/source2.json.

  response   |H(f)| / sensitivity at the band centres for each station's sensor epochs (StationXML, source/resp)
  steps      residual step (median after - before) at each sensor/digitiser change, sample su, for the full-response model
             with one site term per station (source/resp) and with one per sensor epoch (source/epoch)
  fit        held-out su spread and eq split-half for scalar / full response / + epochs
  path, honest, old_auc   source_tests.json, source_tests_honest.json (source/epoch); old_auc = event-bootstrap AUCs
  cluster    source/epoch/cluster: sweep per feature set, reference shares and profiles per k
  nps        NPS window check (src/source/nps_realign.py): per event shift of the onset, and the network envelope stack
             of mora42a and mora169 with the old and new window start (from subtype/mora_wide_multi)
  blind      source_blind.json (trained without the NPS events, scored on them)
  infra      infra/infra_check.json (infrasound-firing su vs magnitude-matched controls)
  validity   validity/{discrete,synth,external,controls}.json (src/source/cluster_validity.py) and example synthetic envelopes
  ~/miniconda3/envs/surface/bin/python dashboard/cluster_explainer/build_source2.py
"""
import os, sys, json, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "source"))
import path_site as P                                         # noqa: E402

SRC = "/data/wsd01/ak287/source"
E, RS = os.path.join(SRC, "epoch"), os.path.join(SRC, "resp")
J = lambda d, f: json.load(open(os.path.join(d, f)))
BANDS = ["1-2", "2-4", "4-8", "8-16"]
FC = {b: float(np.sqrt(np.prod([float(x) for x in b.split("-")]))) for b in BANDS}
CHANGES = {"UW.FMW": ["2014-10-13", "2018-10-12"], "UW.STAR": ["2014-10-13"], "UW.RER": ["2022-09-20"], "CC.PANH": ["2018-09-13"],
           "CC.OBSR": ["2016-09-13", "2024-07-24"], "UW.RCM": ["2014-08-19", "2018-09-19"], "UW.LON": ["2014-08-07", "2016-09-23", "2019-06-19"]}


def response():
    from obspy import read_inventory
    M = J(E, "epochs.json"); out = {}
    for ns, m in M.items():
        p = os.path.join(RS, f"resp_{ns}.xml")
        if not os.path.exists(p):
            continue
        inv = read_inventory(p)
        for key in sorted(set(v for k, v in m.items() if k != "_n_eq")):
            raw = [k for k, v in m.items() if v == key and k != "_n_eq"]
            cha, d = (key.split("@")[1] if "@" in key else max(raw, key=lambda r: r.split(":")[1])).split(":")
            c = [c for n in inv.select(channel=cha) for s in n for c in s if str(c.start_date)[:10] == d]
            if not c:
                continue
            c = c[0]; s = c.response.instrument_sensitivity.value
            h = np.abs(c.response.get_evalresp_response_for_frequencies(np.array([FC[b] for b in BANDS]), output="VEL")) / s
            out[key] = dict(sensor=(c.sensor.description or "")[:40] if c.sensor else "", ratio={b: round(float(v), 2) for b, v in zip(BANDS, h)})
    return out


def steps(W, key):
    P.W = W; P.USE_EPOCH = key
    A = P.load(key=key); su = A[(A.label == "su") & (A.loc_basis == "catalog") & (A.snr_db >= P.SNR_MIN)].copy()
    m, G = J(W, "model2.json"), J(W, "eq_site.json")["site"]; S = pd.read_parquet(os.path.join(W, "source_spectra.parquet"))
    su["d"] = pd.to_datetime(su.t0.str[:10]); out = {}
    for b in BANDS:
        D = su[su.band == b].copy(); D["S"] = D.id.map(S[b]); D = D.dropna(subset=["S"])
        D["r"] = np.log10(D.amp) - D.station.map(G[b]) - D.S + 0.5 * np.log10(D.R) + m["model"][b]["K"] * D.R
        for ns, cs in CHANGES.items():
            d = D[D.sta == ns]
            for c in cs:
                a, z = d[d.d < c].r, d[d.d >= c].r
                if len(a) > 50 and len(z) > 50:
                    out.setdefault(f"{ns.split('.')[1]} {c[:4]}", {})[b] = round(float(z.median() - a.median()), 3)
    return out


def fit():
    out = {}
    for name, d in [("scalar sensitivity", SRC), ("full response", RS), ("full response + sensor epochs", E)]:
        c, e = J(d, "check2.json"), J(d, "eq_site.json")
        out[name] = {b: dict(std=c[b]["std_after"], worst=round(float(max(abs(x["med"]) for x in c[b]["after"])), 3), split=e["eq"][b]["site_split_half"]) for b in BANDS}
    return out


def cluster():
    C = os.path.join(E, "cluster"); out = {}
    for f in sorted(glob.glob(os.path.join(C, "sweep_*.csv"))):
        name = os.path.basename(f)[6:-4]; sw = pd.read_csv(f)
        ks = {}
        for k in sw.k:
            r = pd.read_csv(os.path.join(C, f"refs_{name}_k{k}.csv"), index_col=0)
            pr = pd.read_csv(os.path.join(C, f"profile_{name}_k{k}.csv"), index_col=0)
            ks[int(k)] = dict(refs={c: {str(j): float(v) for j, v in row.items()} for c, row in r.iterrows()},
                              profile={str(i): {c: (None if pd.isna(v) else float(v)) for c, v in row.items()} for i, row in pr.iterrows()})
        out[name] = dict(sweep=json.loads(sw.to_json(orient="records")), k=ks)
    return out


def stack(eid, r):
    """Network 2-8 Hz envelope stack (median log10 env/noise over stations within nps_realign.ONSET_KM), as nps_realign.onset."""
    import scipy.signal as ss
    sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "subtype")); import feasibility as F
    from nps_realign import km, ONSET_KM
    z = np.load(os.path.join(F.W, "mora_wide_multi", f"{eid}.npz"), allow_pickle=True); start = pd.Timestamp(str(z["start"])); E = []
    for x, fs, la, lo in zip(z["data"], z["fs"], z["lat"], z["lon"]):
        x = np.asarray(x, float)
        if km(la, lo, r.lat, r.lon) > ONSET_KM or not np.isfinite(x).all() or np.allclose(x, 0) or len(x) < 600 * fs:
            continue
        e = F._rms(ss.sosfiltfilt(ss.butter(4, [2, min(8, 0.45 * fs)], "bandpass", fs=float(fs), output="sos"), ss.detrend(x)), float(fs))
        E.append(np.log10(e / np.percentile(e, 20)))
    n = min(map(len, E)); st = np.median(np.array([e[:n] for e in E]), 0)
    t = lambda x: round((pd.Timestamp(x) - start).total_seconds(), 1)
    return dict(y=np.round(10 ** st[::2], 2).tolist(), dt=2.0, old=t(r.t0_old), new=t(r.onset), rep=t(r.t_rep), n_sta=len(E))


def nps():
    sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "source")); import nps_realign as NR
    old = NR.events().set_index("id"); V = pd.read_csv(os.path.join(NR.D, "windows_v2.csv")).set_index("id")
    rows = [dict(id=i, cls=r.cls, clear=i in V.index, shift_s=(int(V.shift_s[i]) if i in V.index else None)) for i, r in old.iterrows()]
    V["t0_old"] = old.t0.reindex(V.index)
    return dict(events=rows, stacks={i: dict(cls=V.cls[i], **stack(i, V.loc[i])) for i in ["mora42a", "mora169"]})


def validity():
    V = os.path.join(E, "validity"); out = {k: J(V, f"{k}.json") for k in ["discrete", "synth", "external", "controls"]}
    import cluster_validity as CV
    rng = np.random.default_rng(3); out["synth_examples"] = {str(a): np.round(CV._source_env(rng, a, 5.0)[:500], 3).tolist() for a in [1.0, 0.5, 0.0]}
    return out


def main():
    T, H = J(E, "source_tests.json"), J(E, "source_tests_honest.json")
    out = dict(response=response(), fit=fit(), steps_resp=steps(RS, False), steps_epoch=steps(E, True),
               epochs={ns: m.get("_n_eq", {}) for ns, m in J(E, "epochs.json").items()},
               path=T["path"], old_auc=T["types"]["auc"], honest=H, n_sample=T["n_sample"], n_refs=T["n_refs"], cluster=cluster(),
               nps=nps(), blind=J(E, "source_blind.json"), infra=J(os.path.join(E, "infra"), "infra_check.json"), validity=validity())
    json.dump(out, open(os.path.join(HERE, "data", "source2.json"), "w"), separators=(",", ":"))
    print("wrote", os.path.getsize(os.path.join(HERE, "data", "source2.json")) // 1024, "KB")
    print(json.dumps(dict(steps_resp=out["steps_resp"], steps_epoch=out["steps_epoch"]), indent=0)[:2000])
    print({k: v["ratio"] for k, v in out["response"].items()})


if __name__ == "__main__":
    main()
