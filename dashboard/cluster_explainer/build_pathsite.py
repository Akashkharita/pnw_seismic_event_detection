"""Data for the "removing the path and the site" section of the su clustering explainer and the book chapter 16:
data/pathsite.json.

Everything from src/source/path_site.py outputs (/data/wsd01/ak287/source), current model = earthquake site terms, no
station-quarter gain terms (30 Nov 2026):
  stations     distance range each station sees for su and for earthquakes (why site and distance mixed for su)
  cens         share of su station readings under SNR_MIN by distance and band (why far weak readings biased fit 1)
  first_K      attenuation of the first joint fit (model.json)
  coda         coda site terms (coda_site.json) and the coda window test (coda_windows.json)
  eq           earthquake site terms (eq_site.json): terms, split-half stability, held-out eq residual
  versions     held-out su spread and worst distance bin for coda+gain / eq+gain / eq without gain (check2_coda, _gain, check2)
  gain         PANH residual by year and by sensor, with and without the gain terms (panh_check_gain.json, panh_check.json)
  panh_meta    FDSN station metadata (EarthScope station service, read 30 Nov 2026)
  near         near-distance check (near_check.json) and the residual of detected stations by censored share
  fit2, check  current model and its held-out su check (model2.json, check2.json); trade = N 0.5 vs 1.0 with eq site terms
  ~/miniconda3/envs/surface/bin/python dashboard/cluster_explainer/build_pathsite.py
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "source"))
import path_site as P                                         # noqa: E402

W = P.W
J = lambda f: json.load(open(os.path.join(W, f)))
BANDS = [f"{a}-{b}" for a, b in P.BANDS]
PANH_META = dict(
    PANH=dict(name="Panhandle Gap", elev_m=2086, where="9 km east of the summit", site="Hut with the seismometer in a vault on a talus ridge; ~3 h hike; GPS PNHG at the same site",
              epochs=[("2007-09", "2018-09", "Guralp CMG-6T sensor, CMG-6TD digitiser"), ("2018-09", "now", "Nanometrics Trillium Compact Posthole, Centaur digitiser")], sps=50),
    PARA=dict(name="Paradise Precip Tower", elev_m=1651, where="south of the summit, Paradise", site="On and behind the precipitation tower by the Nisqually Vista Trail; posthole sensor at 1 m depth",
              epochs=[("2020-10", "now", "Nanometrics Trillium Compact Posthole, Centaur digitiser")], sps=50))


def main():
    A = P.load()
    su = A[(A.label == "su") & (A.loc_basis == "catalog")]
    E = P.eq_rows()
    def rng(D):
        d = D[D.band == "4-8"].groupby("station").R
        return pd.DataFrame(dict(p10=d.quantile(.1), p50=d.median(), p90=d.quantile(.9), n=d.size()))
    r_su, r_eq = rng(su), rng(E)
    r_su = r_su[r_su.n >= 1000].sort_values("p50")
    stations = [dict(sta=s.split(".")[1], **{k: round(float(v), 1) for k, v in r.items()},
                     eq_p10=round(float(r_eq.p10.get(s, np.nan)), 1), eq_p90=round(float(r_eq.p90.get(s, np.nan)), 1)) for s, r in r_su.iterrows()]
    bins = [0, 3, 6, 10, 15, 30]
    su_b = su.assign(rb=pd.cut(su.R, bins))
    cens = {b: [round(float(v), 3) for v in g.groupby("rb", observed=False).snr_db.apply(lambda s: (s < P.SNR_MIN).mean())] for b, g in su_b.groupby("band")}

    m2, chk, eqs = J("model2.json"), J("check2.json"), J("eq_site.json")
    G = eqs["site"]
    # spreading / attenuation trade-off on held-out complete su (as path_site.fit2), eq site terms
    B = su[su.station.isin(set(G["4-8"]))].copy(); B["cens"] = B.snr_db < P.SNR_MIN
    B = B[B.groupby(["id", "band"]).cens.transform(lambda c: (~c).sum()) >= 2]
    idx = {e: i for i, e in enumerate(sorted(B.id.unique()))}; B["half"] = B.id.map(idx) % 2
    trade = {}
    for b in BANDS:
        D = B[B.band == b]; Gb = pd.Series(G[b]); fc = np.sqrt(np.prod([float(x) for x in b.split("-")])); trade[b] = []
        for N in (0.5, 1.0):
            mt = P.fit_censored(D[D.half == 0], Gb, n_spread=N)
            te = D[D.half == 1]; te = te[te.groupby("id").cens.transform("sum") == 0]; te = te[te.groupby("id").station.transform("size") >= 4]
            c = te.la - te.station.map(Gb).fillna(0) + N * np.log10(te.R) + mt["K"] * te.R
            r = c - c.groupby(te.id).transform("mean")
            Q = np.pi * fc * np.log10(np.e) / (mt["K"] * P.V_KMS) if mt["K"] > 0 else None
            trade[b].append(dict(N=N, K=round(mt["K"], 4), Q=None if Q is None else round(Q), std=round(float(r.std()), 3)))
        print(b, trade[b], flush=True)

    def worst(c): return round(float(max(abs(x["med"]) for x in c["after"])), 3)
    versions = {name: {b: dict(std=c[b]["std_after"], worst=worst(c[b]), raw=c[b]["std_raw"]) for b in BANDS}
                for name, c in [("coda site + gain terms", J("check2_coda.json")), ("eq site + gain terms", J("check2_gain.json")), ("eq site, no gain terms", chk)]}

    pg, pn = J("panh_check_gain.json")["CC.PANH"]["bands"], J("panh_check.json")["CC.PANH"]["bands"]
    gain = dict(years=sorted(set(pg["2-4"]["year"]) | set(pn["2-4"]["year"])),
                with_gain={k: v["med"] for k, v in pg["2-4"]["year"].items()}, no_gain={k: v["med"] for k, v in pn["2-4"]["year"].items()},
                sensor={b: dict(with_gain=dict(su={k: v["med"] for k, v in pg[b]["sensor"].items()}, eq={k: v["med"] for k, v in pg[b]["eq_sensor"].items()}),
                                no_gain=dict(su={k: v["med"] for k, v in pn[b]["sensor"].items()}, eq={k: v["med"] for k, v in pn[b]["eq_sensor"].items()})) for b in BANDS},
                term_step=0.85, sensitivity_step=round(float(np.log10(2.4883726699662676e9 / 2.996400077226168e8)), 2))
    gq = pd.read_csv("/data/wsd01/ak287/trends/station_terms.csv"); gq = gq[gq.station == "CC.PANH"]
    gain["terms_by_quarter"] = {q: round(float(c), 2) for q, c in zip(gq.quarter, gq.c)}

    nc = J("near_check.json")
    # residual of detected stations by censored share of the event (current model)
    S = pd.read_parquet(os.path.join(W, "source_spectra.parquet"))
    C = su.copy(); C["cens"] = C.snr_db < P.SNR_MIN
    C["share"] = C.groupby(["id", "band"]).cens.transform("mean")
    cs = {}
    for b in BANDS:
        D = C[(C.band == b) & ~C.cens].copy(); D["S"] = D.id.map(S[b]); D = D.dropna(subset=["S"])
        D["r"] = D.la - D.station.map(m2["site"][b]) - D.S + 0.5 * np.log10(D.R) + m2["model"][b]["K"] * D.R
        g = pd.cut(D.share, [-0.01, 0, 1 / 3, 1], labels=["none", "up to 1/3", "over 1/3"])
        cs[b] = {str(k): round(float(v), 3) for k, v in D.r.groupby(g, observed=True).median().items()}
    near = dict(src_elev_med=round(nc["src_elev_med"], 2), dz_med=round(nc["dz_med"], 2), spread_med=round(nc["spread_med"], 2),
                bands={b: dict(epi=dict(bins=v["epi"]["bins"], worst=v["epi"]["worst"]), R3=dict(bins=v["R3"]["bins"], worst=v["R3"]["worst"]),
                               near_by_spread=v["near_by_spread"], spread_cuts=v["spread_cuts_km"]) for b, v in nc["bands"].items()},
                censored_share=cs)

    cw = J("coda_windows.json")
    out = dict(stations=stations, cens=dict(bins=bins, share=cens), snr_min=P.SNR_MIN,
               first_K={b: round(v["K"], 4) for b, v in J("model.json")["model"].items()},
               coda=dict(site=J("coda_site.json")["site"], n_eq={b: v["n_events"] for b, v in J("coda_site.json")["info"].items()}, win=J("coda_site.json")["win"],
                         test=[dict(band=r["band"], win=r["win"], n=r["n_events"], drop=r.get("drop_per_doubling"), ci=r.get("ci"), slope=r.get("slope")) for r in cw["result"]]),
               eq=dict(site=G, n_eq={b: v["n_eq"] for b, v in eqs["eq"].items()}, split_half={b: v["site_split_half"] for b, v in eqs["eq"].items()},
                       split_max_diff={b: v["site_split_max_diff"] for b, v in eqs["eq"].items()}, vs_freeN={b: v["site_vs_freeN"] for b, v in eqs["eq"].items()},
                       heldout={b: v["heldout_after"] for b, v in eqs["eq"].items()}),
               versions=versions, gain=gain, panh_meta=PANH_META, near=near,
               fit2={b: dict(K=v["K"], Q=v["Q"], n_cens=v["n_cens"], n_rows=v["n_rows"], n_events=v["n_events"]) for b, v in m2["model"].items()},
               check={b: dict(raw=v["raw"], after=v["after"], std_raw=v["std_raw"], std_after=v["std_after"], n_events=v["n_events"],
                              by_station={k.split(".")[1]: x for k, x in v["by_station"].items()}) for b, v in chk.items()},
               trade=trade, n_spectra=int(len(S)))
    json.dump(out, open(os.path.join(HERE, "data", "pathsite.json"), "w"), separators=(",", ":"))
    print("wrote", os.path.getsize(os.path.join(HERE, "data", "pathsite.json")) // 1024, "KB")
    print(json.dumps(versions)); print(cs)


if __name__ == "__main__":
    main()
