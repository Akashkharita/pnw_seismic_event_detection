"""PhD physics lab, E6 (5 Dec 2026): do the largest mass movements carry long-period (10-30 s) signal for a force inversion?

A force-history inversion (Ekstrom & Stark 2013; Allstadt 2013) needs the 10-100 s ground motion of the sliding mass
above noise on broadband stations. Check: every mass-movement reference and 40 random point sources (control) on the
broadband channels (BH?/HH? with a flat response to >= 30 s) of full_net/wave_multi: response removed with obspy
(pre-filter 0.01-0.02 ... 8-10 Hz, water level 60), displacement and velocity band-passed 0.033-0.1 Hz (10-30 s);
SNR = max |x| in -20..+300 s over the RMS of -115..-30 s (3x RMS ~ peak of noise).
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/lp_check.py
Out: W/physics_lab/lp_check.csv, lp_check.json
"""
import os, sys, json, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
W = P.W; O = os.path.join(W, "physics_lab"); WM = os.path.join(W, "full_net", "wave_multi"); ES = os.path.join(W, "env_store")


def one(r):
    warnings.filterwarnings("ignore")
    import obspy
    from obspy import read_inventory, UTCDateTime
    z = np.load(os.path.join(WM, f"{r['id']}.npz"), allow_pickle=True); t_start = pd.Timestamp(str(z["start"]))
    off = (pd.Timestamp(r["t0"]) - t_start).total_seconds(); out = []
    for i in range(len(z["data"])):
        ns, cha, fs = str(z["stations"][i]), str(z["channel"][i]), float(z["fs"][i])
        if cha[:2] not in ("BH", "HH"):
            continue
        f = os.path.join(P.RESP_DIR, f"resp_{ns}.xml")
        if not os.path.exists(f):
            continue
        x = np.asarray(z["data"][i], float)
        if len(x) < (off + 200) * fs or np.allclose(x, 0):
            continue
        net, sta = ns.split(".")
        tr = obspy.Trace(x, header=dict(network=net, station=sta, location="*", channel=cha, sampling_rate=fs, starttime=UTCDateTime(t_start.to_pydatetime())))
        try:
            inv = read_inventory(f).select(channel=cha, time=UTCDateTime((t_start + pd.Timedelta(off, "s")).to_pydatetime()))
            loc = [c.location_code for n in inv for s in n for c in s][0]; tr.stats.location = loc
            tr.detrend("demean"); tr.taper(0.05)
            tr.remove_response(inv, output="VEL", pre_filt=(0.01, 0.02, 8, 10), water_level=60)
        except Exception:
            continue
        tr.filter("bandpass", freqmin=0.033, freqmax=0.1, corners=4, zerophase=True)
        y = tr.data; t = np.arange(len(y)) / fs - off
        nz = np.sqrt(np.mean(y[(t >= -115) & (t < -30)] ** 2)); sig = np.abs(y[(t >= -20) & (t <= 300)]).max()
        out.append(dict(id=r["id"], group=r["group"], sta=ns, cha=cha, d_km=float(z["dist"][i]), lp_snr=float(sig / (3 * nz)) if nz > 0 else np.nan,
                        lp_peak_ums=float(sig * 1e6)))
    return out


def main():
    E = pd.read_csv(os.path.join(ES, "events.csv"))
    M = E[E.kind == "mm"]; Pt = E[E.kind == "point"].sample(40, random_state=0)
    with Pool(16) as p:
        R = pd.DataFrame([x for y in p.map(one, pd.concat([M, Pt]).to_dict("records")) for x in y])
    R.to_csv(os.path.join(O, "lp_check.csv"), index=False)
    ev = R.groupby(["id", "group"]).agg(lp_snr_max=("lp_snr", "max"), n_bb=("sta", "size"), n_above=("lp_snr", lambda s: int((s > 1).sum()))).reset_index()
    res = ev.groupby("group").agg(n=("id", "size"), snr_med=("lp_snr_max", "median"), share_any_above=("n_above", lambda s: float((s >= 1).mean())),
                                  share_3plus=("n_above", lambda s: float((s >= 3).mean()))).round(2)
    print(res.to_string()); print(ev.sort_values("lp_snr_max", ascending=False).head(15).round(2).to_string())
    json.dump(dict(by_group=res.to_dict(orient="index"), top=ev.sort_values("lp_snr_max", ascending=False).head(15).round(2).to_dict(orient="records")),
              open(os.path.join(O, "lp_check.json"), "w"), indent=1)
    print("LP_DONE")


if __name__ == "__main__":
    main()
