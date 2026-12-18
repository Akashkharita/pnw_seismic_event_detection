import sys, os, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, "src/subtype"); import loud_infra as LI
warnings.filterwarnings("ignore")
O = "/data/wsd01/ak287/subtype/infra_scan/long70"
E = pd.read_csv(f"{O}/events.csv")
def one(r):
    p = f"{O}/wave/{r['id']}.npz"
    if not os.path.exists(p): return []
    S = np.load(p, allow_pickle=True)["sites"].item(); out = []
    for q, s in S.items():
        x = np.asarray(s["x"], float); fs = float(s["fs"])
        if np.any(np.std(x, 1) == 0): continue
        x = sosfiltfilt(butter(4, [2, min(10, .45 * fs)], "bandpass", fs=fs, output="sos"), x - x.mean(1, keepdims=True), axis=1)
        exp = r["s_t"] + s["d"] / 0.34; tl = r["tail"]
        T, Sm, P = LI.fk(x, fs, s["ll"], keep=lambda t: -110 < t < -20 or exp - 15 < t < exp + tl)
        sm = Sm.reshape(len(T), -1).max(1); nz = (T > -110) & (T < -20); thr = np.quantile(sm[nz], .95); snr = P / np.median(P[nz])
        bi = [np.unravel_index(m.argmax(), m.shape) for m in Sm]; vv = LI.VEL[[v for _, v in bi]]
        a = (T > exp - 15) & (T < exp + tl)
        out.append(dict(id=r["id"], sta=q, d=s["d"], month=r["month"], n=a.sum(), sem_noise_med=np.median(sm[nz]), thr=thr,
                        sem_ac_max=sm[a].max(), p_sem=(sm[a] > thr).mean(), p_snr=(snr[a] > 2).mean(), snr_max=snr[a].max(),
                        p_vel=((vv[a] >= .3) & (vv[a] <= .42)).mean(), p_all=((sm[a] > thr) & (snr[a] > 2) & (vv[a] >= .3) & (vv[a] <= .42)).sum()))
    return out
with Pool(12) as P: R = pd.DataFrame([x for o in P.map(one, E.to_dict("records")) for x in o])
R.to_csv(sys.argv[1], index=False)
print(R[["sem_noise_med", "thr", "sem_ac_max", "p_sem", "p_snr", "snr_max", "p_vel"]].describe().round(2).to_string())
print("arrays with snr_max>2:", (R.snr_max > 2).sum(), "| sem_ac_max>thr:", (R.sem_ac_max > R.thr).sum(), "| both any:", ((R.snr_max>2)&(R.sem_ac_max>R.thr)).sum(), "of", len(R))
