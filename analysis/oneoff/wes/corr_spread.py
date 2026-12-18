# Per-station spread of the coda ratios behind the method-3 corrections (AmpLoc get_coda_corr, same inputs as calc-corrections).
import os, sqlite3, pickle, yaml, numpy as np
os.environ["WORKING_DIR"] = "/home/ak287/pnw_seismic_event_detection/src/amploc-1.0.0"
from obspy import UTCDateTime
from amploc.lib.calc.amp_correct import get_coda_corr, get_quakes
from amploc.lib.utils.amp_db_tools import get_db_connection
cfg = yaml.safe_load(open(os.environ["WORKING_DIR"] + "/config/rainier_config_full.yaml"))
cnx = get_db_connection(os.environ["WORKING_DIR"] + "/data/rainier/amp_rainier.db"); cnx.row_factory = sqlite3.Row
sta = cnx.execute("select sta_list from coda_corr_method where method_key=3").fetchone()[0].split()
md = dict(sta_list=sta, s2n=cfg["s2n"], inner_radius=cfg["corr_min_radius"], outer_radius=cfg["corr_max_radius"], elapsed_time=cfg["corr_elapsed_time"],
          freq=[3, 6], window_length=cfg["window_length"], avtype="reference", ref_sta=cfg["ref_sta"], coeff=cfg["coeff"],
          start_time=UTCDateTime(cfg["corr_start_date"]), end_time=UTCDateTime(cfg["corr_end_date"]))
evid, la, lo, dep, t = get_quakes(cnx, cfg["grid_center_lat"], cfg["grid_center_lon"], inner_radius=md["inner_radius"], outer_radius=md["outer_radius"], start_time=md["start_time"], end_time=md["end_time"])
print("quakes", len(evid))
out = {}
for f in [3, 6]:
    ratio, times, el, med, n, info = get_coda_corr(evid, f, md, cnx)
    out[f] = dict(ratio=ratio, med=med, n=n, info=info)
    print(f, type(ratio), np.shape(ratio), type(med), np.shape(med), type(info), (info[:3] if isinstance(info, list) else info))
pickle.dump(dict(out=out, sta=sta, evlat=la, evlon=lo, evt=t), open("corr_spread.pkl", "wb"))
