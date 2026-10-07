# Concatenate all raw per-station QuakeXNet detections into one parquet (per year, then merged)
import glob,sys,pandas as pd
from concurrent.futures import ProcessPoolExecutor
COLS=['station','class','auc','mean_prob','max_prob','start_time','end_time']
def load(y):
    fs=sorted(glob.glob(f'logs/mt_rainier_detections/{y}????_0000_{y}????_2359/*.csv'))
    out=[]
    for f in fs:
        try: x=pd.read_csv(f,usecols=COLS); out.append(x) if len(x) else None
        except Exception as e: pass
    d=pd.concat(out,ignore_index=True)
    for c in ['start_time','end_time']: d[c]=pd.to_datetime(d[c],utc=True,format='ISO8601')
    d['station']=d.station.astype('category'); d['class']=d['class'].astype('category')
    d.to_pickle(f'data/label_rules/raw_{y}.pkl'); return y,len(fs),len(d)
with ProcessPoolExecutor(8) as ex:
    for r in ex.map(load,range(2010,2027)): print(r,flush=True)
