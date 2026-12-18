# "How the events were located": ENVELOC and AmpLoc, as they were run for the Rainier Surface Event Atlas.
# Reads only existing files (nothing is re-located):
#   dashboard/web/data.json                 station coordinates, basemap georeference, atlas run counts
#   dashboard/web/basemap_{light,dark}.jpg  hillshade basemap (cropped as in dashboard/station_map)
#   data/detection_gpu/run_log.csv          the real station set of one month, used for the demos
# The method parameters written into the page were read from:
#   src/locate_events.py (ENVELOC preprocessing), ~/enveloc/enveloc/core.py + xcorr_utils.py + xloc_utils.py
#   (XCOR defaults, pair weights, misfit), src/run_amploc_batch.py and
#   src/amploc-1.0.0/config/rainier_config_full.yaml (AmpLoc run 120), src/locate/amploc_fast.py (the fit),
#   dashboard/build_data.py (how the atlas picked one AmpLoc solution per event).
import base64, io, json, math, os
import pandas as pd
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
P = lambda *a: os.path.join(ROOT, *a)
HERE = os.path.dirname(os.path.abspath(__file__))

D = json.load(open(P('dashboard/web/data.json')))
S, G, stats = D['S'], D['geo'], D['stats']
coord = {n + '.' + s: (la, lo, el) for n, s, la, lo, el in zip(S['net'], S['sta'], S['lat'], S['lon'], S['elev'])}

DEMO_MONTH = '201908'
L = pd.read_csv(P('data/detection_gpu/run_log.csv'), dtype=str)
ok = L[(L.status == 'ok') & (L.tag.str[:6] == DEMO_MONTH)]
ids = sorted((ok.net + '.' + ok.sta).unique())
ids = [i for i in ids if i != 'UW.LON']          # LON sits on the LO2 pier; enveloc ignores pairs closer than 0.1 km
stations = [dict(id=i, sta=i.split('.')[1], lat=coord[i][0], lon=coord[i][1], el=coord[i][2]) for i in ids]

CROP = (600, 500, 1520, 1250)
def crop(name):
    im = Image.open(P(f'dashboard/web/basemap_{name}.jpg')).crop(CROP)
    b = io.BytesIO(); im.save(b, 'JPEG', quality=78, optimize=True, progressive=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()

data = dict(geo=dict(z=G['z'], x0=G['x0'], y0=G['y0'], cx=CROP[0], cy=CROP[1], w=CROP[2] - CROP[0], h=CROP[3] - CROP[1]),
            summit=G['summit'], stations=stations, month=f'{DEMO_MONTH[:4]}-{DEMO_MONTH[4:]}',
            stats={k: stats[k] for k in ('total', 'su_total', 'env_total', 'env_su', 'env_px', 'amp_attempted',
                                          'amp_events', 'amp_good', 'amp_rows', 'amp_edge')},
            amp_freq=stats.get('amp_freq', {}))
T = open(os.path.join(HERE, 'template.html'), encoding='utf-8').read()
html = (T.replace('/*__DATA__*/', json.dumps(data, separators=(',', ':')))
         .replace('__BASE_LIGHT__', crop('light')).replace('__BASE_DARK__', crop('dark')))
open(os.path.join(HERE, 'index.html'), 'w', encoding='utf-8').write(html)
print('stations', len(stations), 'bytes', len(html))
