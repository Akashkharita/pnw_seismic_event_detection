# Station map animation: which stations QuakeXNet ran on, month by month, 2010-2025.
# Reads only existing outputs:
#   data/detection_gpu/run_log.csv            station-days and their run status (ok = model ran)
#   logs/mt_rainier_detections/*/stations_*.json   channel family used for each station-day
#   dashboard/web/data.json                   station coordinates + basemap georeference
#   dashboard/web/basemap_{light,dark}.jpg    hillshade basemap (cropped here)
# Writes dashboard/station_map/index.html (self-contained).
import base64, calendar, io, json, math, os, glob, collections
import pandas as pd
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
P = lambda *a: os.path.join(ROOT, *a)

L = pd.read_csv(P('data/detection_gpu/run_log.csv'), dtype=str)
L = L[(L.status == 'ok') & (L.tag.str[:4] <= '2025')].copy()
L['ns'] = L.net + '.' + L.sta
L['ym'] = L.tag.str[:6]

# channel family per station-day (from the station lists the run used)
chn = {}
for f in glob.glob(P('logs/mt_rainier_detections/2*_2359/stations_*.json')):
    tag = os.path.basename(os.path.dirname(f))
    for s in json.load(open(f)):
        chn[(tag, s['net'] + '.' + s['sta'])] = s['chn']
L['chn'] = [chn.get((t, n), '?') for t, n in zip(L.tag, L.ns)]
FAM = {'BH': 'bb', 'HH': 'bb', 'EH': 'sp', 'EN': 'sm', 'CH': 'sp'}
L['fam'] = L.chn.map(lambda c: FAM.get(c, 'sp'))

months = [f'{y}{m:02d}' for y in range(2010, 2026) for m in range(1, 13)]
mi = {m: i for i, m in enumerate(months)}
ndays = [calendar.monthrange(int(m[:4]), int(m[4:]))[1] for m in months]

D = json.load(open(P('dashboard/web/data.json')))
S, G = D['S'], D['geo']
coord = {n + '.' + s: (la, lo, el) for n, s, la, lo, el in zip(S['net'], S['sta'], S['lat'], S['lon'], S['elev'])}
W = 256 * 2 ** G['z']
mx = lambda lon: (lon + 180) / 360 * W - G['x0'] * 256
my = lambda lat: (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * W - G['y0'] * 256

CROP = (600, 500, 1520, 1250)      # basemap pixels: x0, y0, x1, y1
def crop(name):
    im = Image.open(P(f'dashboard/web/basemap_{name}.jpg')).crop(CROP)
    b = io.BytesIO(); im.save(b, 'JPEG', quality=80, optimize=True, progressive=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()

stations = []
for ns, g in L.groupby('ns'):
    days = [0] * len(months); fam = [''] * len(months)
    for ym, gg in g.groupby('ym'):
        days[mi[ym]] = len(gg); fam[mi[ym]] = gg.fam.mode().iloc[0]
    la, lo, el = coord[ns]
    stations.append(dict(id=ns, x=round(mx(lo) - CROP[0], 1), y=round(my(la) - CROP[1], 1), elev=el,
                         first=g.tag.min()[:8], last=g.tag.max()[:8], n=len(g),
                         d=days, f=''.join({'bb': 'b', 'sp': 's', 'sm': 'm', '': '-'}[x] for x in fam)))
# nudge co-located pairs so both triangles show
seen = collections.defaultdict(int)
for s in sorted(stations, key=lambda s: s['first']):
    k = (round(s['x']), round(s['y']))
    s['x'] += 9 * seen[k]; s['left'] = seen[k] == 0 and any(
        (round(t['x']), round(t['y'])) == k and t is not s for t in stations); seen[k] += 1

summit = (round(mx(G['summit'][1]) - CROP[0], 1), round(my(G['summit'][0]) - CROP[1], 1))
km_px = 1 / (156543.03 * math.cos(math.radians(G['summit'][0])) / 2 ** G['z'] / 1000)  # basemap px per km
data = dict(months=months, ndays=ndays, stations=stations, summit=summit, km=round(km_px, 3),
            w=CROP[2] - CROP[0], h=CROP[3] - CROP[1], total_sd=int(len(L)))

T = open(os.path.join(os.path.dirname(__file__), 'template.html')).read()
html = (T.replace('/*__DATA__*/', json.dumps(data, separators=(',', ':')))
         .replace('__BASE_LIGHT__', crop('light')).replace('__BASE_DARK__', crop('dark')))
open(os.path.join(os.path.dirname(__file__), 'index.html'), 'w').write(html)
print('stations', len(stations), 'station-days', len(L), 'bytes', len(html))
