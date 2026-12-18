# Presentation book: existing dashboards arranged as pages, in committee-talk order.
# Nothing is recomputed. Each source dashboard is COPIED into pages/ (originals untouched) with a small
# script added that (a) shows only one section when the page is opened as file.html#<section-id>,
# and (b) forwards PageUp/PageDown/arrow keys to the book so a clicker works while the page has focus.
# Add a page: append one dict to PAGES (chapter, title, note, src, section or None). Then run this file.
import os, re, json, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
DASH = os.path.dirname(HERE)

CHAPTERS = [
    ('1', 'The QuakeXNet catalog'), ('2', 'Problem with the explosions'), ('3', 'Problem with the association'),
    ('4', 'Fixing the association'), ('5', 'The new model'), ('6', 'Event-level features'), ('7', 'Final labels'),
    ('8', 'Location'), ('9', 'Magnitude'), ('10', 'Final output'), ('11', 'Precursors'), ('12', 'Seasons and trends'),
    ('13', 'Glaciers'), ('14', 'LF earthquakes'), ('15', 'Clustering approaches'), ('16', 'Source features'),
]

PAGES = [
    dict(ch='1', title='From raw streams to an event label', src='book/src/flowchart.html', sec=None,
         note='The processing pipeline at a glance.'),
    dict(ch='1', title='QuakeXNet on Rainier: detection, stations and the first catalog', src='book/src/intro.html', sec=None,
         note='Four slides: how one station detects, where it ran, the v1 catalog, the seasons.'),
    dict(ch='1', title='Where the model ran: stations, 2010–2025', src='station_map/index.html', sec=None,
         note='41 stations, 94,211 station-days. Press play.'),
    dict(ch='1', title='Each station sends a continuous stream', src='labelling/index.html', sec='s1',
         note='One real surface event, 20 February 2015.'),
    dict(ch='1', title='A 100-second window slides along, 10 seconds at a time', src='labelling/index.html', sec='s2',
         note='Four class probabilities per window.'),
    dict(ch='1', title='Smooth, then cut out detections', src='labelling/index.html', sec='s3',
         note='Station-level detections from the probability curves.'),
    dict(ch='1', title='Locating events: two ideas, timing and amplitude', src='location_methods/index.html', sec='m1',
         note='ENVELOC and AmpLoc, and how many events each located.'),
    dict(ch='1', title='ENVELOC: how it works, what we changed, what it assumes', src='book/src/enveloc.html', sec=None,
         note='Drag the source on the real station map; press Play all for the four steps.'),
    dict(ch='1', title='AmpLoc: how it works, what we changed, what it assumes', src='book/src/amploc.html', sec=None,
         note='Pick a real event, then step through; in step 2 drag the trial source.'),
    dict(ch='1', title='ENVELOC and AmpLoc side by side', src='location_methods/index.html', sec='m8',
         note='Assumptions, and what each gave the atlas.'),
    dict(ch='1', title='The first catalog: Rainier Surface Event Atlas', src='rainier_atlas.html', sec=None,
         note='Network detections located with ENVELOC and the first AmpLoc run, before the relabel. Click an event to see both locations.'),
    dict(ch='2', title='Do v1 explosions behave like blasts?', src='book/src/explosions.html', sec=None,
         note='Hour, weekday and place of v1 px against analyst-confirmed PNSN explosions; how many can be blasts.'),
    dict(ch='2', title='So what are v1 explosions?', src='book/src/px_what.html', sec=None,
         note='Vote ties, weak votes, waveforms and phase pickers: mostly small surface events.'),
    dict(ch='2', title='Why did v1 say px, and what did it cost?', src='book/src/px_cost.html', sec=None,
         note='The px share follows the network; counted as su, summit px change the 15-year rise.'),
    dict(ch='3', title='Problem with the association', src='book/src/association.html', sec=None,
         note='The 5–40 s window problem, how v1 grouped detections, why peaks are the better clock, and ghost events.'),
    dict(ch='4', title='Fixing the association', src='book/src/assoc_fix.html', sec=None,
         note='Peak-time grouping, SNR-weighted votes and a ghost merge: event time, labels and ghosts before and after.'),
    dict(ch='5', title='The new model: retraining QuakeXNet', src='book/src/new_model.html', sec=None,
         note='Onsets anywhere fixed the position problem, broke the summit; the cause was missing short surface events.'),
    dict(ch='6', title='Event-level features: one label per event', src='book/src/event_level.html', sec=None,
         note='Combining all stations, amplitude pattern and phase picks: most of the labelling gain, and its limits.'),
    dict(ch='7', title='From classifier to final labels', src='book/src/final_labels.html', sec=None,
         note='Explosions that are not blasts: a distant-earthquake flag and a blast score, then the final labels and the PNSN check.'),
    dict(ch='8', title='Location: where the events are', src='book/src/location.html', sec=None,
         note='Median of three onset methods, coverage, accuracy against PNSN, a calibrated 90% radius, and the limits of the test.'),
    dict(ch='9', title='Magnitude: how big the events are', src='book/src/magnitude.html', sec=None,
         note='Distance-corrected local magnitude, a hidden anchor drift and its fix, the ComCat check, and the limits.'),
    dict(ch='10', title='Final output: the catalog', src='book/src/final_output.html', sec=None,
         note='Pipeline in numbers, what a row holds, first vs final catalog, how to use it safely, and what comes next.'),
    dict(ch='11', title='Precursors: do big surface events announce themselves?', src='book/src/precursors.html', sec=None,
         note='Small events before big rock and ice failures: the rise, checks against hearing, distance and weather, and St Helens.'),
    dict(ch='12', title='Seasons and trends: over the year and over 15 years', src='book/src/seasonal.html', sec=None,
         note='The seasonal cycle, why raw counts mislead, the 2022 drop explained, a flank shift that was the station set, and weather.'),
    dict(ch='13', title='Glaciers: what the catalog can say glacier by glacier', src='book/src/glaciers.html', sec=None,
         note='Where surface events sit on the glaciers, location vs glacier size, apparent trends that were the station set, and the snouts.'),
    dict(ch='14', title='Low-frequency earthquakes near the summit', src='book/src/lf.html', sec=None,
         note='Shallow summit earthquakes that look like surface events: depth, spectra, features, and a review score.'),
    dict(ch='15', title='Clustering surface events: towards event types', src='book/src/clustering.html', sec=None,
         note='Embedding vs physical features, a two-group split, supervised types, and infrasound for rock and ice falls.'),
    dict(ch='16', title='Source features, step 1: removing the road and the room', src='book/src/source.html', sec=None,
         note='Path + site model on band amplitudes: why the first fit failed, coda site terms, a censored fit, the held-out test and what is left.'),
    dict(ch='16', title='Source features, steps 2-4: sensor periods, source numbers, honest tests, clusters, blind and infrasound checks', src='book/src/source2.html', sec=None,
         note='Full response and site terms per sensor period; ten source numbers; episode-held-out tests; clustering finds a mass-movement group; blind test on re-aligned NPS events; infrasound check.'),
    dict(ch='16', title='Source features, step 5: are the clusters different sources? (literature review and four checks)', src='book/src/source3.html', sec=None,
         note='32 studies reviewed; gap statistic, synthetic truth, infrasound/season/weather, noise and station-half controls: one real direction, no separate boxes.'),
]

INJECT = r"""
<script>
(function(){
  var id = window.__BOOK_SEC__ || decodeURIComponent((location.hash || '').slice(1));
  function isolate(){
    var t = id && document.getElementById(id);
    if (!t) return;
    var n = t;
    while (n && n.parentElement && n !== document.body) {
      Array.prototype.forEach.call(n.parentElement.children, function(c){
        if (c !== n && !/^(SCRIPT|STYLE|LINK|TEMPLATE)$/.test(c.tagName)) c.style.display = 'none';
      });
      n = n.parentElement;
    }
    window.scrollTo(0, 0);
    window.dispatchEvent(new Event('resize'));
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', isolate); else isolate();
  window.addEventListener('load', function(){ setTimeout(isolate, 50); });
  document.addEventListener('keydown', function(e){
    var k = e.key;
    if (k === 'PageDown' || k === 'PageUp' || ((k === 'ArrowRight' || k === 'ArrowLeft') && e.altKey)) {
      e.preventDefault(); parent.postMessage({book: k === 'PageUp' || k === 'ArrowLeft' ? 'prev' : 'next'}, '*');
    }
  }, true);
})();
</script>
"""

HEAD = '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1">\n'

def copy_page(src):
    name = re.sub(r'[^a-z0-9]+', '_', src.replace('/index.html', '').replace('.html', '').lower()).strip('_') + '.html'
    s = open(os.path.join(DASH, src), encoding='utf-8').read()
    if not s.lstrip().lower().startswith('<!doctype'):
        s = HEAD + '</head>\n<body>\n' + s + '\n</body>\n</html>\n'
    i = s.lower().rfind('</body>')
    s = s[:i] + INJECT + s[i:] if i >= 0 else s + INJECT
    os.makedirs(os.path.join(HERE, 'pages'), exist_ok=True)
    open(os.path.join(HERE, 'pages', name), 'w', encoding='utf-8').write(s)
    return 'pages/' + name

done = {}
for p in PAGES:
    if p['src'] not in done:
        done[p['src']] = copy_page(p['src'])
    p['key'] = os.path.basename(done[p['src']])[:-5]
    p['href'] = done[p['src']] + ('#' + p['sec'] if p['sec'] else '')
    p['source'] = 'dashboard/' + p['src']

# Pages are shown through iframe srcdoc, never as a frame navigation to pages/... (that request hit the university
# sign-in, which cannot run inside a frame), and a fetch of pages/... fails on claude.ai too ("Failed to fetch", 16 Nov).
# So every page is embedded in its book file, and the talk is split into parts to stay under the 16 MB artifact limit.
PARTS = [dict(out='index.html', title='Rainier Catalog Book', chapters={'1'}),
         dict(out='part2.html', title='Rainier Catalog Book, Part 2', chapters={'2', '3', '4', '5', '6', '7', '8'}),
         dict(out='part3.html', title='Rainier Catalog Book, Part 3', chapters={c for c, _ in CHAPTERS} - {'1', '2', '3', '4', '5', '6', '7', '8'})]
T = open(os.path.join(HERE, 'template.html'), encoding='utf-8').read()
for part in PARTS:
    pp = [p for p in PAGES if p['ch'] in part['chapters']]
    keys = {p['key'] for p in pp}
    blobs = []
    for src, rel in done.items():
        key = os.path.basename(rel)[:-5]
        if key not in keys: continue
        html = open(os.path.join(HERE, rel), encoding='utf-8').read()
        blobs.append('<script type="application/json" id="src-%s">%s</script>' % (key, json.dumps(html, ensure_ascii=False).replace('</', '<\\/')))
    book = dict(chapters=[dict(id=c, title=t) for c, t in CHAPTERS if c in part['chapters']], fetch=[],
                pages=[{k: p.get(k) for k in ('ch', 'title', 'note', 'key', 'sec', 'source')} for p in pp])
    out = (T.replace('<title>Rainier Catalog Book</title>', '<title>%s</title>' % part['title'])
            .replace('/*__BOOK__*/', json.dumps(book, ensure_ascii=False)).replace('<!--__SOURCES__-->', '\n'.join(blobs)))
    open(os.path.join(HERE, part['out']), 'w', encoding='utf-8').write(out)
    print(part['out'], len(pp), 'pages,', len(blobs), 'sources,', round(len(out.encode()) / 1e6, 2), 'MB')
