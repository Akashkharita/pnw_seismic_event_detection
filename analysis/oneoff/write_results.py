import csv
from datetime import datetime
from zoneinfo import ZoneInfo
IN='/data/wsd01/ak287/source/epoch/audit/web_verify/to_verify.csv'
OUT='/data/wsd01/ak287/source/epoch/audit/web_verify/results.csv'
PT=ZoneInfo('America/Los_Angeles')
PNSN11='https://assets.pnsn.org/volcanoes/rainier/RainRockFall/welcome.html'
SPOK='https://www.spokesman.com/stories/2011/jun/29/unusually-large-avalanches-mount-rainier/'
IMG11='https://mountainguides.com/wordpress/2011/06/30/mt-rainier/rock-avalanche-on-nisqually-glacier/'
EXO='https://pnsn.org/earthquakes/exotic-events'
TAY='https://turns-all-year.com/forum/index/random-tracks/48220-huge-avalanche-rockfall-on-rainier?start=12'
PNSN_WIN_Q='for periods when PNSN staff characterized seismic signals as being typical of moderate to large rock falls.'
NOIND='Not independent: morageology.com is the NPS park-geologist event database that the mora* reference list comes from.'
R={}
def s(i,match,urls='',st='',q='',loc='',conf='',notes=''):
    R[i]=dict(match=match,source_url=' | '.join(urls) if isinstance(urls,list) else urls,source_type=st,quote=q,location_in_source=loc,confidence=conf,notes=notes)
# ---- references
s('esec62','supported',['https://www.heraldnet.com/news/climber-missing-after-rainier-avalanche/','https://mountainguides.com/wordpress/?p=678'],'news; blog (guide service)',
  'At about 4:45 a.m. Saturday, several climbing teams were overtaken by the slab avalanche that occurred at 12,500-foot level',
  'Ingraham Direct route / Ingraham Glacier headwall, ~12,500 ft','high',
  't0 = 04:34 PDT 5 Jun 2010; Herald (AP) says ~4:45 a.m.; IMG blog: "relatively large dry soft slab avalanche ran more than 1000 vertical feet" on the Ingraham Glacier; 11 climbers caught, 1 missing.')
s('esec83','supported',[PNSN11,SPOK,IMG11,TAY],'other (PNSN web page); news; blog',
  '(09:37 PDT) followed by a much larger and longer lasting strange signal at 16:41 UTC.',
  'Nisqually Cleaver / Nisqually Glacier','high',
  't0 = 09:40 PDT 24 Jun 2011, matches PNSN 16:41 UTC signal. PNSN is seismic interpretation (likely same lineage as ESEC); eyewitness: forum webcam images 9:40am Jun 22 vs Jun 25 "before/after the avalanche"; Spokesman: rockfalls since Friday (Jun 24).')
s('esec25','supported',[PNSN11,SPOK,EXO],'other (PNSN web page); news',PNSN_WIN_Q,
  'Nisqually Cleaver / Nisqually Glacier','medium',
  't0 = 08:20 PDT 25 Jun 2011. PNSN lists the 2011/06/25 12Z (12-24 UTC) webicorder window as containing moderate-large rockfalls; not individually timed. Spokesman: several rockfalls since Fri, biggest Sat afternoon.')
s('esec26','supported',[TAY,SPOK,PNSN11],'blog (public forum); news; other (PNSN)',
  'More debris came down around 4pm on June 25, which can be seen in the next clear webcam view at 6:10pm',
  'Nisqually ice cliff / Nisqually Glacier','high',
  't0 = 16:04 PDT 25 Jun 2011 matches "around 4pm"; Spokesman: "The one that let loose Saturday afternoon was the biggest."; PNSN links video dated afternoon of June 25.')
s('esec27','supported',[PNSN11,EXO],'other (PNSN web page)',PNSN_WIN_Q,'Nisqually Cleaver / Nisqually Glacier','medium',
  't0 = 18:28 PDT 25 Jun 2011; falls in PNSN 2011/06/26 00Z (00-12 UTC) window listed as containing rockfalls; not individually timed.')
s('esec28','supported',[SPOK,PNSN11],'news; other (PNSN)','Another avalanche hit Monday.','Mount Rainier (Nisqually episode; place not restated)','medium',
  't0 = 11:56 PDT Mon 27 Jun 2011; Spokesman (29 Jun) reports an avalanche Monday; PNSN 2011/06/27 12Z window listed.')
s('esec118','supported',[EXO,IMG11],'other (PNSN); blog (guide service)','"Large ice/rock avalanches" at Mount Rainier, Jun-Jul, 2011','Mount Rainier (Nisqually)','low',
  't0 = 20:42 PDT 28 Jun 2011. Episode-level support only: no PNSN sample window for 28/29 Jun; IMG (30 Jun) says rock/ice fall came down the Nisqually over the previous week.')
s('esec29','supported',[PNSN11,EXO],'other (PNSN web page)',PNSN_WIN_Q,'Nisqually Cleaver / Nisqually Glacier','medium',
  't0 = 16:30 PDT 1 Jul 2011; in PNSN 2011/07/01 12Z window; not individually timed.')
s('esec119','supported',[EXO],'other (PNSN)','"Large ice/rock avalanches" at Mount Rainier, Jun-Jul, 2011','Mount Rainier','low',
  't0 = 09:25 PDT 2 Jul 2011. Episode-level only; no PNSN sample window covers 2 Jul 16 UTC.')
s('esec30','supported',[PNSN11,EXO],'other (PNSN web page)',PNSN_WIN_Q,'Nisqually Cleaver / Nisqually Glacier','medium',
  't0 = 17:07 PDT 2 Jul 2011; in PNSN 2011/07/03 00Z window; not individually timed.')
s('esec120','supported',[PNSN11,EXO],'other (PNSN web page)',PNSN_WIN_Q,'Nisqually Cleaver / Nisqually Glacier','medium',
  't0 = 15:23 PDT 6 Jul 2011; in PNSN 2011/07/06 12Z window; not individually timed.')
s('esec82','supported',['https://pnsn.org/blog/ice-avalanches-on-cascade-volcanoes',EXO],'blog (PNSN)',
  'The main event starts at about 13:39:49.5 UT (05:39 AM PST).','near top of Nisqually Glacier, above the Nisqually Cleaver','high',
  'Exact time match. PNSN later update re-interprets as ice/rock fall with a separate (possibly differently timed) wet snow avalanche to the Nisqually terminus. morageology eid 142 dates it 2014-02-28 (likely observation date).')
s('esec32','supported',['https://www.usgs.gov/news/small-debris-flows-observed-tahoma-creek-mount-rainier-national-park','https://nps.gov/mora/learn/news/westside-road-outburst-flood.htm','https://pnsn.org/blog/2015/08/21/summer-rockfall-time-yet-again'],'other (USGS); NPS; blog (PNSN)',
  'On August 13, a series of small debris flows rumbled down Tahoma Creek, in Mount Rainier National Park.','Tahoma Creek (South Tahoma Glacier outburst)','high',
  't0 = 09:49 PDT; USGS: "The debris flow signal starts at ~9:50 AM PDT"; NPS: outburst flood and debris flow "beginning at approximately 9:40 am".')
s('esec36','supported',['https://pnsn.org/blog/2015/08/21/summer-rockfall-time-yet-again'],'blog (PNSN)',
  'On Aug 19, 2015 at 11:49:53 AM PDT a seismic event at Mount Rainier ... recognized the event to be a large rock fall','rock fall scar on or near the Success Cleaver (park geologist)','high',
  'Exact time match (t0 11:49:50 PDT). Auto-located as M3.2 quake, re-classified by analysts. PNSN is seismological, not eyewitness; scar identified by park geologist.')
s('esec128','supported',['https://bendbulletin.com/?p=685358','https://snowbrains.com/mount-rainier-icefall-unsurvivable'],'news (Seattle Times via Bend Bulletin); blog',
  'Seismograms show evidence of a large ice or rockfall event just before 10:40 p.m.','Ingraham Glacier, ice across Disappointment Cleaver route','high',
  't0 = 22:38 PDT 6 Jul 2018; article: "The initial collapse likely took place on July 6." Guided party found debris next morning.')
s('esec178','supported',['https://www.nps.gov/mora/learn/news/tahoma-creek-debris-flow-august-2019.htm','https://www.king5.com/article/news/debris-flow-carrying-mud-rocks-closes-mount-rainier-park-road/281-9230c0d0-3089-4013-a965-91b582f72dc7'],'NPS; news',
  'The flow, which carried mud, sediment, and rocks downstream, happened Monday between 6:48 p.m. and 7:58 p.m.','Tahoma Creek, SW side of park','high',
  't0 = 18:44 PDT 5 Aug 2019, 4 min before stated 6:48 pm start (multi-surge sequence).')
s('esec175','supported',['https://www.morageology.com/geoEvent.php?eid=149'],'NPS (park geologist database)',
  'Debris Flow detected by seismic/RSAM system at 17:49:30 PDT (00:49:30 UTC). Confirmed in the field by S. Beason.','South Tahoma Glacier / Tahoma Creek','low',
  't0 = 17:43 PDT 26 Sep 2019 (6 min before RSAM detection). Only source found; NPS geologist database, not independent news; no press coverage found.')
for i in ['logR8','logR9','logR10','logR11','logR15']:
    s(i,'none',notes='Nothing found (park largely closed spring 2020; no NWAC/news/climbing-blog report found for this date).')
s('esec176','none',notes='No report of a Carbon Glacier avalanche around 9 Apr 2020 found.')
s('esec177','none',['https://www.sciencebase.gov/catalog/item/6a3970ab1ba49b4f9d9e137e'],'other (USGS data release = ESEC itself)','','','',
  'Only the ESEC/USGS ScienceBase listing itself ("16 July 2020 rock and ice fall on Liberty Cap Glacier") - not independent. Climbing-ranger blog July 2020 has no north-side icefall report; morageology lists 2020-07-16 Van Trump Creek hydrologic anomaly (south side, different type).')
s('logR36','none',notes='Nothing for 25/26 Nov 2020; NWAC obs of avalanches near Mazama Ridge dated 28 Nov 2020 (search result only, not opened) - different date, not counted.')
s('logR37','none',notes='No avalanche report for 12 Jan 2021 found.')
s('esec179','none',notes='No independent report of a Sunset Amphitheater avalanche on 11 Mar 2021 found (news, NWAC, PNSN searched).')
for i in ['esec290','esec291']:
    s(i,'none',notes='No report of a Nisqually ice fall on 13 Sep 2021; climbing-ranger blog has posts only on 11 and 22 Sep 2021, neither mentions Nisqually icefall.')
s('logR93','none',notes='Flow-log mentions a video by Jost; no public video/news found on YouTube or news searches.')
for i in ['logR109','logR111','logR113']:
    s(i,'none',notes='No avalanche report found for this date.')
s('logR114','none',notes='A search result pointed to an NWAC public obs (13 Jan 2022, natural size-2 wet loose slides below Panorama Point, ~4 km S of event) but the page returned 404, so not counted; would be date-only at best.')
for i in ['logR121','logR122','logR123','logR124','logR125','logR126','logR127','logR128','logR129','logR130']:
    s(i,'none',notes='No public report found for this date.')
R['logR123']['notes']+=' KIRO7 (15 Jul 2022) video of a big avalanche on "Tuesday" (=12 Jul 2022) does not match this date.'
R['logR124']['notes']+=' Same KIRO7/SnowBrains mid-July 2022 avalanche video is dated to 12 Jul, not 13 Jul.'
s('esec332','none',notes='No report of a Willis Wall ice fall around 28 May 2023 (climbing blog May 2023 ends 25 May).')
s('esec320','supported',['https://www.usgs.gov/data/elevation-difference-products-schematic-flow-path-and-volume-polygons-august-15-2023-debris'],'other (USGS data release)',
  'associated with the August 15, 2023 debris flow in Tahoma Creek at Mount Rainier, Washington.','Tahoma Creek','high',
  't0 = 16:23 PDT 15 Aug 2023. USGS release gives date only; search results also show a USGS paper on its seismic signal and a morageology entry giving ~4:25 pm (not opened).')
s('esec335','none',notes='No report of an Emmons avalanche on 10 Dec 2023 found (only a 5 Dec 2023 atmospheric-river flood entry).')
s('mora42a','contradicted',['https://www.morageology.com/geoEvent.php?eid=42'],'NPS (park geologist database)',
  'looks to me like a large very wet snow and ice avalanche','SE side of upper mountain, possibly Little Tahoma','low',
  't0 = 10:08 PST 21 Feb 2012 matches signal 1 "about 10:08 am PST" in a quoted S. Malone email. Group here is "noise" but the source calls it a probable large wet snow/ice avalanche. '+NOIND)
s('mora42c','supported',['https://www.morageology.com/geoEvent.php?eid=42'],'NPS (park geologist database)',
  '','NE side of mountain','low',
  't0 = 22:21 PST 21 Feb 2012 matches signal 3. Page (paraphrased by fetch tool, no verbatim quote captured): signal 3 about 10:22 pm PST, much smaller, more like an avalanche than a lahar, NE side. '+NOIND)
s('mora35','supported',['https://www.nps.gov/mora/learn/news/westsiderd.htm'],'NPS (news release)',
  'had occurred on the Westside Road at the Dry Creek public parking area','Westside Road at Dry Creek (below Mount Wow)','high',
  'Release dated 16 May 2014: boulders fell "sometime prior to Thursday, May 14", found Thursday afternoon (Thursday was actually 15 May 2014). t0 = 10:09 PDT 15 May - consistent. Separate document from the geology database.')
s('mora138','none',notes='Climbing-ranger blog has no posts after 21 Sep 2018; nothing else found.')
s('mora143','date-only',['https://mountrainierclimbing.blogspot.com/2019/06'],'NPS (climbing rangers blog)',
  'Icefall from the Wilson Headwall has been reaching the altitude of the traverse from The Castle','Fuhrer Finger / Wilson Headwall (next to upper Nisqually)','low',
  'Conditions update posted 2 Jun 2019 describes ongoing icefall and natural rockfall nearby, not a specific event at t0 (09:44 PDT).')
s('mora147','none',notes='No independent report of a Willis Wall avalanche on 13 Aug 2019 (climbing blog Aug 2019 silent).')
s('mora155','none',notes='No report of Wilson Headwall rockfall on 9 Aug 2020 (blog has no posts 8-12 Aug 2020).')
s('mora169','none',notes='Only the morageology entry itself (large avalanche 5:46 am, ~6 min). '+NOIND)
s('mora170','none',notes='Only the morageology entry itself. A WTA trip report dated 24 Feb 2024 (search result, page 403) mentions a large avalanche on the south flank seen from Mildred Point ~1-2 days earlier - not opened, not counted.')
s('mora175','none',notes='Only the morageology entry (skier video ~13:45 on 22 Mar 2025, links a YouTube Short not opened). t0 13:42 PDT would match. '+NOIND)
s('mora182','none',['https://www.kiro7.com/news/local/mt-rainier-national-park-warning-debris-flows-with-atmospheric-river-forecast/LMFL6UZBXNEV5ENWZBOHP6GGAQ'],'news','','','',
  'Only a pre-event warning (KIRO7, 14 Aug 2025: rare atmospheric river "could trigger debris flows"); no report of an actual Kautz Creek flow found apart from morageology.')
s('mora189','supported',['https://volcanoes.usgs.gov/hans-public/notice/DOI-USGS-CVO-2026-07-03T15:22:27+00:00'],'other (USGS CVO notice)',
  'Early on July 3, sensors recorded a minor debris flow in Tahoma Creek at Mount Rainier.','Tahoma Creek (South Tahoma Glacier outburst inferred)','high',
  't0 = 02:38 PDT 3 Jul 2026. Instrumental detection; not confirmed by ground observers at time of notice.')
s('mora190','supported',['https://volcanoes.usgs.gov/hans-public/notice/DOI-USGS-CVO-2026-07-10T16:05:20+00:00'],'other (USGS CVO notice)',
  'On the afternoon of July 7, there was a minor debris flow detected within the Tahoma Creek at Mount Rainier.','Tahoma Creek','high',
  't0 = 13:59 PDT 7 Jul 2026 (afternoon). Instrumental detection.')
# ---- model su
for i in ['v2_523861','v2_252554','v2_438743','v2_258536','v2_233231','v2_124842','v2_116671','v2_329786','v2_47742','v2_3803','v2_79093','v2_12441','v2_97611','v2_452665','v2_330579']:
    s(i,'none',notes='No public report found for this date and place.')
R['v2_359628']=None
s('v2_359628','none',notes='No report found; location (46.756,-122.063) is outside the park near Ashford/Mineral.')
s('v2_8434','none',['https://www.morageology.com/geoEvent.php?eid=98'],'NPS (park geologist database)','','Curtis Ridge','',
  'Nearest event is the Curtis Ridge rockfall dated 22 Aug 2010 (dust cloud coated Camp Schurman) - one week before t0 (21:17 PDT 29 Aug 2010); not a match.')
s('v2_355592','supported',['https://mountrainierclimbing.blogspot.com/2022/06/avalanche-activity-on-emmons-winthrop.html'],'NPS (climbing rangers blog)',
  'Recent snow and wind has caused a significant avalanche cycle on the Emmons-Winthrop Route.','Emmons-Winthrop route; one slide below Camp Schurman on the Winthrop Glacier','low',
  'Post 13 Jun 2022, photos from 11 and 13 Jun; D3 slides. t0 = 17:29 PDT 11 Jun 2022 at 46.90,-121.76 (Winthrop side). Individual slide times not given.')
s('v2_34421','supported',[PNSN11,SPOK],'other (PNSN web page); news',PNSN_WIN_Q,'Nisqually Cleaver / Nisqually Glacier','medium','Same event as esec25 (08:20 PDT 25 Jun 2011); in PNSN 2011/06/25 12Z window.')
s('v2_34316','supported',[PNSN11,SPOK,TAY],'other (PNSN web page); news; blog',
  '(09:37 PDT) followed by a much larger and longer lasting strange signal at 16:41 UTC.','Nisqually Cleaver / Nisqually Glacier','high','Same event as esec83 (09:40 PDT 24 Jun 2011).')
rows=list(csv.DictReader(open(IN)))
cols=['id','list','group','t0','local_date','match','source_url','source_type','quote','location_in_source','confidence','notes']
with open(OUT,'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
    for r in rows:
        t=datetime.fromisoformat(r['t0']).astimezone(PT)
        d=R[r['id']]
        out=dict(id=r['id'],list=r['list'],group=r['group'],t0=r['t0'],local_date=t.strftime('%Y-%m-%d %H:%M %Z'),**d)
        w.writerow(out)
missing=[r['id'] for r in rows if r['id'] not in R]; print('missing',missing, len(rows))
for q in [d['quote'] for d in R.values() if d and d['quote']]:
    if len(q.split())>30: print('LONG',len(q.split()),q)
