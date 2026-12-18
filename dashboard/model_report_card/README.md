# Model report card

Old (QuakeXNet v3, station average) vs new (v13 + amplitude + pickers, event-level) classifier.

- `index.html`: open this in any browser (data embedded, d3 and fonts from CDN). Generated: do not edit by hand.
- `dash_page.html`: the page source, as used by the live claude.ai dashboard https://claude.ai/artifact/YQuQLvdDagfWFbPFr9MMN5
- `data/*.csv`: the tables behind every number.

Rebuild:

    OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/dash_data.py dashboard/model_report_card/data
    python3 dashboard/model_report_card/build_standalone.py

`dash_data.py` reads the fair-eval reports `/data/wsd01/ak287/event_net/fair_v6.txt`, `fair_v13.txt` and
`/data/wsd01/ak287/event_net_v3/fair_v3.txt`.
