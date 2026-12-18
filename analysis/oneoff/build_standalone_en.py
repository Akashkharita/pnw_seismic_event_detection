"""Standalone index.html: the claude.ai dashboard page (dash_page.html) with its data/*.csv embedded and a small
stand-in for the dashboard's `dash` API, theme tokens and d3, so it opens in any browser."""
import os, json, glob

HERE = "/home/ak287/pnw_seismic_event_detection/dashboard/model_report_card"
page = open(os.path.join(HERE, "dash_page_en.html")).read().replace('<meta name="dash-one-writer">', "")
data = {os.path.basename(p)[:-4]: open(p).read() for p in sorted(glob.glob(os.path.join(HERE, "data", "*.csv")))}

HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model Report Card</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap">
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.8.5/d3.min.js"></script>
<style>
  :root {
    --color-fg: #1d2127; --color-fg-muted: #5d6673; --color-bg: #f6f7f9; --color-panel: #ffffff; --color-border-line: #dde1e7;
    --color-ok: #1f7a4d; --color-warn: #a86400; --color-bad: #b42318;
    --cds-chart-muted: #b9c0ca; --cds-chart-grid: #eceff3; --cds-chart-axis: #a3abb6; --cds-chart-reference: #7d8794;
    --cds-chart-status-critical: #d92d20; --cds-surface-popover: #ffffff; --cds-border: #dde1e7; --cds-text-secondary: #5d6673;
    --cds-shadow-popover: 0 4px 16px rgba(20, 30, 45, .12);
    --font-anthropic-sans: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
    --font-anthropic-serif: "Source Serif 4", Georgia, "Times New Roman", serif;
    --cds-font-size-caption: 12.5px; --cds-font-size-body: 15px; --cds-font-size-heading: 19px; --cds-font-size-title: 34px;
    --cds-font-weight-medium: 600;
    --cds-gap-xs: 4px; --cds-gap-sm: 8px; --cds-gap-md: 16px; --cds-gap-lg: 24px; --cds-gap-xl: 40px;
    --cds-pad-xs: 4px; --cds-pad-sm: 8px; --cds-pad-md: 12px; --cds-pad-lg: 20px; --cds-radius: 8px;
    --cds-dur-slow: 400ms; --cds-ease-out: cubic-bezier(.2, .7, .2, 1);
    color-scheme: light;
  }
  @media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
    --color-fg: #e8eaee; --color-fg-muted: #9aa3b0; --color-bg: #14171c; --color-panel: #1c2027; --color-border-line: #2c323c;
    --color-ok: #4cc38a; --color-warn: #e0a243; --color-bad: #f97066;
    --cds-chart-muted: #5b6370; --cds-chart-grid: #262b33; --cds-chart-axis: #5b6370; --cds-chart-reference: #8a93a0;
    --cds-chart-status-critical: #f97066; --cds-surface-popover: #232831; --cds-border: #353c47; --cds-text-secondary: #9aa3b0;
    --cds-shadow-popover: 0 4px 16px rgba(0, 0, 0, .4); color-scheme: dark; } }
  body { margin: 0; background: var(--color-bg); color: var(--color-fg); font-family: var(--font-anthropic-sans); font-size: var(--cds-font-size-body); }
  #dash-root { padding-block: 32px 48px; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
  .dash-skeleton { background: var(--cds-chart-grid); border-radius: var(--cds-radius); }
  [hidden] { display: none !important; }
</style>
<script>
  window.__DATA__ = __DATA_JSON__;
  (function () {
    const dark = matchMedia('(prefers-color-scheme: dark)').matches;
    const draws = {};
    const parsed = {};
    window.dash = {
      colors: dark ? ['#6ea8fe', '#f0a35e', '#5fd0a4', '#c49bf5', '#f47e9a', '#7fd3e6', '#d8c35a', '#a3abb6']
                   : ['#2563c9', '#c46a14', '#13866a', '#7c4dc4', '#c43d63', '#1b8aa6', '#9a7f10', '#6b7480'],
      data(id) {
        if (!(id in window.__DATA__)) return { status: 'missing', data: [] };
        parsed[id] = parsed[id] || d3.csvParse(window.__DATA__[id]);
        return { status: 'ok', data: parsed[id], columns: parsed[id].columns };
      },
      draw(name, fn) { draws[name] = fn; },
      onData(fn) { fn(); },
    };
    const run = () => Object.entries(draws).forEach(([n, fn]) => document.querySelectorAll(`[data-draw="${n}"]`).forEach((el) => fn(el)));
    window.addEventListener('load', run);
    let t; window.addEventListener('resize', () => { clearTimeout(t); t = setTimeout(run, 150); });
  })();
</script>
</head>
<body>
<div id="dash-root">
"""
html = HEAD.replace("__DATA_JSON__", json.dumps(data)) + page + "\n</div>\n</body>\n</html>\n"
open(os.path.join(HERE, "index_en.html"), "w").write(html)
print("wrote index_en.html", len(html))
