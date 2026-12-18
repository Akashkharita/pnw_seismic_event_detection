"""Inline data + basemaps into one self-contained HTML that opens from disk (file://)."""
import base64, os, sys
src = sys.argv[1]; out = sys.argv[2]
s = open(os.path.join(src, 'index.html')).read()
d = open(os.path.join(src, 'data.json')).read()
ev = open(os.path.join(src, 'events.b64.txt')).read().strip()
b = {n: base64.b64encode(open(os.path.join(src, f'basemap_{n}.jpg'), 'rb').read()).decode() for n in ('light', 'dark')}
s = s.replace("fetch('data.json').then(r => r.json())", "Promise.resolve(JSON.parse(document.getElementById('d-json').textContent))")
s = s.replace("fetch('events.b64.txt').then(r => r.text())", "Promise.resolve(document.getElementById('d-ev').textContent)")
s = s.replace("'basemap_light.jpg'", "'data:image/jpeg;base64," + b['light'] + "'").replace("'basemap_dark.jpg'", "'data:image/jpeg;base64," + b['dark'] + "'")
assert s.count('data:image/jpeg') == 2 and 'fetch(' not in s
head = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n')
i = s.index('<div class="wrap">')
s = (head + s[:i] + '</head>\n<body>\n<script type="application/json" id="d-json">' + d + '</script>\n'
     '<script type="text/plain" id="d-ev">' + ev + '</script>\n' + s[i:] + '\n</body>\n</html>\n')
open(out, 'w').write(s)
print(out, round(os.path.getsize(out) / 1e6, 1), 'MB')
