import sys, re
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
def R(a, b, n):
    global s
    c = s.count(a); assert c == n, (a, c, n); s = s.replace(a, b)
R('id="kya-hai"', 'id="what-it-does"', 1); R('id="imtihaan"', 'id="tests"', 1); R('id="bharosa"', 'id="trust"', 1)
R('data-model="Purana"', 'data-model="old"', 1); R('data-model="Naya"', 'data-model="new"', 1)
i = s.index("  // display-only English names"); j = s.index("  window.rcEn")
s = s[:i] + "  // display names for the data's model values\n  const EN = { old: 'Old', new: 'New' };\n" + s[j:]
R("who === 'Naya'", "who === 'new'", 1)
R("{ name: rcEn('Purana'), color: OLD, get: get('Purana') }, { name: rcEn('Naya'), color: dash.colors[0], get: get('Naya') }",
  "{ name: rcEn('old'), color: OLD, get: get('old') }, { name: rcEn('new'), color: dash.colors[0], get: get('new') }", 2)
R("const S = ['Kamzor', 'Madhyam', 'Strong'];", "const S = ['Weak', 'Mid', 'Strong'];", 1)
R("const S = ['Strong', 'Madhyam', 'Kamzor', 'Kul'];", "const S = ['Strong', 'Mid', 'Weak', 'All'];", 1)
R("const SL = { Strong: 'Strong (≥8 stations)', Madhyam: 'Mid (4–7)', Kamzor: 'Weak (≤3)', Kul: 'All' };",
  "const SL = { Strong: 'Strong (≥8 stations)', Mid: 'Mid (4–7)', Weak: 'Weak (≤3)', All: 'All' };", 1)
R("a.m === 'Purana'", "a.m === 'old'", 1); R("r.m === 'Purana'", "r.m === 'old'", 2); R("r.s === 'Kul'", "r.s === 'All'", 1)
open(p, "w", encoding="utf-8").write(s)
