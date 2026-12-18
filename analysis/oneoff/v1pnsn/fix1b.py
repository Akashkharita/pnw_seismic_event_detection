import os; p=os.environ["P"]; s=open(p).read()
R=[('eid = n[(n.n >= 15) & n.M.between(1.2, 2.0)].sort_values("rr").index[-1]; e = P[P.id == eid]','eid = "v2_1020678"; e = P[P.id == eid]'),
('''    ff = np.polyfit(s.lr, s.y0, 1); xx = np.linspace(np.log10(2), np.log10(40), 10); b.plot(xx, np.polyval(ff, xx), color=col, lw=2.5)
    b.text(np.log10(42), np.polyval(ff, np.log10(40)),''','''    xx = np.linspace(np.log10(2), np.log10(40), 10); y_ = -be * xx + np.median(s.y0 + be * s.lr); b.plot(xx, y_, color=col, lw=2.5)
    b.text(np.log10(42), y_[-1],'''),
('xax(b); b.set_xlim(np.log10(1.5), np.log10(80))','xax(b); b.set_xlim(np.log10(1.5), np.log10(80)); b.set_ylim(-3, 3.5)'),
('"same downhill slope at every size;\\nbigger quake = whole band shifted up"','"bigger quake = whole band shifted up\\n(lines: the fitted rule, slope −0.97)"'),
('f"All three numbers come out of one fit together: slope with distance ({be:.2f}), size step per magnitude ({al:.2f}), and one constant per station (site)."',
 'f"One fit finds all three together: distance slope {be:.2f}, size step {al:.2f} per magnitude, one constant per station."'),
]
for a,b in R:
    assert a in s, a; s=s.replace(a,b)
open(p,"w").write(s)
