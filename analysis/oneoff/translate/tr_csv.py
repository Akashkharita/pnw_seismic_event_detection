import csv, sys, os, re
SRC, OUT = sys.argv[1], sys.argv[2]
V = {  # whole-cell values
 "Purana": "old", "Naya": "new", "Kul": "All", "Kamzor": "Weak", "Madhyam": "Mid", "Strong": "Strong",
 "Kamzor (≤3 stations)": "Weak (≤3 stations)", "Madhyam (4–7)": "Mid (4–7)",
 "Raat (8pm–6am)": "Night (8pm–6am)", "Din (6am–8pm)": "Day (6am–8pm)",
 "22 km se door": "Beyond 22 km", "Rainier ke 22 km ke andar": "Within 22 km of Rainier",
 "Station average (purana tareeka)": "Station average (old method)", "Bina QuakeXNet": "Without QuakeXNet",
 "S−P samay": "S−P time", "Detect karne wale stations": "Detecting stations",
 "Amplitude–doori sambandh": "Amplitude–distance correlation",
 "Sabse tez stations ki summit se doori": "Distance of strongest stations from summit",
 "QuakeXNet su (top 3 tez stations)": "QuakeXNet su (top 3 strongest stations)",
 "QuakeXNet px (top 3 tez stations)": "QuakeXNet px (top 3 strongest stations)",
}
M = {  # facts.csv meaning, by key
 "old_catalog_summit_px": "Old catalog (v3 vote): share of summit (≤5 km) events labelled px, 2010–2025",
 "old_catalog_summit_px_n": "Old catalog: summit px events",
 "old_catalog_summit_n": "Old catalog: summit (≤5 km) events",
 "old_catalog_summit_px_2122": "Old catalog px share on the 1,000 random test B events",
 "new_summit_px": "New model: summit px share, 1,000 random events",
 "new_A_f1": "New model: test A macro F1",
 "new_v3px_px": "Share of old-catalog summit px that the new model still calls px",
 "new_A_su_px": "New model: analyst su called px",
 "new_A_eq_su": "New model: analyst eq called su",
 "new_B_eq": "New model: summit events called eq (truth unknown)",
 "A_weak_n": "Test A events that are weak (≤3 stations ≥10 dB)",
 "far_weak_eq_su": "Weak eq beyond 22 km called su (CV)",
 "imp_pick": "Pickers' share of test A F1 (permutation)",
 "imp_qxn": "QuakeXNet's share of test A F1 (permutation)",
 "imp_amp": "Amplitude's share of test A F1 (permutation)",
 "px_to_su_new": "New model (CV): PNSN px called su",
 "px_to_su_old": "v3 station average: PNSN px called su",
 "px_to_eq_new": "New model (CV): PNSN px called eq",
 "px_to_eq_old": "v3 station average: PNSN px called eq",
 "old_A_eq_su": "v3 station average: analyst eq called su",
 "old_A_su_px": "v3 station average: analyst su called px",
 "px_in_train": "PNSN px that were in the training split",
 "px_far": "PNSN px more than 22 km from Rainier",
 "px_dmed": "Median distance of PNSN px (km)",
 "A_px_su_new": "New model: test A px called su",
 "A_px_su_old": "v3 station average: test A px called su",
 "catalog_n": "Catalog v2 events to relabel",
 "cost_days_now": "Relabel with the current method (days)",
 "cost_days_stream_lo": "Day-level streaming estimate, low end (days)",
 "cost_days_stream_hi": "Day-level streaming estimate, high end (days)",
}
for fn in sorted(os.listdir(SRC)):
    if not fn.endswith(".csv"): continue
    rows = list(csv.reader(open(f"{SRC}/{fn}", newline="", encoding="utf-8")))
    hdr = rows[0]
    out = [hdr]
    for r in rows[1:]:
        r = [V.get(c, c) for c in r]
        if fn == "facts.csv" and r[0] in M: r[2] = M[r[0]]
        if fn == "eq_distance.csv": r[hdr.index("key")] = r[hdr.index("dist")] + " · " + r[hdr.index("strength")]
        out.append(r)
    with open(f"{OUT}/{fn}", "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows(out)
