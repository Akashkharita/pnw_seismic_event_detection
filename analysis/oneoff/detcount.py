import glob, os, sys
from multiprocessing import Pool
S17 = "UW.STAR UW.RCM UW.RCS CC.OBSR UW.RER CC.PANH UW.LON UW.FMW CC.MILD CC.PARA CC.COPP CC.GNOB CC.PR05 CC.RUSH CC.PR04 CC.OPCH CC.LONR UW.LO2".split()
fs = [f for s in S17 for f in glob.glob(f"*/{s}_*_events.csv")]
def n(f):
    with open(f) as h: return os.path.basename(f).split("_")[0], os.path.basename(f).split("_")[1], sum(1 for _ in h) - 1
with Pool(24) as p: R = p.map(n, fs, chunksize=200)
with open(sys.argv[1], "w") as o:
    o.write("sta,day,n\n"); [o.write(f"{a},{b},{c}\n") for a, b, c in R]
