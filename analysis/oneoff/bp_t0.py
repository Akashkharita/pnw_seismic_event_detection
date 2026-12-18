import numpy as np, runpy, sys
sys.argv=['x','logR129']
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path('loc_infra.py')
L, R, snr, km, LA, LO, ZS, FLOW, SUMMIT = [g[k] for k in ('L','R','snr','km','LA','LO','ZS','FLOW','SUMMIT')]
use = snr > 2.0; Lu = L[use]; n = use.sum(); DT = 0.5
SEIS = (46.8780, -121.7661)
for c in (0.33, 0.34):
    for t0 in (10, 15, 20, 25, 30, 35):
        idx = np.clip(np.round((t0 + R[..., use] / c + 110) / DT).astype(int), 0, L.shape[1] - 1)
        M = Lu[np.arange(n), idx].mean(-1); j = np.unravel_index(M.argmax(), M.shape)
        fl = np.unravel_index(km(LA, LO, *FLOW).argmin(), LA.shape); se = np.unravel_index(km(LA, LO, *SEIS).argmin(), LA.shape)
        print(f"c={c} t0=+{t0:2d}: best {LA[j]:.4f},{LO[j]:.4f} elev {ZS[j]*1000:.0f} m stack {M[j]:.2f} | flow-log {M[fl]:.2f} | seis-amp {M[se]:.2f} | d_flow {km(LA[j],LO[j],*FLOW):.1f} km, az from summit {np.degrees(np.arctan2((LO[j]-SUMMIT[1])*0.684,(LA[j]-SUMMIT[0]))):.0f} deg")
