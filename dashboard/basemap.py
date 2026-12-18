import numpy as np
from PIL import Image
H = np.load('elev.npy').astype(np.float64)
# pixel size (m) at lat ~46.85, z11
px = 156543.03 * np.cos(np.radians(46.85)) / 2**11
gy, gx = np.gradient(H, px)
az, alt = np.radians(315), np.radians(40)
slope = np.arctan(np.hypot(gx, gy) * 1.6)
aspect = np.arctan2(-gx, gy)
hs = np.sin(alt)*np.cos(slope) + np.cos(alt)*np.sin(slope)*np.cos(az - aspect)
hs = np.clip(hs, 0, 1)
e = np.clip(H, 0, 4400) / 4400
def ramp(stops, v):
    out = np.zeros(v.shape + (3,))
    xs = [s[0] for s in stops]
    for c in range(3):
        out[..., c] = np.interp(v, xs, [s[1][c] for s in stops])
    return out
light = ramp([(0,(214,220,206)),(0.12,(206,212,196)),(0.3,(198,201,186)),(0.5,(206,203,192)),(0.62,(226,226,224)),(1,(250,251,253))], e)
dark  = ramp([(0,(30,36,40)),(0.2,(38,44,46)),(0.45,(48,52,54)),(0.62,(72,78,84)),(1,(118,126,136))], e)
water = H < 2
for name, base, lo, hi in (('light', light, 0.55, 1.08), ('dark', dark, 0.45, 1.25)):
    shade = lo + (hi - lo) * hs
    img = np.clip(base * shade[..., None], 0, 255)
    img[water] = (196, 211, 222) if name == 'light' else (24, 34, 44)
    # 500 m contours, faint
    c = (np.floor(H / 500) != np.floor(np.roll(H, 1, 0) / 500)) | (np.floor(H / 500) != np.floor(np.roll(H, 1, 1) / 500))
    img[c] = img[c] * (0.9 if name == 'light' else 1.12)
    Image.fromarray(np.clip(img,0,255).astype(np.uint8)).save(f'basemap_{name}.jpg', quality=78, optimize=True, progressive=True)
