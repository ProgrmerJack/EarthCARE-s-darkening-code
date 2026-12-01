"""G68 post-hoc (not registered, 2026-11-18): trend and step of R, T and T* (unobscured low cloud) over ice-free 40-60 S ocean; -> outputs/g68/posthoc_full_lowcloud.json."""
import sys, json, numpy as np, pandas as pd, xarray as xr
sys.path[:0] = [str(_d) for _d in sorted(__import__("pathlib").Path("scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g68_within_type_split as g68, g59_zelinka_target as g59, g35_independent_step as g35
from darkening.config import OUT, RAW
from darkening.stats import zone_weights, linear_trend
mp = xr.open_dataset(OUT / "g62" / "maps.nc"); sel = mp.time <= np.datetime64("2022-03-01"); times = pd.DatetimeIndex(mp.time.sel(time=sel).values)
oc = g59.ocean1(); band = ((g59.LAT1 >= -60) & (g59.LAT1 <= -40))[:, None] & np.ones((1, 360), bool)
ice = xr.open_dataset(RAW / "oisst_icec" / "icec.mon.mean.nc").icec.sel(time=slice("2003-01", "2022-12"), lat=slice(-60, 60))
imax = ice.max("time").coarsen(lat=4, lon=4, boundary="trim").max().fillna(0)
icefree = imax.interp(lat=g59.LAT1, lon=g59.LON1, method="nearest").values <= 0.15
m = oc & band & icefree; w = zone_weights(xr.DataArray(g59.LAT1, dims="lat")).values[:, None] * np.ones((1, 360))
def bm(x):
    ww = np.where(m, w, 0)[None]; ok = np.isfinite(x); return np.where(ok, x * ww, 0).sum((1, 2)) / np.where(ok, ww, 0).sum((1, 2))
out = {}
for k in ("R", "T", "Tstar"):
    a = g59.anom(bm(mp[k].sel(time=sel).values.astype(float)), times); tr = linear_trend(a)
    b = (times >= "2011-01-01") & (times <= "2014-12-01"); af = (times >= "2017-01-01") & (times <= "2019-12-01"); st = g35.step(a[b], a[af])
    out[k] = {"trend": float(tr["slope"]), "ci95": float(tr["ci95"]), "step": st["step"], "step_ci95": st["ci95"]}
print(json.dumps(out, indent=1))
json.dump(out, open(OUT / "g68" / "posthoc_full_lowcloud.json", "w"), indent=1)
