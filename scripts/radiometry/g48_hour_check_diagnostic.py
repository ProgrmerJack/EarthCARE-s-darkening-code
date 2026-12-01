"""G48, POST-HOC diagnostic of the registered hour-check stop (the run stopped at 2021-10). Computes no trend, step or T.

1. Clock check: for every ScaRaB orbit of the given months, the time offset (-120..+120 min, 2-min steps) that minimises
   the median |SZA(pixel_time, lat, lon) - Solar_Zenith_Angle(file)|; SZA from the NOAA (Spencer) solar-position
   formulas. An offset that jumps between orbits or months would show pixel_time inconsistent with the time used for the
   file's SZA; a smooth seasonal pattern equal to minus the equation of time means the file's SZA uses mean solar time
   and pixel_time is the time that SZA was computed from. A clock error shared by both is not detectable by this test
   (review, 2026-11-15); the SYN side is checked separately (insolation centroid at solar noon).
2. Margin of the hour check: corr(F, C at k=0) - corr(F, C at k=+1) with a by-day bootstrap (500 draws, seed 20261115),
   the samples exactly as in the registered check (scripts/radiometry/g48_scarab_ceres.py process()).
Usage: python scripts/radiometry/g48_hour_check_diagnostic.py YYYY-MM [...]   Output: outputs/g48/posthoc_hour_check_diagnostic.json
"""
import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore", category=FutureWarning)
sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g48_scarab_ceres as g   # noqa: E402
from darkening import runlog   # noqa: E402

SEED, NB = 20261115, 500


def sza_calc(t, lat, lon):
    t = pd.DatetimeIndex(t); doy = t.day_of_year.values; hr = t.hour.values + t.minute.values / 60 + t.second.values / 3600
    gam = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    dec = (0.006918 - 0.399912 * np.cos(gam) + 0.070257 * np.sin(gam) - 0.006758 * np.cos(2 * gam) + 0.000907 * np.sin(2 * gam)
           - 0.002697 * np.cos(3 * gam) + 0.00148 * np.sin(3 * gam))
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(gam) - 0.032077 * np.sin(gam) - 0.014615 * np.cos(2 * gam) - 0.040849 * np.sin(2 * gam))
    lon = np.where(lon > 180, lon - 360, lon); ha = np.deg2rad((hr * 60 + eot + 4 * lon) / 4 - 180)
    la = np.deg2rad(lat)
    return np.rad2deg(np.arccos(np.clip(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha), -1, 1))), eot


def clock(ms):
    offs = np.arange(-120, 121, 2); rows = []
    for f in sorted((g.SCA / ms[:4]).glob(f"scarab_{ms.replace('-', '')}*.nc")):
        with xr.open_dataset(f) as d:
            if d.sizes.get("cell", 0) == 0:
                continue
            t = d.pixel_time.values.astype("datetime64[ns]"); oi = d.orbit_index.values; sza = d.Solar_Zenith_Angle.values
            la, lo = d.lat.values.astype(float), d.lon.values.astype(float)
        for k in np.unique(oi):
            m = (oi == k) & np.isfinite(sza) & (sza < 85) & ~np.isnat(t)
            if m.sum() < 50:
                continue
            err = [np.median(np.abs(sza_calc(t[m] + np.timedelta64(int(o), "m"), la[m], lo[m])[0] - sza[m])) for o in offs]
            eot = float(np.median(sza_calc(t[m], la[m], lo[m])[1]))
            rows.append((int(offs[int(np.argmin(err))]), eot))
    a = np.array(rows)
    return {"n_orbits": len(rows), "best_offset_min_counts": {int(k): int(v) for k, v in zip(*np.unique(a[:, 0], return_counts=True))},
            "median_best_offset_min": float(np.median(a[:, 0])), "median_equation_of_time_min": float(np.median(a[:, 1])),
            "max_abs(best_offset + eot)_min": float(np.max(np.abs(a[:, 0] + a[:, 1])))}


def margin(ms, rng):
    p = pd.Period(ms, "M"); A, _ = g.syn_array(p); s, _, _ = g.month_samples(p)
    ok = np.isfinite(s["F"]) & (s["sza"] < 80) & (s["cov"] >= 50); s = {k: v[ok] for k, v in s.items()}
    iy, ix = np.rint(s["lat"] + 29.5).astype(int), np.rint(s["lon"] - 0.5).astype(int)
    hour = ((s["t"] - s["t"].astype("datetime64[D]")) // np.timedelta64(1, "h")).astype(int)
    Ck = np.stack([A[(hour + k) % 24, iy, ix] for k in g.KS]); m5 = np.isfinite(Ck).all(0)
    F, Ck = s["F"][m5], Ck[:, m5]
    ud, inv = np.unique(s["t"][m5].astype("datetime64[D]"), return_inverse=True)
    c = [float(np.corrcoef(F, Ck[j])[0, 1]) for j in range(5)]

    def wc(a, b, w):
        ma, mb = np.average(a, weights=w), np.average(b, weights=w)
        return np.average((a - ma) * (b - mb), weights=w) / np.sqrt(np.average((a - ma) ** 2, weights=w) * np.average((b - mb) ** 2, weights=w))
    d = []
    for _ in range(NB):
        w = np.bincount(rng.integers(0, ud.size, ud.size), minlength=ud.size)[inv].astype(float)
        d.append(wc(F, Ck[2], w) - wc(F, Ck[3], w))
    return {"days": int(ud.size), "n": int(F.size), "corr_k-2..2": c, "argmax_k": int(g.KS[int(np.argmax(c))]),
            "corr0_minus_corr+1": c[2] - c[3], "ci95_day_bootstrap": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def main():
    rng = np.random.default_rng(SEED)
    out = {"label": "POST-HOC diagnostic of the registered G48 hour-check stop; no trend, step or T computed", "months": {}}
    for ms in sys.argv[1:]:
        out["months"][ms] = {"clock": clock(ms), "hour_check_margin": margin(ms, rng)}
        print(ms, json.dumps(out["months"][ms]), flush=True)
    (g.OD / "posthoc_hour_check_diagnostic.json").write_text(json.dumps(out, indent=1))
    runlog.write(g.OD / "posthoc_hour_check_diagnostic_log", {"scarab": "data/extract/scarab_l2b", "syn": "data/extract/syn1deg_mhour"},
                 {"seed": SEED, "n_boot": NB, "months": sys.argv[1:]})


if __name__ == "__main__":
    main()
