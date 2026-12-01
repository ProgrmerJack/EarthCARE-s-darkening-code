"""G105 (docs/analysis_plan.md, pre-registered 2026-12-01T13:28:38Z; sha256 in docs/prereg_hashes.txt): over extratropical land, is
the CERES Aqua daytime-longwave residual a CERES artefact or a real change of the day-night longwave seen by AIRS?
A = trend(dLW - b dWN) (CERES window residual, b = night-time LW-on-WN slope 2003-2007 as G101c); X = trend(dLW - dAIRS) with
d = day (13:30) - night (01:30), on cell-days where CERES LW and WN and AIRS OLR are all present (days 1, 8, 15, 22).
Inputs: data/extract/ssf1deg_hour_aqua_lwwn_4day (CERES SSF1deg-Hour Aqua Ed4A), data/extract/airs_olr_daily (AIRS3STD v7),
ERA5 land-sea mask (g101_lw_leak.lsm_on).
.venv/bin/python scripts/radiometry/g105_land_airs.py -> outputs/g105/result.json (+ run_log.json); verification and the power gate run first,
and no trend of X is printed unless both pass.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g101_lw_leak import lsm_on, wmean  # noqa: E402
from g101b_lw_leak_aqua import trend_ci  # noqa: E402
from g101c_lw_wn import slope, BASE  # noqa: E402
from darkening.config import OUT, ROOT  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g105"
WIN = ("2003-01", "2019-12")          # primary
WIN2 = ("2003-01", "2021-12")         # sensitivity (and G101b/G101c's window)


def load():
    fs = sorted((ROOT / "data" / "extract" / "ssf1deg_hour_aqua_lwwn_4day").rglob("*.nc"))
    c_full = xr.open_mfdataset(fs, combine="by_coords")[["lw_day", "lw_night", "wnr_day", "wnr_night"]].load()
    a = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "airs_olr_daily").glob("*.nc")), combine="by_coords")
    a = a.assign_coords(lon=a.lon % 360).sortby("lon").sel(lat=slice(-60, 60))[["OLR_A", "OLR_D", "ClrOLR_A", "ClrOLR_D"]].load()
    days = c_full.time.to_index().intersection(a.time.to_index())
    c, a = c_full.sel(time=days), a.sel(time=days)
    assert np.allclose(a.lat, c.lat) and np.allclose(a.lon, c.lon)
    return c_full, c, a.assign_coords(lat=c.lat, lon=c.lon), days


def monthly(x, mask, months):
    return pd.Series(wmean(x, mask).values, index=months).groupby(level=0).mean()


def main():
    OD.mkdir(parents=True, exist_ok=True)
    c_full, c, a, days = load()
    months = pd.DatetimeIndex(days).to_period("M").to_timestamp()
    lsm = lsm_on(c.lw_day.isel(time=0)); alat = abs(c.lat)
    regions = {"land_extrop": (lsm >= 0.5) & (alat >= 30), "ocean_extrop": (lsm < 0.5) & (alat >= 30), "land_60": lsm >= 0.5}
    cer = c.lw_day.notnull() & c.lw_night.notnull() & c.wnr_day.notnull() & c.wnr_night.notnull()
    common = cer & a.OLR_A.notnull() & a.OLR_D.notnull()
    ver = {}
    # v1: matched days cover >= 190 of the 204 months 2003-2019
    mset = set(pd.DatetimeIndex(days).to_period("M")); want = pd.period_range("2003-01", "2019-12", freq="M")
    ver["v1_months_covered"] = int(sum(m in mset for m in want)); ver["v1_pass"] = ver["v1_months_covered"] >= 190
    # v2: 2017 level agreement over extratropical land
    y17 = slice("2017-01-01", "2017-12-31"); m17 = (common & regions["land_extrop"]).sel(time=y17)
    dd = lambda x: float(wmean(x.sel(time=y17), m17).mean())
    ver["v2_day_diff"] = abs(dd(c.lw_day) - dd(a.OLR_A)); ver["v2_night_diff"] = abs(dd(c.lw_night) - dd(a.OLR_D))
    ver["v2_pass"] = ver["v2_day_diff"] <= 10 and ver["v2_night_diff"] <= 10
    # series on matched cell-days
    ser, bs = {}, {}
    for r, m in regions.items():
        mm = m & common
        bs[r] = slope(c.lw_night, c.wnr_night, mm, *BASE)[0]
        ser[r] = pd.DataFrame({k: monthly(x, mm, months) for k, x in
                               (("ld", c.lw_day), ("ln", c.lw_night), ("wd", c.wnr_day), ("wn", c.wnr_night),
                                ("aA", a.OLR_A), ("aD", a.OLR_D))})
        mc = mm & a.ClrOLR_A.notnull() & a.ClrOLR_D.notnull()
        ser[r]["cA"] = monthly(a.ClrOLR_A, mc, months); ser[r]["cD"] = monthly(a.ClrOLR_D, mc, months)
    idx = ser["land_extrop"].index
    tdec = (idx.year + (idx.month - 0.5) / 12).values / 10.0
    # v3: injected ramp recovered in X
    s = ser["land_extrop"]; Xs = (s.ld - s.ln) - (s.aA - s.aD)
    ver["v3_recovered"] = trend_ci(Xs + 0.1 * (tdec - tdec[0]), idx, WIN)["trend"] - trend_ci(Xs, idx, WIN)["trend"]
    ver["v3_pass"] = abs(ver["v3_recovered"] - 0.1) <= 0.01
    # v4: A on the CERES-only sample reproduces G101c's land_60 value (2003-2021)
    lsm_f = lsm_on(c_full.lw_day.isel(time=0))
    cer_f = c_full.lw_day.notnull() & c_full.lw_night.notnull() & c_full.wnr_day.notnull() & c_full.wnr_night.notnull()
    mf = (lsm_f >= 0.5) & cer_f; months_f = pd.DatetimeIndex(c_full.time.to_index()).to_period("M").to_timestamp()
    bf = slope(c_full.lw_night, c_full.wnr_night, mf, *BASE)[0]
    sf = {k: monthly(x, mf, months_f) for k, x in (("ld", c_full.lw_day), ("ln", c_full.lw_night), ("wd", c_full.wnr_day), ("wn", c_full.wnr_night))}
    A4 = trend_ci((sf["ld"] - sf["ln"]) - bf * (sf["wd"] - sf["wn"]), sf["ld"].index, WIN2)["trend"]
    g101c = json.loads((OUT / "g101c" / "result.json").read_text())["results"]["wnr:land_60"]["L_WN_night_b"]["trend"]
    ver["v4_A_ceres_only_land60"] = A4; ver["v4_g101c"] = g101c; ver["v4_pass"] = abs(A4 - g101c) <= 1e-6
    res = {"registration": "G105", "verification": ver, "n_days": int(len(days)), "window": WIN, "b_night_2003_2007": bs}
    if not all(v for k, v in ver.items() if k.endswith("_pass")):
        res["stopped"] = "verification failed"
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float)); return

    def stats(r, win):
        s = ser[r]; dLW, dWN, dA = s.ld - s.ln, s.wd - s.wn, s.aA - s.aD
        return {"A": trend_ci(dLW - bs[r] * dWN, idx, win), "X": trend_ci(dLW - dA, idx, win),
                "dCERES": trend_ci(dLW, idx, win), "dAIRS": trend_ci(dA, idx, win),
                "night_leg_ceres_minus_airs": trend_ci(s.ln - s.aD, idx, win),
                "airs_clear_day_minus_night": trend_ci(s.cA - s.cD, idx, win)}
    # power gate on extratropical land: projected half-width of X against |A|/2 (X's trend not printed here)
    st = stats("land_extrop", WIN)
    hw = (st["X"]["ci95"][1] - st["X"]["ci95"][0]) / 2; gate = abs(st["A"]["trend"]) / 2
    res["power"] = {"half_width_X": hw, "half_A": gate, "pass": bool(hw < gate)}
    if not res["power"]["pass"]:
        res["decision"] = "not run (power)"
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res["power"], indent=1)); return
    out = {f"{r}:{w[1][:4]}": stats(r, w) for r in regions for w in (WIN, WIN2)}
    inside = lambda v, ci: ci[0] <= v <= ci[1]
    o = out["ocean_extrop:2019"]; valid = (not inside(0.0, o["X"]["ci95"])) and inside(o["A"]["trend"], o["X"]["ci95"])
    l = out["land_extrop:2019"]; X, A = l["X"], l["A"]["trend"]
    z, a_in = inside(0.0, X["ci95"]), inside(A, X["ci95"])
    if not valid:
        dec = "AIRS cannot arbitrate"
    else:
        dec = ("CERES artefact over land" if (not z and a_in) else "real day-night change (not a CERES artefact)" if (z and not a_in)
               else "partly CERES" if (not z and not a_in) else "undetermined")
        nl = l["night_leg_ceres_minus_airs"]
        if abs(nl["trend"]) > 0.1 and not inside(0.0, nl["ci95"]):
            dec = f"undetermined (AIRS night leg drifts against CERES over land; rule would give: {dec})"
    for k, v in out.items():
        v["X_over_A_descriptive"] = v["X"]["trend"] / v["A"]["trend"] if v["A"]["trend"] else None
        # registered: X/A with its interval by the ratio of the bounds (descriptive); added 2026-12-01 after the review (D1)
        v["X_over_A_interval_by_bounds"] = ([v["X"]["ci95"][0] / v["A"]["trend"], v["X"]["ci95"][1] / v["A"]["trend"]]
                                             if v["A"]["trend"] else None)
    res.update({"results": out, "ocean_control_valid": bool(valid), "decision": dec})
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"verification": ver, "power": res["power"], "ocean_control_valid": valid, "decision": dec}, indent=1, default=float))
    for k, v in out.items():
        f = lambda q: f"{v[q]['trend']:+.3f} [{v[q]['ci95'][0]:+.3f},{v[q]['ci95'][1]:+.3f}]"
        print(f"{k:18s} A {f('A')} X {f('X')} dC {f('dCERES')} dAIRS {f('dAIRS')} night {f('night_leg_ceres_minus_airs')} "
              f"clr {f('airs_clear_day_minus_night')}")
    runlog.write(OD, {"inputs": ["SSF1deg-Hour Aqua Ed4A LW + WN day/night (4-day sample)", "AIRS3STD v7 OLR day/night", "ERA5 LSM"]},
                 {"days": "1,8,15,22", "base": BASE, "window": WIN, "sensitivity": WIN2})


def posthoc_area():
    """Post hoc (2026-12-01; plan entry "G105 post hoc: area-weighted contributions"): ocean-only and AIRS-referenced land contributions
    to the 60S-60N EBAF longwave excess, from stored results and G104's region masks."""
    import g104_ebaf_offset as g104
    grid = xr.DataArray(np.zeros((120, 360)), coords={"lat": np.arange(-59.5, 60, 1.0), "lon": np.arange(0.5, 360, 1.0)}, dims=("lat", "lon"))
    reg = g104.regions_of(lsm_on(grid), grid.lat); w = np.cos(np.deg2rad(grid.lat)) * xr.ones_like(grid)
    area = lambda m: float(w.where(m).sum()); tot = area(reg["all_60"])
    fo, fl = area(reg["ocean_60"]) / tot, area(reg["land_60"]) / tot
    M = json.loads((OUT / "g104" / "posthoc_fixed_cells.json").read_text())["regions"]
    D = {r: M[r]["W2"]["D"] for r in ("all_60", "ocean_60", "land_60")}
    X = json.loads((OD / "result.json").read_text())["results"]["land_60:2019"]["X"]
    out = {"label": "post hoc, not registered (2026-12-01)", "ocean_fraction_60S60N": fo, "land_fraction_60S60N": fl,
           "check_recombined_D_all60": fo * D["ocean_60"]["trend"] + fl * D["land_60"]["trend"], "stored_D_all60": D["all_60"]["trend"],
           "ocean_only_contribution_60S60N": {"value": fo * D["ocean_60"]["trend"], "ci95": [fo * x for x in D["ocean_60"]["ci95"]]},
           "ocean_only_contribution_global_poles_unbiased": {"value": 0.866 * fo * D["ocean_60"]["trend"],
                                                             "ci95": [0.866 * fo * x for x in D["ocean_60"]["ci95"]]},
           "land_contribution_airs_referenced_60S60N": {"value": fl * X["trend"] / 2, "ci95": [fl * x / 2 for x in X["ci95"]]}}
    out["check_pass"] = abs(out["check_recombined_D_all60"] - out["stored_D_all60"]) <= 0.002
    (OD / "posthoc_area.json").write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    posthoc_area() if "--posthoc-area" in sys.argv else main()
