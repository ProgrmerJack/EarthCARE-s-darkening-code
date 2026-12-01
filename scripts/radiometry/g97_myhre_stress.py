"""G97 (docs/analysis_plan.md, pre-registered 2026-11-27T11:57:00Z; sha256 in docs/prereg_hashes.txt): how large a CERES shortwave
calibration drift would remove Myhre et al. (2025)'s exclusion of low climate sensitivity, and does ocean heat uptake allow it?

Inputs: CERES EBAF Ed4.2.1 global means (local); Myhre et al. Fig. 3b,c member trends (Zenodo 15087491, data/raw/myhre2025/);
Myhre Table S1 ECS (below); G85 bounds (outputs/g85/result.json, read for the record); Zelinka ECS (cross-check only).
Table S1 source: Myhre et al. 2025 supplementary materials, Table S1, as transcribed in
research_notes/Late 2017 temperature step causes/myhre_2025_constraint.md (2026-11-25, from the supplement read in full). The
supplement PDF could not be re-fetched on 2026-11-27 (science.org challenge page), so the transcription is cross-checked here
against Zelinka's independent ECS table.
Usage: python scripts/radiometry/g97_myhre_stress.py [--lw-coupling C]   (C: documented SW->LW coupling coefficient; sensitivity only)
Output: outputs/g97/result.json, run_log.json
"""
import json, sys, time
from pathlib import Path

import numpy as np
import xarray as xr
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "g97"
EBAF = ROOT / "data" / "raw" / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc"
ZEN = ROOT / "data" / "raw" / "myhre2025" / "lw_sw_yr23_histssp585.txt"
ZEL = ROOT / "data" / "raw" / "zelinka_ecs" / "cmip56_forcing_feedback_ecs.json"

# Table S1: model -> (members, ECS K)
S1 = {"ACCESS-CM2": (10, 4.73), "ACCESS-ESM1-5": (40, 3.86), "AWI-CM-1-1-MR": (1, 3.13), "BCC-CSM2-MR": (1, 3.03),
      "CAMS-CSM1-0": (2, 2.32), "CanESM5": (50, 5.62), "CESM2": (3, 5.24), "CESM2-WACCM": (3, 4.75), "CIESM": (1, 5.54),
      "CNRM-CM6-1": (6, 4.96), "CNRM-ESM2-1": (5, 4.71), "EC-Earth3": (4, 4.11), "EC-Earth3-Veg": (8, 4.30), "E3SM-1-0": (5, 5.34),
      "FGOALS-f3-L": (1, 3.01), "FGOALS-g3": (4, 2.80), "FIO-ESM-2-0": (3, 4.26), "GFDL-CM4": (1, 3.94), "GFDL-ESM4": (1, 2.67),
      "GISS-E2-1-G": (10, 2.72), "GISS-E2-1-H": (10, 3.08), "GISS-E2-2-G": (5, 2.39), "HadGEM3-GC31-LL": (4, 5.58),
      "IITM-ESM": (1, 2.37), "INM-CM4-8": (1, 1.85), "INM-CM5-0": (1, 1.90), "IPSL-CM6A-LR": (7, 4.52), "KACE-1-0-G": (3, 4.69),
      "MIROC6": (50, 2.56), "MPI-ESM1-2-HR": (2, 2.96), "MPI-ESM1-2-LR": (30, 3.02), "MRI-ESM2-0": (6, 3.17), "NESM3": (2, 4.70),
      "NorESM2-LM": (1, 2.58), "NorESM2-MM": (1, 2.43), "TaiESM1": (1, 4.35), "UKESM1-0-LL": (5, 5.37)}
# Table S2, 99.999 % upper line and 50 % line of SW trend (W m-2 dec-1) on ECS
UP_C, UP_B = 0.007, 0.205
MID_C, MID_B = -0.183, 0.154
LO_CI = stats.norm.ppf(0.95)          # 90 % two-sided
GRID = np.round(np.arange(0, 1.2001, 0.01), 2)  # % per decade
ECS_LOW, ECS_MID = 2.5, 3.0


def gmean(da):
    w = np.cos(np.deg2rad(da.lat))
    return da.weighted(w).mean(("lat", "lon"))


def loeb_trend(y, level=0.90):
    """Loeb et al. 2022: OLS trend of monthly anomalies; effective sample size (Gelman 2013) if any residual ACF lag is
    significant; Santer et al. 2000 interval with t at n_eff - 2. Returns (trend per decade, half-width, n_eff)."""
    n = len(y); t = np.arange(n) / 120.0
    b = np.polyfit(t, y, 1); r = y - np.polyval(b, t)
    rc = r - r.mean(); ac = np.array([1.0] + [np.sum(rc[:-k] * rc[k:]) / np.sum(rc * rc) for k in range(1, n // 4)])
    bound = stats.norm.ppf(0.9) / np.sqrt(n)        # 10-90 % bounds
    if np.any(np.abs(ac[1:]) > bound):
        s = 0.0
        for m in range(0, (len(ac) - 1) // 2):       # Geyer/Gelman: stop at the first negative pair sum
            pair = ac[2 * m + 1] + (ac[2 * m + 2] if 2 * m + 2 < len(ac) else 0.0)
            if pair < 0:
                break
            s += pair
        neff = n / (1 + 2 * s)
    else:
        neff = float(n)
    se = np.sqrt(np.sum(r ** 2) / (n - 2) / np.sum((t - t.mean()) ** 2)) * np.sqrt((n - 2) / (neff - 2))
    hw = stats.t.ppf(0.5 + level / 2, neff - 2) * se
    return float(b[0]), float(hw), float(neff)


def ceres():
    d = xr.open_dataset(EBAF).sel(time=slice("2001-01", "2023-12"))
    sw, lw, so = gmean(d.toa_sw_all_mon), gmean(d.toa_lw_all_mon), gmean(d.solar_mon)
    anom = lambda x: (x.groupby("time.month") - x.groupby("time.month").mean()).values
    asr, olr = (so - sw), lw
    out = {"n_months": int(len(sw)), "Rbar_sw_reflected": float(sw.mean()),
           "check_global_var_max_abs_diff": float(np.abs(sw.values - d.gtoa_sw_all_mon.values).max())}
    for k, v in (("asr", anom(asr)), ("minus_olr", -anom(olr)), ("minus_rsw", -anom(sw))):
        tr, hw, ne = loeb_trend(v); out[k] = {"trend": tr, "hw90": hw, "n_eff": ne}
    return out


def zenodo():
    rows = []
    for line in ZEN.read_text().splitlines()[2:]:
        p = [x.strip() for x in line.split(",")]
        if len(p) == 3:                       # NorESM2-LM rows have no comma between model and member (lines 311-312)
            p = p[:2] + p[2].split()
        if len(p) == 4:
            rows.append((float(p[0]), float(p[1]), p[2], p[3]))
        elif line.strip():
            raise ValueError(f"unparsed row: {line!r}")
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lw_c = float(sys.argv[sys.argv.index("--lw-coupling") + 1]) if "--lw-coupling" in sys.argv else None
    C = ceres()
    rows = zenodo()
    mem = [r for r in rows if r[3] != "mean"]; means = {r[2]: (r[0], r[1]) for r in rows if r[3] == "mean"}
    models = sorted({r[2] for r in mem})
    v3_mean = max(max(abs(np.mean([m[0] for m in mem if m[2] == k]) - means[k][0]),
                      abs(np.mean([m[1] for m in mem if m[2] == k]) - means[k][1])) for k in models)
    asr, olr, Rb = C["asr"], C["minus_olr"], C["Rbar_sw_reflected"]
    lo0 = asr["trend"] - asr["hw90"]
    ecs_thr0 = (lo0 - UP_C) / UP_B
    ver = {"v1_asr": abs(asr["trend"] - 0.816) <= 0.01 and abs(asr["hw90"] - 0.206) <= 0.02,
           "v1_olr": abs(olr["trend"] + 0.301) <= 0.01 and abs(olr["hw90"] - 0.161) <= 0.02,
           "v2_threshold": abs(ecs_thr0 - 2.93) <= 0.05, "ecs_thr0": ecs_thr0,
           "v3_models": len(models), "v3_members": len(mem), "v3_ok": len(models) == 35 and len(mem) == 285 and bool(v3_mean <= 0.002),
           "v3_mean_rows_max_abs_diff": float(v3_mean), "zenodo_models_not_in_S1": [m for m in models if m not in S1],
           "S1_models_not_in_zenodo": [m for m in S1 if m not in models]}
    # v4: OLS of ensemble-mean SW on ECS
    xs = np.array([S1[m][1] for m in models if m in S1]); ys = np.array([means[m][1] for m in models if m in S1])
    b, a = np.polyfit(xs, ys, 1)
    ver["v4_ols_mean_sw_on_ecs"] = {"const": float(a), "slope": float(b), "tableS2_const": MID_C, "tableS2_slope": MID_B}
    # Zelinka cross-check (mean over Zelinka's variants)
    zel = json.loads(ZEL.read_text())["CMIP6"]; xc = {}
    for m, (_, e) in S1.items():
        if m in zel:
            z = np.mean([v["ECS"] for v in zel[m].values() if "ECS" in v]); xc[m] = {"myhre": e, "zelinka": float(z), "diff": float(e - z)}
    ver["zelinka_crosscheck"] = {"n": len(xc), "max_abs_diff": max(abs(v["diff"]) for v in xc.values()),
                                 "over_0p1": {m: v for m, v in xc.items() if abs(v["diff"]) > 0.1}}
    run = {"verification": ver}
    if not (ver["v1_asr"] and ver["v1_olr"] and ver["v2_threshold"]):
        run["stopped"] = "v1 or v2 failed"; (OUT / "result.json").write_text(json.dumps({"ceres": C, **run}, indent=1)); print(json.dumps(run, indent=1)); return

    def members_below(e):
        return [r for r in mem if r[2] in S1 and S1[r[2]][1] < e]
    low, mid = members_below(ECS_LOW), members_below(ECS_MID)
    lw_lo, lw_hi = olr["trend"] - olr["hw90"], olr["trend"] + olr["hw90"]

    def scan(coupling):
        curve = []
        for g in map(float, GRID):
            shift = g / 100 * Rb
            lo, hi = asr["trend"] - shift - asr["hw90"], asr["trend"] - shift + asr["hw90"]
            llo, lhi = lw_lo + coupling * shift, lw_hi + coupling * shift
            ins = lambda ms: sum(1 for r in ms if lo <= r[1] <= hi and llo <= r[0] <= lhi)
            curve.append({"g": float(g), "sw_lo": lo, "ecs_thr": (lo - UP_C) / UP_B,
                          "band_25_reaches": UP_C + UP_B * ECS_LOW >= lo,
                          "max_low_member_sw_reaches": max(r[1] for r in low) >= lo,
                          "joint_low": ins(low), "joint_mid": ins(mid),
                          "lw_low_inside": sum(1 for r in low if llo <= r[0] <= lhi)})
        first = lambda key: next((c["g"] for c in curve if (c[key] > 0 if isinstance(c[key], int) and not isinstance(c[key], bool) else c[key])), None)
        return curve, {"g_band": first("band_25_reaches"), "g_member": first("max_low_member_sw_reaches"),
                       "g_joint_low": first("joint_low"), "g_joint_mid": first("joint_mid")}

    curve, gs = scan(0.0)
    g_band_exact = 100 * (lo0 - (UP_C + UP_B * ECS_LOW)) / Rb
    g85 = json.loads((ROOT / "outputs" / "g85" / "result.json").read_text())
    gb = gs["g_band"]
    sw_dec = ("SW exclusion robust to calibration" if gb is None or gb > 0.79 else
              "SW exclusion within calibration uncertainty" if gb < 0.44 else "intermediate")
    lw_in = sum(1 for r in low if lw_lo <= r[0] <= lw_hi)
    lw_dec = "LW exclusion holds" if lw_in == 0 else "LW exclusion fails"
    reading = ("the CERES exclusion of ECS < 2.5 K rests on the longwave trend alone once shortwave calibration uncertainty is admitted"
               if sw_dec.endswith("uncertainty") and lw_in == 0 else
               "the CERES trends do not exclude ECS < 2.5 K once calibration uncertainty is admitted"
               if sw_dec.endswith("uncertainty") else None)
    res = {"ceres": C, **run, "n_members_ecs_lt_2p5": len(low), "n_members_ecs_lt_3": len(mid),
           "low_members_max_sw": max(r[1] for r in low), "low_members_lw_range": [min(r[0] for r in low), max(r[0] for r in low)],
           "lw_interval": [lw_lo, lw_hi], "low_members_inside_lw": lw_in,
           "mid_members_inside_lw": sum(1 for r in mid if lw_lo <= r[0] <= lw_hi),
           "mid_members_inside_lw_list": sorted({r[2] for r in mid if lw_lo <= r[0] <= lw_hi}),
           "g_grid_results_pct_per_dec": gs, "g_band_exact_pct_per_dec": g_band_exact,
           "g85_reference": {"global_IAP_2005_2022_bound": 0.44, "largest_global_variant": 0.79, "IAP_point_values": [0.19, 0.29],
                             "g85_result_file_keys": sorted(g85)[:20]},
           "decision_sw": sw_dec, "g_band_below_IAP_point_values": gb is not None and gb < 0.19, "decision_lw": lw_dec,
           "reading": reading, "curve": curve}
    if lw_c is not None:
        c2, gs2 = scan(lw_c); res["sensitivity_lw_coupling"] = {"coefficient": lw_c, "g": gs2, "curve": c2}
    else:
        res["sensitivity_lw_coupling"] = "not run: no documented coupling coefficient supplied"
    if lw_c is not None:   # post-hoc use (2026-11-29): the registered result.json and run_log are not overwritten
        reg = json.loads((OUT / "result.json").read_text())
        same = all(abs(reg[k] - res[k]) < 1e-12 for k in ("g_band_exact_pct_per_dec", "low_members_max_sw")) and reg["decision_lw"] == res["decision_lw"]
        (OUT / "posthoc_lw_coupling.json").write_text(json.dumps({"label": "post hoc, not registered (2026-11-29); coupling +1 = shortwave-channel-only drift (TOT - SW)",
                                                                  "reproduces_registered": same, "sensitivity_lw_coupling": res["sensitivity_lw_coupling"]},
                                                                 indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        print(json.dumps({"reproduces_registered": same, "g": res["sensitivity_lw_coupling"]["g"]}, indent=1)); return
    (OUT / "result.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (OUT / "run_log.json").write_text(json.dumps({"script": "scripts/radiometry/g97_myhre_stress.py", "argv": sys.argv[1:],
                                                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                   "inputs": {"ebaf": str(EBAF.name), "zenodo_sha256": json.loads((ZEN.parent / "MANIFEST.json").read_text())[ZEN.name]["sha256"]}}, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
