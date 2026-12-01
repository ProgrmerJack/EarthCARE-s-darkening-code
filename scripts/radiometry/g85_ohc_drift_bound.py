"""G85 (docs/analysis_plan.md, pre-registered 2026-11-24T12:35:39Z; sha256 in docs/prereg_hashes.txt): the uniform CERES SW gain drift
that ocean heat uptake allows, and how much of the observed 40-60 S darkening it could carry.
.venv/bin/python scripts/radiometry/g85_ohc_drift_bound.py -> outputs/g85/result.json (+ run_log.json)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g65_amip_step as g65  # noqa: E402
from darkening.config import OUT, RAW  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening.stats import zone_weights, linear_trend  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g85"
EBAF = RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc"
WIN = {"2005-07_2019-06": ("2005-07", "2019-06"), "2005-07_2022-12": ("2005-07", "2022-12")}
G73B_RESID, G73B_CBAR = 1.0804605211836629, -67.93188785557936


def main():
    OD.mkdir(parents=True, exist_ok=True)
    st = json.loads((OUT / "g1d" / "stakes.json").read_text()); iap = json.loads((OUT / "g1d" / "iap_posthoc.json").read_text())["results"]
    d = xr.open_dataset(EBAF); t = pd.DatetimeIndex(d.time.values)
    lat = d.lat.values; w = zone_weights(xr.DataArray(lat, dims="lat")).values[:, None] * np.ones((1, d.lon.size))
    lf = land_fraction_1deg().reindex(lat=d.lat, lon=d.lon, method="nearest", tolerance=1e-6).values; oc = lf < 0.5
    sw = d.toa_sw_all_mon.values
    res = {"verification": {}, "windows": {}}
    for wk, (a, b) in WIN.items():
        sel = (t >= a + "-01") & (t <= pd.Period(b, "M").end_time)        # fix 2026-11-24: "b-01" dropped the last month (mid-month stamps)
        Rg = float(np.mean((sw[sel] * w[None]).sum((1, 2)) / w.sum())); Rg_e = float(d.gtoa_sw_all_mon.values[sel].mean())
        Ro = float(np.mean((np.where(oc, sw[sel], 0) * w[None]).sum((1, 2)) / w.sum()))
        res["verification"][f"v1_R_{wk}"] = {"gridded": Rg, "ebaf_global": Rg_e, "pass": bool(abs(Rg / Rg_e - 1) <= 0.001)}
        e = st["eei"][wk]; nc = e["ceres_net"]["slope"]; hc = e["ceres_net"]["ci95"]
        ohc = {"NCEI": (e["ncei_0_2000m"]["trend"], 0.5 * (e["ncei_0_2000m"]["ci95"][1] - e["ncei_0_2000m"]["ci95"][0])),
               "IAP": (iap[wk][0], 0.5 * (iap[wk][1][1] - iap[wk][1][0]))}
        rows = {}
        for prod, (no, ho) in ohc.items():
            for k in (1.0, 1.1):
                for infl in (1.0, 1.5):
                    E = nc - k * no; h = float(np.hypot(infl * hc, k * ho))
                    rows[f"{prod}_k{k}_ceresx{infl}"] = {"excess": E, "h": h, "g_max_global_pct": 100 * (E + h) / Rg, "g_max_ocean_pct": 100 * (E + h) / Ro,
                                                         "g_point_global_pct": 100 * E / Rg, "g_point_ocean_pct": 100 * E / Ro}
        aq = st["aqua"]["energy"][wk] if "energy" in st.get("aqua", {}) else None
        res["windows"][wk] = {"R_global": Rg, "R_ocean_contribution": Ro, "ceres_net": nc, "ceres_h": hc, "bounds": rows}
        if aq is not None:
            res["verification"][f"v2_g1d_corrected_{wk}"] = {"stored": aq["ceres_corrected"], "pass": bool(np.isfinite(aq["ceres_corrected"]))}
    # 40-60 S ocean: raw C-bar and trend
    m = g65.masks(); w65 = zone_weights(xr.DataArray(g65.GRID_LAT, dims="lat")).values[:, None] * np.ones((1, 360))
    C = (d.toa_sw_clr_t_mon - d.toa_sw_all_mon).sel(lat=slice(-69.5, 69.5)).values
    s = pd.Series(g65.bmean(C, m["S"], w65), index=t)
    sw_ = s[(s.index >= "2003-07-01") & (s.index <= "2024-06-30")]          # fix 2026-11-24: "2024-06-01" dropped June 2024 (mid-month stamps)
    Cbar = float(sw_.mean()); an = (sw_ - sw_.groupby(sw_.index.month).transform("mean")).values
    tr = linear_trend(an)
    O = float(tr["slope"])
    res["south"] = {"Cbar_raw": Cbar, "observed_trend": O, "observed_ci95": float(tr["ci95"])}
    P = res["windows"]["2005-07_2022-12"]["bounds"]["IAP_k1.0_ceresx1.0"]
    A = P["g_max_ocean_pct"] / 100 * abs(Cbar)
    res["primary"] = {"g_max_ocean_pct": P["g_max_ocean_pct"], "A_max": A, "O_S": O, "share_of_observed": A / O,
                      "share_of_residual_normalised": (P["g_max_ocean_pct"] / 100 * abs(G73B_CBAR)) / G73B_RESID}
    res["decision"] = ("a uniform CERES drift allowed by ocean heat uptake cannot carry most of the observed southern darkening" if A < 0.5 * O else
                       "it could carry most of it" if A >= O else "it could carry part of it")
    res["all_A_max_share_of_observed"] = {f"{wk}|{k}|{form}": v[f"g_max_{form}_pct"] / 100 * abs(Cbar) / O
                                          for wk, W in res["windows"].items() for k, v in W["bounds"].items() for form in ("global", "ocean")}
    ok = all(v["pass"] for v in res["verification"].values())
    res["verification_pass"] = ok
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["verification"], indent=1, default=float))
    print("south", res["south"]); print("primary", res["primary"], "->", res["decision"])
    for wk, W in res["windows"].items():
        print(wk, "R", round(W["R_global"], 2), "Ro", round(W["R_ocean_contribution"], 2))
        for k, v in W["bounds"].items():
            print("  ", k, {q: round(x, 3) for q, x in v.items()})
    sh = res["all_A_max_share_of_observed"]; print("share of observed: min %.2f max %.2f" % (min(sh.values()), max(sh.values())))
    runlog.write(OD, {"inputs": ["outputs/g1d/stakes.json", "outputs/g1d/iap_posthoc.json", str(EBAF.relative_to(RAW.parent.parent))]}, {})


# ------------------------------------------------------------------------------------------------ G85b: paired CERES vs OHC
A_EARTH, YR = 5.10e14, 3.15576e7


def paired():
    from scipy import stats
    OD.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261124)
    g85 = json.loads((OD / "result.json").read_text())
    d = xr.open_dataset(EBAF); t = pd.DatetimeIndex(d.time.values)
    N = pd.Series(d.gtoa_net_all_mon.values.astype(float), index=t.to_period("M"))
    iap = xr.open_dataset(ROOT_IAP).OHC2000.to_series(); iap.index = pd.DatetimeIndex(iap.index).to_period("M")
    rows = []
    for q in ("1-3", "4-6", "7-9", "10-12"):
        rows.append(np.loadtxt(RAW / "ncei_ohc" / f"3month_h22-w0-2000m{q}.dat", skiprows=1, usecols=(0, 1)))
    nc = np.unique(np.concatenate(rows), axis=0)
    def quad(tt, y, blk):
        tc = tt - tt.mean(); X = np.column_stack([np.ones_like(tc), tc, tc ** 2])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ beta; n = len(y); nb = int(np.ceil(n / blk)); qb = []
        for _ in range(2000):
            st = rng.integers(0, n - blk + 1, nb); e = np.concatenate([res[a:a + blk] for a in st])[:n]
            qb.append(np.linalg.lstsq(X, X @ beta + e, rcond=None)[0][2])
        conv = lambda qq: 2 * np.asarray(qq) * 1e21 / YR / A_EARTH * 10
        qb = conv(qb)
        return float(conv(beta[2])), float(np.percentile(qb, 2.5)), float(np.percentile(qb, 97.5))
    out = {"verification": {}, "windows": {}}
    for wk, (a, b) in WIN.items():
        pa, pb = pd.Period(a, "M"), pd.Period(b, "M")
        Nw = N[(N.index >= pa) & (N.index <= pb)]
        sec = np.array([p.days_in_month * 86400.0 for p in Nw.index])
        Ecum_end = np.cumsum(Nw.values * sec) * A_EARTH / 1e21                    # ZJ at month ends
        Emid = Ecum_end - 0.5 * Nw.values * sec * A_EARTH / 1e21                  # ZJ at mid-month
        tm = np.array([p.year + (p.month - 0.5) / 12 for p in Nw.index])
        # IAP monthly
        I = iap[(iap.index >= pa) & (iap.index <= pb)].reindex(Nw.index).values
        res_w = {}
        for alpha in (1.0, 1.1):
            ok = np.isfinite(I)
            E, lo, hi = quad(tm[ok], Emid[ok] - alpha * I[ok], 24)
            res_w[f"IAP_a{alpha}"] = {"E": E, "lo": lo, "hi": hi}
        # NCEI quarterly: CERES integral at quarter mid-points
        q = nc[(nc[:, 0] >= tm[0] - 0.13) & (nc[:, 0] <= tm[-1] + 0.13)]
        Eq = np.interp(q[:, 0], tm, Emid)
        for alpha in (1.0, 1.1):
            E, lo, hi = quad(q[:, 0], Eq - alpha * q[:, 1] * 10.0, 8)            # NCEI in 1e22 J -> ZJ x10
            res_w[f"NCEI_a{alpha}"] = {"E": E, "lo": lo, "hi": hi}
        if wk == "2005-07_2022-12":
            ok = np.isfinite(I)
            v1 = quad(tm[ok], -I[ok], 24)[0]; v2 = quad(tm, Emid, 24)[0]
            out["verification"]["v1_iap_alone"] = {"here": -v1, "g1d": 0.299, "pass": bool(abs(-v1 - 0.299) <= 0.01)}
            out["verification"]["v2_ceres_alone"] = {"here": v2, "ebaf_net_trend": 0.49, "pass": bool(abs(v2 - 0.49) <= 0.05)}
        # method (b): annual
        ann = []
        for y in range(pa.year + (1 if pa.month > 1 else 0), pb.year + 1):
            Ny = N[(N.index >= pd.Period(f"{y}-01", "M")) & (N.index <= pd.Period(f"{y}-12", "M"))]
            i1, i0 = iap.get(pd.Period(f"{y}-12", "M")), iap.get(pd.Period(f"{y - 1}-12", "M"))
            if len(Ny) == 12 and i1 is not None and i0 is not None:
                ann.append((y, Ny.mean() - (i1 - i0) * 1e21 / YR / A_EARTH))
        ann = np.array(ann); sl = stats.linregress(ann[:, 0], ann[:, 1])
        res_w["IAP_annual_b"] = {"E": float(sl.slope * 10), "h": float(1.5 * stats.t.ppf(0.975, len(ann) - 2) * sl.stderr * 10), "n_years": len(ann)}
        out["windows"][wk] = res_w
    Cbar = abs(g85["south"]["Cbar_raw"]); O = g85["south"]["observed_trend"]
    prop = {}
    for wk, W in out["windows"].items():
        Rg, Ro = g85["windows"][wk]["R_global"], g85["windows"][wk]["R_ocean_contribution"]
        for k, v in W.items():
            hi = v["hi"] if "hi" in v else v["E"] + v["h"]
            for form, R in (("global", Rg), ("ocean", Ro)):
                g = max(hi, 0) / R
                prop[f"{wk}|{k}|{form}"] = {"g_max_pct": 100 * g, "A_max": g * Cbar, "share_observed": g * Cbar / O,
                                            "share_residual": g * 67.93188785557936 / G73B_RESID, "share_residual_lower_0.880": g * 67.93188785557936 / 0.880}
    out["propagation"] = prop
    P = prop["2005-07_2022-12|IAP_a1.0|ocean"]
    out["primary"] = P
    out["decision"] = ("cannot carry most of the observed southern darkening" if P["A_max"] < 0.5 * O else
                       "could carry most of it" if P["A_max"] >= O else "could carry part of it")
    ok = all(v["pass"] for v in out["verification"].values()); out["verification_pass"] = ok
    (OD / "result_g85b.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["verification"], indent=1, default=float))
    for wk, W in out["windows"].items():
        print(wk, {k: {q: round(x, 3) for q, x in v.items()} for k, v in W.items()})
    print("primary", {k: round(v, 3) for k, v in P.items()}, "->", out["decision"])
    sh = [v["share_observed"] for v in prop.values()]; print("share of observed across variants %.2f-%.2f" % (min(sh), max(sh)))


ROOT_IAP = RAW.parent / "extract" / "iap_ohc" / "iap_ohc_global_monthly.nc"

if __name__ == "__main__":
    paired() if "--paired" in sys.argv else main()
