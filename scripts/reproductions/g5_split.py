"""G5 split stage: amount / optical-depth splits of the Stage 0c SWCRE_low trend (definitions fixed in
docs/analysis_plan.md, "G5 split stage", 2026-10-31, before any split was computed).

(i)   kernel-change split: amount = sum Kbar L_n(t); brightness = sum Lbar_n K(t); cross = total - amount - brightness.
(ii)  climatological-kernel Zelinka et al. 2013 split of sum Kbar L_n into amount, tau redistribution, altitude, residual.
(iii) as (ii) with the time-varying FBCT kernel K(t) (binned by MODIS tau).
Each component is built per product exactly like scripts/reproductions/stage0c_swcre_low.py `main` (climatological fill of K where
L > 0, (1 - U_clim) obscuration factor, NOAA-20 shifted by the per-cell calendar-month overlap difference, S-bar/S
normalisation, 60 S-60 N scaled to the global area, trend of the deseasonalised series, Jul 2003 - Jun 2024).
Output: outputs/g5/split.json
"""
import json, sys
from pathlib import Path

import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from stage0c_swcre_low import load
from darkening.config import OUT
from darkening.stats import area_mean, deseasonalize, linear_trend, zone_weights
from darkening import runlog

S = ("od_bin", "low_bin")


def clim(x, ds):
    return x.groupby("time.month").mean("time").sel(month=ds["time.month"]).drop_vars("month")


def components(ds):
    k = ds.clr_sw - ds.Rcld_sw
    kbar = clim(k, ds)
    k = xr.where(k.isnull(), kbar, k).fillna(0)        # empty bins too (review fix: they are weighted by Lbar in the splits)
    kbar = kbar.fillna(0)
    ln = (ds.L / (1 - ds.U)).fillna(0)
    lnbar = clim(ln, ds)
    fac = (1 - clim(ds.U, ds))
    c = {"total": (k * ln).sum(S), "i_amount": (kbar * ln).sum(S), "i_brightness": (lnbar * k).sum(S)}
    c["i_cross"] = c["total"] - c["i_amount"] - c["i_brightness"]
    LT = ln.sum(S); LTbar = lnbar.sum(S)
    frac = (lnbar / LTbar).where(LTbar > 0, 0)
    Lstar = ln - frac * LT
    for tag, K in (("ii", kbar), ("iii", k)):
        tot = (K * ln).sum(S)
        amount = (K * frac).sum(S) * LT
        wt = lnbar.sum("low_bin"); wp = lnbar.sum("od_bin")
        K_tau = ((K * lnbar).sum("low_bin") / wt).where(wt > 0, 0)
        K_p = ((K * lnbar).sum("od_bin") / wp).where(wp > 0, 0)
        tau = (K_tau * Lstar.sum("low_bin")).sum("od_bin")
        alt = (K_p * Lstar.sum("od_bin")).sum("low_bin")
        c.update({f"{tag}_total": tot, f"{tag}_amount": amount, f"{tag}_tau": tau, f"{tag}_altitude": alt,
                  f"{tag}_residual": tot - amount - tau - alt})
    ok = ds.U.notnull()
    return {n: (fac * v).where(ok) for n, v in c.items()}


def main():
    ta, _ = load("fbct_ta_4a"); n20, _ = load("fbct_n20_1b")
    cta = components(ta.sel(time=slice("2003-01", "2022-04")))
    cn = components(n20.sel(time=slice("2018-05", "2024-07")))
    ins = xr.concat([ta.insol.sel(time=slice("2003-01", "2022-04")), n20.insol.sel(time=slice("2022-05", "2024-07"))], "time")
    ins = ins.sel(time=slice("2003-07", "2024-06"))
    ov = slice("2018-05", "2022-04")
    res = {}
    for name in cta:
        a, b = cta[name], cn[name]
        diff = b.sel(time=ov).groupby("time.month").mean("time") - a.sel(time=ov).groupby("time.month").mean("time")
        b_adj = (b.sel(time=slice("2022-05", "2024-07")).groupby("time.month") - diff).drop_vars("month")
        f = xr.concat([a, b_adj], "time").sel(time=slice("2003-07", "2024-06"))
        f = f * ins.mean("time") / ins
        lat60 = abs(f.lat) <= 60
        w = zone_weights(f.lat); frac60 = float(w.where(lat60).sum() / w.sum())
        s = (area_mean(f.where(lat60), lat60.broadcast_like(f.isel(time=0, drop=True))) * frac60).compute()
        tr = linear_trend(deseasonalize(s).values)
        res[name] = {"slope": tr["slope"], "se": tr["se"], "ci95": tr["ci95"]}
        print(f"{name:16s} {tr['slope']:+.3f} +- {tr['se']:.3f}", flush=True)
    res["checks"] = {"i_sum_minus_total": res["i_amount"]["slope"] + res["i_brightness"]["slope"] + res["i_cross"]["slope"] - res["total"]["slope"],
                     "iii_total_equals_total": res["iii_total"]["slope"] - res["total"]["slope"]}
    res["ceppi_statement"] = {"amount": 0.21, "optical_depth": 0.01}
    (OUT / "g5").mkdir(exist_ok=True)
    (OUT / "g5" / "split.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OUT / "g5" / "split_log", {"extracts": ["data/extract/fbct_ta_4a", "data/extract/fbct_n20_1b"]})


if __name__ == "__main__":
    main()
