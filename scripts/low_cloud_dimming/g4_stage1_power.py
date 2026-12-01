"""G4 Stage 1, re-scoped (pre-registered in docs/analysis_plan.md, 2026-10-30 17:54 UTC, commit 678a3a7): noise and
predicted effect sizes of the natural experiments; no outcome inside any event window is computed.

Every input series is cut at the event start before anything is computed (climatologies included), so event-window
values cannot enter. E2's noise uses the Terra/Aqua record (its NOAA-20 record is too short for placebos).
Outcomes: Y1 = ln N_d (MYD08, Grosvenor eq. 11), Y2 = low-cloud fixed-type albedo sum_b fbar_b (R_b - Rbar_b) / I
over low FBCT types (reflectance-positive), Y3 = EBAF all-sky albedo. Series: box mean of corridor/treatment minus
control (E3 primary: treatment only), anomalies from calendar-month means over each window's baseline.
DiD = mean(event) - mean(baseline); SE = SD over placebo start months; MDE = 2.8 SE.
Usage: .venv/bin/python scripts/low_cloud_dimming/g4_stage1_power.py      Output: outputs/g4/stage1.json (+ run_log)
"""
import json, sys, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
from darkening.config import RAW, OUT
from darkening.grids import land_fraction_1deg
from darkening.modis import droplet_number
from darkening.stats import deseasonalize, linear_trend, zone_weights
from darkening import runlog

OUTD = OUT / "g4"
T_START = "2002-07"
EXP = {  # name: event start, event months, baseline months, treatment box, control (box | "corridor" | None)
    "E1_IMO2020": {"start": "2020-01", "n_ev": 36, "n_base": 60},
    "E2_RedSea": {"start": "2021-01", "n_ev": 24, "n_base": 34},       # noise only, from the Terra/Aqua record (see doc)
    "E3_Holuhraun": {"start": "2014-09", "n_ev": 6, "n_base": 60, "treat": (45, 60, -40, 10), "ctrl": (45, 60, -160, -130)},
    "E4_Kilauea": {"start": "2018-05", "n_ev": 4, "n_base": 60, "treat": (10, 22, -175, -160), "ctrl": (10, 22, -150, -140)},
}
E1_BOXES = {"SE_Atlantic": (-30, 0, -20, 15), "NE_Pacific": (15, 45, -160, -115), "N_Atlantic": (30, 60, -60, 0)}


def lon180(lon):
    return ((np.asarray(lon) + 180) % 360) - 180


def box_mask(lat, lon, b):
    la0, la1, lo0, lo1 = b
    LA, LO = np.meshgrid(lat, lon180(lon), indexing="ij")
    return (LA >= la0) & (LA < la1) & (LO >= lo0) & (LO < lo1)


def on_grid(da):
    """Put any 1-degree field on lat ascending -89.5..89.5, lon 0.5..359.5."""
    da = da.rename({k: v for k, v in {"latitude": "lat", "longitude": "lon"}.items() if k in da.dims})
    da = da.assign_coords(lon=da.lon % 360).sortby("lon").sortby("lat")
    return da


def ship_flux():
    """2017-2019 mean EDGAR-HTAP v3.2 International Shipping SO2 flux per unit area on the 1-degree grid.
    CORRECTION 2026-10-30 (separate review): EDGAR gives Mg per month per 0.5-degree cell; the first runs ranked
    corridors by this mass, which favours low latitudes. It is now divided by the cell area (zone_weights), as the
    pre-registration's "flux" requires."""
    acc = None
    for y in (2017, 2018, 2019):
        with zipfile.ZipFile(RAW / "edgar_htap_v32_so2" / f"edgar_HTAPv32_{y}_SO2.zip") as z:
            name = [n for n in z.namelist() if n.endswith(".nc")][0]
            tmp = OUTD / f"_edgar_{y}.nc"; tmp.write_bytes(z.read(name))
        with xr.open_dataset(tmp) as d:
            v = d["HTAPv3_1_International_Shipping"].mean("time").load()
        tmp.unlink()
        acc = v if acc is None else acc + v
    v = on_grid((acc / 3).coarsen(lat=2, lon=2).sum())                     # Mg per month per 1-degree cell
    return v / zone_weights(v.lat)                                          # relative area: rank-preserving within a latitude


def wmean(field, mask):
    if np.isinf(field).any():
        raise ValueError("infinite values in field (an inf times a zero weight becomes NaN in weighted means)")
    w = zone_weights(field.lat).broadcast_like(field.isel(time=0, drop=True)).where(mask).fillna(0)
    return field.weighted(w).mean(("lat", "lon")).to_series()


def did(base, ev):
    """DiD of one window pair: event-window mean minus baseline mean, anomalies from baseline calendar-month means."""
    clim = base.groupby(base.index.month).mean()
    return float((ev - clim.reindex(ev.index.month).values).mean() - (base - clim.reindex(base.index.month).values).mean())


def placebos(s, event_start, n_ev, n_base):
    """DiD at every placebo start month whose windows end before the event (one value per start month)."""
    s = s[s.index < pd.Timestamp(event_start)]
    if not np.isfinite(s.values).all():                     # a skipped NaN would silently bias the placebo means
        raise ValueError(f"series has {int((~np.isfinite(s.values)).sum())} non-finite months")
    return np.array([did(s.iloc[i - n_base:i], s.iloc[i:i + n_ev]) for i in range(n_base, len(s) - n_ev + 1)])


def did_noise(s, event_start, n_ev, n_base):
    """SD of DiD over placebo start months whose windows end before the event."""
    vals = placebos(s, event_start, n_ev, n_base)
    return {"se": float(vals.std(ddof=1)), "n_placebo": int(len(vals)), "mde": float(2.8 * vals.std(ddof=1))}


def load_fields(cut, clim_end=None):
    """Y1, Y2, Y3 on the 1-degree grid, months T_START .. before `cut`. Y2's fixed-type climatology uses the months up to
    clim_end (default: all loaded months; Stage 2 passes the last pre-event month so Y2 is defined as in Stage 1)."""
    t1 = (pd.Timestamp(cut) - pd.Timedelta(days=1)).strftime("%Y-%m")
    myd = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "myd08_m3").glob("myd08_m3_20*.nc")), combine="by_coords").sel(time=slice(T_START, t1))
    nd = droplet_number(myd["Cloud_Optical_Thickness_Liquid_Mean_Mean"], myd["Cloud_Effective_Radius_Liquid_Mean_Mean"])
    y1 = on_grid(np.log(nd.where(nd > 0))).compute()
    fb = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords")[["amount", "sw", "insol"]]
    fb = fb.sel(time=slice(T_START, t1)).isel(press_layer=[0, 1])
    f = (fb.amount / 100).fillna(0); R = fb.sw.where(f > 0)
    clim = lambda x: (x if clim_end is None else x.sel(time=slice(None, clim_end))).groupby("time.month").mean("time")
    fc, Rc = clim(f), clim(R)
    at = lambda c: c.sel(month=fb["time.month"]).drop_vars("month")
    Rf = xr.where(R.isnull() & (f > 0), at(Rc), R)
    y2 = ((at(fc) * (Rf - at(Rc)).fillna(0)).sum(("od_bin", "press_layer")) / fb.insol).where(fb.insol > 0)
    share = ((at(fc) * at(Rc).fillna(0)).sum(("od_bin", "press_layer")) / fb.insol).where(fb.insol > 0)
    y2, share = on_grid(y2).compute(), on_grid(share).compute()
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc").sel(time=slice(T_START, t1))
    y3 = on_grid((eb.toa_sw_all_mon / eb.solar_mon).where(eb.solar_mon > 0)).compute()   # polar night: 0/0 and x/0 = inf
    for y in (y1, y2, y3, share):
        y["time"] = pd.to_datetime(y.time.values).to_period("M").to_timestamp()
    return {"Y1": y1, "Y2": y2, "Y3": y3}, share


def predictions(cut_fields, ocean):
    """S_std and S_NH (d ln A / d ln N_d at fixed type), from pre-event data and saved G1g/G1i results."""
    shapes = json.loads((OUT / "g1g" / "shapes.json").read_text())["aqua"]
    med = json.loads((OUT / "g1g" / "cell_medians.json").read_text())["aqua"]
    low = [k for k in shapes if k.startswith("low")]
    dlnA_dre = float(np.mean([shapes[k]["dlnA_dre"] for k in low]))
    S_std = dlnA_dre * 14.0 * (-7.0 / 15.0)
    w = np.array([med[k]["n_fp"] for k in low]); p = np.array([1 - med[k]["L"] / med["dcc"]["L"] for k in low])
    g1i = json.loads((OUT / "g1i" / "aqua.json").read_text())["partitions"]["lat"]["pooled_A"]["nh_minus_sh"]
    dA = g1i["value"] / 100 * float((w * p).sum() / w.sum())                 # NH - SH ln A excess per decade
    # CORRECTION 2026-10-30 (review): the pre-registration specifies the 2003-2022 trend (the first run used 2003-2019).
    # A global NH - SH trend, not a corridor outcome, so the post-2019 months do not leak into any DiD.
    myd = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "myd08_m3").glob("myd08_m3_20*.nc")), combine="by_coords").sel(time=slice("2003-01", "2022-12"))
    nd = droplet_number(myd["Cloud_Optical_Thickness_Liquid_Mean_Mean"], myd["Cloud_Effective_Radius_Liquid_Mean_Mean"])
    y1 = on_grid(np.log(nd.where(nd > 0))).compute()
    y1["time"] = pd.to_datetime(y1.time.values).to_period("M").to_timestamp()
    nh = box_mask(y1.lat, y1.lon, (15, 60, -180, 180)) & ocean; sh = box_mask(y1.lat, y1.lon, (-60, -15, -180, 180)) & ocean
    def lnser(m):                                                            # ln of the area-mean N_d, as Stage 0b
        s = wmean(np.exp(y1), m); s.index = pd.DatetimeIndex(s.index)
        return np.log(s)
    tr = lambda s: linear_trend(deseasonalize(xr.DataArray(s.values, coords={"time": s.index}, dims="time")).values)["slope"]
    dN = tr(lnser(nh)) - tr(lnser(sh))
    return {"dlnA_dre_per_um": dlnA_dre, "S_std": S_std, "g1i_nh_minus_sh_pct_dec": g1i["value"], "dlnA_nh_minus_sh_per_dec": dA,
            "dlnNd_trend_nh_minus_sh_per_dec": dN, "S_NH": dA / dN if dN != 0 else None}


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    ocean = land_fraction_1deg().pipe(on_grid) < 0.5
    res = {"experiments": {}}
    flux = ship_flux()
    cache = {}
    for name, e in EXP.items():
        cut = e["start"] if name != "E2_RedSea" else "2020-01"          # E2 noise: Terra/Aqua record, pre-IMO2020 period
        if cut not in cache:
            cache[cut] = load_fields(cut)
        fields, share = cache[cut]
        oc = ocean.reindex_like(fields["Y2"].isel(time=0, drop=True), method="nearest").values
        lat, lon = fields["Y2"].lat.values, fields["Y2"].lon.values
        if name in ("E1_IMO2020", "E2_RedSea"):
            boxes = E1_BOXES if name == "E1_IMO2020" else {"SE_Atlantic": E1_BOXES["SE_Atlantic"]}
            fl = flux.reindex(lat=lat, lon=lon, method="nearest").values
            out = {}
            for b, bb in boxes.items():
                inbox = box_mask(lat, lon, bb) & oc & np.isfinite(fl)
                v = fl[inbox]; hi, lo = np.quantile(v, 0.9), np.quantile(v, 0.5)
                corr, ctrl = inbox & (fl >= hi), inbox & (fl <= lo)
                r = {"n_corridor_cells": int(corr.sum()), "n_control_cells": int(ctrl.sum())}
                for y, fld in fields.items():
                    s = wmean(fld, corr) - wmean(fld, ctrl); s.index = pd.DatetimeIndex(s.index)
                    r[y] = did_noise(s, cut, e["n_ev"], e["n_base"])
                if name == "E1_IMO2020":
                    y1 = fields["Y1"].sel(time=slice("2015-01", "2019-12"))
                    diff = float((wmean(y1, corr) - wmean(y1, ctrl)).mean())
                    r["baseline_lnNd_corridor_minus_control"] = diff
                    r["dlnNd_pred"] = -0.8 * diff if diff > 0 else 0.0
                    r["low_albedo_share_corridor"] = float(wmean(share.sel(time=slice("2015-01", "2019-12")), corr).mean())
                out[b] = r
            res["experiments"][name] = out
        else:
            tm = box_mask(lat, lon, e["treat"]) & oc; cm = box_mask(lat, lon, e["ctrl"]) & oc
            r = {"n_treat_cells": int(tm.sum()), "n_control_cells": int(cm.sum())}
            for y, fld in fields.items():
                st = wmean(fld, tm); st.index = pd.DatetimeIndex(st.index)
                sc = wmean(fld, cm); sc.index = pd.DatetimeIndex(sc.index)
                r[y] = did_noise(st if name == "E3_Holuhraun" else st - sc, cut, e["n_ev"], e["n_base"])
                if name == "E3_Holuhraun":
                    r[y + "_spatial_DiD"] = did_noise(st - sc, cut, e["n_ev"], e["n_base"])
            r["low_albedo_share_treat"] = float(wmean(share, tm).mean())
            res["experiments"][name] = r
        print(name, json.dumps(res["experiments"][name], default=float)[:900], flush=True)
    pred = predictions(cache["2020-01"][0], ocean.reindex_like(cache["2020-01"][0]["Y1"].isel(time=0, drop=True), method="nearest").values)
    res["predictions"] = pred
    dS = abs(pred["S_NH"] - pred["S_std"]) if pred["S_NH"] is not None else None
    dec = {}
    for b, r in res["experiments"]["E1_IMO2020"].items():
        eff2 = dS * abs(r["dlnNd_pred"]) * r["low_albedo_share_corridor"] if dS else None
        dec[b] = {"first_stage_powered": bool(r["Y1"]["mde"] < abs(r["dlnNd_pred"])),
                  "fixed_type_effect_difference_albedo": eff2, "fixed_type_powered": bool(eff2 is not None and r["Y2"]["mde"] < eff2)}
    for name in ("E2_RedSea", "E3_Holuhraun", "E4_Kilauea"):
        rr = res["experiments"][name]; rr = rr["SE_Atlantic"] if name == "E2_RedSea" else rr
        share_k = "low_albedo_share_corridor" if name == "E2_RedSea" else "low_albedo_share_treat"
        sh = rr.get(share_k) or res["experiments"]["E1_IMO2020"]["SE_Atlantic"]["low_albedo_share_corridor"]
        dec[name] = {"min_abs_dlnNd_for_fixed_type_power": rr["Y2"]["mde"] / (dS * sh) if dS else None}
    res["decision"] = dec
    print("predictions", json.dumps(pred, default=float), flush=True)
    print("decision", json.dumps(dec, default=float), flush=True)
    (OUTD / "stage1.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OUTD / "stage1_log", {"myd08": "data/extract/myd08_m3", "fbct": "data/extract/fbct42_ta_4a", "ebaf": "data/raw/ceres_ebaf_ed4.2.1",
                                        "edgar": "data/raw/edgar_htap_v32_so2", "g1g": "outputs/g1g", "g1i": "outputs/g1i/aqua.json"}, {})


if __name__ == "__main__":
    main()
