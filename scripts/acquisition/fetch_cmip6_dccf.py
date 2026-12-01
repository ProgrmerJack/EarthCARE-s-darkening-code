"""G62 fetch (docs/analysis_plan.md, "G62", 2026-11-18T12:09:30Z): CMIP6 change of the six meteorological cloud-controlling factors
per kelvin of global warming, abrupt-4xCO2 years 121-150 minus the parallel 30 piControl years.

Per model of the G20/G23 sample (data/extract/cmip6_ccf2d/SELECTION.json) with ts, tas, psl, uas, vas, sfcWind, ta, zg, hur, wap
(Amon, 700 hPa for the plev fields) in both experiments: the 360 months of each epoch are read from the Pangeo stores (anonymous;
reader scripts/fetch_cmip6_ccf2d.read_one, which validates units, dims, level and month labels), the CCFs are computed monthly as
in G23 (g23.to_grid to 1 degree, g5.eis_lts, g5.sst_adv; SST = ts, RH700 = hur, omega700 = wap, WS = sfcWind), averaged to the
5-degree boxes (g5.to5) and over the epoch. Global-mean tas (cos-latitude weights, all latitudes) per epoch.
piControl epoch: the 30 years parallel to abrupt years 121-150, from the abrupt store's branch_time_in_parent and
parent_time_units (cftime, piControl calendar); if unresolvable or outside the store, piControl years 121-150 of the store (flagged).
Member: the first member (sorted) with all ten variables in abrupt-4xCO2; piControl the same member if complete, else the first.
Output: outputs/g62/dccf/<model>.nc (epoch means, 5-degree, and gmst) + outputs/g62/dccf/MANIFEST.json. Resumable.
Usage: .venv/bin/python scripts/acquisition/fetch_cmip6_dccf.py [--workers N] [--models A,B]
"""
import json, os, sys, time, traceback
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import fetch_cmip6_zonal as z  # noqa: E402
import fetch_cmip6_ccf2d as f2  # noqa: E402
from darkening.config import ROOT, OUT  # noqa: E402

OD = OUT / "g62" / "dccf"
f2.BLOCK = 10 ** 6                  # read each 360-month window in one request (the 24-month default re-reads whole store chunks)
VARS = ["ts", "tas", "psl", "uas", "vas", "sfcWind", "ta", "zg", "hur", "wap"]
EXPS = ("abrupt-4xCO2", "piControl")
Y0, NY = 120, 30                    # years 121-150 (0-based offset 120)


def members(cat, model, exp):
    x = cat[(cat.source_id == model) & (cat.experiment_id == exp) & (cat.table_id == "Amon") & (cat.variable_id.isin(VARS))]
    out = {}
    for mem, g in x.groupby("member_id"):
        if set(g.variable_id) >= set(VARS):
            out[mem] = g
    return sorted(out, key=z.member_key)


def store(cat, model, mem, var, exp):
    s = f2.lookup(cat, model, mem, var, exp)
    if s is None:
        raise RuntimeError(f"no store {model} {mem} {var} {exp}")
    return s[0]


def window_labels(cat, model, mem_a, mem_p):
    """Month-label windows (year*12+month-1) of the two epochs and the provenance of the piControl window."""
    da = z._open(store(cat, model, mem_a, "tas", "abrupt-4xCO2"))
    ya, ma, _, _ = z._year_month(da); yma = ya * 12 + (ma - 1)
    if yma.size < (Y0 + NY) * 12:
        raise RuntimeError(f"abrupt-4xCO2 has {yma.size} months < {(Y0 + NY) * 12}")
    a0 = int(yma[0]) + Y0 * 12
    dp = z._open(store(cat, model, mem_p, "tas", "piControl"))
    yp, mp, calp, _ = z._year_month(dp); ymp = yp * 12 + (mp - 1)
    prov = "branch_time_in_parent"
    try:
        import cftime
        bt = float(da.attrs["branch_time_in_parent"]); pu = da.attrs["parent_time_units"]
        cal = dp["time"].attrs.get("calendar", "standard")
        d = cftime.num2date(bt, pu, calendar=cal)
        p0 = d.year * 12 + (d.month - 1) + Y0 * 12
        if not (np.isin(np.arange(p0, p0 + NY * 12), ymp).all()):
            raise ValueError("parallel window outside the piControl store")
    except Exception as e:  # noqa
        p0 = int(ymp[0]) + Y0 * 12; prov = f"store years 121-150 (branch alignment failed: {str(e)[:120]})"
        if ymp.size < (Y0 + NY) * 12:
            raise RuntimeError("piControl too short for the fallback window")
    return (a0, a0 + NY * 12 - 1), (p0, p0 + NY * 12 - 1), prov


def to_da(r):
    t = pd.date_range("2000-01-01", periods=r["data"].shape[0], freq="MS")       # placeholder monthly axis (epoch means only)
    return xr.DataArray(r["data"].astype(np.float64), dims=("time", "lat", "lon"), coords={"time": t, "lat": r["lat"], "lon": r["lon"]})


CACHE = ROOT / "data" / "extract" / "cmip6_dccf_cache"     # native epoch fields (gitignored with data/), so a restart resumes
BLK = 60                                                     # months per CCF block (memory)


def read_cached(cat, model, mem, exp, v, lo, hi):
    CACHE.mkdir(parents=True, exist_ok=True)
    cp = CACHE / f"{model}__{mem}__{exp}__{v}__{lo}_{hi}.npz"
    if cp.exists():
        z_ = np.load(cp, allow_pickle=False)
        return {"data": z_["data"], "lat": z_["lat"], "lon": z_["lon"], "notes": list(z_["notes"])}
    t1 = time.time()
    r = f2.read_one(store(cat, model, mem, v, exp), v, exp, lo, hi, latmax=90.0 if v == "tas" else f2.LATMAX)
    print(f"  {model} {exp} {v} read in {time.time() - t1:.0f} s", flush=True)
    tmp = cp.with_suffix(".tmp.npz")
    np.savez(tmp, data=r["data"].astype(np.float32), lat=r["lat"], lon=r["lon"], notes=np.array(r["notes"], dtype=str))
    os.replace(tmp, cp)
    return r


def epoch(cat, model, mem, exp, lo, hi, land):
    import g23_perfect_model as g23
    import g5_ccf_ensemble as g5
    raw, notes = {}, []
    for v in VARS:
        r = read_cached(cat, model, mem, exp, v, lo, hi)
        notes += list(r["notes"]); raw[v] = r
    x = to_da(raw["tas"]); w = np.cos(np.radians(x.lat))
    gm = float(x.weighted(w).mean(("lat", "lon")).mean("time"))
    nt = raw["ts"]["data"].shape[0]; sums, cnt = {}, 0
    for b0 in range(0, nt, BLK):
        f = {}
        for v in VARS:
            r = raw[v]; d = {"data": r["data"][b0:b0 + BLK], "lat": r["lat"], "lon": r["lon"]}
            xa = to_da(d)
            if v == "tas":
                xa = xa.sel(lat=slice(-f2.LATMAX, f2.LATMAX))
            f[v] = g23.to_grid(xa)
        ccf = {"SST": f["ts"], "RH700": f["hur"], "omega700": f["wap"], "WS": f["sfcWind"], "SSTadv": g5.sst_adv(f["uas"], f["vas"], f["ts"]),
               "EIS": g5.eis_lts(f["tas"], f["psl"], f["ta"], f["zg"], land)}
        nb = f["ts"].sizes["time"]
        for k, v in ccf.items():
            s = g5.to5(v.drop_vars([c for c in v.coords if c not in ("time", "lat", "lon")])).sum("time", min_count=1).compute()
            sums[k] = s if k not in sums else sums[k] + s
        cnt += nb
        del f, ccf
    return xr.Dataset({k: v / cnt for k, v in sums.items()}), gm, notes


def one(args):
    model, = args
    OD.mkdir(parents=True, exist_ok=True)
    dest = OD / f"{model}.nc"
    if dest.exists():
        return model, {"status": "exists"}
    t0 = time.time()
    try:
        from darkening.grids import land_fraction_1deg
        import g23_perfect_model as g23
        cat = z.load_catalogue()
        ma = members(cat, model, "abrupt-4xCO2")
        if not ma:
            return model, {"status": "skipped", "reason": "no abrupt-4xCO2 member with all variables"}
        mpl = members(cat, model, "piControl")
        if not mpl:
            return model, {"status": "skipped", "reason": "no piControl member with all variables"}
        mem_a = ma[0]; mem_p = mem_a if mem_a in mpl else mpl[0]
        (a0, a1), (p0, p1), prov = window_labels(cat, model, mem_a, mem_p)
        land = land_fraction_1deg().interp(lat=g23.GRID1.lat, lon=g23.GRID1.lon) >= 0.5
        ea, ga, na = epoch(cat, model, mem_a, "abrupt-4xCO2", a0, a1, land)
        ep, gp, npn = epoch(cat, model, mem_p, "piControl", p0, p1, land)
        ds = xr.Dataset({**{f"{k}_abrupt": ea[k] for k in ea}, **{f"{k}_pi": ep[k] for k in ep}})
        ds.attrs.update({"model": model, "member_abrupt": mem_a, "member_piControl": mem_p, "gmst_abrupt": ga, "gmst_pi": gp, "dgmst": ga - gp,
                         "abrupt_labels": json.dumps([a0, a1]), "pi_labels": json.dumps([p0, p1]), "pi_window_provenance": prov,
                         "notes": json.dumps(na + npn)[:4000]})
        tmp = OD / f"{model}.nc.tmp"; ds.to_netcdf(tmp); os.replace(tmp, dest)
        return model, {"status": "ok", "dgmst": ga - gp, "pi_window": prov, "seconds": round(time.time() - t0)}
    except Exception as e:  # noqa
        return model, {"status": "failed", "error": f"{type(e).__name__}: {str(e)[:300]}", "trace": traceback.format_exc()[-800:]}


def main():
    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    sel = json.loads((ROOT / "data" / "extract" / "cmip6_ccf2d" / "SELECTION.json").read_text())["models"]
    models = sys.argv[sys.argv.index("--models") + 1].split(",") if "--models" in sys.argv else sorted(sel)
    OD.mkdir(parents=True, exist_ok=True)
    mp = OD / "MANIFEST.json"
    man = json.loads(mp.read_text()) if mp.exists() else {}
    with ProcessPoolExecutor(w) as ex:
        for m, r in ex.map(one, [(m,) for m in models]):
            if r["status"] != "exists":
                man[m] = r
            mp.write_text(json.dumps(man, indent=1))
            print(m, r.get("status"), r.get("dgmst"), r.get("pi_window", "")[:60], r.get("error", ""), flush=True)


if __name__ == "__main__":
    main()
