"""G66 (docs/analysis_plan.md, pre-registered 2026-11-18T19:22:36Z): multi-model observed-ocean-forced ensembles and the 2015-16
southern cloud step; forcing-fixed arms; GOGA vs TOGA.

Stages (.venv/bin/python scripts/southern_shift/g66_ensembles.py fetch_nird | fetch_am4 | fetch_gdex | run):
  fetch_*  download (checksum-verified where published) or OPeNDAP-subset, reduce every run to monthly band means of the SW cloud
           effect C = rsutcs - rsut and of cloud cover on the 1-degree grid (g23.to_grid; masks as G65), delete raw files.
           -> outputs/g66/series/<family>__<arm>__<member>.csv, provenance outputs/g66/fetch_<source>.json. Resumable.
  run      verification, member steps, arm means, decisions -> outputs/g66/result.json.
"""
import hashlib, json, os, sys, time, warnings, urllib.request
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as sps

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import fetch_cmip6_zonal as z  # noqa: E402
import g65_amip_step as g65  # noqa: E402
from darkening.config import ROOT, OUT  # noqa: E402
from darkening.stats import zone_weights  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / os.environ.get("G66_OUT", "g66"); SER = OD / "series"          # G81 (2026-11-24) reuses the fetch with G66_OUT=g81, G66_Y0=2001
TMP = ROOT / "data" / "extract" / (os.environ.get("G66_OUT", "g66") + "_tmp")
Y0, Y1 = int(os.environ.get("G66_Y0", 2011)), int(os.environ.get("G66_Y1", 2019))
NIRD_VARS = tuple(os.environ.get("G66_VARS", "rsut,rsutcs,rsdt,clt").split(","))          # G81a second pass: G66_VARS=cllvi,clivi
NIRD_REQ = set(os.environ.get("G66_REQ", "rsut,rsutcs,rsdt").split(","))
NIRD = "https://data.archive.sigma2.no/dataset/9c0a3fcc-261c-43f1-aae4-76075140486f/download/"
NIRD_ARMS = {("CESM2", "varying"): "baseCEDS21", ("CESM2", "fixed"): "constALL", ("NorESM2", "varying"): "base", ("NorESM2", "fixed"): "all2000",
             ("HadGEM3", "varying"): "amip", ("HadGEM3", "fixed"): "amip-constantALL"}
AM4 = {"varying": "https://zenodo.org/records/4784726/files/vf_200101_202012_ens120_LWP.nc?download=1",
       "fixed": "https://zenodo.org/records/4784726/files/ff_200101-202012_ens120_LWP.nc?download=1"}
GDEX = "https://tds.gdex.ucar.edu/thredds/dodsC/files/g/d651010/"
_M = None


def M():
    global _M
    if _M is None:
        _M = (g65.masks(), zone_weights(xr.DataArray(g65.GRID_LAT, dims="lat")).values[:, None] * np.ones((1, 360)))
    return _M


def reduce_da(da, ym):
    """da (time, lat, lon) on a native lat-lon grid with month labels ym -> band means on the 1-degree grid, global native mean, v2 pair."""
    import g23_perfect_model as g23
    m, w = M()
    lat = da["lat"].values; latw = xr.DataArray(np.cos(np.radians(lat)), dims="lat", coords={"lat": da["lat"]})
    glob = ((da * latw).sum(("lat", "lon")) / (latw.sum() * da.sizes["lon"])).values
    sel = (da["lat"] >= -60) & (da["lat"] <= -40)
    nat = float((da.isel(time=0).where(sel) * latw).sum() / (latw.where(sel) * xr.ones_like(da.isel(time=0))).sum())
    x = da.assign_coords(time=pd.date_range("2000-01-01", periods=da.sizes["time"], freq="MS"))
    x = x.where(np.abs(x["lat"]) <= 75, drop=True)
    g1 = g23.to_grid(x).values
    out = {k: g65.bmean(g1, mm, w) for k, mm in m.items()}
    out["global"] = glob
    return pd.DataFrame(out, index=[f"{i // 12}-{i % 12 + 1:02d}" for i in ym]), (nat, float(out["S_all"][0]))


def window(ds, fname=None):
    try:
        y, mo, _, _ = z._year_month(ds)
    except RuntimeError:
        # NorESM2 files in the NIRD archive: time units "day since 01-01-1850" (non-standard) with end-of-month labels and no bounds;
        # months are taken from the file-name period, which must match the record length exactly (correction recorded 2026-11-18)
        import re as _re
        m = _re.search(r"(\d{4})(\d{2})-(\d{4})(\d{2})\.nc$", fname or "")
        if not m:
            raise
        a = int(m[1]) * 12 + int(m[2]) - 1; b = int(m[3]) * 12 + int(m[4]) - 1
        if b - a + 1 != ds.sizes["time"]:
            raise RuntimeError(f"file-name period {b - a + 1} months != record length {ds.sizes['time']}")
        ymi = np.arange(a, b + 1); y, mo = ymi // 12, ymi % 12 + 1
    sel = np.where((y >= Y0) & (y <= Y1))[0]
    return sel, (y * 12 + mo - 1)[sel]


def save(family, arm, member, cols, v2, prov):
    SER.mkdir(parents=True, exist_ok=True)
    df = pd.concat({k: v for k, v in cols.items()}, axis=1)
    df.columns = [f"{a}_{b}" for a, b in df.columns]
    df.to_csv(SER / f"{family}__{arm}__{member}.csv")
    prov[f"{family}__{arm}__{member}"] = {"status": "ok", "months": len(df), "v2": v2}


def _ranged(url, dest, size, nparts=8):
    """Parallel byte-range download (Zenodo serves ~0.15 MB/s per connection, ~3 MB/s over 4+; added 2026-11-24)."""
    from concurrent.futures import ThreadPoolExecutor
    step = -(-size // nparts); parts = [(i * step, min(size, (i + 1) * step) - 1) for i in range(nparts)]
    def get(i):
        lo, hi = parts[i]; pf = dest.with_suffix(dest.suffix + f".r{i}")
        have = pf.stat().st_size if pf.exists() else 0
        for a in range(6):
            if lo + have > hi:
                return
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "darkening-g66/1.0", "Range": f"bytes={lo + have}-{hi}"})
                with urllib.request.urlopen(req, timeout=120) as r, open(pf, "ab") as f:
                    while b := r.read(1 << 22):
                        f.write(b); have += len(b)
            except Exception:  # noqa
                time.sleep(10 * (a + 1))
        if lo + have <= hi:
            raise RuntimeError(f"range {i} incomplete")
    with ThreadPoolExecutor(nparts) as ex:
        list(ex.map(get, range(nparts)))
    with open(dest, "wb") as f:
        for i in range(nparts):
            pf = dest.with_suffix(dest.suffix + f".r{i}"); f.write(pf.read_bytes()); pf.unlink()


def download(url, dest, md5=None):
    h = hashlib.md5(); n = 0
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "darkening-g66/1.0", "Range": "bytes=0-0"})   # Zenodo honours ranges
        with urllib.request.urlopen(req, timeout=60) as r:                                                       # without advertising them
            rng = r.status == 206; cr = r.headers.get("Content-Range", ""); size = int(cr.split("/")[-1]) if "/" in cr else 0
        if rng and size > 200_000_000:
            _ranged(url, dest, size)
            with open(dest, "rb") as f:
                while b := f.read(1 << 24):
                    h.update(b)
            if dest.stat().st_size != size or (md5 and h.hexdigest() != md5):
                dest.unlink(missing_ok=True); raise RuntimeError(f"ranged download check failed {dest.name}")
            return size
    except RuntimeError:
        raise
    except Exception:  # noqa  (HEAD not supported: fall back to one stream)
        h = hashlib.md5()
    for a in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "darkening-g66/1.0"}), timeout=120) as r, open(dest, "wb") as f:
                while b := r.read(1 << 22):
                    f.write(b); h.update(b); n += len(b)
            if md5 and h.hexdigest() != md5:
                raise RuntimeError(f"md5 mismatch {dest.name}")
            return n
        except Exception as e:  # noqa
            last = e; time.sleep(10 * (a + 1)); h = hashlib.md5(); n = 0
    raise last


# ---------------------------------------------------------------------------------------------- NIRD (CESM2, NorESM2, HadGEM3)
def nird_toc():
    p = OD / "nird_table_of_contents.csv"
    if not p.exists():
        OD.mkdir(parents=True, exist_ok=True)
        download(NIRD + "table_of_contents_10.11582_2024.00024.csv", p)
    rows = []
    for line in p.read_text().splitlines()[2:]:
        f = [x.strip() for x in line.split("|")]
        if len(f) >= 7:
            rows.append({"url": f[0], "path": f[2], "size": int(f[4]), "md5": f[6]})
    return rows


def nird_runs(rows):
    runs = {}
    for r in rows:
        p = r["path"]
        if p.startswith("CESM2/EEIv1n"):
            d, fn = p.split("/")[1], p.split("/")[2]
            mem, exp = d[len("EEIv1"):].split("_", 1); var = fn.split("_")[0]
            fam = "CESM2"
        elif p.startswith("NorESM2/NorESM2.newceds."):
            d, fn = p.split("/")[1], p.split("/")[2]
            exp, mem = d.split(".")[2], d.split(".")[3]; var = fn.split(".")[-3]
            fam = "NorESM2"
        elif p.startswith("HadGEM3/"):
            fn = p.split("/")[1]; parts = fn.split("_"); var, exp, mem = parts[0], parts[3], parts[4]
            fam = "HadGEM3"
        else:
            continue
        arm = {v: k[1] for k, v in NIRD_ARMS.items() if k[0] == fam}.get(exp)
        if arm is None or var not in NIRD_VARS:
            continue
        runs.setdefault((fam, arm, mem), {})[var] = r
    return runs


def fetch_nird():
    TMP.mkdir(parents=True, exist_ok=True)
    runs = nird_runs(nird_toc())
    pj = OD / "fetch_nird.json"; prov = json.loads(pj.read_text()) if pj.exists() else {}
    print("NIRD runs:", len(runs), sorted({(f, a) for f, a, _ in runs}), flush=True)
    for (fam, arm, mem), vs in sorted(runs.items()):
        if (SER / f"{fam}__{arm}__{mem}.csv").exists():
            continue
        try:
            if not NIRD_REQ <= set(vs):
                raise RuntimeError(f"variables present: {sorted(vs)}")
            cols, v2 = {}, None
            for var, r in vs.items():
                dest = TMP / Path(r["path"]).name
                download(r["url"], dest, r["md5"])
                with xr.open_dataset(dest, decode_times=False) as ds:
                    sel, ym = window(ds, dest.name)
                    da = ds[var].isel(time=sel).load()
                    if "lev" in da.dims or da.ndim != 3:
                        raise RuntimeError(f"{var} dims {da.dims}")
                    df, vv = reduce_da(da, ym)
                dest.unlink(missing_ok=True)
                cols[var] = df
                if var == "rsut":
                    v2 = vv
            save(fam, arm, mem, cols, v2, prov)
        except Exception as e:  # noqa
            prov[f"{fam}__{arm}__{mem}"] = {"status": "failed", "error": f"{type(e).__name__}: {str(e)[:300]}"}
        pj.write_text(json.dumps(prov, indent=1, default=float))
        print(fam, arm, mem, prov[f"{fam}__{arm}__{mem}"]["status"], prov[f"{fam}__{arm}__{mem}"].get("error", ""), flush=True)
    runlog.write(OD / "fetch_nird_log", {"inputs": ["NIRD 10.11582/2024.00024"]}, {"stage": "fetch_nird"})


# ---------------------------------------------------------------------------------------------- GFDL AM4 (Zenodo)
def fetch_am4():
    TMP.mkdir(parents=True, exist_ok=True)
    pj = OD / "fetch_am4.json"; prov = json.loads(pj.read_text()) if pj.exists() else {}
    api = json.loads(urllib.request.urlopen("https://zenodo.org/api/records/4784726", timeout=60).read())
    md5s = {f["key"]: f["checksum"].split(":")[1] for f in api["files"]}
    for arm, url in AM4.items():
        key = url.split("/files/")[1].split("?")[0]
        if all((SER / f"AM4__{arm}__m{k + 1:02d}.csv").exists() for k in range(20)):
            continue
        dest = TMP / key
        if not dest.exists():
            download(url, dest, md5s.get(key))
        with xr.open_dataset(dest, decode_times=False) as ds:
            sel, ym = window(ds)
            mdim = [d for d in ds["swup_toa"].dims if d not in ("time", "lat", "lon")][0]
            for k in range(ds.sizes[mdim]):
                cols = {}; v2 = None
                for var, nm in (("rsut", "swup_toa"), ("rsutcs", "swup_toa_clr"), ("rsdt", "swdn_toa"), ("clt", "tot_cld_amt")):
                    da = ds[nm].isel({mdim: k, "time": sel}).load()
                    df, vv = reduce_da(da, ym); cols[var] = df
                    if var == "rsut":
                        v2 = vv
                save("AM4", arm, f"m{k + 1:02d}", cols, v2, prov)
                print("AM4", arm, k + 1, flush=True)
        dest.unlink(missing_ok=True)
        pj.write_text(json.dumps(prov, indent=1, default=float))
    runlog.write(OD / "fetch_am4_log", {"inputs": ["Zenodo 4784726"]}, {"stage": "fetch_am4"})


# ---------------------------------------------------------------------------------------------- CESM2 GOGA / TOGA (GDEX OPeNDAP)
def gdex_urls(arm, n, var):
    if arm == "GOGA":
        b = GDEX + f"global/CESM2.1_GOGA_ERSSTv5/atm/proc/tseries/month_1/{var}/"
        return [b + f"f.e21.FHIST_BGC.f09_f09.historical.ersstv5.goga.ens{n:02d}.cam.h0.{var}.188001-201412.nc",
                b + f"f.e21.FSSP370_BGC.f09_f09.ssp370.ersstv5.goga.{n:02d}.cam.h0.{var}.201501-201912.nc"]
    b = GDEX + "tropical/"
    return [b + f"f.e21.FHIST.f09_f09.historical.ersstv5.toga.ens{n:02d}/atm/month_1/f.e21.FHIST.f09_f09.historical.ersstv5.toga.ens{n:02d}.cam.h0.{var}.188001-201412.nc",
            b + f"f.e21.FSSP370.f09_f09.ssp370.ersstv5.toga.{n:02d}/atm/month_1/f.e21.FSSP370.f09_f09.ssp370.ersstv5.toga.{n:02d}.cam.h0.{var}.201501-201912.nc"]


def read_gdex(urls, var):
    parts, yms = [], []
    for u in urls:
        for a in range(4):
            try:
                with xr.open_dataset(u, decode_times=False) as ds:
                    sel, ym = window(ds)
                    if sel.size:
                        parts.append(ds[var].isel(time=sel).load()); yms.append(ym)
                break
            except Exception as e:  # noqa
                last = e; time.sleep(15 * (a + 1))
        else:
            raise last
    return xr.concat(parts, "time"), np.concatenate(yms)


def fetch_gdex():
    pj = OD / "fetch_gdex.json"; prov = json.loads(pj.read_text()) if pj.exists() else {}
    for arm in ("GOGA", "TOGA"):
        for n in range(1, 11):
            mem = f"m{n:02d}"
            if (SER / f"CESM2-ERSST__{arm}__{mem}.csv").exists():
                continue
            try:
                f = {v: read_gdex(gdex_urls(arm, n, v), v) for v in ("FSNTOA", "FSNTOAC", "SOLIN", "CLDTOT")}
                ym = f["SOLIN"][1]
                if not all(np.array_equal(f[v][1], ym) for v in f):
                    raise RuntimeError("month labels differ between variables")
                sol = f["SOLIN"][0]
                cols = {}
                cols["rsut"], v2 = reduce_da(sol - f["FSNTOA"][0], ym)
                cols["rsutcs"], _ = reduce_da(sol - f["FSNTOAC"][0], ym)
                cols["rsdt"], _ = reduce_da(sol, ym)
                cols["clt"], _ = reduce_da(100.0 * f["CLDTOT"][0], ym)
                save("CESM2-ERSST", arm, mem, cols, v2, prov)
            except Exception as e:  # noqa
                prov[f"CESM2-ERSST__{arm}__{mem}"] = {"status": "failed", "error": f"{type(e).__name__}: {str(e)[:300]}"}
            pj.write_text(json.dumps(prov, indent=1, default=float))
            print("GDEX", arm, mem, prov[f"CESM2-ERSST__{arm}__{mem}"]["status"], prov[f"CESM2-ERSST__{arm}__{mem}"].get("error", ""), flush=True)
    runlog.write(OD / "fetch_gdex_log", {"inputs": ["NCAR GDEX d651010 (OPeNDAP)"]}, {"stage": "fetch_gdex"})


# ---------------------------------------------------------------------------------------------- run
def arm_stats(steps):
    st = np.array([s for s in steps if np.isfinite(s)]); n = st.size
    if n < 2:
        return {"n": int(n), "P": float(st.mean()) if n else float("nan"), "ci95": float("nan"), "sd": float("nan")}
    return {"n": int(n), "P": float(st.mean()), "ci95": float(sps.t.ppf(0.975, n - 1) * st.std(ddof=1) / np.sqrt(n)), "sd": float(st.std(ddof=1))}


def label(a, O):
    if a["n"] < 3 or not np.isfinite(a["ci95"]):
        return "not decided (fewer than 3 valid members)"
    if a["P"] >= 0.5 * O and a["P"] - a["ci95"] > 0:
        return "reproduces the step"
    if a["P"] + a["ci95"] < 0.5 * O:
        return "does not reproduce it"
    return "undetermined"


def run():
    O = json.loads((OUT / "g65" / "result.json").read_text())["observed"]["primary"]
    res = {"observed_G65": O, "members": {}, "arms": {}, "verification": {"failed_runs": []}}
    provs = {}
    for f in OD.glob("fetch_*.json"):
        provs.update(json.loads(f.read_text()))
    for p in sorted(SER.glob("*.csv")):
        fam, arm, mem = p.stem.split("__")
        df = pd.read_csv(p, index_col=0)
        C = {b: df[f"rsutcs_{b}"] - df[f"rsut_{b}"] for b in ("S", "T", "N")}
        g_rsdt = float(df["rsdt_global"].mean()); g_C = float((df["rsutcs_global"] - df["rsut_global"]).mean())
        nat, reg = provs.get(p.stem, {}).get("v2", [np.nan, np.nan])
        v2 = abs(reg / nat - 1) if nat else np.nan
        ok = (335 <= g_rsdt <= 345) and (-60 <= g_C <= -35) and v2 <= 0.005
        rec = {"family": fam, "arm": arm, "v1_rsdt": g_rsdt, "v1_C": g_C, "v2": v2, "valid": bool(ok),
               "steps": {b: g65.wstep(C[b], g65.BEFORE, g65.AFTER)["step"] for b in C}}
        if "clt_S" in df:
            rec["clt_step_S_pp"] = g65.wstep(df["clt_S"], g65.BEFORE, g65.AFTER)["step"]
        res["members"][p.stem] = rec
        if not ok:
            res["verification"]["failed_runs"].append(p.stem)
    groups = {}
    for k, r in res["members"].items():
        if r["valid"]:
            groups.setdefault((r["family"], r["arm"]), []).append(r)
    for (fam, arm), rs in sorted(groups.items()):
        a = {b: arm_stats([r["steps"][b] for r in rs]) for b in ("S", "T", "N")}
        a["clt_S"] = arm_stats([r.get("clt_step_S_pp", np.nan) for r in rs])
        a["label_S"] = label(a["S"], O["S"]["step"])
        res["arms"][f"{fam}|{arm}"] = a
    fam_dec = {}
    for fam in ("CESM2", "NorESM2", "HadGEM3", "AM4"):
        v, f = res["arms"].get(f"{fam}|varying"), res["arms"].get(f"{fam}|fixed")
        fam_dec[fam] = {"varying": v["label_S"] if v else "missing", "fixed": f["label_S"] if f else "missing",
                        "ocean_driven_in_this_model": bool(v and f and v["label_S"] == f["label_S"] == "reproduces the step")}
    nrep = sum(d["varying"] == "reproduces the step" for d in fam_dec.values())
    res["families"] = fam_dec
    res["paper_level"] = ("observed-ocean-forced atmospheres generally reproduce the southern step" if nrep >= 3 else
                          "generally do not" if nrep <= 1 else "model-dependent")
    g, t = res["arms"].get("CESM2-ERSST|GOGA"), res["arms"].get("CESM2-ERSST|TOGA")
    if g and t and (g["S"]["n"] < 3 or t["S"]["n"] < 3):
        res["goga_toga"] = {"decision": "not decided (fewer than 3 valid members in an arm)"}      # registered gate (review fix)
    elif g and t:
        gs = [r["steps"]["S"] for r in groups[("CESM2-ERSST", "GOGA")]]; ts = [r["steps"]["S"] for r in groups[("CESM2-ERSST", "TOGA")]]
        tt = sps.ttest_ind(gs, ts, equal_var=False); d = float(np.mean(gs) - np.mean(ts))
        se = np.sqrt(np.var(gs, ddof=1) / len(gs) + np.var(ts, ddof=1) / len(ts)); dfw = tt.df if hasattr(tt, "df") else len(gs) + len(ts) - 2
        hw = float(sps.t.ppf(0.975, dfw) * se)
        if g["label_S"] == "reproduces the step" and d - hw > 0 and t["S"]["P"] < 0.5 * g["S"]["P"]:
            gt = "the step is driven from the extratropical ocean in CESM2"
        elif t["S"]["P"] >= 0.5 * g["S"]["P"] and t["S"]["P"] - t["S"]["ci95"] > 0:
            gt = "tropically driven"
        else:
            gt = "undetermined"
        res["goga_toga"] = {"GOGA_minus_TOGA": d, "ci95": hw, "decision": gt}
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print("observed S", O["S"]["step"], "±", O["S"]["ci95"])
    for k, a in res["arms"].items():
        print(f"{k:24s} n={a['S']['n']:2d}  S {a['S']['P']:+.2f}±{a['S']['ci95']:.2f}  T {a['T']['P']:+.2f}±{a['T']['ci95']:.2f}  N {a['N']['P']:+.2f}±{a['N']['ci95']:.2f}"
              f"  clt_S {a['clt_S']['P']:+.2f}±{a['clt_S']['ci95']:.2f}  -> {a['label_S']}")
    print("families", fam_dec); print("paper-level:", res["paper_level"]); print("GOGA/TOGA:", res.get("goga_toga")); print("failed:", res["verification"]["failed_runs"])
    runlog.write(OD, {"inputs": ["outputs/g66/series", "outputs/g65/result.json"]}, {"stage": "run"})


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    {"fetch_nird": fetch_nird, "fetch_am4": fetch_am4, "fetch_gdex": fetch_gdex, "run": run}.get(st, lambda: (_ for _ in ()).throw(SystemExit("usage: g66_ensembles.py fetch_nird|fetch_am4|fetch_gdex|run")))()
