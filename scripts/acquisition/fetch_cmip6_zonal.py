"""G20 fetch: zonal-mean (latitude x month) TOA SW fluxes of CMIP6 models, from the Pangeo CMIP6 Google Cloud archive.
(pre-registered in docs/analysis_plan.md, "G20", 2026-11-10 08:45 UTC)

Source: catalogue https://storage.googleapis.com/cmip6/pangeo-cmip6.csv (snapshot stored next to the extracts), Zarr
stores gs://cmip6/... read anonymously (gcsfs, token="anon"), lazily: only the time chunks that cover the window are
transferred. Table Amon, variables rsut, rsutcs, rsdt (rsdt is not needed for piControl).

Selection (pre-registered): every model with all three variables in `historical` and the scenario for at least one common
member. Primary sample = the first common member in numeric order r, i, p, f (r1i1p1f1 if present). Large ensembles = all
common members of each model that has >= 10. Scenarios: ssp245 (primary), ssp370, ssp585 (sensitivities).
For each (model, member, experiment) one NetCDF is written to data/extract/cmip6_sw_zonal/ with the zonal means over
Jan 2003-Dec 2024 (historical: 2003-01..2014-12; scenario: 2015-01..2024-12; piControl: first 500 years), the latitudes,
latitude bounds (flagged when computed from midpoints), year/month integers (never datetime64: the calendars are mixed) and the
source store URLs. The historical part is stored once per member and joined to a scenario file by g20_cmip6_bands.py.
No data defect is judged here: coverage is stored and g20_cmip6_bands.py decides and lists every drop.

Outputs: data/extract/cmip6_sw_zonal/{pangeo-cmip6.csv, SELECTION.json, MANIFEST.json, FAILURES.json, <model>__<member>__<exp>.nc}
Resumable (existing files are skipped); individual failures are logged in FAILURES.json and do not stop the run.

Usage: python scripts/acquisition/fetch_cmip6_zonal.py [--stage primary|large|ssp370|ssp585|picontrol|all ...] [--workers N] [--models A,B]
       [--dry-run] [--refresh-catalogue]
Stages are run in the order given; `all` = primary large ssp370 ssp585 (piControl only when named explicitly).

ESGF route (added 2026-11-10, "ESGF only as fallback for a model that is missing in Pangeo", G20 registration): `--source esgf`
leaves every Pangeo path above untouched and writes only new files (SELECTION_ESGF.json, MANIFEST_ESGF.json,
FAILURES_ESGF.json, esgf_search_snapshot/, <model>__<member>__<exp>.nc for models absent from the Pangeo ssp245 sample).
  --source esgf --stage survey     query ESGF Amon rsut/rsutcs/rsdt, historical + ssp245 (raw responses saved), build SELECTION_ESGF.json
  --source esgf --stage primary    fetch the primary member (files downloaded over HTTPS, checksum-verified, reduced to zonal means by
                                   fetch_one, deleted), then the integrity checks
  --source esgf --stage validate --models M --outdir DIR   re-fetch a model that is in the Pangeo sample into DIR and compare
`all` for the ESGF source = survey primary. Downloads go to --tmpdir (never inside the repo).
"""
import argparse, gzip, hashlib, json, os, re, shutil, sys, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from darkening.config import ROOT

CAT_URL = "https://storage.googleapis.com/cmip6/pangeo-cmip6.csv"
OUTDIR = ROOT / "data" / "extract" / "cmip6_sw_zonal"
VARS = ["rsut", "rsutcs", "rsdt"]
PIVARS = ["rsut", "rsutcs"]
SCENARIOS = ["ssp245", "ssp370", "ssp585"]
WIN = {"historical": (2003, 1, 2014, 12), "scenario": (2015, 1, 2024, 12)}
PI_MONTHS = 500 * 12
BLOCK = 120  # months read per zarr slice


def member_key(m):
    return tuple(int(x) for x in re.match(r"r(\d+)i(\d+)p(\d+)f(\d+)$", m).groups())


def load_catalogue(refresh=False):
    import pandas as pd
    OUTDIR.mkdir(parents=True, exist_ok=True)
    p = OUTDIR / "pangeo-cmip6.csv"
    man_p = OUTDIR / "MANIFEST.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {}
    if refresh or not p.exists():
        with urllib.request.urlopen(CAT_URL, timeout=120) as r, open(p, "wb") as f:
            while b := r.read(1 << 22):
                f.write(b)
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        man[p.name] = {"source_url": CAT_URL, "bytes": p.stat().st_size, "sha256": h,
                       "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        man_p.write_text(json.dumps(man, indent=1, sort_keys=True))
    return pd.read_csv(p, low_memory=False)


def build_selection(cat):
    """{scenario: {model: {"common": [members], "primary": m, "large": bool, "grid": g}}} plus piControl model list."""
    a = cat[(cat.table_id == "Amon") & cat.variable_id.isin(VARS) & cat.experiment_id.isin(["historical", *SCENARIOS])]
    full = a.groupby(["source_id", "experiment_id", "member_id"]).variable_id.apply(lambda s: set(s) == set(VARS))
    full = full[full].reset_index()
    sel = {}
    for scn in SCENARIOS:
        sel[scn] = {}
        for model, g in full.groupby("source_id"):
            h = set(g[g.experiment_id == "historical"].member_id)
            s = set(g[g.experiment_id == scn].member_id)
            com = sorted(h & s, key=member_key)
            if com:
                sel[scn][model] = {"common": com, "primary": com[0], "large": len(com) >= 10}
    models = sorted({m for v in sel.values() for m in v})
    pi = cat[(cat.table_id == "Amon") & cat.variable_id.isin(PIVARS) & (cat.experiment_id == "piControl")]
    pi = pi.groupby(["source_id", "member_id"]).variable_id.apply(lambda s: set(s) == set(PIVARS))
    pi = pi[pi].reset_index()
    picm = {m: sorted(g.member_id, key=member_key)[0] for m, g in pi.groupby("source_id")}
    return {"scenarios": sel, "piControl_member": picm, "models": models}


def stores(cat, model, exp, member, variables):
    x = cat[(cat.source_id == model) & (cat.experiment_id == exp) & (cat.member_id == member) & (cat.table_id == "Amon")
            & cat.variable_id.isin(variables)]
    d = {r.variable_id: (r.zstore, r.grid_label) for r in x.itertuples()}
    if set(d) != set(variables):
        raise RuntimeError(f"catalogue lacks {set(variables) - set(d)} for {model} {exp} {member}")
    return d


def fname(model, member, exp):
    return f"{model}__{member}__{exp}.nc"


# ---------------------------------------------------------------------------------------------- worker side
_BYTES = [0]


def _count_bytes():
    import gcsfs
    orig = gcsfs.GCSFileSystem._cat_file

    async def counted(self, *a, **k):
        r = await orig(self, *a, **k)
        _BYTES[0] += len(r)
        return r
    gcsfs.GCSFileSystem._cat_file = counted


def _year_month(ds):
    """Year and month integers of every time step (calendar-safe, no datetime64).

    Uses the `time` values (CMOR monthly means are labelled mid-month). If any label falls outside days 8-24 the label is
    ambiguous (start/end of month), and the month of the time_bnds midpoint is used instead, with the units of time_bnds
    itself (the bounds of some models are in different units from `time`). Anything else raises.
    """
    import cftime
    t = ds["time"]
    units, cal = t.attrs["units"], t.attrs.get("calendar", "standard")
    d = cftime.num2date(np.asarray(t.values, float), units, calendar=cal, only_use_cftime_datetimes=True)
    day = np.array([x.day for x in d])
    src = "time"
    if day.min() < 8 or day.max() > 24:
        bn = t.attrs.get("bounds")
        if bn is None or bn not in ds:
            raise RuntimeError(f"time labels on days {day.min()}-{day.max()} and no time_bnds")
        b = np.asarray(ds[bn].values, float).mean(axis=1)
        bu = ds[bn].attrs.get("units", units)
        d = cftime.num2date(b, bu, calendar=ds[bn].attrs.get("calendar", cal), only_use_cftime_datetimes=True)
        day = np.array([x.day for x in d]); src = "time_bnds midpoint"
        if day.min() < 8 or day.max() > 24:
            raise RuntimeError(f"cannot assign months: bounds-midpoint days {day.min()}-{day.max()}")
    return np.array([x.year for x in d]), np.array([x.month for x in d]), cal, src


def _lat_info(ds):
    """Ascending latitudes, their order index, cell bounds (nlat, 2), bounds source, raw store bounds (or NaN).

    Store bounds are used when contiguous and containing the cell centre; the outermost edges (some Gaussian grids stop at
    +-89.5) are then extended to +-90 so that the cells tile the sphere. Otherwise bounds are midpoints between centres
    (outer edges at +-90 at most) and flagged "midpoints".
    """
    lat = np.asarray(ds["lat"].values, float)
    if lat.ndim != 1:
        raise RuntimeError("lat is not 1-D")
    order = np.argsort(lat)
    lat = lat[order]
    raw = np.full((lat.size, 2), np.nan)
    bn, src = None, "midpoints"
    if "lat_bnds" in ds:
        b = np.sort(np.asarray(ds["lat_bnds"].values, float)[order], axis=1)
        if b.shape == (lat.size, 2):
            raw = b.copy()
            if (np.all(np.abs(b[1:, 0] - b[:-1, 1]) < 1e-3) and abs(b[0, 0] + 90) < 2 and abs(b[-1, 1] - 90) < 2
                    and np.all(b[:, 0] <= lat) and np.all(lat <= b[:, 1])):
                bn = b.copy(); bn[0, 0] = -90.0; bn[-1, 1] = 90.0
                src = "store" if np.allclose(b, bn, atol=1e-6) else "store (outer edges extended to +-90)"
    if bn is None:
        mid = (lat[1:] + lat[:-1]) / 2
        edges = np.concatenate([[max(-90.0, lat[0] - (mid[0] - lat[0]))], mid, [min(90.0, lat[-1] + (lat[-1] - mid[-1]))]])
        bn = np.column_stack([edges[:-1], edges[1:]])
    return lat, order, bn, src, raw


def _open(url, retries=4):
    """Open one store lazily (retried)."""
    import xarray as xr
    last = None
    for a in range(retries):
        try:
            ds = xr.open_zarr(url, consolidated=True, decode_times=False, chunks=None, storage_options={"token": "anon"})
            return ds
        except Exception as e:  # noqa
            last = e; time.sleep(3 * (a + 1))
    raise last


def fetch_one(task):
    """Worker: build one NetCDF. Returns a result dict (never raises)."""
    import xarray as xr
    t0 = time.time()
    model, member, exp = task["model"], task["member"], task["exp"]
    out = Path(task.get("outdir") or OUTDIR) / fname(model, member, exp)
    try:
        if "esgf" not in task:  # (the ESGF route reads local files, not Pangeo stores)
            _count_bytes()
        _BYTES[0] = 0
        variables = task["vars"]
        dss = {}
        for v in variables:
            dss[v] = _open_esgf(task, v) if "esgf" in task else _open(task["urls"][v])
        d0 = dss[variables[0]]
        for v, d in dss.items():
            if d[v].dims != ("time", "lat", "lon"):
                raise RuntimeError(f"{v} dims {d[v].dims} are not (time, lat, lon)")
        year, month, cal, tsrc = _year_month(d0)
        yms = {}
        for v, d in dss.items():
            y2, m2, _, _ = _year_month(d)
            yms[v] = y2 * 12 + (m2 - 1)
            if not np.all(np.diff(yms[v]) >= 1):
                raise RuntimeError(f"time axis of {v} is not strictly increasing in months")
            if not np.array_equal(np.asarray(d["lat"].values), np.asarray(d0["lat"].values)):
                raise RuntimeError(f"lat of {v} differs")
        # The variables of one run may have stores of different length (e.g. rsut extended to 2299, rsutcs to 2100): use the
        # months present in all of them. Where the axes are identical (all but 3 of 340 files) this is the full axis.
        common = yms[variables[0]]
        for v in variables[1:]:
            common = np.intersect1d(common, yms[v])
        if exp == "piControl":
            wanted = common[:PI_MONTHS]
        else:
            y0, m0, y1, m1 = WIN["historical" if exp == "historical" else "scenario"]
            wanted = common[(common >= y0 * 12 + m0 - 1) & (common <= y1 * 12 + m1 - 1)]
        if wanted.size == 0:
            raise RuntimeError("no common months in the window")
        if not np.all(np.diff(wanted) == 1) and exp == "piControl":
            raise RuntimeError("common piControl months are not contiguous")
        idx = {v: np.searchsorted(yms[v], wanted) for v in variables}
        axes_equal = all(yms[v].size == yms[variables[0]].size and np.array_equal(yms[v], yms[variables[0]]) for v in variables)
        for v in variables:  # each variable's selected months must be one contiguous run of its own axis
            if not np.all(np.diff(idx[v]) == 1):
                raise RuntimeError(f"selected months of {v} are not contiguous in its store")
        lat, order, latb, lsrc, latb_raw = _lat_info(d0)
        lon = np.asarray(d0["lon"].values, float)
        dl = np.diff(np.sort(lon))
        if not np.allclose(dl, dl[0], rtol=1e-3):
            raise RuntimeError("irregular longitude spacing: unweighted zonal mean not valid")
        res, nonfinite = {}, {}
        for v in variables:
            blocks = []
            j0, j1 = int(idx[v][0]), int(idx[v][-1]) + 1
            for b0 in range(j0, j1, BLOCK):
                x = dss[v][v].isel(time=slice(b0, min(b0 + BLOCK, j1))).values
                blocks.append(np.asarray(x, np.float64).mean(axis=2)[:, order])
            z = np.concatenate(blocks)
            nonfinite[v] = int((~np.isfinite(z)).sum())
            res[v] = z.astype("float32")
        n = int(wanted.size)
        yy, mm = wanted // 12, wanted % 12 + 1
        ds = xr.Dataset(
            {**{v: (("time", "lat"), res[v], {"units": "W m-2", "source_store": task["urls"][v]}) for v in variables},
             "year": (("time",), yy.astype("int32")), "month": (("time",), mm.astype("int8")),
             "lat_bnds": (("lat", "bnds"), latb), "lat_bnds_store": (("lat", "bnds"), latb_raw)},
            coords={"time": np.arange(n, dtype="int32"), "lat": lat})
        ds.attrs.update({
            "model": model, "member": member, "experiment": exp, "grid_label": task["grid"], "calendar": cal,
            "time_source": tsrc, "lat_bnds_source": lsrc, "n_lon": int(lon.size), "nonfinite_counts": json.dumps(nonfinite), "store_axes_identical": int(axes_equal),
            "source_stores": json.dumps(task["urls"]), "catalogue": task.get("catalogue", CAT_URL),
            "note": "zonal mean = unweighted mean over longitude (regular lon grid checked); G20 pre-registration 2026-11-10"})
        tmp = out.with_name(out.name + ".tmp")
        ds.to_netcdf(tmp)
        os.replace(tmp, out)
        return {"file": out.name, "status": "ok", "seconds": round(time.time() - t0, 1), "bytes_read": _BYTES[0],
                "months": int(n), "first": [int(yy[0]), int(mm[0])], "last": [int(yy[-1]), int(mm[-1])],
                "calendar": cal, "time_source": tsrc, "month_gaps_in_file": int((np.diff(wanted) != 1).sum()), "store_axes_identical": axes_equal,
                "lat_bnds_source": lsrc, "nlat": int(lat.size), "nonfinite": nonfinite,
                "source_stores": task["urls"], "task": task_key(task),
                **({"provenance": task["_prov"]} if "esgf" in task else {})}
    except Exception as e:  # noqa
        return {"file": out.name, "status": "failed", "error": f"{type(e).__name__}: {e}", "seconds": round(time.time() - t0, 1),
                "task": task_key(task), "source_stores": task.get("urls"),
                **({"provenance": task.get("_prov")} if "esgf" in task else {})}


def task_key(t):
    return f"{t['model']}|{t['member']}|{t['exp']}"


# ---------------------------------------------------------------------------------------------- parent side
def make_tasks(cat, sel, stage, models=None):
    want = []  # (model, member, exp)
    ms = lambda scn: {m: v for m, v in sel["scenarios"][scn].items() if not models or m in models}
    if stage == "primary":
        for m, v in ms("ssp245").items():
            want += [(m, v["primary"], "historical"), (m, v["primary"], "ssp245")]
    elif stage == "large":
        for m, v in ms("ssp245").items():
            if v["large"]:
                for mem in v["common"]:
                    want += [(m, mem, "historical"), (m, mem, "ssp245")]
    elif stage in ("ssp370", "ssp585"):
        for m, v in ms(stage).items():
            mems = v["common"] if v["large"] else [v["primary"]]
            for mem in mems:
                want += [(m, mem, "historical"), (m, mem, stage)]
    elif stage == "picontrol":
        used = [m for m in sel["scenarios"]["ssp245"] if not models or m in models]
        for m in used:
            if m in sel["piControl_member"]:
                want.append((m, sel["piControl_member"][m], "piControl"))
    else:
        raise SystemExit(f"unknown stage {stage}")
    seen, tasks = set(), []
    for m, mem, exp in want:
        if (m, mem, exp) in seen:
            continue
        seen.add((m, mem, exp))
        tasks.append((m, mem, exp))
    return tasks


# ---------------------------------------------------------------------------------------------- ESGF route
# (added 2026-11-10; used only with --source esgf. Nothing above this line depends on it except the three `"esgf" in task` hooks
# in fetch_one, which are inert for Pangeo tasks.)
ESGF_INDEX = ["https://esgf.ceda.ac.uk/esg-search/search", "https://esgf-data.dkrz.de/esg-search/search",
              "https://esgf.nci.org.au/esg-search/search", "https://esgf-node.ornl.gov/esgf-1-5-bridge"]
# (the ORNL "1.5 bridge" is the successor of the retired LLNL index; its catalogue is larger (1183 vs 555 ssp245 rsutcs datasets
# on 2026-11-10); it rejects the `retracted` parameter, so retracted documents are filtered after the search)
ESGF_SNAP = OUTDIR / "esgf_search_snapshot"
ESGF_SEL, ESGF_FAIL, ESGF_MAN = OUTDIR / "SELECTION_ESGF.json", OUTDIR / "FAILURES_ESGF.json", OUTDIR / "MANIFEST_ESGF.json"
ESGF_EXPS = ["historical", "ssp245"]
ESGF_WINDOW = (2003, 1, 2024, 12)
ESGF_TMP = Path("/tmp/darkening/esgf_tmp")
W_M2 = {"w m-2", "w m^-2", "w/m2", "w/m^2", "w m**-2", "w.m-2"}
UA = {"User-Agent": "darkening-g20-esgf/1.0"}


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _one(x):
    return x[0] if isinstance(x, (list, tuple)) else x


def _safe_member_key(m):
    try:
        return (0, member_key(m))
    except Exception:  # noqa
        return (1, (m,))


def _json_write(p, obj):
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
    os.replace(tmp, p)


def esgf_query(params, node=None):
    """One ESGF search call (solr JSON). Tries `node` or every index node in turn; returns (node, raw bytes, parsed)."""
    last = None
    for n in ([node] if node else ESGF_INDEX):
        pr = {k: v for k, v in params.items() if not (k == "retracted" and "bridge" in n)}
        q = urllib.parse.urlencode({**pr, "format": "application/solr+json"})
        for a in range(3):
            try:
                req = urllib.request.Request(f"{n}?{q}", headers=UA)
                with urllib.request.urlopen(req, timeout=120) as r:
                    raw = r.read()
                js = json.loads(raw)
                if js["responseHeader"]["status"] != 0:
                    raise RuntimeError(f"solr status {js['responseHeader']['status']}")
                return n, raw, js
            except Exception as e:  # noqa
                last = f"{n}: {type(e).__name__}: {e}"; time.sleep(3 * (a + 1))
    raise RuntimeError(f"no index node answered ({last})")


def esgf_harvest(kind, params, tag=None, page=500, node=None, tries=6):
    """All docs of a search at ONE index node (paged), pages saved raw (gzip) under ESGF_SNAP when `tag` is given.

    Every page is validated (numFound equal to the first page's, exactly the expected number of docs); an inconsistent page was
    seen in practice (numFound 209 and no docs on page 2 of a 1594-hit query) and is re-requested. Returns (docs, node, numFound)."""
    docs, off, nf = [], 0, None
    while True:
        last = None
        for a in range(tries):
            n, raw, js = esgf_query({**params, "type": kind, "limit": page, "offset": off, "distrib": "true"}, node)
            r = js["response"]
            if (nf is None or r["numFound"] == nf) and len(r["docs"]) == min(page, r["numFound"] - off):
                break
            last = f"page offset {off}: numFound {r['numFound']} (first page {nf}), {len(r['docs'])} docs"
            time.sleep(5 * (a + 1))
        else:
            raise RuntimeError(f"inconsistent search pages at {n}: {last}")
        node, nf = n, r["numFound"]
        if tag:
            ESGF_SNAP.mkdir(parents=True, exist_ok=True)
            with gzip.open(ESGF_SNAP / f"{tag}__{off:05d}.json.gz", "wb") as f:
                f.write(raw)
        docs += [d for d in r["docs"] if d.get("retracted") is not True]; off += page
        if off >= nf:
            break
    return docs, node, nf


def order_records(recs):
    """Newest version first; originals before replicas; then by node name."""
    vi = lambda r: int(r["version"]) if str(r["version"]).isdigit() else 0
    return sorted(recs, key=lambda r: (-vi(r), bool(r["replica"]), r["data_node"]))


def esgf_survey(refresh=True):
    """Query the search API for the six (variable x experiment) sets, save raw responses, build SELECTION_ESGF.json."""
    pang = json.loads((OUTDIR / "SELECTION.json").read_text())["scenarios"]["ssp245"]
    t0 = _utc()
    recs, counts = {}, {}
    for exp in ESGF_EXPS:
        for var in VARS:
            par = {"project": "CMIP6", "table_id": "Amon", "experiment_id": exp, "variable_id": var, "latest": "true",
                   "retracted": "false"}
            docs, per_node = [], {}
            for n in ESGF_INDEX:  # every index node is harvested: their distributed indexes were found to differ in size
                host = n.split("//")[1].split("/")[0]
                try:
                    dn, _, nf_n = esgf_harvest("Dataset", par, tag=f"Dataset__{var}__{exp}__{host}", node=n)
                    per_node[host] = {"numFound": nf_n, "docs": len(dn)}; docs += dn
                except Exception as e:  # noqa
                    per_node[host] = {"failed": f"{type(e).__name__}: {e}"}
            if not docs:
                raise SystemExit(f"no index node answered for {var} {exp}: {per_node}")
            counts[f"{var}|{exp}"] = per_node
            nf = len({d["id"] for d in docs})
            node = "union of " + ", ".join(h for h in per_node if "failed" not in per_node[h])
            seen = set()
            for d in docs:
                if d["id"] in seen:
                    continue
                seen.add(d["id"])
                model, mem, grid = _one(d["source_id"]), _one(d["variant_label"]), _one(d["grid_label"])
                r = {"instance_id": d["instance_id"], "dataset_id": d["id"], "data_node": d["data_node"],
                     "replica": bool(d.get("replica")), "version": str(d["version"]), "size": d.get("size"),
                     "number_of_files": d.get("number_of_files"), "datetime_start": d.get("datetime_start"),
                     "datetime_stop": d.get("datetime_stop"), "index_node": d.get("index_node"),
                     "institution_id": _one(d.get("institution_id"))}
                recs.setdefault(model, {}).setdefault(mem, {}).setdefault(grid, {}).setdefault(exp, {}).setdefault(var, []).append(r)
            print(f"[survey] {var:7s} {exp:10s} {nf:5d} distinct datasets, {node}; per node: {per_node}", flush=True)
    models = {}
    for model, mems in sorted(recs.items()):
        common = {}
        for mem, grids in mems.items():
            ok = [g for g, e in grids.items() if all(e.get(x, {}).get(v) for x in ESGF_EXPS for v in VARS)]
            if ok:
                common[mem] = sorted(ok, key=lambda g: (g != "gn", g))
        mlist = sorted(common, key=_safe_member_key)
        ent = {"n_common_members": len(mlist), "common": mlist, "in_pangeo_ssp245_sample": model in pang,
               "pangeo_primary": pang[model]["primary"] if model in pang else None, "n_pangeo_common": len(pang[model]["common"]) if model in pang else None}
        if mlist:
            pm = mlist[0]
            ent["primary"] = pm
            ent["grids_complete_for_primary"] = common[pm]
            ent["grid"] = common[pm][0]
            ent["primary_datasets"] = {g: {x: {v: order_records(recs[model][pm][g][x][v]) for v in VARS} for x in ESGF_EXPS}
                                       for g in common[pm]}
        # every member that has at least one of the six sets, to show what is missing
        ent["members_with_any_data"] = len(mems)
        ent["missing_for_members"] = {m: sorted(f"{x}:{v}" for x in ESGF_EXPS for v in VARS
                                                if not any(g.get(x, {}).get(v) for g in grids.values()))
                                      for m, grids in mems.items() if m not in common} if len(mems) <= 400 else "omitted"
        models[model] = ent
        if pang.get(model):
            ent["pangeo_primary_datasets"] = {}
            pp = pang[model]["primary"]
            for g, e in recs.get(model, {}).get(pp, {}).items():
                if all(e.get(x, {}).get(v) for x in ESGF_EXPS for v in VARS):
                    ent["pangeo_primary_datasets"][g] = {x: {v: order_records(e[x][v]) for v in VARS} for x in ESGF_EXPS}
    new = sorted(m for m, e in models.items() if e["n_common_members"] and not e["in_pangeo_ssp245_sample"])
    sel = {"queried_utc_start": t0, "queried_utc_end": _utc(), "index_nodes_tried": ESGF_INDEX, "queries": counts,
           "snapshot_dir": str(ESGF_SNAP.relative_to(ROOT)), "rule": "primary = first common member in ascending r,i,p,f order; common = "
           "all three variables in historical and ssp245 on one grid_label; grid = gn if complete, else first sorted",
           "models": models, "new_models": new,
           "pangeo_ssp245_models_not_on_esgf_common": sorted(m for m in pang if not models.get(m, {}).get("n_common_members"))}
    _json_write(ESGF_SEL, sel)
    man_p = ESGF_MAN
    man = json.loads(man_p.read_text()) if man_p.exists() else {}
    for p in sorted(ESGF_SNAP.glob("*.json.gz")):
        man[f"esgf_search_snapshot/{p.name}"] = {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                                  "utc": t0}
    _json_write(man_p, man)
    print_survey(sel)
    return sel


def print_survey(sel):
    rows = sorted(sel["models"].items(), key=lambda kv: (-kv[1]["n_common_members"], kv[0]))
    print(f"\n{'model':22s} {'n_common':>8s} {'primary':>10s} {'grid':>5s} {'in_Pangeo':>9s} {'Pangeo_n':>8s}")
    for m, e in rows:
        mark = "  <== >=10" if e["n_common_members"] >= 10 else ""
        print(f"{m:22s} {e['n_common_members']:8d} {e.get('primary', '-'):>10s} {e.get('grid', '-'):>5s} "
              f"{str(e['in_pangeo_ssp245_sample']):>9s} {str(e['n_pangeo_common'] or '-'):>8s}{mark}")
    print("\nnew models (common member on ESGF, not in Pangeo ssp245 sample):", sel["new_models"])


def _norm_units(u):
    return str(u).strip().lower()


def _download(url, dest, size, retries=3):
    """Stream `url` to `dest`; returns (sha256, md5, bytes). Verification against the published checksum is the caller's."""
    last = None
    t_wait = time.time()
    while size and shutil.disk_usage(dest.parent).free < size + 400e6:  # the scratch directory may be a RAM-backed tmpfs
        if time.time() - t_wait > 3600:
            raise RuntimeError(f"no room for {size / 1e6:.0f} MB in {dest.parent} after 1 h")
        time.sleep(20)
    for a in range(retries):
        try:
            h5, hm, n = hashlib.sha256(), hashlib.md5(), 0
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                while b := r.read(1 << 20):
                    f.write(b); h5.update(b); hm.update(b); n += len(b)
            if size and n != size:
                raise RuntimeError(f"size {n} != published {size}")
            return h5.hexdigest(), hm.hexdigest(), n
        except Exception as e:  # noqa
            last = e; time.sleep(5 * (a + 1))
    raise RuntimeError(f"download failed ({type(last).__name__}: {last})")


def _file_window_overlap(title, y0, m0, y1, m1):
    m = re.search(r"_(\d{4})(\d{2})-(\d{4})(\d{2})\.nc$", title)
    if not m:
        return True
    a, b = int(m[1]) * 12 + int(m[2]) - 1, int(m[3]) * 12 + int(m[4]) - 1
    return not (b < y0 * 12 + m0 - 1 or a > y1 * 12 + m1 - 1)


def _trim_piece(path, v):
    """Variable `v` of one downloaded file reduced to the months inside Jan 2003-Dec 2024 (None if none)."""
    import xarray as xr
    with xr.open_dataset(path, decode_times=False, engine="netcdf4") as ds:
        if v not in ds:
            raise RuntimeError(f"{v} not in {Path(path).name}")
        da = ds[v]
        if da.dims != ("time", "lat", "lon"):
            raise RuntimeError(f"{v} dims {da.dims} are not (time, lat, lon)")
        if _norm_units(da.attrs.get("units")) not in W_M2:
            raise RuntimeError(f"{v} units {da.attrs.get('units')!r} are not W m-2")
        y, m, cal, src = _year_month(ds)
        ym = y * 12 + m - 1
        y0, m0, y1, m1 = ESGF_WINDOW
        idx = np.where((ym >= y0 * 12 + m0 - 1) & (ym <= y1 * 12 + m1 - 1))[0]
        if idx.size == 0:
            return None
        t = ds["time"]
        bn = t.attrs.get("bounds")
        lat_b = ds["lat"].attrs.get("bounds", "lat_bnds")
        data = np.concatenate([np.asarray(da.isel(time=idx[b0:b0 + 24]).values, np.float32) for b0 in range(0, idx.size, 24)])
        piece = {"data": data, "time": np.asarray(t.values)[idx],
                 "time_attrs": dict(t.attrs), "lat": np.asarray(ds["lat"].values), "lon": np.asarray(ds["lon"].values),
                 "lat_attrs": dict(ds["lat"].attrs), "lon_attrs": dict(ds["lon"].attrs), "var_attrs": dict(da.attrs),
                 "tbnds": np.asarray(ds[bn].values)[idx] if bn and bn in ds else None,
                 "tbnds_attrs": dict(ds[bn].attrs) if bn and bn in ds else {}, "bnds_name": bn if bn and bn in ds else None,
                 "latb": np.asarray(ds[lat_b].values) if lat_b in ds else None, "ym": ym[idx], "cal": cal}
    return piece


_DAP_BAD = {}  # host -> consecutive OPeNDAP failures in this process (a host that refuses OPeNDAP is not retried for every file)


def _trim_retry(src, v, tries=2):
    host = urllib.parse.urlparse(str(src)).netloc
    if str(src).startswith("http") and _DAP_BAD.get(host, 0) >= 2:
        raise RuntimeError(f"OPeNDAP skipped: {host} failed twice in this process")
    last = None
    for a in range(tries):
        try:
            r = _trim_piece(src, v)
            _DAP_BAD[host] = 0
            return r
        except Exception as e:  # noqa
            last = e; time.sleep(3)
    _DAP_BAD[host] = _DAP_BAD.get(host, 0) + 1
    raise last


def esgf_files(dataset_id):
    """File documents of a dataset: the first index node that knows the dataset answers."""
    for n in ESGF_INDEX:
        try:
            _, _, js = esgf_query({"type": "File", "dataset_id": dataset_id, "limit": 1000, "distrib": "true"}, n)
        except Exception:  # noqa
            continue
        if js["response"]["docs"]:
            return js["response"]["docs"]
    return []


def _esgf_assemble(rec, v, exp, tmpdir, route="opendap"):
    """Reduce the files of dataset `rec` that overlap the window to the window; return (xarray Dataset shaped like a Pangeo
    store, provenance). route "opendap": the window months are read from the data node's OPeNDAP service (time-subset transfer;
    no file checksum can be checked, the sha256 of the transferred window array is recorded instead) and a file whose OPeNDAP
    read fails is downloaded over HTTPS instead; route "https": every file is downloaded, verified against the ESGF checksum,
    reduced and deleted."""
    import xarray as xr
    files = esgf_files(rec["dataset_id"])
    if not files:
        raise RuntimeError("file search returned no files")
    y0, m0, y1, m1 = ESGF_WINDOW
    files = sorted((f for f in files if _file_window_overlap(f["title"], y0, m0, y1, m1)), key=lambda f: f["title"])
    if not files:
        raise RuntimeError("no file overlaps the window")
    tmpdir.mkdir(parents=True, exist_ok=True)
    pieces, prov = [], []
    for f in files:
        urls = {u.split("|")[2]: u.split("|")[0] for u in f["url"]}
        if "HTTPServer" not in urls:
            raise RuntimeError(f"no HTTPServer url for {f['title']}")
        ck, ct = _one(f.get("checksum")), _one(f.get("checksum_type"))
        if not ck or not ct:
            raise RuntimeError(f"{f['title']}: no checksum published")
        entry = {"title": f["title"], "esgf_checksum": ck, "esgf_checksum_type": ct, "tracking_id": _one(f.get("tracking_id")),
                 "published_bytes": f.get("size")}
        pc, dap_err = None, None
        if route == "opendap" and urls.get("OPENDAP"):
            dap = urls["OPENDAP"][:-5] if urls["OPENDAP"].endswith(".html") else urls["OPENDAP"]
            try:
                pc = _trim_retry(dap, v)
                entry.update({"route": "OPeNDAP", "url": dap, "file_checksum_verified": False,
                              "window_data_sha256": None if pc is None else hashlib.sha256(pc["data"].tobytes()).hexdigest()})
                done = True
            except Exception as e:  # noqa
                dap_err = f"{type(e).__name__}: {e}"; done = False
        else:
            done = False
        if not done:
            dest = tmpdir / (f["title"] + ".part")
            try:
                sha, md5, n = _download(urls["HTTPServer"], dest, f.get("size"))
                got = {"SHA256": sha, "SHA-256": sha, "MD5": md5}.get(str(ct).upper())
                if got is None:
                    raise RuntimeError(f"{f['title']}: unsupported checksum type {ct}")
                if got != ck.lower():
                    raise RuntimeError(f"{f['title']}: {ct} {got} != published {ck}")
                pc = _trim_piece(dest, v)
            finally:
                dest.unlink(missing_ok=True)
            entry.update({"route": "HTTPS", "url": urls["HTTPServer"], "bytes": n, "sha256": sha, "md5": md5, "file_checksum_verified": True,
                          "window_data_sha256": None if pc is None else hashlib.sha256(pc["data"].tobytes()).hexdigest()})
            if dap_err:
                entry["opendap_failed_then_https"] = dap_err
        prov.append({**entry, "months_in_window": 0 if pc is None else int(pc["data"].shape[0])})
        if pc is not None:
            pieces.append(pc)
    if not pieces:
        raise RuntimeError("no month of the window in the files")
    p0 = pieces[0]
    for p in pieces[1:]:
        for k in ("lat", "lon"):
            if p[k].shape != p0[k].shape or not np.allclose(p[k], p0[k]):
                raise RuntimeError(f"{k} differs between files of one dataset")
        if p["time_attrs"].get("units") != p0["time_attrs"].get("units") or p["cal"] != p0["cal"]:
            raise RuntimeError("time units/calendar differ between files of one dataset")
        if p["tbnds_attrs"].get("units") != p0["tbnds_attrs"].get("units"):
            raise RuntimeError("time_bnds units differ between files of one dataset")
    data = np.concatenate([p["data"] for p in pieces])
    t = np.concatenate([p["time"] for p in pieces])
    ds = xr.Dataset({v: (("time", "lat", "lon"), data, p0["var_attrs"])},
                    coords={"time": ("time", t, p0["time_attrs"]), "lat": ("lat", p0["lat"], p0["lat_attrs"]),
                            "lon": ("lon", p0["lon"], p0["lon_attrs"])})
    if p0["bnds_name"]:
        ds[p0["bnds_name"]] = (("time", "bnds"), np.concatenate([p["tbnds"] for p in pieces]), p0["tbnds_attrs"])
    if p0["latb"] is not None:
        ds["lat_bnds"] = (("lat", "bnds"), p0["latb"])
    return ds, {"dataset": rec["instance_id"], "dataset_id": rec["dataset_id"], "data_node": rec["data_node"],
                "replica": rec["replica"], "version": rec["version"], "files": prov}


_REACH = {}  # data node -> reachable (TCP connect to port 80 or 443 within 8 s), per process


def _node_reachable(host):
    import socket
    if host not in _REACH:
        ok = False
        for port in (443, 80):
            try:
                socket.create_connection((host, port), timeout=8).close(); ok = True; break
            except OSError:
                pass
        _REACH[host] = ok
    return _REACH[host]


def _open_esgf(task, v):
    """Worker side: the first candidate dataset (newest version, originals first) that downloads, verifies and reads."""
    e = task["esgf"]
    errors = []
    for rec in e["candidates"][v]:
        if not _node_reachable(rec["data_node"]):  # an unreachable node would cost minutes of connect timeouts per file
            errors.append({"dataset": rec["instance_id"], "data_node": rec["data_node"], "version": rec["version"],
                           "error": "data node unreachable (TCP connect to ports 443 and 80 failed within 8 s)"})
            continue
        try:
            ds, pv = _esgf_assemble(rec, v, task["exp"], Path(e["tmpdir"]) / task_key(task).replace("|", "_"), e.get("route", "opendap"))
            pv["failed_candidates_before"] = errors
            task.setdefault("_prov", {})[v] = pv
            task["urls"][v] = f"esgf:{rec['dataset_id']}"
            return ds
        except Exception as ex:  # noqa
            errors.append({"dataset": rec["instance_id"], "data_node": rec["data_node"], "version": rec["version"],
                           "error": f"{type(ex).__name__}: {ex}"})
    task.setdefault("_prov", {})[v] = {"failed_candidates": errors}
    raise RuntimeError(f"all {len(e['candidates'][v])} candidate datasets failed for {v}: {errors}")


def _band_w(latb, lo, hi):
    a = np.maximum(np.deg2rad(latb[:, 0]), np.deg2rad(lo)); b = np.minimum(np.deg2rad(latb[:, 1]), np.deg2rad(hi))
    return np.clip(np.sin(b) - np.sin(a), 0.0, None)


def esgf_integrity(model, member, outdir=None):
    """Registered checks inside the window only. Returns a list of defects (empty = pass)."""
    import xarray as xr
    od = Path(outdir or OUTDIR)
    ph, ps = od / fname(model, member, "historical"), od / fname(model, member, "ssp245")
    for p in (ph, ps):
        if not p.exists():
            return [f"file missing: {p.name}"]
    h, s = xr.open_dataset(ph), xr.open_dataset(ps)
    d = []
    ym = np.concatenate([h.year.values.astype(int) * 12 + h.month.values.astype(int) - 1,
                         s.year.values.astype(int) * 12 + s.month.values.astype(int) - 1])
    if not np.array_equal(ym, np.arange(2003 * 12, 2025 * 12)):
        d.append(f"months are not the 264 consecutive months Jan 2003-Dec 2024 ({ym.size} months, first {ym[0] // 12}-{ym[0] % 12 + 1:02d}, "
                 f"last {ym[-1] // 12}-{ym[-1] % 12 + 1:02d}, {int((np.diff(ym) != 1).sum())} breaks)")
    for v in VARS:
        if h[v].attrs.get("units") != "W m-2" or s[v].attrs.get("units") != "W m-2":
            d.append(f"units of {v} are not W m-2")
        x = np.concatenate([h[v].values, s[v].values])
        if not np.isfinite(x).all():
            d.append(f"{v}: {int((~np.isfinite(x)).sum())} non-finite zonal-mean values")
    if not d:
        latb = h.lat_bnds.values.astype(float)
        for bn, b in {"40-60S": (-60.0, -40.0), "40-60N": (40.0, 60.0)}.items():
            w = _band_w(latb, *b); sel = w > 0
            for v in VARS:
                x = (np.concatenate([h[v].values, s[v].values])[:, sel].astype(float) * w[sel]).sum(1) / w[sel].sum()
                lo, hi = (0.0, 600.0) if v == "rsdt" else (-0.1, 500.0)
                if x.min() < lo or x.max() > hi:
                    d.append(f"band mean of {v} in {bn} outside {lo}..{hi} W m-2 ({x.min():.2f}..{x.max():.2f})")
    return d


def _esgf_tasks(sel, models, outdir, tmpdir, pangeo=False, route="opendap"):
    """(model, member, exp) tasks for the ESGF primary members (or, with pangeo=True, the Pangeo primary members)."""
    tasks = []
    for m in models:
        e = sel["models"][m]
        if pangeo:
            mem = e["pangeo_primary"]
            ds_all = e.get("pangeo_primary_datasets")
            if not ds_all:
                raise SystemExit(f"{m}: Pangeo primary member {mem} has no complete set on ESGF")
        else:
            mem, ds_all = e["primary"], e["primary_datasets"]
        # grid: for validation the grid of the stored Pangeo file; otherwise the registered choice
        if pangeo:
            import xarray as xr
            g = xr.open_dataset(OUTDIR / fname(m, mem, "ssp245")).attrs["grid_label"]
            if g not in ds_all:
                raise SystemExit(f"{m}: Pangeo grid {g} not complete on ESGF ({sorted(ds_all)})")
        else:
            g = e["grid"]
        for exp in ESGF_EXPS:
            cand = {v: ds_all[g][exp][v] for v in VARS}
            tasks.append({"model": m, "member": mem, "exp": exp, "vars": VARS, "grid": g, "outdir": str(outdir),
                          "urls": {v: f"esgf:{cand[v][0]['dataset_id']}" for v in VARS},
                          "catalogue": "ESGF search API " + ", ".join(ESGF_INDEX),
                          "esgf": {"candidates": cand, "tmpdir": str(tmpdir), "route": route}})
    return tasks


def _run_esgf_tasks(tasks, workers, outdir, overwrite, man, fails, stage, write_state=True):
    """Fetch every task whose file is absent; returns {task_key: result}. State files are updated after each result."""
    outdir = Path(outdir)
    todo = []
    for t in tasks:
        p = outdir / fname(t["model"], t["member"], t["exp"])
        if p.exists() and not overwrite:
            import xarray as xr
            at = xr.open_dataset(p).attrs
            if at.get("grid_label") != t["grid"]:
                raise SystemExit(f"{p.name} exists with grid {at.get('grid_label')} but the ESGF choice is {t['grid']}: diagnose")
            if write_state and p.name not in man:
                man[p.name] = {"reused_existing_file": True, "bytes": p.stat().st_size,
                               "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "source_stores_attr": at.get("source_stores"),
                               "note": "present before the ESGF stage (Pangeo route); not rewritten"}
            continue
        todo.append(t)
    print(f"[esgf {stage}] {len(tasks)} files, {len(tasks) - len(todo)} present, {len(todo)} to fetch", flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_one, t) for t in todo]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results[r["task"]] = r
            if r["status"] == "ok":
                p = outdir / r["file"]
                if write_state:
                    man[r["file"]] = {"source_urls": r["source_stores"], "catalogue": "ESGF search API", "bytes": p.stat().st_size,
                                      "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "months": r["months"], "first": r["first"],
                                      "last": r["last"], "seconds": r["seconds"], "fetched_utc": _utc(), "provenance": r.get("provenance")}
                    fails.pop(r["task"], None)
            elif write_state:
                fails[r["task"]] = {"error": r["error"], "stage": stage, "utc": _utc(), "provenance": r.get("provenance")}
            if write_state:
                _json_write(ESGF_MAN, man); _json_write(ESGF_FAIL, fails)
            print(f"[esgf {stage}] {k}/{len(todo)} {r['status']} {r['file']} {r['seconds']}s {r.get('error', '')[:300]}", flush=True)
    return results


def esgf_main(a):
    stages = []
    for s in a.stage:
        stages += ["survey", "primary"] if s == "all" else [s]
    tmp = Path(a.tmpdir)
    if str(tmp.resolve()).startswith(str(ROOT.resolve())):
        raise SystemExit("--tmpdir must be outside the repository")
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "dodsrc").write_text("HTTP.TIMEOUT=300\nHTTP.CONNECTTIMEOUT=60\n")  # netCDF-C OPeNDAP client timeouts
    os.environ["DODSRC"] = str(tmp / "dodsrc")
    man = json.loads(ESGF_MAN.read_text()) if ESGF_MAN.exists() else {}
    fails = json.loads(ESGF_FAIL.read_text()) if ESGF_FAIL.exists() else {}
    for stage in stages:
        if stage == "survey":
            esgf_survey()
        elif stage == "primary":
            sel = json.loads(ESGF_SEL.read_text())
            models = [m for m in sel["new_models"] if not a.models or m in set(a.models.split(","))]
            tasks = _esgf_tasks(sel, models, OUTDIR, tmp, route=a.route)
            if a.dry_run:
                print("dry run:", [(t["model"], t["member"], t["exp"], t["grid"]) for t in tasks]); continue
            _run_esgf_tasks(tasks, a.workers, OUTDIR, a.overwrite, man, fails, stage)
            drops, used = {}, []
            for m in models:
                mem = sel["models"][m]["primary"]
                failed = [k for k in (f"{m}|{mem}|historical", f"{m}|{mem}|ssp245") if k in fails]
                if failed:
                    drops[m] = {"member": mem, "stage": "fetch", "reasons": [fails[k]["error"] for k in failed]}; continue
                d = esgf_integrity(m, mem)
                if d:
                    drops[m] = {"member": mem, "stage": "integrity check", "reasons": d}
                else:
                    used.append(m)
            sel["added_models"] = {m: {"member": sel["models"][m]["primary"], "grid": sel["models"][m]["grid"]} for m in used}
            sel["dropped_models"] = drops
            sel["primary_stage_utc"] = _utc()
            _json_write(ESGF_SEL, sel)
            print(f"[esgf primary] added {len(used)}: {used}\n[esgf primary] dropped {len(drops)}: "
                  f"{ {m: d['reasons'] for m, d in drops.items()} }")
        elif stage == "validate":
            esgf_validate(a, tmp)
        else:
            raise SystemExit(f"unknown ESGF stage {stage}")


def esgf_validate(a, tmp):
    """Fetch Pangeo-sample model(s) through the ESGF route into --outdir and compare with the stored Pangeo files."""
    import xarray as xr
    if not a.outdir or not a.models:
        raise SystemExit("validate needs --models and --outdir")
    outdir = Path(a.outdir)
    if str(outdir.resolve()).startswith(str(OUTDIR.resolve())):
        raise SystemExit("--outdir for validation must not be the extract directory")
    outdir.mkdir(parents=True, exist_ok=True)
    sel = json.loads(ESGF_SEL.read_text())
    models = a.models.split(",")
    tasks = _esgf_tasks(sel, models, outdir, tmp, pangeo=True, route=a.route)
    res = _run_esgf_tasks(tasks, a.workers, outdir, a.overwrite, {}, {}, "validate", write_state=False)
    sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
    import g20_cmip6_bands as g20
    report = {}
    for m in models:
        mem = sel["models"][m]["pangeo_primary"]
        r = {"member": mem, "files": {}}
        for exp in ESGF_EXPS:
            n = fname(m, mem, exp)
            pe, ps = xr.open_dataset(outdir / n), xr.open_dataset(OUTDIR / n)
            f = {"grid_esgf": pe.attrs["grid_label"], "grid_pangeo": ps.attrs["grid_label"],
                 "months": [int(pe.sizes["time"]), int(ps.sizes["time"])],
                 "year_month_identical": bool(np.array_equal(pe.year.values, ps.year.values) and np.array_equal(pe.month.values, ps.month.values)),
                 "lat_identical": bool(np.array_equal(pe.lat.values, ps.lat.values)),
                 "lat_bnds_max_abs_diff": float(np.nanmax(np.abs(pe.lat_bnds.values - ps.lat_bnds.values))),
                 "lat_bnds_source": [pe.attrs["lat_bnds_source"], ps.attrs["lat_bnds_source"]],
                 "calendar": [pe.attrs["calendar"], ps.attrs["calendar"]], "n_lon": [int(pe.attrs["n_lon"]), int(ps.attrs["n_lon"])]}
            for v in VARS:
                dd = np.abs(pe[v].values.astype(float) - ps[v].values.astype(float))
                f[v] = {"max_abs_diff": float(np.nanmax(dd)), "n_not_bitwise_equal": int((pe[v].values != ps[v].values).sum())}
            f["esgf_versions"] = {v: res[f"{m}|{mem}|{exp}"]["provenance"][v]["version"] for v in VARS} if f"{m}|{mem}|{exp}" in res else "(file reused)"
            f["esgf_data_nodes"] = {v: res[f"{m}|{mem}|{exp}"]["provenance"][v]["data_node"] for v in VARS} if f"{m}|{mem}|{exp}" in res else "(file reused)"
            f["pangeo_stores"] = json.loads(ps.attrs["source_stores"])
            if f"{m}|{mem}|{exp}" in res:
                f["esgf_route_per_file"] = {v: [{k: x[k] for k in ("title", "route", "file_checksum_verified", "url")}
                                                for x in res[f"{m}|{mem}|{exp}"]["provenance"][v]["files"]] for v in VARS}
            r["files"][exp] = f
        trends = {}
        for label, ed in (("esgf", outdir), ("pangeo", OUTDIR)):
            g20.ED = ed
            d, defects = g20.load_member(m, mem, "ssp245")
            br = g20.band_results(d, g20.DECISION)
            trends[label] = {"defects": defects, **{bn: {c: br[bn][c]["slope"] for c in g20.COMPONENTS} for bn in g20.DECISION}}
        trends["max_abs_diff"] = {bn: {c: abs(trends["esgf"][bn][c] - trends["pangeo"][bn][c]) for c in g20.COMPONENTS} for bn in g20.DECISION}
        r["band_trends_W_m-2_per_decade"] = trends
        report[m] = r
    out = {"utc": _utc(), "outdir": str(outdir), "report": report}
    _json_write(outdir / "VALIDATION_ESGF.json", out)
    print(json.dumps(out, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", default=["all"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--models", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="re-fetch files that already exist")
    ap.add_argument("--refresh-catalogue", action="store_true")
    ap.add_argument("--source", choices=["pangeo", "esgf"], default="pangeo")
    ap.add_argument("--tmpdir", default=str(ESGF_TMP), help="ESGF route: scratch directory for downloads (outside the repo)")
    ap.add_argument("--route", choices=["opendap", "https"], default="opendap",
                    help="ESGF route: OPeNDAP time-subset reads (HTTPS+checksum for a file whose OPeNDAP read fails) or HTTPS+checksum only")
    ap.add_argument("--outdir", default=None, help="ESGF route, validate stage: where the re-fetched files are written")
    a = ap.parse_args()
    if a.source == "esgf":
        return esgf_main(a)
    stages = []
    for s in a.stage:
        stages += ["primary", "large", "ssp370", "ssp585"] if s == "all" else [s]
    models = set(a.models.split(",")) if a.models else None
    cat = load_catalogue(a.refresh_catalogue)
    sel = build_selection(cat)
    (OUTDIR / "SELECTION.json").write_text(json.dumps(sel, indent=1))
    man_p, fail_p = OUTDIR / "MANIFEST.json", OUTDIR / "FAILURES.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {}
    fails = json.loads(fail_p.read_text()) if fail_p.exists() else {}
    for stage in stages:
        tasks = make_tasks(cat, sel, stage, models)
        todo = [t for t in tasks if a.overwrite or not (OUTDIR / fname(*t)).exists()]
        print(f"[{stage}] {len(tasks)} files, {len(tasks) - len(todo)} present, {len(todo)} to fetch", flush=True)
        if a.dry_run:
            continue
        jobs = []
        for m, mem, exp in todo:
            variables = PIVARS if exp == "piControl" else VARS
            st = stores(cat, m, exp, mem, variables)
            jobs.append({"model": m, "member": mem, "exp": exp, "vars": variables,
                         "urls": {v: st[v][0] for v in variables}, "grid": st[variables[0]][1]})
        t0 = time.time(); tot = 0; ok = 0
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(fetch_one, j) for j in jobs]
            for k, f in enumerate(as_completed(futs), 1):
                r = f.result()
                key = r["task"]
                if r["status"] == "ok":
                    p = OUTDIR / r["file"]
                    man[r["file"]] = {"source_urls": r["source_stores"], "catalogue": CAT_URL, "bytes": p.stat().st_size,
                                      "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                      "bytes_read_from_store": r["bytes_read"], "seconds": r["seconds"],
                                      "months": r["months"], "first": r["first"], "last": r["last"],
                                      "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                    fails.pop(key, None); tot += r["bytes_read"]; ok += 1
                else:
                    fails[key] = {"error": r["error"], "stage": stage, "source_stores": r["source_stores"],
                                  "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                man_p.write_text(json.dumps(man, indent=1, sort_keys=True))
                fail_p.write_text(json.dumps(fails, indent=1, sort_keys=True))
                print(f"[{stage}] {k}/{len(jobs)} {r['status']} {r['file']} {r['seconds']}s "
                      f"{r.get('bytes_read', 0) / 1e6:.1f} MB {r.get('error', '')}", flush=True)
        dt = time.time() - t0
        print(f"[{stage}] done: {ok}/{len(jobs)} ok, {tot / 1e6:.0f} MB read from stores in {dt:.0f} s "
              f"({tot / 1e6 / max(dt, 1):.1f} MB/s)", flush=True)


if __name__ == "__main__":
    main()
