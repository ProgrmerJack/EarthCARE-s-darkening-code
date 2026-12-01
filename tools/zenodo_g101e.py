"""G101e archive: two new Zenodo draft depositions (one per satellite) with the every-day CERES SSF1deg-Hour LW/WN extracts.

Zenodo allows 100 files per record: Aqua (~85 parts of <= 60 MB) and Terra (~77) each get their own draft.
Reuses the deterministic tar parts and the paced, hashing upload source of tools/zenodo_archive.py, keeps its own
state (outputs/logs/zenodo_g101e_<sat>_state.json, gitignored) and never touches the project's other records.
Never publishes (publishing is the owner's irreversible decision).
Usage:
  python tools/zenodo_g101e.py aqua|terra create             # create the draft (reserved DOI); idempotent
  python tools/zenodo_g101e.py aqua|terra upload [--jobs 16] # tar parts; skips parts already there (md5)
  python tools/zenodo_g101e.py aqua|terra finalize           # SHA256SUMS (parts + every archived file) and README.md
  python tools/zenodo_g101e.py aqua|terra status
Restore on another machine: download every file of the record, `sha256sum -c` the parts, `tar -xf` each from the repo root.
"""
import hashlib, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zenodo_archive import API, METADATA, RATE, _Source, _h, _measure, plan   # noqa: E402
from darkening.config import ROOT   # noqa: E402

SAT_NAME = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("aqua", "terra") else None
_S = {"aqua": ("Aqua", "2003-01 to 2021-12"), "terra": ("Terra", "2003-01 to 2019-12")}
SAT, PERIOD = _S.get(SAT_NAME, ("?", "?"))
STATE = ROOT / "outputs" / "logs" / f"zenodo_g101e_{SAT_NAME}_state.json"
TITLE = f"EarthCARE-s-darkening G101e: CERES SSF1deg-Hour {SAT} daily day/night LW and window-channel extracts"
GROUPS = [(f"ssf1deg_hour_{SAT_NAME}_lwwn", f"data/extract/ssf1deg_hour_{SAT_NAME}_lwwn")]
LOCK = threading.Lock()
DESC = (
    "<p>Inputs of the analysis G101e of https://github.com/ProgrmerJack/EarthCARE-s-darkening "
    "(docs/analysis_plan.md): does the CERES daytime-longwave artefact reach the merged EBAF record? "
    f"Every UTC day of CERES SSF1deg-Hour {SAT}-MODIS Edition4A, {PERIOD}, 60S-60N.</p>"
    "<p>Each daily granule (HDF4, ~52 MB) was streamed and reduced by darkening.ssf1deg_hour.extract_lw_wn "
    "(scripts/acquisition/fetch_extract.py SSF1DEG_HOUR_" + SAT.upper() + "_LWWN) to 1 degree cell means of all-sky TOA LW flux "
    "(lw), window-channel filtered radiance (wnr) and window flux (wnf), separately for sunlit hours (centre-footprint "
    "SZA &lt; 90 deg, *_day) and night hours (*_night), averaged over hours where all three are present. Granules "
    "failing the range checks (LW 50-450 W m-2, WN &gt; 0, SZA present) were skipped, never kept. MANIFEST.json "
    "records the source URL and sha256 of every granule.</p>"
    "<p>Contents: tar parts of at most 60 MB; SHA256SUMS lists every part and every archived file. Restore: from the "
    "repository root, tar -xf each part; files land in data/extract/ssf1deg_hour_" + (SAT_NAME or "") + "_lwwn/.</p>"
    "<p>Source: NASA Langley Research Center Atmospheric Science Data Center, CER_SSF1deg-Hour_" + SAT + "-MODIS "
    "Edition4A. Users should cite the original data product.</p>")


def _state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"parts": {}}


def _save(s):
    STATE.parent.mkdir(parents=True, exist_ok=True); STATE.write_text(json.dumps(s, indent=1) + "\n")


def create():
    s = _state()
    if s.get("record"):
        print("draft exists:", s["record"]["html"], s["record"]["reserved_doi"]); return
    md = {k: v for k, v in METADATA.items() if k not in ("keywords",)}
    md.update(title=TITLE, description=DESC, prereserve_doi=True,
              keywords=["CERES", "SSF1deg-Hour", "outgoing longwave radiation", "window channel", "calibration", SAT])
    r = requests.post(API, headers=_h(), json={"metadata": md}, timeout=120); r.raise_for_status()
    d = r.json()
    s["record"] = {"id": d["id"], "bucket": d["links"]["bucket"], "html": d["links"]["html"],
                   "reserved_doi": d["metadata"].get("prereserve_doi", {}).get("doi")}
    _save(s); print("created draft", s["record"])


def _remote(rec):
    r = requests.get(f"{API}/{rec['id']}", headers=_h(), timeout=120); r.raise_for_status()
    d = r.json()
    assert d["state"] != "done" and not d["submitted"], "record is published; refusing to touch it"
    return {f["filename"]: f["checksum"].removeprefix("md5:") for f in d["files"]}


def _put(rec, name, part, remote):
    n, md5, sha = _measure(part)
    if remote.get(name) != md5:
        for attempt in range(8):
            src = _Source(part, n, RATE)
            try:
                try:
                    r = requests.put(f"{rec['bucket']}/{name}", data=src, timeout=(600, 3600),
                                     headers={**_h(), "Content-Length": str(n), "Content-Type": "application/octet-stream"})
                finally:
                    src.close(check=False)
                r.raise_for_status()
                got = r.json().get("checksum", "").removeprefix("md5:")
                if src.n == n and src.md5.hexdigest() == md5 and got == md5:
                    break
                print(f"{name}: checksum mismatch (local {md5}, zenodo {got}), retrying", flush=True)
            except (requests.RequestException, RuntimeError) as e:
                print(f"{name}: attempt {attempt + 1} failed: {type(e).__name__}", flush=True)
                time.sleep(30 * (attempt + 1))
        else:
            raise RuntimeError(f"{name}: upload failed 8 times")
    with LOCK:
        st = _state(); st["parts"][name] = {"members": part["members"], "bytes": n, "md5": md5, "sha256": sha}; _save(st)
    print(f"{name}: ok ({n / 1e6:.1f} MB)", flush=True)


def upload(jobs):
    s = _state(); rec = s["record"]
    parts = [p for name, path in GROUPS for p in plan(name, path)]
    for p in parts:
        p["members"] = [m for m in p["members"] if "/_tmp/" not in m]
    parts = [p for p in parts if p["members"]]
    remote = _remote(rec)
    print(f"{len(parts)} parts", flush=True)
    with ThreadPoolExecutor(jobs) as ex:
        futs = [ex.submit(_put, rec, p["name"], p, remote) for p in parts]
        errs = [f.exception() for f in futs if f.exception()]
    if errs:
        sys.exit(f"failures: {errs}")
    names = {p["name"] for p in parts}
    stale = [n for n in _state()["parts"] if n not in names]
    if stale:
        sys.exit(f"state holds parts not in the current plan (data changed?): {stale}")


def finalize():
    s = _state(); rec = s["record"]
    lines = [f"{v['sha256']}  {n}" for n, v in sorted(s["parts"].items())]
    for n, v in sorted(s["parts"].items()):
        for m in v["members"]:
            h = hashlib.sha256()
            with open(ROOT / m, "rb") as f:
                while b := f.read(1 << 22):
                    h.update(b)
            lines.append(f"{h.hexdigest()}  {m}")
    sums = STATE.parent / "SHA256SUMS"; sums.write_text("\n".join(lines) + "\n")
    readme = STATE.parent / "README.md"
    readme.write_text(
        f"# {TITLE}\n\nDraft deposition, reserved DOI {rec['reserved_doi']}.\n\n"
        "Inputs of the analysis G101e of https://github.com/ProgrmerJack/EarthCARE-s-darkening "
        f"(docs/analysis_plan.md, `# G101e`): every UTC day of CERES SSF1deg-Hour {SAT}-MODIS Edition4A, {PERIOD}, "
        "60S-60N, reduced to 1 degree day/night means of all-sky TOA LW flux and window-channel radiance and flux.\n\n"
        "## Source\n"
        f"- NASA LaRC ASDC, `CER_SSF1deg-Hour_{SAT}-MODIS` Edition4A, one HDF4 granule per UTC day. Reduced by "
        f"`scripts/acquisition/fetch_extract.py SSF1DEG_HOUR_{SAT.upper()}_LWWN` (`src/darkening/ssf1deg_hour.py`, "
        f"`extract_lw_wn`) -> `data/extract/ssf1deg_hour_{SAT_NAME}_lwwn/<year>/`. `MANIFEST.json` records the source "
        "URL and sha256 of every granule; `CMR_LISTING.json` caches the granule list.\n\n"
        "## Files\n" + "".join(f"- `{n}` ({v['bytes']:,} bytes): {len(v['members'])} files\n" for n, v in sorted(s["parts"].items())) +
        "\n## Restore\nFrom the repository root: `sha256sum -c SHA256SUMS` on the parts, then `tar -xf` each part. "
        "`SHA256SUMS` also lists every extracted file. Each extract keeps its source file names and sha256 "
        "(`MANIFEST.json`, file attributes).\n")
    _remote(rec)
    for p in (sums, readme):
        b = p.read_bytes()
        r = requests.put(f"{rec['bucket']}/{p.name}", headers=_h(), data=b, timeout=(600, 3600)); r.raise_for_status()
        assert r.json().get("checksum", "").removeprefix("md5:") == hashlib.md5(b).hexdigest(), "checksum mismatch"
        print(p.name, "ok")


def status():
    s = _state(); rec = s["record"]; rem = _remote(rec)
    print(rec); print(len(rem), "files in the draft;", sum(1 for n, v in s["parts"].items() if rem.get(n) == v["md5"]), "parts verified")


if __name__ == "__main__":
    a = sys.argv[2:] if SAT_NAME else []
    cmds = {"create": create, "finalize": finalize, "status": status,
            "upload": lambda: upload(int(a[a.index("--jobs") + 1]) if "--jobs" in a else 16)}
    if not a or a[0] not in cmds:
        sys.exit(__doc__)
    cmds[a[0]]()
