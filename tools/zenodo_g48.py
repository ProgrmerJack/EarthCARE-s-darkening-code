"""G48 archive: ONE new Zenodo draft deposition with the ScaRaB-3 and CERES SYN1deg extracts and the G48 results.

Reuses the deterministic tar parts (<= 60 MB) and the paced, hashing upload source of tools/zenodo_archive.py, but
keeps its own state (outputs/logs/zenodo_g48_state.json, gitignored) and never touches the project's archive records.
Never publishes (publishing is the owner's irreversible decision).
Usage:
  python tools/zenodo_g48.py create            # create the draft (reserved DOI); idempotent
  python tools/zenodo_g48.py upload [--jobs 24] # tar parts of the three groups; skips parts already there (md5)
  python tools/zenodo_g48.py finalize          # SHA256SUMS (parts + every archived file) and README.md
  python tools/zenodo_g48.py status
"""
import hashlib, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zenodo_archive import API, METADATA, RATE, _Source, _h, _measure, plan   # noqa: E402
from darkening.config import ROOT   # noqa: E402

STATE = ROOT / "outputs" / "logs" / "zenodo_g48_state.json"
TITLE = "EarthCARE-s-darkening G48: ScaRaB-3 and CERES SYN1deg extracts and results"
GROUPS = [("scarab_l2b", "data/extract/scarab_l2b"), ("syn1deg_mhour", "data/extract/syn1deg_mhour"), ("outputs_g48", "outputs/g48")]
LOCK = threading.Lock()
DESC = (
    "<p>Inputs and results of the pre-registered analysis G48 of https://github.com/ProgrmerJack/EarthCARE-s-darkening "
    "(docs/analysis_plan.md, section 'G48'): does the CERES shortwave record drift against the independently calibrated "
    "ScaRaB-3 radiometer on Megha-Tropiques, 30S-30N, 2012-2021?</p>"
    "<p>Contents (tar parts of at most 60 MB; SHA256SUMS lists every part and every archived file):</p><ul>"
    "<li>data/extract/scarab_l2b: ScaRaB-3 Level-2B 1.0 deg flux product v2.02, reduced to valid cells, one file per day "
    "(scripts/acquisition/fetch_scarab.py). Source: ICARE Data and Services Center, product SCARAB/MT1_L2B-FLUX-SCASL1A2_1.0deg.v2.02. "
    "Credit: CNRS/AERIS/ICARE.</li>"
    "<li>data/extract/syn1deg_mhour: CERES SYN1deg-MHour Terra-Aqua-NOAA20 Edition4B monthly means per GMT hour, "
    "30S-30N (scripts/acquisition/fetch_extract.py SYN1DEG_MHOUR; src/darkening/syn1deg.py). Source: NASA Langley Research Center "
    "Atmospheric Science Data Center, CER_SYN1deg-MHour_Terra-Aqua-NOAA20 Edition4B.</li>"
    "<li>outputs/g48: results and verification of scripts/radiometry/g48_scarab_ceres.py.</li></ul>"
    "<p>Restore: extract every tar part from the repository root (tar -xf PART); files land at the paths above. "
    "Each extract records its source files and sha256 (MANIFEST.json, file attributes). Users should cite the original "
    "data products.</p>")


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
              keywords=["CERES", "ScaRaB", "Megha-Tropiques", "calibration drift", "shortwave radiation", "SYN1deg"])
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
        "Inputs and results of the pre-registered analysis G48 of https://github.com/ProgrmerJack/EarthCARE-s-darkening "
        "(docs/analysis_plan.md, `# G48`): CERES SYN1deg against ScaRaB-3 (Megha-Tropiques), 30S-30N, 2012-2021.\n\n"
        "## Sources\n"
        "- ScaRaB-3 L2B 1.0 deg v2.02: ICARE Data and Services Center, `SCARAB/MT1_L2B-FLUX-SCASL1A2_1.0deg.v2.02`. "
        "Credit: CNRS/AERIS/ICARE. Reduced to valid cells by `scripts/acquisition/fetch_scarab.py` -> `data/extract/scarab_l2b/`.\n"
        "- CERES SYN1deg-MHour: NASA LaRC ASDC, `CER_SYN1deg-MHour_Terra-Aqua-NOAA20` Edition4B. Reduced to 30S-30N "
        "hourly monthly means by `scripts/acquisition/fetch_extract.py SYN1DEG_MHOUR` (`src/darkening/syn1deg.py`) -> "
        "`data/extract/syn1deg_mhour/`.\n"
        "- Results: `scripts/radiometry/g48_scarab_ceres.py` (stages smoke, verify, run) -> `outputs/g48/`.\n\n"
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
    a = sys.argv[1:]
    cmds = {"create": create, "finalize": finalize, "status": status,
            "upload": lambda: upload(int(a[a.index("--jobs") + 1]) if "--jobs" in a else 24)}
    if not a or a[0] not in cmds:
        sys.exit(__doc__)
    cmds[a[0]]()
