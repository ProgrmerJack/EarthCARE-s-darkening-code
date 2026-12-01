"""Download Earthdata granules found via CMR, with a sha256 manifest per source directory.

Raw files are written once and never modified; re-running skips files already listed
in the manifest with a matching size.
"""
import hashlib, json, time, urllib.parse, urllib.request
from pathlib import Path

from .config import RAW, secret

CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"


def cmr_granules(short_name: str, version: str | None = None, temporal: str | None = None,
                 provider: str | None = None, page_size: int = 2000) -> list[dict]:
    params = {"short_name": short_name, "page_size": page_size, "sort_key": "start_date"}
    if version: params["version"] = version
    if temporal: params["temporal"] = temporal
    if provider: params["provider"] = provider
    out, page = [], 1
    while True:
        params["page_num"] = page
        with urllib.request.urlopen(CMR + "?" + urllib.parse.urlencode(params), timeout=120) as r:
            entries = json.load(r)["feed"]["entry"]
        out += entries
        if len(entries) < page_size:
            return out
        page += 1


def data_url(entry: dict) -> str:
    links = [l["href"] for l in entry["links"]
             if l.get("rel", "").endswith("/data#") and l["href"].startswith("https")
             and not l["href"].endswith((".met", ".xml", ".cmr.xml"))]
    if not links:
        raise ValueError(f"no https data link for {entry['title']}")
    return links[0]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, source: str, retries: int = 4) -> Path:
    dest_dir = RAW / source
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / Path(urllib.parse.urlparse(url).path).name
    man_path = dest_dir / "MANIFEST.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    if dest.name in manifest and dest.exists() and dest.stat().st_size == manifest[dest.name]["bytes"]:
        return dest
    token = secret("EARTHDATA_TOKEN")
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(req, timeout=600) as r, tmp.open("wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
            break
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    tmp.rename(dest)
    dest.chmod(0o444)
    manifest[dest.name] = {"url": url, "bytes": dest.stat().st_size, "sha256": _sha256(dest),
                           "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    man_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return dest


def cds_retrieve_fast(collection, request, dest, parts=16, key_name="CDSAPI_KEY", key=None):
    """Submit a CDS request, wait for it, then download the result with `parts` parallel HTTP Range requests.

    CDS throttles each connection (about 45 kB/s on 2026-11-27); 8 parallel ranges gave about 1 MB/s on the same file.
    Writes dest atomically; returns (bytes, sha256). Raises if the assembled size differs from the server's length.
    """
    import hashlib, urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from ecmwf.datastores import Client
    from darkening.config import secret

    dest = Path(dest)
    c = Client(url="https://cds.climate.copernicus.eu/api", key=key or secret(key_name))   # key: explicit override (second account)
    res = c.submit_and_wait_on_results(collection, request)
    url, n = res.location, int(res.content_length)
    step = n // parts + 1
    spans = [(i * step, min(n, (i + 1) * step) - 1) for i in range(parts) if i * step < n]

    def get(span):
        a, b = span
        for attempt in range(10):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(req, timeout=600) as r:
                    data = r.read()
                if len(data) != b - a + 1:
                    raise IOError(f"range {a}-{b}: got {len(data)} bytes")
                return data
            except Exception:
                if attempt == 9:
                    raise
                time.sleep(10 * (attempt + 1))

    with ThreadPoolExecutor(len(spans)) as ex:
        chunks = list(ex.map(get, spans))
    body = b"".join(chunks)
    if len(body) != n:
        raise IOError(f"assembled {len(body)} bytes, server reported {n}")
    tmp = dest.with_name(dest.name + ".part"); tmp.write_bytes(body); tmp.rename(dest)
    return n, hashlib.sha256(body).hexdigest()
