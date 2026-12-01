"""Repository paths and credential loading (credentials come from .env, never from code)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"


# Alternative key names accepted in .env (owner's local naming) -> the names the code reads.
ALIASES = {"Earthdata": "EARTHDATA_TOKEN", "CEDA": "CEDA_TOKEN", "OpenAlex": "OPENALEX_API_KEY",
           "ADS_key": "ADSAPI_KEY", "NAOO": "NOAA_NCEI_TOKEN", "OpenAQ": "OPENAQ_API_KEY",
           "EarthCare": "MAAP_OFFLINE_TOKEN"}


def load_env() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith(("#", "//")):
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip("\"'")
            if not k.isidentifier():
                continue
            os.environ.setdefault(k, v)
            if k in ALIASES:
                os.environ.setdefault(ALIASES[k], v)


def secret(name: str) -> str:
    load_env()
    v = os.environ.get(name)
    if not v:
        raise RuntimeError(f"{name} missing: add it to {ROOT / '.env'}")
    return v
