"""MISR L2 TOA/cloud albedo (MIL2TCAL v002) values collocated with stored Terra CERES SSF footprints (roadmap G1b:
MISR as an independently calibrated third instrument on Terra, for the CERES and the MODIS legs of the fixed-tau tests).

Geolocation: footprint lat/lon -> MISR SOM (x, y) with PROJ '+proj=misrsom +path=P' -> block / line / sample. Block b
(1-based) has its upper-left corner at (ulc_x + (b-1) * 140800 m, ulc_y + BLOCK_OFFSET_PX[b-1] * 1100 m), with
ulc = (7460750, 527450) m from the file attributes. BLOCK_OFFSET_PX was derived on 2026-10-30 by projecting the
AGP GeoLatitude/GeoLongitude (MIANCAGP v001) of paths 91 and 1 into SOM: residual within blocks <= 0.5 m, along-track
step exactly 140.8 km, offsets identical on both paths to 0.01 m (multiples of 16 x 1.1 km).

Fields checked on MISR_AM1_TC_ALBEDO_P091_O056235_F05_0011.hdf (2026-10-30): BRFTop_Mean (block, 64, 256, band, cam),
bands 446/558/672/866 nm, camera index 4 = An (median view zenith 9.5 deg; cameras Df..Da); float fill -9999, uint8
fill 0, int8 fill -99; BRF values of exactly 0 are treated as missing (not a physical TOA reflectance);
CloudTopTemperature in deg C; geometry on the 17.6 km grid (8 x 32 per block).
"""
import numpy as np
import xarray as xr

ULC_X, ULC_Y = 7460750.0, 527450.0
BLOCK_X, PIX = 140800.0, 2200.0
AN = 4
WIN = 3                                   # half-width of the 2.2 km window averaged over the CERES footprint (7 x 7 px)
BLOCK_OFFSET_PX = np.array([int(v) for v in """0,0,16,16,32,32,32,32,48,48,48,48,48,64,64,64,64,64,64,64,64,64,64,64,64,64,64,
48,48,48,48,32,32,32,16,16,16,0,0,-16,-16,-32,-32,-48,-64,-64,-80,-80,-96,-112,-112,-128,-144,-160,-160,-176,-192,-208,-224,
-224,-240,-256,-272,-288,-304,-320,-336,-352,-368,-384,-400,-416,-432,-448,-464,-480,-496,-512,-528,-544,-560,-576,-592,-608,
-624,-656,-672,-688,-704,-720,-736,-752,-768,-784,-800,-816,-848,-864,-880,-896,-912,-928,-944,-960,-976,-992,-1008,-1024,
-1040,-1056,-1072,-1088,-1104,-1120,-1136,-1152,-1168,-1184,-1200,-1216,-1216,-1232,-1248,-1264,-1280,-1296,-1296,-1312,-1328,
-1344,-1344,-1360,-1376,-1376,-1392,-1392,-1408,-1424,-1424,-1440,-1440,-1456,-1456,-1456,-1472,-1472,-1488,-1488,-1488,-1504,
-1504,-1504,-1504,-1504,-1520,-1520,-1520,-1520,-1520,-1520,-1520,-1520,-1520,-1520,-1520,-1520,-1520,-1520,-1520,-1520,-1520,
-1520,-1504,-1504,-1504,-1488,-1488,-1488,-1472,-1472""".split(",")])
assert len(BLOCK_OFFSET_PX) == 180


def som_xy(lat, lon, path):
    import pyproj
    t = pyproj.Transformer.from_crs("EPSG:4326", pyproj.CRS(f"+proj=misrsom +path={int(path)} +ellps=WGS84 +units=m"),
                                    always_xy=True)
    return t.transform(np.asarray(lon, float), np.asarray(lat, float))


def bls(x, y):
    """0-based block, line and sample (2.2 km grid) of SOM points; -1 where outside the path's 180 blocks."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = np.floor((x - ULC_X) / BLOCK_X).astype(int)
    inb = (b >= 0) & (b < 180) & np.isfinite(x) & np.isfinite(y)
    bb = np.where(inb, b, 0)
    line = np.floor((x - (ULC_X + bb * BLOCK_X)) / PIX).astype(int)
    samp = np.floor((y - (ULC_Y + BLOCK_OFFSET_PX[bb] * 1100.0)) / PIX).astype(int)
    ok = inb & (line >= 0) & (line < 64) & (samp >= 0) & (samp < 256)
    return np.where(ok, b, -1), np.where(ok, line, -1), np.where(ok, samp, -1)


def locate(lat, lon, path):
    """0-based block, line and sample (2.2 km grid) of each point; -1 where outside the path's 180 blocks."""
    return bls(*som_xy(lat, lon, path))


def _f(a, fill=-9999.0):
    a = a.astype(np.float32)
    a[(a == fill) | (a <= -100)] = np.nan
    return a


def extract(path_hdf, fp):
    """fp: dict of 1-D arrays lat, lon (+ id columns), already restricted to this orbit's time window.
    The 7 x 7 window is built in SOM coordinates around the footprint's 2.2 km pixel, so it continues into the
    neighbouring block (with that block's cross-track offset) when the footprint lies near an along-track block edge."""
    import re
    from pyhdf.SD import SD, SDC
    f = SD(str(path_hdf), SDC.READ)
    path = int(f.attributes()["Path_number"])
    m = re.search(r"_O(\d{6})_", str(path_hdf)); orbit = int(m.group(1)) if m else -1
    x, y = som_xy(fp["lat"], fp["lon"], path)
    b, l, s = bls(x, y)
    k = np.nonzero(b >= 0)[0]
    if not len(k):
        f.end(); return None
    # window pixel centres: footprint pixel centre + (-WIN..WIN) x 2.2 km in both SOM directions
    xc = ULC_X + b[k] * BLOCK_X + (l[k] + 0.5) * PIX
    yc = ULC_Y + BLOCK_OFFSET_PX[b[k]] * 1100.0 + (s[k] + 0.5) * PIX
    off = np.arange(-WIN, WIN + 1) * PIX
    wx = (xc[:, None, None] + off[None, :, None]).repeat(len(off), 2).reshape(len(k), -1)
    wy = (yc[:, None, None] + off[None, None, :]).repeat(len(off), 1).reshape(len(k), -1)
    wb, wl, ws = bls(wx, wy)
    blocks = np.unique(np.concatenate([wb[wb >= 0], b[k]]))
    rd = lambda name, sl: {int(bl): f.select(name)[(int(bl),) + sl] for bl in blocks}
    brf = {kk: _f(v) for kk, v in rd("BRFTop_Mean", (slice(None), slice(None), slice(None), AN)).items()}   # (64, 256, 4)
    alb = {kk: _f(v) for kk, v in rd("AlbedoLocal", ()).items()}
    ccd, clp = rd("CloudyClearDesignation", ()), rd("CloudLiquidProbability", ())
    ctt, sza = {kk: _f(v) for kk, v in rd("CloudTopTemperature", ()).items()}, {kk: _f(v) for kk, v in rd("SolarZenithAngle", ()).items()}
    vza = {kk: _f(v) for kk, v in rd("ViewZenithAngle", (slice(None), slice(None), AN)).items()}
    raa = {kk: _f(v) for kk, v in rd("RelativeAzimuthAngle", (slice(None), slice(None), AN)).items()}
    f.end()
    n = len(k)
    wbrf = np.full(wb.shape + (4,), np.nan, np.float32); walb = np.full(wb.shape + (4,), np.nan, np.float32)
    for bl in blocks:
        sel = wb == bl
        wbrf[sel] = brf[int(bl)][wl[sel], ws[sel]]; walb[sel] = alb[int(bl)][wl[sel], ws[sel]]
    wbrf = np.where(wbrf > 0, wbrf, np.nan); walb = np.where(walb > 0, walb, np.nan)
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)     # all-missing windows give NaN by design
        brf_mean, alb_mean = np.nanmean(wbrf, 1).astype(np.float32), np.nanmean(walb, 1).astype(np.float32)
    brf_n = np.isfinite(wbrf).sum(1).astype(np.int16)
    win_px = (wb >= 0).sum(1).astype(np.int16)                     # window pixels inside the path (swath edges < 49)
    cen = {"brf_an_center": (("fp", "band"), np.stack([np.where(brf[int(b[j])][l[j], s[j]] > 0, brf[int(b[j])][l[j], s[j]], np.nan) for j in k]).astype(np.float32)),
           "ccd": ("fp", np.array([ccd[int(b[j])][l[j], s[j]] for j in k], np.uint8)),
           "clp": ("fp", np.array([clp[int(b[j])][l[j], s[j]] for j in k], np.int8)),
           "ctt": ("fp", np.array([ctt[int(b[j])][l[j], s[j]] for j in k], np.float32)),
           "sza": ("fp", np.array([sza[int(b[j])][l[j] // 8, s[j] // 8] for j in k], np.float32)),
           "vza_an": ("fp", np.array([vza[int(b[j])][l[j] // 8, s[j] // 8] for j in k], np.float32)),
           "raa_an": ("fp", np.array([raa[int(b[j])][l[j] // 8, s[j] // 8] for j in k], np.float32))}
    out = {c: ("fp", fp[c][k]) for c in fp if c not in ("lat", "lon")}
    out |= {"brf_an": (("fp", "band"), brf_mean), "brf_an_n": (("fp", "band"), brf_n), "win_px": ("fp", win_px),
            "albedo_local": (("fp", "band"), alb_mean), "misr_path": ("fp", np.full(n, path, np.int16)),
            "orbit": ("fp", np.full(n, orbit, np.int32)), "block": ("fp", (b[k] + 1).astype(np.int16)),
            "line": ("fp", l[k].astype(np.int16)), "sample": ("fp", s[k].astype(np.int16))} | cen
    ds = xr.Dataset(out, coords={"band": np.array([446, 558, 672, 866], np.int16)})
    ds.attrs.update(window_px=2 * WIN + 1)
    return ds


# --- MISR L3 monthly cloud-top-height x optical-depth histograms (MIL3MCOD v001; G11) -----------------------------
# Layout checked on MISR_AM1_CTH_1D_OD_JAN_2010_F02_0007.hdf (2026-11-05): grid 180 x 360 at 1 deg, upper-left
# (-180, 90), pixel-centred, rows north to south; "Cloud Top Height - Optical Depth Histogram (Best Camera)"
# (Y, X, HeightBin 16, OpticalDepthBin 8) uint32, fill 0; "Total Counts (Best Camera)" (Y, X). Bin edges from the
# file's vdata: height -9999 (no retrieval), <0.5, 0.5-1.0, ..., 2.5-3.0, 3-4, 4-5, 5-7, 7-9, 9-11, 11-13, 13-15,
# 15-17, 17-100 km; optical depth no retrieval, <0.3, 0.3-1.3, 1.3-3.6, 3.6-9.4, 9.4-23, 23-60, 60-1000.
COD_HEIGHT_EDGES_M = [-9999.0, -9998.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 4000.0, 5000.0, 7000.0, 9000.0,
                      11000.0, 13000.0, 15000.0, 17000.0, 100000.0]
COD_OD_EDGES = [-9999.0, 0.0, 0.3, 1.3, 3.6, 9.4, 23.0, 60.0, 1000.0]


def extract_cod(hdf_path, time, lat_range=(-70.0, -30.0)) -> xr.Dataset:
    """Best-camera CTH x OD histogram and total counts for lat_range, lon 0.5..359.5 ascending."""
    from pyhdf.SD import SD, SDC
    f = SD(str(hdf_path), SDC.READ)
    h = f.select("Cloud Top Height - Optical Depth Histogram (Best Camera)")[:]
    n = f.select("Total Counts (Best Camera)")[:]
    f.end()
    lat = 89.5 - np.arange(180.0); lon = -179.5 + np.arange(360.0)
    rows = (lat >= lat_range[0]) & (lat <= lat_range[1])
    ds = xr.Dataset({"hist": (("lat", "lon", "hbin", "odbin"), h[rows].astype(np.uint32)),
                     "total": (("lat", "lon"), n[rows].astype(np.uint32))},
                    coords={"lat": lat[rows], "lon": lon, "hbin": np.arange(16), "odbin": np.arange(8)})
    ds = ds.assign_coords(lon=ds.lon % 360).sortby("lon").sortby("lat")
    ds.attrs.update({"height_edges_m": COD_HEIGHT_EDGES_M, "od_edges": COD_OD_EDGES})
    return ds.expand_dims(time=[np.datetime64(time, "ns")])


# --- MISR L3 monthly component global albedo (MIL3MAL v006; G16) ---------------------------------------------------
# Layout checked on MISR_AM1_CGAL_JAN_2010_F06_0024.hdf (2026-11-10): "Expansive albedo average - 1 deg" and
# "Expansive albedo solar insolation - 1 deg" (180, 360, band 5); band enumeration Blue 443, Green 555, Red 670,
# Infrared 865, Broadband; fill -9999; grid as MIL3MCOD (rows north to south from 89.5, columns from -179.5).
def extract_mal(hdf_path, time) -> xr.Dataset:
    """Broadband (band index 4) expansive albedo and its solar insolation on the 1-degree grid, lon 0.5..359.5."""
    from pyhdf.SD import SD, SDC
    f = SD(str(hdf_path), SDC.READ)
    a = f.select("Expansive albedo average - 1 deg")[:][:, :, 4].astype(np.float32)
    s = f.select("Expansive albedo solar insolation - 1 deg")[:][:, :, 4].astype(np.float32)
    f.end()
    a = np.where(a < 0, np.nan, a); s = np.where(s < 0, np.nan, s)
    lat = 89.5 - np.arange(180.0); lon = -179.5 + np.arange(360.0)
    ds = xr.Dataset({"albedo_bb": (("lat", "lon"), a), "insol_bb": (("lat", "lon"), s)}, coords={"lat": lat, "lon": lon})
    ds = ds.assign_coords(lon=ds.lon % 360).sortby("lon").sortby("lat")
    return ds.expand_dims(time=[np.datetime64(time, "ns")])


def extract_mal_spec(hdf_path, time) -> xr.Dataset:
    """All five bands (Blue 443, Green 555, Red 670, Infrared 865, Broadband) of the expansive albedo and its solar
    insolation on the 1-degree grid (G29); same grid and fill handling as extract_mal; band index 4 equals extract_mal."""
    from pyhdf.SD import SD, SDC
    f = SD(str(hdf_path), SDC.READ)
    a = f.select("Expansive albedo average - 1 deg")[:].astype(np.float32)
    s = f.select("Expansive albedo solar insolation - 1 deg")[:].astype(np.float32)
    f.end()
    if a.shape != (180, 360, 5) or s.shape != (180, 360, 5):
        raise ValueError(f"unexpected MAL shape {a.shape} / {s.shape}")
    a = np.where(a < 0, np.nan, a); s = np.where(s < 0, np.nan, s)
    lat = 89.5 - np.arange(180.0); lon = -179.5 + np.arange(360.0)
    band = np.array(["blue_443", "green_555", "red_670", "infrared_865", "broadband"])
    ds = xr.Dataset({"albedo": (("lat", "lon", "band"), a), "insol": (("lat", "lon", "band"), s)},
                    coords={"lat": lat, "lon": lon, "band": band})
    ds = ds.assign_coords(lon=ds.lon % 360).sortby("lon").sortby("lat")
    return ds.expand_dims(time=[np.datetime64(time, "ns")])
