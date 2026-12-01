"""G95 post-hoc (2026-11-25, after the G95 result; not registered; review of 2026-11-25): the 2017-11 step against raw and homogenised
sondes for every product, the step in the CUON adjustment series itself (deseasonalised, box-weighted as the test), the step excluding the
US (USM) and Australian (ASM) stations, stations continuous over 2016-2019, and the step t statistic scanned over 2016-01..2018-12.
.venv/bin/python scripts/temperature_records/g95_sounder_bias_posthoc.py -> outputs/g95/posthoc.json
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g6_sonde_t700 as g6  # noqa: E402
import g6b_cuon as g6b  # noqa: E402
from g95_sounder_bias import fit_step, surrogate_p, OD  # noqa: E402
from darkening.config import OUT  # noqa: E402

SEED = 951


def main():
    g6j = json.loads((OUT / "g6" / "sonde_t700.json").read_text()); st = pd.DataFrame(g6j["stations"]).set_index("id")
    bl = np.floor(st.lat.values / 5) * 5 + 2.5; bo = np.floor((st.lon.values % 360) / 5) * 5 + 2.5
    boxes = np.array([f"{a:+.1f}_{b:.1f}" for a, b in zip(bl, bo)])
    wts = pd.Series({k: float(np.cos(np.deg2rad(float(k.split("_")[0])))) for k in np.unique(boxes)})
    s = g6.sonde_t700()
    an = pd.concat([g6.deseason(s[h].reindex(columns=st.index)) for h in s]).groupby(level=0).mean().reindex(g6.MONTHS)
    cu = g6b.load_cuon(); m, _ = g6b.match(st, cu)
    A = pd.DataFrame(index=g6.MONTHS, columns=st.index, dtype=float)
    for sid, ids in m.items():
        if ids:
            A[sid] = cu[cu.sid.isin(ids)].groupby("month").adj.mean().reindex(g6.MONTHS)
    anh = g6.deseason(an - A.fillna(0.0))
    fields = g6.product_t700(); lat1 = np.floor(st.lat.values) + 0.5; lon1 = np.floor(st.lon.values % 360) + 0.5
    months = [x.strftime("%Y-%m") for x in g6.MONTHS]; k17 = months.index("2017-11")
    def net(D, sel=None):
        sel = np.ones(D.shape[1], bool) if sel is None else sel
        bm = D.loc[:, sel].T.groupby(boxes[sel]).mean().T; wb = wts.reindex(bm.columns).values
        return ((bm * wb).sum(axis=1) / (bm.notna() * wb).sum(axis=1)).values
    rng = np.random.default_rng(SEED)
    us_au = np.array([i[:3] in ("USM", "ASM") for i in st.index])
    cont = an.loc["2016-01":"2019-12"].notnull().all().values
    out = {"adjustment_series_step_2017_11": surrogate_p(net(g6.deseason(A)), k17, rng), "products": {}}
    scan_months = [i for i, mo in enumerate(months) if "2016-01" <= mo <= "2018-12"]
    for p in ("era5", "merra2", "climcaps", "airs"):
        v = pd.DataFrame(fields[p].sel(lat=xr.DataArray(lat1, dims="s"), lon=xr.DataArray(lon1, dims="s"), method="nearest").compute().transpose("time", "s").values,
                         index=g6.MONTHS, columns=st.index)
        pv = g6.deseason(v.where(an.notnull()))
        draw, dhom = pv - an, pv - anh
        r = {"raw": surrogate_p(net(draw), k17, rng), "hom": surrogate_p(net(dhom), k17, rng),
             "raw_excl_US_AU": surrogate_p(net(draw, ~us_au), k17, rng), "raw_US_AU_only": surrogate_p(net(draw, us_au), k17, rng),
             "raw_continuous_2016_2019": surrogate_p(net(draw, cont), k17, rng)}
        r["n_excl_US_AU"], r["n_US_AU"], r["n_continuous"] = int((~us_au).sum()), int(us_au.sum()), int(cont.sum())
        y = net(draw); r["t_scan_raw"] = {months[k]: fit_step(y, k)[1] for k in scan_months}
        best = max(r["t_scan_raw"], key=lambda q: abs(r["t_scan_raw"][q])); r["t_scan_best"] = [best, r["t_scan_raw"][best]]
        out["products"][p] = r
    (OD / "posthoc.json").write_text(json.dumps(out, indent=1, default=float))
    a = out["adjustment_series_step_2017_11"]; print(f"CUON adjustment step 2017-11: {a['step_K']:+.3f} K t {a['t']:.1f} p {a['p_surrogate']:.3f}")
    for p, r in out["products"].items():
        print(p, " | ".join(f"{k} {r[k]['step_K']:+.3f} (t {r[k]['t']:.1f}, p {r[k]['p_surrogate']:.3f})" for k in ("raw", "hom", "raw_excl_US_AU", "raw_US_AU_only", "raw_continuous_2016_2019")),
              f"| best t {r['t_scan_best'][0]} {r['t_scan_best'][1]:.1f}; t>=7 months: {sum(abs(t) >= 7 for t in r['t_scan_raw'].values())}/{len(r['t_scan_raw'])}")
    print("n excl US/AU", out["products"]["era5"]["n_excl_US_AU"], "US/AU", out["products"]["era5"]["n_US_AU"], "continuous", out["products"]["era5"]["n_continuous"])


if __name__ == "__main__":
    main()
