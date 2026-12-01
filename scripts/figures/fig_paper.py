"""Main-text figures for the manuscript (G6b, G13, G14, G16, G8/G9/G15), built from committed outputs only.

Fig 1  stability arbitration: (a) product minus homogenised-sonde T700 trend (G6b), (b) fraction of the all-cloud and
       low-cloud darkening reconstructed, by EIS source (G13 boxes, G5 ensemble)
Fig 2  where meteorology fails: (a) observed vs reconstructed all-cloud SW CRE trend by 10-degree band, by stability
       class, with the envelope of all 40 members (G13 boxes), (b) cross-validated R^2 by band (G18 maps),
       (c) map of the residual (primary members)
Fig 3  robustness: (a) fraction explained across tests (G13, G14, G17b, G17e), (b) MISR vs CERES relative d ln A/dt
       (G16 primary)
Fig 4  the mid-latitude residual: (a) reduction of the 42.5-57.5 S and N all-cloud residuals by each control (G17d),
       (b) apparent SW cloud response per K of GMST trend (G13)
Palette: dataviz reference slots violet #6250d6 (sonde-consistent / reanalysis) and yellow #eda100 (IR sounders),
validated (CVD dE 37.9; yellow < 3:1 on the surface, so every yellow mark is direct-labelled); observed in neutral ink;
diverging map blue #2a78d6 - grey #f0efec - red #e34948. Fig 4a hemispheres: violet (SH) and aqua #1baf7a (NH), validated
(CVD dE 27.1; aqua < 3:1 on the surface, so every bar carries a value label).
Output: outputs/figures/fig{1..4}_*.{png,pdf}
"""
import json, re, sys
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from darkening.config import OUT

SONDE, SOUND, INK, MUTED, GRID, SURF = "#6250d6", "#eda100", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
NHC, ENV = "#1baf7a", "#e1e0d9"
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
FD = OUT / "figures"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
CLASS = {"era5": SONDE, "merra2": SONDE, "jra3q": SONDE, "airs": SOUND, "climcaps": SOUND}
NAME = {"era5": "ERA5", "merra2": "MERRA-2", "jra3q": "JRA-3Q", "airs": "AIRS v7", "climcaps": "CLIMCAPS"}


def save(fig, name):
    FD.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FD / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def area(v, lat):
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], v.shape); ok = np.isfinite(v)
    return float(np.sum(v[ok] * w[ok]) / w[ok].sum())


def fig1():
    g = json.loads((OUT / "g6b" / "cuon.json").read_text())["samples"]["all"]
    d = xr.open_dataset(OUT / "g13" / "allcloud_boxes.nc"); lat = d.lat.values; obs = area(d.obs_trend.values, lat)
    g5 = json.loads((OUT / "g5" / "ensemble.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.45})
    srcs = ["era5", "merra2", "jra3q", "climcaps", "airs"]
    for k, s in enumerate(srcs):
        v = g[f"D_{s}_hom"]; lo, hi = v["ci95"]
        a.plot([lo, hi], [k, k], color=CLASS[s], lw=2, solid_capstyle="round")
        a.plot(v["mean"], k, "o", ms=6, color=CLASS[s], mec=SURF, mew=1.5)
        a.text(hi + 0.006, k, f"{v['mean']:+.3f}", va="center", color=INK)
    a.axvline(0, color=MUTED, lw=1)
    a.set_yticks(range(len(srcs)), [NAME[s] for s in srcs]); a.invert_yaxis()
    a.set_xlabel("T700 trend minus homogenised sondes (K dec$^{-1}$)")
    a.set_title("a  Radiosondes reject the IR-sounder stability trends", loc="left", fontsize=8, color=INK)
    a.grid(axis="x", color=GRID, lw=0.6)
    for k, s in enumerate(srcs):
        ms = [m for m in d.member.values if m.startswith(s + "|")]
        frac_all = np.mean([area(d.recon_trend.sel(member=m).values, lat) for m in ms]) / obs
        frac_low = g5["ensemble"]["by_eis_source"][s] / g5["observed_trend_5deg"]
        b.plot([frac_low, frac_all], [k, k], color=GRID, lw=1.5, zorder=1)
        b.plot(frac_low, k, "s", ms=6, color=CLASS[s], mec=SURF, mew=1.5, zorder=2)
        b.plot(frac_all, k, "o", ms=6, color=CLASS[s], mec=SURF, mew=1.5, zorder=2)
    b.axvline(1, color=MUTED, lw=1, ls=(0, (2, 2)))
    b.set_yticks(range(len(srcs)), [NAME[s] for s in srcs]); b.invert_yaxis()
    b.set_xlabel("Fraction of the observed darkening reconstructed by CCFs")
    b.plot([], [], "o", color=MUTED, label="all-cloud SW CRE"); b.plot([], [], "s", color=MUTED, label="low-cloud SW CRE")
    b.legend(frameon=False, loc="upper right")
    b.set_title("b  Explained share depends on the stability record", loc="left", fontsize=8, color=INK)
    b.grid(axis="x", color=GRID, lw=0.6)
    save(fig, "fig1_stability")


def fig2():
    d = xr.open_dataset(OUT / "g13" / "allcloud_boxes.nc"); lat = d.lat.values
    b0s = list(range(-60, 60, 10)); mid = np.array(b0s) + 5
    rows = lambda b0: ((lat >= b0) & (lat < b0 + 10))[:, None]
    band = lambda v, b0: area(np.where(rows(b0), v, np.nan), lat)
    obs = [band(d.obs_trend.values, b0) for b0 in b0s]
    rec = {m: [band(d.recon_trend.sel(member=m).values, b0) for b0 in b0s] for m in d.member.values}
    cls = lambda e: [np.mean([rec[m] for m in d.member.values if m.split("|")[0] in e], 0)]
    sonde, sound = cls(("era5", "merra2"))[0], cls(("airs", "climcaps"))[0]
    allr = np.array(list(rec.values()))
    fig = plt.figure(figsize=(7.2, 7.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.6, 0.8, 1.9], hspace=0.5)
    a = fig.add_subplot(gs[0]); c2 = fig.add_subplot(gs[1], sharex=a); b = fig.add_subplot(gs[2])
    a.fill_between(mid, allr.min(0), allr.max(0), color=ENV, lw=0, label="range of all 40 members")
    a.plot(mid, obs, color=INK, lw=2, marker="o", ms=5, label="observed")
    a.plot(mid, sonde, color=SONDE, lw=2, marker="o", ms=5, label="CCF, sonde-consistent stability (ERA5, MERRA-2)")
    a.plot(mid, sound, color=SOUND, lw=2, marker="o", ms=5, label="CCF, IR-sounder stability (rejected)")
    a.axhline(0, color=MUTED, lw=1)
    a.text(mid[-1] + 1.5, obs[-1], "observed", va="center", color=INK); a.text(mid[-1] + 1.5, sound[-1] + 0.08, "sounder", va="center", color=INK)
    a.text(mid[-1] + 1.5, sonde[-1] - 0.08, "sonde-consistent", va="center", color=INK)
    a.set_xlim(-62, 75); a.set_xticks(range(-60, 61, 20))
    a.set_ylabel("All-cloud SW CRE trend\n(W m$^{-2}$ dec$^{-1}$, + = darkening)")
    a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.02), ncol=2, fontsize=7); a.grid(color=GRID, lw=0.6)
    plt.setp(a.get_xticklabels(), visible=False)
    a.set_title("a  Every reconstruction misses the mid-latitude darkening", loc="left", fontsize=8, color=INK)
    sk = np.load(OUT / "g18" / "cv_skill_maps.npz"); r2 = sk["cv_r2"]; la = sk["lat"]
    r2b = [area(np.where(((la >= b0) & (la < b0 + 10))[:, None], r2, np.nan), la) for b0 in b0s]
    c2.bar(mid, r2b, width=7, color=SONDE)
    for x, v in zip(mid, r2b):
        c2.text(x, v + 0.03, f"{v:.2f}", ha="center", color=INK, fontsize=6.5)
    c2.axhline(0.2, color=MUTED, lw=1, ls=(0, (2, 2))); c2.text(61, 0.23, "pre-registered\nskill bar", va="bottom", color=MUTED, fontsize=6.5)
    c2.set_ylim(0, 0.9); c2.set_ylabel("CV $R^2$"); c2.set_xlabel("Latitude (°)"); c2.grid(axis="y", color=GRID, lw=0.6)
    c2.set_title("b  ...although the CCF model is skilful there (out-of-fold monthly anomalies)", loc="left", fontsize=8, color=INK)
    R = d["residual_primary_g6b"]
    vmax = float(np.nanpercentile(np.abs(R.values), 98))
    lon = np.where(d.lon.values > 180, d.lon.values - 360, d.lon.values); order = np.argsort(lon)
    im = b.pcolormesh(lon[order], lat, R.values[:, order], cmap=DIV, norm=TwoSlopeNorm(0, -vmax, vmax), shading="nearest")
    b.set_xlabel("Longitude (°)"); b.set_ylabel("Latitude (°)"); b.set_aspect("equal")
    cb = fig.colorbar(im, ax=b, orientation="horizontal", fraction=0.06, pad=0.22)
    cb.set_label("Unexplained trend (W m$^{-2}$ dec$^{-1}$; red = darkening not reproduced)")
    b.set_title("c  Residual: observed minus sonde-consistent CCF reconstruction", loc="left", fontsize=8, color=INK)
    save(fig, "fig2_where")


def fig3():
    j13 = json.loads((OUT / "g13" / "allcloud.json").read_text()); j14 = json.loads((OUT / "g14" / "robustness.json").read_text())
    rows = [("FBCT, 2003–2024", j13["primary_g6b"]["60S-60N"]["fraction_explained"], j13["primary_g6b"]["60S-60N"]["fraction_min"],
             j13["primary_g6b"]["60S-60N"]["fraction_max"], None),
            ("EBAF target", j14["T14a_ebaf"]["primary_g6b"]["fraction"], j14["T14a_ebaf"]["primary_g6b"]["fraction_min"],
             j14["T14a_ebaf"]["primary_g6b"]["fraction_max"], j14["T14a_ebaf"]["sounders"]["fraction"]),
            ("Terra+Aqua only", j14["T14b_terra_aqua"]["primary_g6b"]["fraction"], j14["T14b_terra_aqua"]["primary_g6b"]["fraction_min"],
             j14["T14b_terra_aqua"]["primary_g6b"]["fraction_max"], j14["T14b_terra_aqua"]["sounders"]["fraction"]),
            ("Out of sample 2013–2024", j14["T14c_out_of_sample"]["all_cloud"]["primary_g6b"]["fraction"],
             j14["T14c_out_of_sample"]["all_cloud"]["primary_g6b"]["fraction_min"], j14["T14c_out_of_sample"]["all_cloud"]["primary_g6b"]["fraction_max"],
             j14["T14c_out_of_sample"]["all_cloud"]["sounders"]["fraction"])]
    rows[0] = rows[0][:4] + (j14["T14c_out_of_sample"]["in_sample_reference"]["all_cloud"]["sounders"]["fraction"],)
    jb = json.loads((OUT / "g17" / "part_b.json").read_text())
    rows.insert(3, ("Raw target (no S̄/S)", jb["primary_g6b"]["fraction"], jb["primary_g6b"]["fraction_min"],
                    jb["primary_g6b"]["fraction_max"], jb["sounders"]["fraction"]))
    je = json.loads((OUT / "g17" / "part_e.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"wspace": 0.55})
    for k, (lab, f, lo, hi, s) in enumerate(rows):
        a.plot([lo, hi], [k, k], color=SONDE, lw=2, solid_capstyle="round"); a.plot(f, k, "o", ms=6, color=SONDE, mec=SURF, mew=1.5)
        a.plot(s, k, "D", ms=5, color=SOUND, mec=SURF, mew=1.2); a.text(s + 0.03, k, "sounder", va="center", color=INK, fontsize=7)
    k = len(rows); lo, hi = je["range"]
    a.plot([lo, hi], [k, k], color=SONDE, lw=2, solid_capstyle="round")
    a.plot([lo, hi], [k, k], "|", ms=7, mew=1.5, color=SONDE); a.text(hi + 0.03, k, "8 samples", va="center", color=INK, fontsize=7)
    rows.append(("Fraction at zero sonde\nmismatch (8 samples)",))
    a.axvline(0.5, color=MUTED, lw=1, ls=(0, (2, 2))); a.set_yticks(range(len(rows)), [r[0] for r in rows]); a.invert_yaxis()
    a.set_xlabel("Fraction of all-cloud darkening reconstructed"); a.grid(axis="x", color=GRID, lw=0.6)
    a.set_title("a  Central estimates below one half in every variant", loc="left", fontsize=8, color=INK)
    import g16_misr_pattern as g16
    dd = g16.load()
    tm, lat5 = g16.box_lnA_trends(*dd["misr"], "2003-07", "2019-12"); tc, _ = g16.box_lnA_trends(*dd["ceres"], "2003-07", "2019-12")
    w = np.cos(np.deg2rad(lat5))[:, None] * np.ones(tm.shape); ok = np.isfinite(tm) & np.isfinite(tc)
    dm = (tm - np.sum(tm[ok] * w[ok]) / w[ok].sum())[ok] * 100; dc = (tc - np.sum(tc[ok] * w[ok]) / w[ok].sum())[ok] * 100
    b.scatter(dc, dm, s=6, color=SONDE, alpha=0.5, lw=0)
    lim = np.nanpercentile(np.abs(np.r_[dm, dc]), 99.5); b.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1, ls=(0, (2, 2)))
    b.set_xlim(-lim, lim); b.set_ylim(-lim, lim); b.set_aspect("equal")
    b.set_xlabel("CERES d ln(albedo)/dt, de-meaned (% dec$^{-1}$)"); b.set_ylabel("MISR (% dec$^{-1}$)")
    r = json.loads((OUT / "g16" / "misr_pattern.json").read_text())["primary_2003-07_2019-12"]["T16b"]
    b.text(0.04, 0.94, f"r = {r['r']:.2f}, slope = {r['slope_misr_on_ceres']:.2f}\n{r['n_boxes']} boxes, 2003–2019", transform=b.transAxes, va="top", color=INK)
    b.set_title("b  MISR confirms the pattern", loc="left", fontsize=8, color=INK); b.grid(color=GRID, lw=0.6)
    save(fig, "fig3_robust")


def fig4():
    g17 = json.loads((OUT / "g17" / "part_d.json").read_text()); j13 = json.loads((OUT / "g13" / "allcloud.json").read_text())
    sh, nh = g17["SH_42.5-57.5S"], g17["NH_42.5-57.5N"]
    rows = [("Storm track (2–6 d v′²)", "storm"), ("Cold-air outbreaks", "MCAO"), ("Sea ice", "sea_ice"), ("Sea salt", "sea_salt"),
            ("Dust", "dust"), ("Chlorophyll (DMS proxy)", "chl"), ("Smoke OM", "OM"), ("Smoke BC", "BC"), ("All jointly", "joint")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"wspace": 0.75, "width_ratios": [1.6, 1]})
    h = 0.38
    for k, (lab, key) in enumerate(rows):
        for off, src, col in ((-h / 2, sh, SONDE), (h / 2, nh, NHC)):
            if key not in src:
                a.text(1.5, k + off, "not tested", va="center", color=MUTED, fontsize=6.5); continue
            v = 100 * src[key]["reduction_fraction_mean"]
            a.barh(k + off, v, height=h * 0.9, color=col)
            a.text(max(v, 0) + 1.5, k + off, f"{v:.0f}%".replace("-0%", "0%"), va="center", color=INK, fontsize=6.5)
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color=SONDE, label="42.5–57.5° S"), Patch(color=NHC, label="42.5–57.5° N")], frameon=False,
             loc="lower right", fontsize=7)
    a.axvline(50, color=MUTED, lw=1, ls=(0, (2, 2))); a.text(49, -0.6, "'explains'\n(≥ 50 %)", color=MUTED, fontsize=7, ha="right", va="top")
    a.axvline(0, color=MUTED, lw=1)
    a.set_yticks(range(len(rows)), [r[0] for r in rows]); a.invert_yaxis(); a.set_xlim(-40, 60)
    a.set_xlabel("Reduction of the all-cloud residual (%)")
    a.set_title("a  No tested control explains the mid-latitude residual", loc="left", fontsize=8, color=INK)
    per = [("observed", j13["primary_g6b"]["apparent_response_per_K"]["hadcrut5"]["observed"], INK),
           ("CCF\nsonde", j13["primary_g6b"]["apparent_response_per_K"]["hadcrut5"]["reconstructed"], SONDE)]
    d = xr.open_dataset(OUT / "g13" / "allcloud_boxes.nc"); lat = d.lat.values
    fr = j13["frac60"]; gm = j13["gmst_trend_K_per_dec"]["hadcrut5"]["slope"]
    snd = np.mean([area(d.recon_trend.sel(member=m).values, lat) * fr for m in d.member.values if m.split("|")[0] in ("airs", "climcaps")]) / gm
    per.append(("CCF\nsounder", snd, SOUND))
    for k, (lab, v, col) in enumerate(per):
        b.bar(k, v, width=0.6, color=col); b.text(k, v + 0.05, f"{v:.2f}", ha="center", color=INK, fontsize=7)
    b.set_xticks(range(3), [p[0] for p in per]); b.set_ylabel("SW cloud response per K of\nGMST trend (W m$^{-2}$ K$^{-1}$)")
    b.set_title("b  Trend-inferred response", loc="left", fontsize=8, color=INK); b.grid(axis="y", color=GRID, lw=0.6)
    save(fig, "fig4_residual")


# ================================================================================================ reframed manuscript (2026-11-24)
# Four figures for the "observational limits" manuscript. Every value is read through tools/claim_ledger.get from the JSONs the
# claim ledger names (docs/claim_ledger.md), so figure and ledger cannot diverge. Hollow markers = post-hoc or descriptive.
# Run: .venv/bin/python scripts/figures/fig_paper.py --reframed   -> outputs/figures/fig{1..4}_{radiosonde_ccf,artefacts,degeneracy,limits}.*
def _L():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    import claim_ledger
    return claim_ledger.get


def _ci(v):
    return v if isinstance(v, list) else [-v, v]


def _title(ax, t):
    ax.set_title(t, loc="left", fontsize=8, color=INK)


def _hrow(ax, y, v, lo, hi, col, hollow=False, label=None):
    ax.plot([lo, hi], [y, y], color=col if not hollow else MUTED, lw=1.6, solid_capstyle="round")
    ax.plot(v, y, "o", ms=6, mfc=SURF if hollow else col, mec=col if not hollow else MUTED, mew=1.4)
    if label:
        ax.text(hi, y, "  " + label, va="center", fontsize=6.5, color=MUTED)


def p_records(a, title="a  Stability records against radiosondes", cmap=None):
    get = _L(); G6B = "outputs/g6b/cuon.json"; PA = "outputs/g96/part_a.json"
    srcs = ["era5", "merra2", "jra3q", "climcaps", "airs"]; CLASS = cmap or globals()["CLASS"]
    for k, s_ in enumerate(srcs):
        m = get(G6B, ["samples", "all", f"D_{s_}_hom", "mean"]); lo, hi = get(G6B, ["samples", "all", f"D_{s_}_hom", "ci95"])
        _hrow(a, k, m, lo, hi, CLASS[s_]); a.text(-0.205, k, NAME[s_], ha="right", va="center", fontsize=7, color=INK)
        pre = get(PA, ["network", s_, "hom", "slope_pre"]); st_ = get(PA, ["network", s_, "hom", "step", "step_K"])
        a.plot(pre, k - 0.28, marker="D", ms=4.5, mfc=SURF, mec=CLASS[s_], mew=1.2, ls="none",
               label="Jul 2003-Oct 2017 slope" if k == 0 else None)
        a.text(0.098, k, f"{st_:+.2f} K", ha="right", va="center", fontsize=6.3, color=MUTED, zorder=4)
    a.text(0.098, len(srcs) - 0.45, "step\nNov 2017", ha="right", va="bottom", fontsize=6.3, color=MUTED, zorder=4)
    a.axvspan(0.052, 0.1, color=SURF, zorder=3); a.set_ylim(-0.7, len(srcs) + 0.25)
    a.axvline(0, color=MUTED, lw=0.8); a.set_yticks([]); a.set_xlim(-0.2, 0.1); a.set_xticks([-0.2, -0.15, -0.1, -0.05, 0.0, 0.05]); a.grid(axis="x", color=GRID, lw=0.6)
    a.legend(frameon=False, fontsize=6.3, loc="lower left", bbox_to_anchor=(0.0, -0.42))
    a.set_xlabel("T700 minus homogenised sonde (K dec$^{-1}$)"); _title(a, title)


def p_unforced(b, title="b  Natural-variability term by record"):
    get = _L(); srcs = ["era5", "merra2", "jra3q", "climcaps", "airs"]
    B1, B2, B3 = "outputs/g96/result.json", "outputs/g96/b2.json", "outputs/g96/b3.json"
    rows = [(f"{NAME[s_]}", B1, ["B1_lowcloud_by_source", s_, "unforced"], CLASS[s_], False) for s_ in srcs]
    rows += [(f"{NAME[s_]}, to Oct 2017", B3, ["lowcloud", "groups", s_, "unforced"], CLASS[s_], True) for s_ in ("era5", "merra2")]
    rows += [("ERA5, step removed", B2, ["lowcloud", "groups", "era5", "unforced"], CLASS["era5"], True)]
    for k, (lab, f, pth, col, hol) in enumerate(rows):
        m = get(f, pth + ["mean"]); lo = get(f, pth + ["min"]); hi = get(f, pth + ["max"])
        _hrow(b, k, m, lo, hi, col, hollow=hol); b.text(-0.135, k, lab, ha="right", va="center", fontsize=6.3, color=INK)
    b.axvline(0, color=MUTED, lw=0.8); b.set_yticks([]); b.set_xlim(-0.13, 0.25); b.invert_yaxis(); b.grid(axis="x", color=GRID, lw=0.6)
    b.set_xlabel("unforced low-cloud term (W m$^{-2}$ dec$^{-1}$)"); _title(b, title)


def p_bands(c, title="c  Where the reconstruction fails", G13="outputs/g13/allcloud.json", key="primary_g6b", lab="CCF reconstruction (sonde-consistent)"):
    get = _L()
    bands = ["-60..-50", "-50..-40", "-40..-30", "-30..-20", "-20..-10", "-10..0", "0..10", "10..20", "20..30", "30..40", "40..50", "50..60"]
    y = [np.mean([float(x) for x in bd.split("..")]) for bd in bands]
    ob = [get(G13, [key, bd, "observed"]) for bd in bands]; rm = [get(G13, [key, bd, "reconstructed_mean"]) for bd in bands]
    rlo = [get(G13, [key, bd, "reconstructed_min"]) for bd in bands]; rhi = [get(G13, [key, bd, "reconstructed_max"]) for bd in bands]
    c.fill_betweenx(y, rlo, rhi, color=ENV, lw=0); c.plot(rm, y, color=SONDE, lw=2, label=lab)
    c.plot(ob, y, color=INK, lw=2, label="observed (CERES)"); c.axvline(0, color=MUTED, lw=0.8)
    for bn, yy in (("40-60S", -50), ("40-60N", 50)):
        c.text(1.25, yy, f"CV R$^2$ {get('outputs/g18/cv_skill.json', ['bands', bn, 'cv_r2']):.2f}", fontsize=6.5, color=MUTED, va="center")
    c.set_xlabel("all-cloud SW CRE trend (W m$^{-2}$ dec$^{-1}$)"); c.set_ylabel("latitude"); c.set_xlim(-1.0, 1.7)
    c.legend(frameon=False, fontsize=6.3, loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=2); c.grid(axis="x", color=GRID, lw=0.6)
    _title(c, title)


def p_perfect(d, title="d  Perfect-model test, 40-60° S", era5_only=False):
    get = _L(); G23 = "outputs/g23/perfect_model.json"
    E = sorted(v["40-60S"]["E"] for v in get(G23, ["per_model_primary_six"]).values())
    d.plot(E, np.zeros(len(E)) + np.random.default_rng(0).uniform(-0.15, 0.15, len(E)), "o", ms=5, mfc=SONDE, mec=SURF, mew=0.8, alpha=0.9)
    eo = get(G23, ["primary", "40-60S", "E_obs"]); z = get(G23, ["primary", "40-60S", "z"])
    if era5_only:   # post hoc (2026-11-28): ERA5-EIS members only, as ledger rows V1/G23
        ob = get(G23, ["primary", "40-60S", "observed"])
        eo = ob["O"] - (ob["R_members"]["era5|era5"] + ob["R_members"]["era5|merra2"]) / 2
        z = (eo - get(G23, ["primary", "40-60S", "mean_E"])) / get(G23, ["primary", "40-60S", "SD_E"])
    d.axvline(eo, color=INK, lw=2); d.text(eo - 0.03, 0.32, f"observed\nz = {z:.2f}", ha="right", fontsize=7, color=INK)
    d.text(np.mean(E), -0.36, "20 CMIP6 models (method error)", ha="center", fontsize=6.5, color=MUTED)
    d.set_yticks([]); d.set_ylim(-0.5, 0.5); d.set_xlabel("CCF residual at 40-60° S (W m$^{-2}$ dec$^{-1}$)"); d.grid(axis="x", color=GRID, lw=0.6)
    _title(d, title)


def rfig1():
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6), gridspec_kw={"wspace": 0.55, "hspace": 0.55}); a, b, c, d = ax.ravel()
    p_records(a); p_unforced(b); p_bands(c); p_perfect(d)
    save(fig, "fig1_radiosonde_ccf")


def rfig2(name="fig2_artefacts"):
    get = _L(); fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4), gridspec_kw={"wspace": 0.5, "hspace": 0.6}); a, b, c, d = ax.ravel()
    J = "outputs/g1j/misr_scene.json"
    for k, per in enumerate(("2003-2019", "2003-2022")):
        v = get(J, ["periods", per, "units_corrected", "binning_share_r", "pct_per_decade"]); lo, hi = get(J, ["periods", per, "units_corrected", "binning_share_r", "ci95"])
        _hrow(a, k, v, lo, hi, SONDE, label=f"{v:.2f}"); a.text(-0.08, k, per + (" (Terra drift)" if k else ""), ha="right", va="center", fontsize=7, color=INK)
    a.axvline(1, color=MUTED, lw=0.8, ls=":"); a.text(1.0, 1.45, "all of it", fontsize=6.5, color=MUTED, ha="center")
    a.set_yticks([]); a.set_ylim(-0.6, 1.7); a.set_xlim(0, 1.45); a.set_xlabel("share of CERES fixed-τ low-cloud dimming\nexplained by MODIS τ creep (vs MISR)")
    a.grid(axis="x", color=GRID, lw=0.6); _title(a, "a  Retrieval creep in a cloud-type budget")
    D = "outputs/g22/displacement.json"; cases = [("S1", "dimming\nin place"), ("S1n", "dimming\n+ noise"), ("S2", "pure\ndisplacement")]
    for k, (key, lab) in enumerate(cases):
        for j, (z_, col) in enumerate((("N", NHC), ("S", SONDE))):
            v = get(D, ["B", "zones", z_, key, "F"]); b.bar(k + (j - 0.5) * 0.34, v, width=0.32, color=col)
            b.text(k + (j - 0.5) * 0.34, v + 0.05, f"{z_} {v:.2f}", ha="center", fontsize=6, color=INK)
    b.set_xticks(range(3), [c_[1] for c_ in cases], fontsize=6.5); b.set_ylabel("area term / zone trend (F)")
    b.grid(axis="y", color=GRID, lw=0.6); _title(b, "b  Regime-area term for synthetic causes")
    G59, G68 = "outputs/g59/result.json", "outputs/g68/posthoc_full_lowcloud.json"; P = ["part_A", "primary_no_normalisation", "40-60S", "trends"]
    rows = [("Zelinka target\n(unobscured low)", get(G59, P + ["R_low_unobsc", "slope"]), get(G59, P + ["R_low_unobsc", "ci95"]), False),
            ("full unobscured\nlow cloud (post-hoc)", get(G68, ["Tstar", "trend"]), get(G68, ["Tstar", "ci95"]), True),
            ("CERES all-cloud", get(G59, P + ["C", "slope"]), get(G59, P + ["C", "ci95"]), False),
            ("CERES all-cloud,\ninsolation-normalised", get(G59, ["part_A", "insolation_normalised", "40-60S", "trends", "C", "slope"]),
             get(G59, ["part_A", "insolation_normalised", "40-60S", "trends", "C", "ci95"]), False)]
    for k, (lab, v, h, ph) in enumerate(rows):
        _hrow(c, k, v, v - h, v + h, INK, hollow=ph); c.text(-1.12, k, lab, ha="right", va="center", fontsize=6.5, color=INK)
    c.axvline(0, color=MUTED, lw=0.8); c.set_yticks([]); c.set_xlim(-1.1, 1.1); c.set_xlabel("40-60° S trend (W m$^{-2}$ dec$^{-1}$)")
    c.grid(axis="x", color=GRID, lw=0.6); _title(c, "c  Climatological low-cloud target vs CERES")
    G69 = "outputs/g69/result.json"; belts = get(G69, ["descriptive_single_belt_p_A_5000"])
    names = list(belts); vals = [belts[n] for n in names]; mid = [np.mean([float(x) for x in n.split("..")]) for n in names]
    d.plot(vals, mid, "o-", color=SONDE, ms=4, lw=1.2, label="single belt, break month chosen")
    pB, pC = get(G69, ["p", "p_B"]), get(G69, ["p", "p_C"])
    d.axvline(0.05, color=MUTED, lw=0.8, ls=":"); d.text(0.06, -45, "p = 0.05", fontsize=6.5, color=MUTED)
    d.text(0.97, 45, f"belt also chosen: p_B {pB:.3f}\nCMIP6 control: p_C {pC:.3f}", ha="right", va="center", fontsize=6.5, color=INK, bbox=dict(fc=SURF, ec="none"))
    d.set_xlim(0, 1); d.set_xlabel("p of the largest break (trend allowed)"); d.set_ylabel("belt centre (latitude)")
    d.grid(color=GRID, lw=0.6); _title(d, "d  Selection-aware break test")
    save(fig, name)


def p_aerosol(a, title="a  Aerosol-forcing gap and N$_d$ continuity"):
    get = _L(); SW, P1 = "outputs/stage0/swap_merra2.json", "outputs/p1g/nd_continuity_g47.json"
    import math
    o1 = get(SW, ["pooled_k", "log_ratio_due_to_change"]) / get(SW, ["pooled_k", "log_ratio_total"])
    o2 = math.log(get(SW, ["pooled_k", "T_B"]) / get(SW, ["pooled_k", "sB_with_dXA"])) / get(SW, ["pooled_k", "log_ratio_total"])
    a.bar([0, 1], [o1, o2], width=0.55, color=SONDE)
    for k, v in enumerate((o1, o2)):
        a.text(k, v + 0.02, f"{v:.2f}", ha="center", fontsize=7, color=INK)
    a.set_xticks([0, 1], ["swap\norder 1", "swap\norder 2"], fontsize=7); a.set_ylim(0, 1); a.set_ylabel("share of the 8x camp gap due to\nthe size of the aerosol change")
    for k, (src, lab) in enumerate((("cldprop_aqua", "Aqua MODIS"), ("cldprop_snpp", "SNPP VIIRS"))):
        v = get(P1, [f"{src}_standard", "pct_per_decade"]); h = get(P1, [f"{src}_standard", "ci95_halfwidth"])
        a.text(2.0, 0.85 - 0.12 * k, f"{lab} N$_d$ {v:+.1f} ± {h:.1f} % dec$^{{-1}}$", fontsize=6.3, color=INK, transform=a.transData)
    dd = get(P1, ["diff_cldprop_aqua-cldprop_snpp_standard", "pct_per_decade"]); dh = get(P1, ["diff_cldprop_aqua-cldprop_snpp_standard", "ci95_halfwidth"])
    a.text(2.0, 0.61, f"difference {dd:+.2f} ± {dh:.2f}", fontsize=6.3, color=INK); a.set_xlim(-0.5, 4.3); a.grid(axis="y", color=GRID, lw=0.6)
    _title(a, title)


def p_regimes(b, title="b  Droplet number vs sulfate by regime"):
    get = _L(); R, RG = "outputs/g87/result.json", "outputs/g87/regimes.json"; regs = ["remote", "intermediate", "outflow"]
    for k, r in enumerate(regs):
        v = get(R, ["trends", "primary", r, "lnNd", "slope"]); h = get(R, ["trends", "primary", r, "lnNd", "ci95"])
        _hrow(b, k + 0.15, v, v - h, v + h, INK)
        for j, (src, col, lab) in enumerate((("cams", SONDE, "CAMS"), ("merra2", NHC, "MERRA-2"))):
            vv = get(RG, ["cams", "saod_trend_pct", f"{r}_{src}", "slope"]); hh = get(RG, ["cams", "saod_trend_pct", f"{r}_{src}", "ci95"])
            _hrow(b, k - 0.15 - 0.15 * j, vv, vv - hh, vv + hh, col, label=lab if k == 0 else None)
        b.text(-27, k, r, ha="right", va="center", fontsize=7, color=INK)
    b.axvline(0, color=MUTED, lw=0.8); b.set_yticks([]); b.set_xlim(-26, 16); b.set_xlabel("trend (% dec$^{-1}$): N$_d$ (black), sulfate AOD (colour)")
    b.grid(axis="x", color=GRID, lw=0.6); _title(b, title)


def p_models(c, title="c  Models do not darken 40-60° S"):
    get = _L(); G20, G81 = "outputs/g20/cmip6_bands_esgf.json", "outputs/g81/result.json"
    for k, bn in enumerate(("40-60S", "40-60N")):
        pm = list(get(G20, ["scenarios", "ssp245", "bands", bn, "C", "per_model"]).values())
        c.plot(np.zeros(len(pm)) + k + np.random.default_rng(k).uniform(-0.18, 0.18, len(pm)), pm, "o", ms=3, mfc=ENV, mec=MUTED, mew=0.5)
        o = get(G20, ["observed", "raw", bn, "C", "slope"]); oh = get(G20, ["observed", "raw", bn, "C", "ci95"])
        c.errorbar(k + 0.32, o, yerr=oh, fmt="o", color=INK, ms=5, capsize=0, lw=1.6)
        c.plot([k - 0.25, k + 0.25], [get(G20, ["scenarios", "ssp245", "bands", bn, "C", "MMM"])] * 2, color=SONDE, lw=2)
    fam = ["AM4", "CESM2", "HadGEM3", "NorESM2"]
    for j, f in enumerate(fam):
        v = get(G81, ["arms", f"{f}|varying", "S", "mean"]); h = get(G81, ["arms", f"{f}|varying", "S", "ci95"])
        c.errorbar(2.0 + 0.18 * j, v, yerr=h, fmt="s", color=NHC, ms=4, lw=1.2); c.text(2.0 + 0.18 * j, v - h - 0.12, f, rotation=90, fontsize=5.5, color=MUTED, ha="center", va="top")
    eo = get(G81, ["observed", "S", "trend"]); eh = get(G81, ["observed", "S", "ci95"])
    c.errorbar(2.85, eo, yerr=eh, fmt="o", color=INK, ms=5, lw=1.6)
    c.set_xticks([0, 1, 2.4], ["40-60° S\ncoupled,\n2003-24", "40-60° N\ncoupled,\n2003-24", "40-60° S\nobserved SST,\n2003-19"], fontsize=6.3)
    c.axhline(0, color=MUTED, lw=0.8); c.set_ylabel("SW CRE trend (W m$^{-2}$ dec$^{-1}$)"); c.grid(axis="y", color=GRID, lw=0.6)
    c.text(0.02, 0.97, "grey: 47 CMIP6 models; violet: mean;\naqua: AMIP families; black: CERES", transform=c.transAxes, fontsize=6, color=MUTED, va="top")
    _title(c, title)


def p_cover(d, title="d  No loss of cloud cover at 40-60° S"):
    get = _L(); G44, G49 = "outputs/g44/cover_imager_vs_lidar.json", "outputs/g49/avhrr_cover.json"; S_ = ["regions", "40-60S", "steps"]
    rows = [("CALIOP lidar, cover", get(G44, S_ + ["proxy_pooled", "rel_pct"]), get(G44, S_ + ["proxy_pooled", "rel_ci95"])),
            ("CALIOP lidar, opaque", get(G44, S_ + ["Fop_pooled", "rel_pct"]), get(G44, S_ + ["Fop_pooled", "rel_ci95"])),
            ("Aqua MODIS", get(G44, S_ + ["aqua_day", "rel_pct"]), get(G44, S_ + ["aqua_day", "rel_ci95"])),
            ("CERES (EBAF) cloud area", get(G44, S_ + ["ebaf_cldarea", "rel_pct"]), get(G44, S_ + ["ebaf_cldarea", "rel_ci95"])),
            ("AVHRR CLARA-A3*", get(G49, ["bands", "40-60S", "steps", "primary_cfc_2017_2020", "rel_pct"]), get(G49, ["bands", "40-60S", "steps", "primary_cfc_2017_2020", "rel_ci95"]))]
    for k, (lab, v, h) in enumerate(rows):
        _hrow(d, -k, v, v - h, v + h, INK); d.text(-1.65, -k, lab, ha="right", va="center", fontsize=6.5, color=INK)
    d.axvline(0, color=MUTED, lw=0.8); d.set_yticks([]); d.set_xlim(-1.6, 3.5); d.set_xlabel("change of cloud cover, 2017-22 vs 2007-14 (%)")
    d.text(3.4, -3.55, "*2017-20", ha="right", fontsize=6, color=MUTED); d.grid(axis="x", color=GRID, lw=0.6)
    _title(d, title)


def rfig3():
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.8), gridspec_kw={"wspace": 0.55, "hspace": 0.6}); a, b, c, d = ax.ravel()
    p_aerosol(a); p_regimes(b); p_models(c); p_cover(d)
    save(fig, "fig3_degeneracy")


def p_routes(a, title="a  Calibration routes", req=False):
    get = _L(); G85 = "outputs/g85/result.json"
    need = get(G85, ["south", "observed_trend"]) / abs(get(G85, ["south", "Cbar_raw"])) * 100
    rows = [("MISR high-SZA\n(G76b)", get("outputs/g76/result_g76b.json", ["bands", "S", "Delta"]), get("outputs/g76/result_g76b.json", ["bands", "S", "Delta_ci95"]), False),
            ("Antarctic plateau\n(G43; no verdict)", get("outputs/g43/invariant_targets.json", ["plateau", "main", "per_decade"]), get("outputs/g43/invariant_targets.json", ["plateau", "main", "ci95_per_decade"]), True),
            ("deserts, clear sky\n(G43)", get("outputs/g43/invariant_targets.json", ["deserts", "main", "per_decade"]), get("outputs/g43/invariant_targets.json", ["deserts", "main", "ci95_per_decade"]), False),
            ("Greenland interior\n(G43)", get("outputs/g43/invariant_targets.json", ["greenland", "main", "per_decade"]), get("outputs/g43/invariant_targets.json", ["greenland", "main", "ci95_per_decade"]), False),
            ("ScaRaB, Terra + Aqua,\nsun-angle matched (post hoc)", get("outputs/g50p/scene.json", ["item5_albedo_ratio", "combined", "T"]),
             [get("outputs/g50p/scene.json", ["item5_albedo_ratio", "combined", "lo"]), get("outputs/g50p/scene.json", ["item5_albedo_ratio", "combined", "hi"])], True),
            ("ScaRaB, Aqua,\nsun-angle matched (post hoc)", get("outputs/g50p/scene.json", ["item5_albedo_ratio", "aqua", "T"]),
             [get("outputs/g50p/scene.json", ["item5_albedo_ratio", "aqua", "lo"]), get("outputs/g50p/scene.json", ["item5_albedo_ratio", "aqua", "hi"])], True)]
    for k, (lab, v, h, ph) in enumerate(rows):
        lo, hi = (v - h, v + h) if not isinstance(h, list) else h
        _hrow(a, -k, v, lo, hi, INK, hollow=ph); a.text(-1.55, -k, lab, ha="right", va="center", fontsize=6.3, color=INK)
    gm = get(G85, ["primary", "g_max_ocean_pct"]); gg = get(G85, ["primary", "g_max_global_pct"]) if "g_max_global_pct" in get(G85, ["primary"]) else get(G85, ["windows", "2005-07_2022-12", "bounds", "IAP_k1.0_ceresx1.0", "g_max_global_pct"])
    a.plot([-gm, 0], [-6, -6], color=SONDE, lw=4, solid_capstyle="butt"); a.plot([-gg, 0], [-6.45, -6.45], color=SONDE, lw=2, solid_capstyle="butt")
    a.text(-1.55, -6.2, "ocean heat uptake\nallows (G85): ocean-only,\nglobal (thin)", ha="right", va="center", fontsize=6.3, color=INK)
    a.axvline(-need, color=INK, lw=1, ls="--"); a.text(-need - 0.04 if req else -need + 0.05, 0.95 if req else 0.75, f"needed to carry the\nsouthern darkening (−{need:.2f})", fontsize=6, color=INK, ha="right" if req else "left", va="center")
    a.axvline(0, color=MUTED, lw=0.8); a.set_yticks([]); a.set_ylim(-6.9, 1.4); a.set_xlim(-1.5, 1.25)
    if req:   # stability requirements: cloud attribution (G92) and the Myhre SW exclusion (G97); main-text version drops G-codes
        r92 = _req92(); r97 = get("outputs/g97/result.json", ["g_band_exact_pct_per_dec"])
        a.axvspan(-r92, r92, color=ENV, zorder=0, lw=0); a.axvspan(-r97, r97, color="#c9c7bf", zorder=0, lw=0)
        a.text(0.30, -1.0, f"required stability:\n±{r92:.2f} cloud attribution\n±{r97:.2f} low-ECS SW exclusion\n(shaded bands)",
               fontsize=5.8, color=MUTED, va="center")
        for t in a.texts:
            t.set_text(re.sub(r"\s*\(G\d+[a-z]?\)", "", t.get_text()).replace("(G43; no verdict)", "(no verdict)")
                       .replace("ocean (G50)", "ocean").replace("allows (G85)", "allows"))
    a.set_xlabel("CERES SW drift bound (% dec$^{-1}$)"); a.grid(axis="x", color=GRID, lw=0.6); _title(a, title)


def p_designs(b, title="b  Power-gated designs"):
    get = _L()
    des = [("OMI cloud\nfraction", get("outputs/g67/power.json", ["median_halfwidth_pct"]) / get("outputs/g67/power.json", ["limit"])),
           ("OMI, paired\nwith CERES", get("outputs/g67/power_b.json", ["median_halfwidth_pct"]) / get("outputs/g67/power_b.json", ["limit"])),
           ("MODIS drizzle\nindex", get("outputs/g77/result_g77b.json", ["power", "projected"]) / get("outputs/g77/result_g77b.json", ["power", "gate"])),
           ("MODIS ice τ\n(S − N)", get("outputs/g79/result.json", ["power", "projected"]) / get("outputs/g79/result.json", ["power", "gate"])),
           ("MODIS ice τ\n(S − T)", get("outputs/g79/result_g79b.json", ["power", "projected"]) / get("outputs/g79/result_g79b.json", ["power", "gate"])),
           ("BSRN ground\nstations", get("outputs/g86/result.json", ["power", "projected_halfwidth_pct", "all"]) / get("outputs/g86/result.json", ["power", "gate"]))]
    for k, (lab, r) in enumerate(des):
        b.barh(-k, r, height=0.55, color=SOUND); b.text(r + 0.05, -k, f"{r:.1f}×", va="center", fontsize=6.5, color=INK)
        b.text(-0.08, -k, lab, ha="right", va="center", fontsize=6.3, color=INK)
    b.axvline(1, color=INK, lw=1); b.text(1.05, -5.55, "required", fontsize=6.3, color=INK)
    b.set_yticks([]); b.set_xlim(0, 6.2); b.set_xlabel("achieved / required precision"); b.grid(axis="x", color=GRID, lw=0.6)
    _title(b, title)


def p_lambda(c, title="c  Apparent feedback, 2003-2022"):
    get = _L(); G2 = "outputs/g2/split.json"; L = ["part_B_g47_floored", "2003-2022", "lambda"]
    for k, (key, lab, col) in enumerate((("ceres", "CERES", SONDE), ("iap_0_2000m", "IAP ocean heat", NHC))):
        m = get(G2, L + [key, "median"]); c.plot([get(G2, L + [key, "p025"]), get(G2, L + [key, "p975"])], [-k, -k], color=col, lw=1.4)
        c.plot([get(G2, L + [key, "p05"]), get(G2, L + [key, "p95"])], [-k, -k], color=col, lw=4, solid_capstyle="butt")
        c.plot(m, -k, "o", ms=6, mfc=SURF, mec=col, mew=1.6); c.text(-1.05, -k, lab, ha="right", va="center", fontsize=6.5, color=INK)
        c.text(get(G2, L + [key, "p975"]) + 0.08, -k, f"{m:.2f}", va="center", fontsize=6.5, color=INK)
    c.axvline(0, color=MUTED, lw=0.8); c.set_yticks([]); c.set_ylim(-1.6, 0.6); c.set_xlim(-1.0, 3.4)
    c.set_xlabel("trend-inferred λ (W m$^{-2}$ K$^{-1}$)\nthick 90 %, thin 95 %"); c.grid(axis="x", color=GRID, lw=0.6)
    _title(c, title)


def rfig4():
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.95, "width_ratios": [1.25, 1, 1]}); a, b, c = ax
    p_routes(a); p_designs(b); p_lambda(c)
    save(fig, "fig4_limits")


def _req92():
    get = _L(); return 0.1 / (get("outputs/g92/result.json", ["Cbar_all_EBAF"]) * get("outputs/g92/result.json", ["frac60"]) / 100)


# ================================================================================================ v1.0 manuscript (2026-11-28)
# Two pillars: temperature records (Fig. 1, 2) and radiometric stability (Fig. 3, 4). Values through tools/claim_ledger.get or the
# committed JSONs; hollow markers = post hoc. Run: .venv/bin/python scripts/figures/fig_paper.py --v1 -> outputs/figures/v1_fig{1..4}_*.*,
# v1_ed_fig6_designs.*, v1_supp_fig{1,2}_*.* (Supplementary Figs 1, 2; Extended Data Figs 1-5 are --extended).
REA = {"era5": (SONDE, "s"), "merra2": (NHC, "D"), "jra3q": (MUTED, "^")}


def _rm12(y):
    y = np.array([np.nan if v is None else v for v in y], float)
    k = np.ones(12); ok = np.isfinite(y).astype(float)
    num = np.convolve(np.nan_to_num(y), k, mode="same"); den = np.convolve(ok, k, mode="same")
    out = num / np.where(den > 0, den, np.nan); out[den < 9] = np.nan
    return out


def _deseason(y, months):
    y = np.array([np.nan if v is None else v for v in y], float); mo = np.array([int(m[5:7]) for m in months])
    for m in range(1, 13):
        sel = mo == m; y[sel] = y[sel] - np.nanmean(y[sel])
    return y


def p_step_profile(a, title):
    get = _L(); G = "outputs/g99/result.json"; levs = [850, 700, 500, 300, 200, 100, 50]
    m2e = [get(G, ["a_product_minus_era5", "merra2", str(l), "all", "step_K"]) for l in levs]
    for s_, (col, mk) in REA.items():
        v = [get(G, ["b_product_minus_sonde", str(l), s_, "step_K"]) for l in levs]
        a.plot(v, levs, marker=mk, ls="-", lw=1.0, ms=3.5, color=col, mfc=SURF, mew=1.1, label=f"{NAME[s_]} − raw sonde")
    a.plot(m2e, levs, "o-", color=INK, lw=2.0, ms=4, label="MERRA-2 − ERA5, no sondes")
    R = _j("outputs/g102/result.json")["levels"]          # G102: reanalysis − GNSS radio occultation (300/200/100 hPa)
    for s_, (col, mk) in REA.items():
        a.plot([R[L][s_]["all"]["step_K"] for L in ("300", "200", "100")], [300, 200, 100], marker="*", ms=8, ls="none", color=col,
               mec=INK, mew=0.4)
    a.plot([], [], marker="*", ls="none", ms=8, color=SURF, mec=INK, mew=0.6, label="reanalysis − radio occultation\n(colour as the reanalysis)")
    a.axvline(0, color=MUTED, lw=0.8); a.set_yscale("log"); a.set_ylim(900, 45); a.set_yticks(levs, [str(l) for l in levs])
    a.minorticks_off(); a.set_xlim(-0.2, 0.3); a.grid(color=GRID, lw=0.5)
    a.set_xlabel("step at Nov 2017 (K)"); a.set_ylabel("pressure (hPa)")
    a.legend(frameon=False, fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2); _title(a, title)


def p_sonde_side(a, title):
    J98, P98, C98 = _j("outputs/g98/result.json"), _j("outputs/g98/posthoc.json"), _j("outputs/g98/arm_c_posthoc.json")
    mde = P98["mde_80pct_power_K"]
    rows = [("day − night soundings\n(same station-months)", P98["sonde_only_day_minus_night_common_mask"], True),
            ("cold − warm stations", J98["B_temperature_class"]["era5"]["cold_minus_warm"], False),
            ("hardware changed −\nunchanged stations", C98["era5"]["changed_minus_unchanged"], True)]
    a.axvspan(-mde, mde, color=ENV, lw=0, zorder=0)
    for k, (lab, r, ph) in enumerate(rows):
        a.plot(r["step_K"], -k, "o", ms=6, mfc=SURF if ph else INK, mec=INK, mew=1.4)
        a.text(r["step_K"] + 0.012, -k - 0.28, f"p {r['p_surrogate']:.2f}", fontsize=6, color=MUTED)
        a.text(-0.105, -k, lab, ha="right", va="center", fontsize=6.3, color=INK)
    for s_, (col, mk) in REA.items():
        v = _j("outputs/g99/result.json")["b_product_minus_sonde"]["700"][s_]["step_K"]
        a.plot(v, -3.0, marker=mk, ms=6, color=col, mfc=col, ls="none")
        a.text(v, -3.35 - (0.3 if s_ == "jra3q" else 0), NAME[s_], fontsize=5.8, color=MUTED, ha="center", va="top")
    a.text(-0.105, -3.0, "reanalysis − raw sonde\nstep, 700 hPa", ha="right", va="center", fontsize=6.3, color=INK)
    a.text(mde + 0.005, 0.6, f"shaded: 80 % detectable, ±{mde:.3f} K", fontsize=5.8, color=MUTED, va="center")
    a.axvline(0, color=MUTED, lw=0.8); a.set_yticks([]); a.set_ylim(-4.1, 0.9); a.set_xlim(-0.1, 0.24)
    a.grid(axis="x", color=GRID, lw=0.6); a.set_xlabel("step contrast at Nov 2017, 700 hPa (K)"); _title(a, title)


def p_step_series(a, title):
    S = _j("outputs/g96/series_a.json"); t = np.array([int(m[:4]) + (int(m[5:7]) - 0.5) / 12 for m in S["months"]])
    a.plot(t, _rm12(S["merra2_minus_era5_ocean"]), color=INK, lw=1.8, label="MERRA-2 − ERA5, open ocean (no sondes)")
    for s_ in ("merra2", "era5"):
        a.plot(t, _rm12(S[s_]["hom"]), color=REA[s_][0], lw=1.2, label=f"{NAME[s_]} − homogenised sondes")
    a.axvline(2017 + 10.5 / 12, color=MUTED, lw=0.8, ls=":"); a.axhline(0, color=GRID, lw=0.8)
    a.text(2017.95, 0.16, "Nov 2017", fontsize=6, color=MUTED)
    fr = _j("outputs/g96/posthoc_temporal_ci.json")["products"]["merra2"]["hom"]["full"]["slope"]
    a.text(2009.0, 0.125, f"MERRA-2 − sondes, full record:\n{fr:+.3f} K dec$^{{-1}}$ (drift and step cancel)", fontsize=5.8, color=INK,
           bbox=dict(fc=SURF, ec="none", alpha=0.9, pad=1.2))
    a.set_xlim(2003.5, 2024.5); a.set_ylabel("700 hPa difference (K)\n12-month mean"); a.set_xlabel("year")
    a.legend(frameon=False, fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1); a.grid(color=GRID, lw=0.5); _title(a, title)


def vfig1():
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.4), gridspec_kw={"wspace": 0.6, "hspace": 0.85}); a, b, c, d = ax.ravel()
    p_records(a, "a  Five records against 457 radiosonde stations", cmap={**CLASS, **{k: v[0] for k, v in REA.items()}}); p_step_series(b, "b  A drift, then a step, with no sondes involved")
    p_step_profile(c, "c  Vertical structure of the late-2017 step"); p_sonde_side(d, "d  No sonde-side signature")
    save(fig, "v1_fig1_temperature_records")


def p_drift(d, title):
    """Unexplained share of the low-cloud target, ERA5 members, against the CERES drift ocean heat uptake allows (G92 registered columns)."""
    get = _L(); G88, G96R, G92 = "outputs/g88/result.json", "outputs/g96/result.json", "outputs/g92/result.json"
    T = get(G88, ["target"]); tot = get(G96R, ["B1_lowcloud_by_source", "era5", "total", "mean"]); tmax = get(G96R, ["B1_lowcloud_by_source", "era5", "total", "max"])
    g = get(G92, ["g"]); art = {k: get(G92, ["low_cloud", k, "drift_artefact"]) for k in ("primary_IAP", "largest_variant")}
    rows = [("no drift", 0.0, (T - tot - 0.05) / T), (f"drift {g['primary_IAP']:.2f} %\n(IAP bound)", g["primary_IAP"], (T - tot - 0.05 - art["primary_IAP"]) / T),
            (f"drift {g['largest_variant']:.2f} %\n(largest variant)", g["largest_variant"], (T - tot - 0.05 - art["largest_variant"]) / T),
            (f"drift {g['largest_variant']:.2f} %, member\nreconstructing most", g["largest_variant"], (T - tmax - 0.05 - art["largest_variant"]) / T)]
    for k, (lab, _, v) in enumerate(rows):
        d.barh(k, 100 * v, color=SONDE if k == 0 else MUTED, height=0.6); d.text(100 * v + 1.5, k, f"{100 * v:.0f} %", va="center", fontsize=6.5, color=INK)
        d.text(-2, k, lab, ha="right", va="center", fontsize=6.0, color=INK)
    d.set_yticks([]); d.invert_yaxis(); d.set_xlim(0, 80); d.grid(axis="x", color=GRID, lw=0.6)
    d.set_xlabel("low-cloud darkening unexplained (%; ERA5)"); _title(d, title)


def vfig2():
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6), gridspec_kw={"wspace": 0.55, "hspace": 0.55}); a, b, c, d = ax.ravel()
    p_unforced(a, "a  Natural-variability term by temperature record")
    p_bands(b, "b  Where the reconstruction fails", G13="outputs/g13/posthoc_era5_bands.json", key="era5_eis", lab="CCF reconstruction (ERA5 stability)")
    p_perfect(c, "c  Perfect-model test, 40-60° S (ERA5 stability)", era5_only=True); p_drift(d, "d  Unexplained share if CERES drifts")
    save(fig, "v1_fig2_attribution")


def p_myhre(a, title):
    g = _j("outputs/g97/result.json"); cv = [x for x in g["curve"] if x["g"] <= 0.6]
    a.plot([x["g"] for x in cv], [x["ecs_thr"] for x in cv], color=INK, lw=2)
    a.axhline(2.5, color=MUTED, lw=0.8, ls="--"); a.text(0.59, 2.55, "ECS 2.5 K", ha="right", fontsize=6, color=MUTED)
    gb, gm, oh = g["g_band_exact_pct_per_dec"], g["g_grid_results_pct_per_dec"]["g_member"], g["g85_reference"]["global_IAP_2005_2022_bound"]
    a.axvspan(0, oh, color=ENV, lw=0, zorder=0)
    a.text(oh - 0.01, 0.08, f"allowed by ocean\nheat uptake (up to {oh:.2f})", ha="right", fontsize=6, color=MUTED)
    for v, lab, yy in ((gb, f"band exclusion\nlost at {gb:.3f}", 3.15), (gm, f"lowest-ECS member\nreaches CERES at {gm:.2f}", 2.22)):
        a.axvline(v, color=SONDE, lw=1); a.text(v + 0.012, yy, lab, fontsize=6, color=INK, va="center")
    a.text(0.30, 2.95, f"longwave: {g['low_members_inside_lw']} of {g['n_members_ecs_lt_2p5']} ECS < 2.5 K\nmembers inside the CERES interval",
           fontsize=6, color=INK, va="center")
    cpl = _j("outputs/g97/posthoc_lw_coupling.json")["sensitivity_lw_coupling"]["curve"]          # post hoc: SW-channel-only drift
    g1 = next(c["g"] for c in cpl if c["lw_low_inside"] > 0); n10 = next(c["lw_low_inside"] for c in cpl if abs(c["g"] - 0.10) < 1e-9)
    a.axvline(g1, color=NHC, lw=1, ls=":")
    a.text(0.012, 0.98, f"SW-channel-only drift (post hoc),\ninvisible to ocean heat: LW admits\na member from {g1:.2f} (dotted),\n{n10} of 10 members at 0.10", fontsize=5.6, color=INK, va="center",
           bbox=dict(fc=SURF, ec="none", alpha=0.92, pad=1.5))
    a.set_xlim(0, 0.6); a.set_ylim(0, 3.4); a.set_xlabel("assumed CERES SW gain drift (% dec$^{-1}$)")
    a.set_ylabel("lowest ECS the SW trend\nstill excludes (K)"); a.grid(color=GRID, lw=0.5); _title(a, title)


def p_lw_series(a, title):
    P = _j("outputs/g101e/posthoc_contrast.json")["series"]; m = P["months"]
    t = np.array([int(x[:4]) + (int(x[5:7]) - 0.5) / 12 for x in m])
    for sat, col in (("aqua", SONDE), ("terra", NHC)):
        for r, ls, lab in (("ocean_extrop", "-", "extratropical ocean"), ("ocean_trop", ":", "tropical ocean (tuning domain)")):
            y = _deseason(P[f"R_{sat}_{r}"], m)
            a.plot(t, _rm12(y), color=col, lw=1.6 if r == "ocean_extrop" else 1.1, ls=ls, label=f"{sat.capitalize()}, {lab}")
    for d in ("2015-01", "2016-03", "2018-02"):          # CERES production-configuration changes (both instruments; G103)
        a.axvline(int(d[:4]) + (int(d[5:]) - 1) / 12, color=MUTED, lw=0.7, ls=(0, (2, 2)))
    a.text(2015.05, a.get_ylim()[1] * 0.97, "production-configuration changes", fontsize=5.6, color=MUTED, va="top")
    a.text(2008.3, a.get_ylim()[0] * 0.80, "extratropical ocean: Aqua departs in 2003-2014, Terra after 2014", fontsize=5.8, color=INK)
    a.axhline(0, color=GRID, lw=0.8); a.set_xlim(2003, 2022); a.set_xticks(range(2004, 2023, 2)); a.grid(color=GRID, lw=0.5)
    a.set_ylabel("daytime LW not explained by\nthe window channel (W m$^{-2}$)"); a.set_xlabel("year")
    a.legend(frameon=False, fontsize=5.6, loc="upper left", ncol=1); _title(a, title)


def p_ebaf(a, title):
    R, M = _j("outputs/g101e/result.json"), _j("outputs/g104/posthoc_fixed_cells.json")["regions"]
    rows = [("tropical ocean", "ocean_trop"), ("extratropical ocean", "ocean_extrop"), ("land", "land_60"), ("60° S-60° N", "all_60")]
    # G105 (registered): AIRS on Aqua confirms the artefact over extratropical ocean, not over land, so land and 60S-60N are muted
    g105 = {"ocean_extrop": "confirmed by AIRS (G105)", "land_60": "not confirmed by AIRS (G105)", "all_60": "upper case (land included)"}
    for k, (lab, r) in enumerate(rows):
        o = R["partB"][r]["W2_w0.5"]; m = M[r]["W2"]["D"]; col = MUTED if r in ("land_60", "all_60") else INK
        _hrow(a, -k, o["D"]["trend"], *o["D"]["ci95"], col)                             # registered: fixed-region EBAF vs daily-cell CERES
        _hrow(a, -k - 0.32, m["trend"], *m["ci95"], col, hollow=True)                    # post hoc: fixed cells, cell-month means
        a.plot(o["P"], -k - 0.16, marker="|", ms=16, mew=2, color=SONDE if col == INK else MUTED)
        a.text(-0.36, -k - 0.16, lab, ha="right", va="center", fontsize=6.3, color=col)
        if r in g105:
            a.text(0.395, -k + 0.22, g105[r], ha="right", va="center", fontsize=5.2, color=col, style="italic")
    a.plot([], [], marker="|", ls="none", ms=9, mew=2, color=SONDE, label="predicted from the artefact")
    a.plot([], [], "o", ls="none", ms=5, color=INK, label="registered (cells differ)")
    a.plot([], [], "o", ls="none", ms=5, mfc=SURF, mec=MUTED, label="fixed cells (post hoc)")
    a.axvline(0, color=MUTED, lw=0.8); a.axvline(0.040, color=MUTED, lw=0.8, ls=":"); a.set_yticks([]); a.set_ylim(-3.7, 0.5); a.set_xlim(-0.35, 0.40)
    a.legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2); a.grid(axis="x", color=GRID, lw=0.6)
    a.set_xlabel("OLR trend excess, 2003-2019 (W m$^{-2}$ dec$^{-1}$)"); _title(a, title)


def vfig3():
    fig = plt.figure(figsize=(7.2, 6.0)); gs = fig.add_gridspec(2, 2, wspace=0.6, hspace=0.75)
    a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[0, 1]); c = fig.add_subplot(gs[1, :])
    p_myhre(a, "a  Shortwave half of the low-ECS exclusion"); p_ebaf(b, "b  The artefact in EBAF")
    p_lw_series(c, "c  Daytime longwave artefact in both CERES instruments")
    save(fig, "v1_fig3_radiometry")


def vfig4():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.9, "width_ratios": [1.5, 1]}); a, b = ax
    p_routes(a, "a  Independent calibration routes and requirements", req=True); p_lambda(b, "b  Apparent feedback, 2003-2022")
    save(fig, "v1_fig4_limits")


def ved_figs():
    rfig2("v1_supp_fig1_methods")
    fig = plt.figure(figsize=(7.2, 6.0)); gs = fig.add_gridspec(2, 2, wspace=0.55, hspace=0.6)
    a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[0, 1]); c = fig.add_subplot(gs[1, :])
    p_aerosol(a); p_regimes(b); p_models(c, "c  Models and the 40-60° S darkening")
    save(fig, "v1_supp_fig2_aerosol_models")
    fig, b = plt.subplots(1, 1, figsize=(3.4, 2.8)); p_designs(b, "Power-gated designs")
    for t in b.texts:   # second attempts labelled as such (registered after a first design failed)
        t.set_text({"OMI, paired\nwith CERES": "OMI, paired with\nCERES (2nd attempt)", "MODIS drizzle\nindex": "MODIS drizzle\nindex (2nd attempt)",
                    "MODIS ice τ\n(S − T)": "MODIS ice τ (S − T)\n(2nd attempt)"}.get(t.get_text(), t.get_text()))
    save(fig, "v1_ed_fig6_designs")


# ================================================================================================ Extended Data (2026-11-25)
# Run: .venv/bin/python scripts/figures/fig_paper.py --extended   -> outputs/figures/ed_fig{1..5}_*.{png,pdf}
def _j(f):
    return json.loads((Path(__file__).resolve().parents[2] / f).read_text())


def _p(p):
    return "p < 0.001" if p < 0.001 else f"p {p:.3f}"


def edfig1():
    """Station map of AIRS - homogenised sonde trend (G6/G6b) and tropical amplification (G6 post-hoc)."""
    st = _j("outputs/g6/sonde_t700.json")["stations"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [2.1, 1], "wspace": 0.75})
    lat = np.array([x["lat"] for x in st]); lon = np.array([(x["lon"] + 180) % 360 - 180 for x in st]); d = np.array([x["D_airs"] for x in st], float)
    sc = a.scatter(lon, lat, c=d, cmap=DIV, norm=TwoSlopeNorm(0, -0.4, 0.4), s=9, edgecolors="none")
    cb = fig.colorbar(sc, ax=a, fraction=0.04, pad=0.02); cb.set_label("AIRS − raw sonde T700 (K dec$^{-1}$)", fontsize=7)
    a.set_xlim(-180, 180); a.set_ylim(-62, 62); a.set_xlabel("longitude"); a.set_ylabel("latitude"); a.grid(color=GRID, lw=0.5)
    _title(a, f"a  {len(st)} radiosonde stations, Jul 2003-Jun 2024")
    ta = _j("outputs/g6/sonde_t700_posthoc.json")["tropical_amplification_lat30"]
    keys = [("sonde_t700_trend", "sondes", INK), ("era5_t700_trend", "ERA5", SONDE), ("merra2_t700_trend", "MERRA-2", SONDE),
            ("jra3q_t700_trend", "JRA-3Q", SONDE), ("climcaps_t700_trend", "CLIMCAPS", SOUND), ("airs_t700_trend", "AIRS v7", SOUND)]
    for k, (key, lab, col) in enumerate(keys):
        v = ta[key]; _hrow(b, k, v["mean"], v["ci95"][0], v["ci95"][1], col); b.text(-0.02, k, lab, ha="right", va="center", fontsize=7, color=INK)
    ma = ta["moist_adiabatic_dT700_dTs"] * ta["t2m_trend_era5"]["mean"]
    b.axvline(ma, color=MUTED, lw=1, ls="--"); b.text(ma - 0.01, -0.92, "moist adiabat\n× surface trend", fontsize=6.3, color=MUTED, ha="right", va="top")
    b.set_yticks([]); b.set_xlim(0.0, 0.5); b.set_ylim(len(keys) - 0.4, -1.0); b.grid(axis="x", color=GRID, lw=0.6)
    b.set_xlabel("T700 trend, |lat| ≤ 30° (K dec$^{-1}$)"); _title(b, "b  Tropical amplification")
    save(fig, "ed_fig1_stations")


def edfig2():
    """Network-mean record - sonde series (raw grey, homogenised coloured), 12-month running mean; ocean MERRA-2 - ERA5 (G96)."""
    S = _j("outputs/g96/series_a.json"); A = _j("outputs/g96/part_a.json")
    t = np.array([int(m[:4]) + (int(m[5:7]) - 0.5) / 12 for m in S["months"]])
    rm = lambda y: np.convolve(np.nan_to_num(np.array(y, float), nan=np.nan), np.ones(12) / 12, mode="same")
    srcs = ["era5", "merra2", "jra3q", "climcaps", "airs"]
    fig, ax = plt.subplots(3, 2, figsize=(7.2, 6.6), sharex=True, gridspec_kw={"hspace": 0.6, "wspace": 0.25})
    for a_, s_ in zip(ax.ravel(), srcs):
        raw = np.array([np.nan if v is None else v for v in S[s_]["raw"]]); hom = np.array([np.nan if v is None else v for v in S[s_]["hom"]])
        a_.plot(t, rm(raw), color=MUTED, lw=1, label="raw sondes"); a_.plot(t, rm(hom), color=CLASS[s_], lw=1.5, label="homogenised")
        a_.axvline(2017 + 10.5 / 12, color=INK, lw=0.8, ls=":"); a_.axhline(0, color=GRID, lw=0.8)
        h = A["network"][s_]["hom"]
        a_.text(0.02, 1.0, f"pre-2017 slope {h['slope_pre']:+.3f} K dec$^{{-1}}$; step {h['step']['step_K']:+.3f} K ({_p(h['step']['p_surrogate'])})",
                transform=a_.transAxes, fontsize=6.3, color=MUTED, va="bottom")
        a_.set_title(f"{NAME[s_]} − sonde (K)", loc="left", fontsize=8, color=INK, pad=12)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), frameon=False, fontsize=7, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.99))
    o = np.array([np.nan if v is None else v for v in S["merra2_minus_era5_ocean"]]); a_ = ax[2, 1]
    a_.plot(t, rm(o), color=SONDE, lw=1.5); a_.axvline(2017 + 10.5 / 12, color=INK, lw=0.8, ls=":"); a_.axhline(0, color=GRID, lw=0.8)
    m = A["merra2_minus_era5_ocean"]
    a_.text(0.02, 1.0, f"pre-2017 slope {m['slope_pre']:+.3f} K dec$^{{-1}}$; step {m['step']['step_K']:+.3f} K ({_p(m['step']['p_surrogate'])})",
            transform=a_.transAxes, fontsize=6.3, color=MUTED, va="bottom")
    a_.set_title("MERRA-2 − ERA5, open ocean 60° S-60° N (K)", loc="left", fontsize=8, color=INK, pad=12)
    for a_ in ax[-1]:
        a_.set_xlabel("year")
    save(fig, "ed_fig2_series")


def edfig3():
    """Fraction explained against sonde mismatch by source and sample (G17e); marine T700 - SST against CMIP6 (G93)."""
    e = _j("outputs/g17/part_e.json"); g6b = _j("outputs/g6b/cuon.json")["samples"]["all"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.4})
    for s_ in ["era5", "merra2", "jra3q", "climcaps", "airs"]:
        x = g6b[f"D_{s_}_hom"]["mean"]; y = e["fraction_by_source"][s_]
        dy = {"merra2": 0.06, "era5": -0.07}.get(s_, 0.02); dx = {"merra2": -0.03, "era5": -0.025}.get(s_, 0.004)
        a.plot(x, y, "o", ms=6, color=CLASS[s_]); a.text(x + dx, y + dy, NAME[s_], fontsize=6.5, color=INK)
    f0 = [v["fraction_at_D0"] for v in e["samples"].values()]
    a.plot(np.zeros(len(f0)), f0, "_", ms=12, color=INK, mew=1.5); a.text(0.004, max(f0) + 0.03, "zero mismatch,\n8 sonde samples", fontsize=6.3, color=MUTED)
    a.axvline(0, color=MUTED, lw=0.8); a.set_xlabel("record − homogenised sonde T700 (K dec$^{-1}$)"); a.set_ylabel("fraction of all-cloud\ndarkening reconstructed")
    a.set_ylim(0, 1.05); a.grid(color=GRID, lw=0.5); _title(a, "a  Fraction explained follows the stability record")
    g = _j("outputs/g93/result.json")["part1"]
    mv = sorted(g["raw"]["models"]["per_model"].values())
    b.plot(mv, np.zeros(len(mv)) + np.random.default_rng(0).uniform(-0.15, 0.15, len(mv)), "o", ms=5, mfc=SONDE, mec=SURF, mew=0.8)
    for k, (lab, key) in enumerate((("raw sondes", "raw"), ("homogenised", "hom"))):
        o = g[key]["obs"]; yy = 0.45 + 0.2 * k
        b.plot([o["ci95"][0], o["ci95"][1]], [yy, yy], color=INK, lw=1.6); b.plot(o["mean"], yy, "o", ms=6, color=INK)
        b.text(o["ci95"][1] + 0.01, yy, lab, va="center", fontsize=6.5, color=INK)
    b.text(np.mean(mv), -0.36, "20 CMIP6 models, same stations", ha="center", fontsize=6.5, color=MUTED)
    b.set_yticks([]); b.set_ylim(-0.5, 0.85); b.axvline(0, color=MUTED, lw=0.8); b.grid(axis="x", color=GRID, lw=0.6)
    b.set_xlabel("T700 − SST trend at marine stations (K dec$^{-1}$)"); _title(b, "b  Marine stability without reanalysis")
    save(fig, "ed_fig3_fraction_marine")


def edfig4():
    """Interval coverage audit (G47): coverage of four interval methods by noise family and series length."""
    g = _j("outputs/g47/coverage.json")["cells"]
    meth = {"m1": "n_eff (used here)", "m2": "Prais-Winsten GLS", "m3": "block bootstrap (biased)", "m4": "annual means"}
    cols = {"m1": INK, "m2": SONDE, "m3": MUTED, "m4": SOUND}
    fam = {"i": "a  AR(1), φ 0.2-0.8", "ii": "b  ARMA(1,1) fitted to residuals", "iii": "c  AR(1) + white noise"}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True, gridspec_kw={"wspace": 0.12})
    for a_, (fk, ft) in zip(ax, fam.items()):
        for mk, ml in meth.items():
            pts = [(c["n"], c["methods"][mk]["coverage"]) for kk, c in g.items() if c["family"] == fk and kk.endswith("slope0")]
            if pts:
                x, y = zip(*pts); a_.plot(np.array(x) + {"m1": -3, "m2": -1, "m3": 1, "m4": 3}[mk], y, "o", ms=3.5, color=cols[mk], label=ml, alpha=0.85)
        a_.axhspan(0.93, 0.97, color=ENV, zorder=0); a_.axhline(0.95, color=MUTED, lw=0.8)
        a_.set_xlabel("months"); a_.grid(color=GRID, lw=0.5); _title(a_, ft)
    ax[0].set_ylabel("coverage of nominal 95 % interval"); ax[0].set_ylim(0.6, 1.0); ax[2].legend(frameon=False, fontsize=6, loc="lower right")
    save(fig, "ed_fig4_coverage")


def edfig5():
    """Observed-SST atmosphere ensembles (G81) by band and globally (post-hoc); 40-60 S share of the absorbed-SW rise (G64)."""
    r = _j("outputs/g81/result.json")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(9.6, 2.9), gridspec_kw={"wspace": 0.9, "width_ratios": [1.6, 1, 1.2]})
    p_cover(c, "c  No loss of cloud cover at 40-60° S")
    bands = [("S", "40-60° S"), ("T", "tropics"), ("N", "40-60° N")]
    fams = ["AM4", "CESM2", "HadGEM3", "NorESM2"]
    for k, (bk, bl) in enumerate(bands):
        ob = r["observed"][bk]; y0 = k * 6
        _hrow(a, y0, ob["trend"], ob["trend"] - ob["ci95"], ob["trend"] + ob["ci95"], INK); a.text(-0.02, y0, f"{bl}, observed", ha="right", va="center", fontsize=6.5, color=INK, transform=a.get_yaxis_transform())
        for j, f in enumerate(fams):
            for arm, hol in (("varying", False), ("fixed", True)):
                v = r["arms"][f"{f}|{arm}"][bk]; yy = y0 + 1 + j + (0.35 if hol else 0)
                _hrow(a, yy, v["mean"], v["mean"] - v["ci95"], v["mean"] + v["ci95"], NHC, hollow=hol)
            a.text(-0.02, y0 + 1.15 + j, f, ha="right", va="center", fontsize=6, color=MUTED, transform=a.get_yaxis_transform())
    a.axvline(0, color=MUTED, lw=0.8); a.set_yticks([]); a.invert_yaxis(); a.set_xlim(-1.2, 2.0); a.grid(axis="x", color=GRID, lw=0.6)
    a.set_xlabel("SW cloud-effect trend 2003-2019 (W m$^{-2}$ dec$^{-1}$)\nfilled: time-varying forcing; hollow: fixed forcing")
    _title(a, "a  Atmospheres given the observed ocean")
    reg = _j("outputs/g64/result.json")["epochs"]["E1_allan_merchant"]["regions"]
    names = [k for k in reg if "ocean" in k]
    for k, nm in enumerate(names):
        v = reg[nm]["ASR"]; b.barh(k, v["share_of_global"], color=NHC if "N" in nm.split("_")[0] else SONDE, height=0.6)
        b.text(v["share_of_global"] + 0.005, k, f"{v['share_of_global']:.3f}", va="center", fontsize=6.5, color=INK)
    b.set_yticks(range(len(names)), [n.replace("_", " ") for n in names], fontsize=6.5); b.invert_yaxis(); b.grid(axis="x", color=GRID, lw=0.6)
    b.set_xlabel("share of global absorbed-SW rise\n(2001-14 to 2015-23)"); _title(b, "b  Regional shares")
    save(fig, "ed_fig5_models_share")


if __name__ == "__main__":
    if "--extended" in sys.argv:
        edfig1(); edfig2(); edfig3(); edfig4(); edfig5()
    elif "--v1" in sys.argv:
        vfig1(); vfig2(); vfig3(); vfig4(); ved_figs()
    elif "--reframed" in sys.argv:
        rfig1(); rfig2(); rfig3(); rfig4()
    else:
        fig1(); fig2(); fig3(); fig4()
    print("figures written to", FD)
