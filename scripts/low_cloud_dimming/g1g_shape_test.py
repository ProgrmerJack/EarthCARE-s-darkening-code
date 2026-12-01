"""G1g + G1h: shape test of the fixed-tau low-cloud dimming (pre-registered in docs/analysis_plan.md, 2026-10-30
13:17 UTC, commit eaa230a). Which mechanism's predicted pattern across tau bin x SZA tercile x metric (A, Q) and clear
ocean matches the observed low - DCC trends?

Stages (run in order):
  1. .venv/bin/python scripts/low_cloud_dimming/g1g_shape_test.py medians aqua terra   -> outputs/g1g/cell_medians.json (covariates only)
  2. .tools/rtenv/bin/python scripts/low_cloud_dimming/g1g_shape_test.py rt            -> outputs/g1g/shapes.json (RRTMG predictions)
  3. .venv/bin/python scripts/low_cloud_dimming/g1g_shape_test.py trends aqua terra    -> outputs/g1g/<sat>_trends.json + _draws.npz
  4. .venv/bin/python scripts/low_cloud_dimming/g1g_shape_test.py fit aqua terra       -> outputs/g1g/<sat>_fit.json, outputs/g1g/decision.json
Cells: low liquid overcast, FBCT tau bins 2-6 x SZA terciles (<40, 40-55, 55-70 deg); clear ocean x SZA terciles;
reference DCC pooled. Cells with < 20,000 footprints are dropped. delta = beta(cell) - beta(DCC), % per decade.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTD = ROOT / "outputs" / "g1g"
SZA_T = [(0, 40), (40, 55), (55, 70)]
TAU_BINS = [2, 3, 4, 5, 6]
MIN_FP = 20000
HYP = ["H1_imager", "H2_nonlin", "H2b_nonlin_log", "H3_spectral", "H4a_droplet", "H4b_vapour", "H5_hetero"]
PRIMARY = ["H1_imager", "H2_nonlin", "H3_spectral", "H4a_droplet", "H4b_vapour", "H5_hetero"]   # H2b = sensitivity form


def cells():
    out = [(f"low_t{t}_s{i}", 1, t, i) for t in TAU_BINS for i in range(3)] + [(f"clear_s{i}", 3, None, i) for i in range(3)]
    return out


def _masks(df, cls, tbin, si):
    from p1e_ssf_test import TAU_EDGES
    lo, hi = SZA_T[si]
    m = (df.cls == cls) & (df.sza >= lo) & (df.sza < hi)
    if tbin is not None:
        m &= np.digitize(df.tau, TAU_EDGES) == tbin
    return m


def medians(sats):
    sys.path[:0] = [str(_d) for _d in sorted((ROOT / "scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
    from p1e_ssf_test import load
    cols = ["time", "sw_rad", "sw_flux", "insol", "tau", "cls", "sza", "pw", "img_0645"]
    res = {}
    for sat in sats:
        cld, _ = load(f"ssf_{sat}", cols); clr, _ = load(f"ssf_{sat}_clr", [c for c in cols if c != "tau"])
        ok = lambda d: (d.sw_rad > 0) & (d.sw_flux > 0) & (d.insol > 0) & (d.img_0645 > 0)
        cld = cld[ok(cld) & (cld.tau > 0)]; clr = clr[ok(clr)]
        r = {}
        for name, cls, t, si in cells():
            d = cld if cls == 1 else clr
            x = d[_masks(d, cls, t, si)]
            r[name] = {"n_fp": int(len(x)), "tau": float(x.tau.median()) if cls == 1 else 0.0,
                       "mu0": float(np.cos(np.deg2rad(x.sza)).median()), "pw_cm": float(x.pw.median()), "L": float(x.sw_rad.median())}
        x = cld[cld.cls == 2]
        r["dcc"] = {"n_fp": int(len(x)), "tau": float(x.tau.median()), "mu0": float(np.cos(np.deg2rad(x.sza)).median()),
                    "pw_cm": float(x.pw.median()), "L": float(x.sw_rad.median())}
        for k, v in r.items():
            print(sat, k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()}, flush=True)
        res[sat] = r
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "cell_medians.json").write_text(json.dumps(res, indent=1))


def rt():
    """RRTMG predictions per cell (run with .tools/rtenv). Set-up as P1-H (scripts/low_cloud_dimming/p1h_spectral_closure.py)."""
    import climlab
    from climlab.radiation import RRTMG_SW
    sys.path[:0] = [str(_d) for _d in sorted((ROOT / "scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
    from p1h_spectral_closure import BANDS, SHAPES, band_mean, S0
    state = climlab.column_state(num_lev=50, water_depth=1.)
    lev = state.Tatm.domain.axes["lev"].points
    dp = np.diff(state.Tatm.domain.axes["lev"].bounds) * 100.0
    ab = {"CO2": 410e-6, "CH4": 1.9e-6, "N2O": 3.3e-7, "O2": 0.21, "CFC11": 0., "CFC12": 0., "CFC22": 0., "CCL4": 0.,
          "O3": 8e-6 * np.exp(-((np.log(lev) - np.log(10.)) / 1.2) ** 2) + 3e-8}
    q0 = climlab.radiation.ManabeWaterVapor(state=state).q
    pw0 = float(np.sum(q0 * np.abs(dp)) / 9.81 / 10.0)
    VIS = BANDS.index((12850, 16000))
    gbar = np.array([[band_mean(s, b) for b in range(14)] for s in SHAPES]).mean(0)      # mean of shapes S1-S4

    def up(scene, tau, mu0, pw, re=14.0, above=1.0, band=None):
        q = q0 * pw / pw0
        q = np.where(lev < 800, q * above, q)                                    # vapour above the low cloud
        cld = np.zeros_like(lev); clwp = np.zeros_like(lev); ciwp = np.zeros_like(lev)
        if scene == "low":                                                         # LWP = 2/3 tau r_e
            cld = ((lev > 800) & (lev < 900)).astype(float); clwp = cld * tau * 2 * re / 3 / cld.sum()
        elif scene == "dcc":
            cld = ((lev > 150) & (lev < 400)).astype(float); ciwp = cld * tau / (3.448e-3 + 2.431 / 30.0) / cld.sum()
        kw = {}
        if band is not None:
            b = np.zeros(14); b[band] = 1.0; kw = dict(isolvar=3, bndsolvar=b)
        rad = RRTMG_SW(state=state, specific_humidity=q, absorber_vmr=ab, cldfrac=cld, clwp=clwp, ciwp=ciwp,
                       r_liq=np.where(cld > 0, re, 10.), r_ice=np.where(cld > 0, 30.0, 30.), coszen=mu0,
                       insolation=S0 * mu0, aldif=.06, aldir=.06, asdif=.06, asdir=.06, icld=1, irng=0, **kw)
        rad.compute_diagnostics()
        return float(rad.SW_flux_up[0])

    def scene_terms(scene, m):
        tau, mu0, pw = m["tau"], m["mu0"], m["pw_cm"]
        lnA = lambda **k: np.log(up(scene, k.pop("tau", tau), mu0, pw, **k))
        lnR = lambda **k: np.log(up(scene, k.pop("tau", tau), mu0, pw, band=VIS, **k))
        out = {}
        f = np.array([up(scene, tau, mu0, pw, band=k) for k in range(14)])
        out["G"] = float(np.dot(f / f.sum(), gbar))
        out["albedo"] = up(scene, tau, mu0, pw) / (S0 * mu0)
        e = np.log(1.1)
        out["dlnA_dlnPWabove"] = (lnA(above=1.1) - lnA(above=1 / 1.1)) / (2 * e)
        if scene != "clear":
            h = 0.05
            a_p, a_m, a_0 = lnA(tau=tau * (1 + h)), lnA(tau=tau * (1 - h)), lnA()
            r_p, r_m, r_0 = lnR(tau=tau * (1 + h)), lnR(tau=tau * (1 - h)), lnR()
            out["s"] = (a_p - a_m) / (r_p - r_m)                                   # dlnA / dlnR_vis along tau
            # 1/2 tau^2 X''/X with X = exp(lnX): X''/X = (lnX)'' + ((lnX)')^2, derivatives in tau. Step +-20 %: a +-5 % step
            # is dominated by RRTMG output noise in the second derivative (checked 2026-10-30 before any trend was computed:
            # tau 2.70 vs 2.734 gave -0.024 vs -0.058 at 5 %, -0.042 vs -0.043 at 20 %; 9-point polynomial fit -0.039)
            h2 = 0.2
            a_p, a_m = lnA(tau=tau * (1 + h2)), lnA(tau=tau * (1 - h2))
            r_p, r_m = lnR(tau=tau * (1 + h2)), lnR(tau=tau * (1 - h2))
            d1a, d2a = (a_p - a_m) / (2 * h2 * tau), (a_p - 2 * a_0 + a_m) / (h2 * tau) ** 2
            d1r, d2r = (r_p - r_m) / (2 * h2 * tau), (r_p - 2 * r_0 + r_m) / (h2 * tau) ** 2
            out["het_A"] = 0.5 * tau ** 2 * (d2a + d1a ** 2)
            out["het_R"] = 0.5 * tau ** 2 * (d2r + d1r ** 2)
        if scene == "low":
            out["dlnA_dre"] = (lnA(re=14.5) - lnA(re=13.5)) / 1.0                  # per micrometre
        return out

    med = json.loads((OUTD / "cell_medians.json").read_text())
    res = {}
    for sat, cm in med.items():
        r = {"dcc": scene_terms("dcc", cm["dcc"])}
        for name, m in cm.items():
            if name == "dcc":
                continue
            r[name] = scene_terms("low" if name.startswith("low") else "clear", m) | {"L": m["L"], "n_fp": m["n_fp"]}
            print(sat, name, {k: round(v, 5) for k, v in r[name].items() if isinstance(v, float)}, flush=True)
        r["dcc"]["L"] = cm["dcc"]["L"]
        print(sat, "dcc", {k: round(v, 5) for k, v in r["dcc"].items()}, flush=True)
        res[sat] = r
    (OUTD / "shapes.json").write_text(json.dumps(res, indent=1))


def shape_vectors(sh, names):
    """Predicted delta per (cell, metric) for each hypothesis, unit amplitude; order: names x (A, Q)."""
    d = sh["dcc"]; P = {h: [] for h in HYP}
    for n in names:
        c = sh[n]; clear = n.startswith("clear")
        for metric in ("A", "Q"):
            if clear:
                h1 = d["s"] if metric == "A" else -1.0 + d["s"]
            else:
                h1 = -(c["s"] - d["s"])
            P["H1_imager"].append(h1)                                           # amplitude = MODIS drift d
            P["H2_nonlin"].append(1.0 - c["L"] / d["L"])
            P["H2b_nonlin_log"].append(np.log(c["L"] / d["L"]))
            P["H3_spectral"].append(-(c["G"] - d["G"]))
            P["H4a_droplet"].append(0.0 if clear else c["dlnA_dre"])
            P["H4b_vapour"].append(c["dlnA_dlnPWabove"])
            P["H5_hetero"].append(0.0 if clear else (c["het_A"] if metric == "A" else c["het_A"] - c["het_R"]))
    return {h: np.array(v) for h, v in P.items()}


def trends(sats):
    sys.path[:0] = [str(_d) for _d in sorted((ROOT / "scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
    from p1e_ssf_test import load, SEED, NB
    from p1e_diag_components import prepare as prepare_cloud
    from p1f_clear_ocean import prepare_clear
    from darkening.febootstrap import FEStats
    from darkening import runlog
    cols = ["time", "sw_rad", "sw_flux", "insol", "img_0469", "img_0645", "tau", "cls", "sza", "vza", "raa", "lat"]   # 0.469: P1-F clear selection
    for sat in sats:
        cld, _ = load(f"ssf_{sat}", cols); clr, _ = load(f"ssf_{sat}_clr", [c for c in cols if c != "tau"])
        gs = {}
        for name, cls, t, si in cells():
            d = cld if cls == 1 else clr
            x = d[_masks(d, cls, t, si)]
            if len(x) < MIN_FP:
                print(sat, name, f"dropped ({len(x)} footprints)", flush=True); continue
            gs[name] = prepare_cloud(x)[0] if cls == 1 else prepare_clear(x)
        gs["dcc"] = prepare_cloud(cld[cld.cls == 2])[0]
        del cld, clr
        years = np.array(sorted(set().union(*[set(g.yr) for g in gs.values()])))
        M = FEStats(gs["dcc"], "ln_A", "ln_tau", years=years).multiplicities(np.random.default_rng(SEED), NB)
        est, boots = {}, {}
        for name, g in gs.items():
            cov = None if name.startswith("clear") else "ln_tau"
            for v in ("ln_A", "ln_ceres_sw", "ln_modis_0645"):
                st = FEStats(g, v, cov, years=years); est[(name, v)] = st.slope(); boots[(name, v)] = np.array([st.slope(m) for m in M])
        res, draws = {"cells": [n for n in gs if n != "dcc"]}, {}
        for name in res["cells"] + ["dcc"]:
            for metric, (a, b) in {"A": ("ln_A", None), "Q": ("ln_ceres_sw", "ln_modis_0645")}.items():
                e = est[(name, a)] - (est[(name, b)] if b else 0.0); bb = boots[(name, a)] - (boots[(name, b)] if b else 0.0)
                res[f"{name}_{metric}"] = {"pct_per_decade": 1000 * e, "ci95": [1000 * float(np.percentile(bb, 2.5)), 1000 * float(np.percentile(bb, 97.5))]}
                draws[f"{name}_{metric}"] = 1000 * bb
        for name in res["cells"]:
            for metric in ("A", "Q"):
                k = f"{name}_{metric}"
                dd = draws[k] - draws[f"dcc_{metric}"]
                res[f"delta_{k}"] = {"pct_per_decade": res[k]["pct_per_decade"] - res[f"dcc_{metric}"]["pct_per_decade"],
                                     "ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]}
                draws[f"delta_{k}"] = dd
        OUTD.mkdir(parents=True, exist_ok=True)
        (OUTD / f"{sat}_trends.json").write_text(json.dumps(res, indent=1))
        np.savez(OUTD / f"{sat}_draws.npz", **draws)
        runlog.write(OUTD / f"{sat}_trends_log", {"cloud": f"data/extract/ssf_{sat}", "clear": f"data/extract/ssf_{sat}_clr"},
                     {"seed": SEED, "n_boot": NB, "min_fp": MIN_FP})
        print(sat, "trends written", flush=True)


def _gls(delta, p, Si):
    a = float(p @ Si @ delta / (p @ Si @ p)); r = delta - a * p
    return a, float(r @ Si @ r)


def fit(sats):
    from scipy import stats
    from darkening import runlog
    shapes = json.loads((OUTD / "shapes.json").read_text())
    published = {"aqua": "ssf_aqua_components.json", "terra": "ssf_terra_components.json"}
    decision = {}
    for sat in sats:
        tr = json.loads((OUTD / f"{sat}_trends.json").read_text()); dr = np.load(OUTD / f"{sat}_draws.npz")
        names = tr["cells"]
        keys = [f"delta_{n}_{m}" for n in names for m in ("A", "Q")]
        delta = np.array([tr[k]["pct_per_decade"] for k in keys]); D = np.stack([dr[k] for k in keys], 1)   # draws x n
        S = np.cov(D, rowvar=False); S = S + 0.01 * np.diag(np.diag(S)); Si = np.linalg.inv(S)
        P = shape_vectors(shapes[sat], names)
        n = len(delta); dof = n - 1; crit = dof + 2 * np.sqrt(2 * dof)
        # power check: scale each shape to the published pooled low - DCC A contrast (footprint-weighted over low A cells)
        pub = json.loads((ROOT / "outputs" / "p1e" / published[sat]).read_text())["diff_ln_A_fixtau"]["pct_per_decade"]
        w = np.array([shapes[sat][nm]["n_fp"] if (nm.startswith("low") and m == "A") else 0.0 for nm in names for m in ("A", "Q")])
        power = {}
        for h in PRIMARY:
            ph = P[h] * pub / (w @ P[h] / w.sum()) if abs(w @ P[h]) > 0 else None
            for h2 in PRIMARY:
                if h2 == h or ph is None:
                    continue
                power[f"{h}->{h2}"] = _gls(ph, P[h2], Si)[1]
        discriminating = any(v >= crit for v in power.values())
        out = {"n": n, "dof": dof, "power_threshold": crit, "power_pairwise_chi2": power, "discriminating": discriminating,
               "published_pooled_A_contrast": pub, "single": {}, "pairs": {}}
        print(sat, f"n={n} power: discriminating={discriminating} (max pairwise chi2 {max(power.values()):.1f} vs {crit:.1f})", flush=True)
        for h in HYP:
            a, c2 = _gls(delta, P[h], Si)
            ab = np.array([_gls(D[b], P[h], Si)[0] for b in range(D.shape[0])])
            pval = float(stats.chi2.sf(c2, dof))
            out["single"][h] = {"amplitude": a, "amp_ci95": [float(np.percentile(ab, 2.5)), float(np.percentile(ab, 97.5))],
                                "chi2": c2, "p": pval, "status": "rejected" if pval < 0.01 else ("consistent" if pval >= 0.05 else "marginal")}
            print(sat, h, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["single"][h].items()}, flush=True)
        for i, h in enumerate(PRIMARY):
            for h2 in PRIMARY[i + 1:]:
                X = np.stack([P[h], P[h2]], 1); A_ = X.T @ Si @ X
                if np.linalg.cond(A_) > 1e12:
                    continue
                coef = np.linalg.solve(A_, X.T @ Si @ delta); r = delta - X @ coef; c2 = float(r @ Si @ r)
                out["pairs"][f"{h}+{h2}"] = {"amplitudes": coef.tolist(), "chi2": c2, "p": float(stats.chi2.sf(c2, n - 2))}
        # G1h: MODIS drift needed by the imager route alone
        out["G1h"] = {"d_star_pct_per_decade": out["single"]["H1_imager"]["amplitude"],
                      "d_star_ci95": out["single"]["H1_imager"]["amp_ci95"], "documented_bound_pct_per_decade": 1.7,
                      "imager_route_alone_excluded": bool(abs(out["single"]["H1_imager"]["amplitude"]) > 1.7
                                                          and min(abs(x) for x in out["single"]["H1_imager"]["amp_ci95"]) > 1.7
                                                          and np.sign(out["single"]["H1_imager"]["amp_ci95"][0]) == np.sign(out["single"]["H1_imager"]["amp_ci95"][1]))}
        (OUTD / f"{sat}_fit.json").write_text(json.dumps(out, indent=1))
        decision[sat] = out
    # joint decision (pre-registered)
    cons = {s: [h for h in PRIMARY if decision[s]["single"][h]["status"] == "consistent"] for s in decision}
    joint = {"discriminating_on_both": all(decision[s]["discriminating"] for s in decision), "consistent": cons}
    common = set.intersection(*[set(v) for v in cons.values()]) if cons else set()
    fav = [h for h in common if all(len(cons[s]) == 1 for s in cons)
           and all(np.sign(decision[s]["single"][h]["amp_ci95"][0]) == np.sign(decision[s]["single"][h]["amp_ci95"][1]) for s in decision)]
    joint["favoured"] = fav[0] if (fav and joint["discriminating_on_both"]) else None
    (OUTD / "decision.json").write_text(json.dumps(joint, indent=1))
    runlog.write(OUTD / "fit_log", {"trends": "outputs/g1g/<sat>_trends.json", "shapes": "outputs/g1g/shapes.json"}, {})
    print("joint:", joint, flush=True)


def posthoc(sats):
    """POST-HOC (labelled; added 2026-10-30 after the pre-registered fit). The pre-registered GLS chi2 is ill-conditioned:
    the bootstrap covariance of 32 observables from 20 resampled years has effective rank ~20 (eigenvalues > 1e-3 of
    the largest: Aqua 22, Terra 20), so chi2(31) is not the reference distribution. Corrected statistics, without
    inverting Sigma:
      (a) WLS amplitude (weights 1/var_i) per hypothesis; T_h = weighted residual SS; p-value from the bootstrap: centred
          draws added to the fitted prediction, amplitude refitted, T recomputed (keeps the year correlation).
      (b) 'radiance only' test, low cells, metric A and Q separately: delta = c0 + c1 (1 - L/L_DCC) [+ c2 ln tau + c3 mu0];
          bootstrap CIs of c2, c3 (same draws). A radiance-dependent measurement error predicts c2 = c3 = 0."""
    shapes = json.loads((OUTD / "shapes.json").read_text())
    med = json.loads((OUTD / "cell_medians.json").read_text())
    res = {}
    for sat in sats:
        tr = json.loads((OUTD / f"{sat}_trends.json").read_text()); dr = np.load(OUTD / f"{sat}_draws.npz")
        names = tr["cells"]; keys = [f"delta_{n}_{m}" for n in names for m in ("A", "Q")]
        delta = np.array([tr[k]["pct_per_decade"] for k in keys]); D = np.stack([dr[k] for k in keys], 1)
        E = D - D.mean(0); w = 1 / D.var(0); P = shape_vectors(shapes[sat], names)
        wls = lambda y, p: float((w * p * y).sum() / (w * p * p).sum())
        out = {"single": {}}
        for h in HYP:
            a = wls(delta, P[h]); T = float((w * (delta - a * P[h]) ** 2).sum())
            Tb = np.array([(w * ((a * P[h] + e) - wls(a * P[h] + e, P[h]) * P[h]) ** 2).sum() for e in E])
            ab = np.array([wls(d, P[h]) for d in D])
            out["single"][h] = {"amplitude": a, "amp_ci95": [float(np.percentile(ab, 2.5)), float(np.percentile(ab, 97.5))],
                                "T": T, "p_boot": float((Tb >= T).mean())}
        # (b) radiance-only test on low cells
        L_dcc = shapes[sat]["dcc"]["L"]; low = [n for n in names if n.startswith("low")]
        X0 = np.array([[1.0, 1 - med[sat][n]["L"] / L_dcc, np.log(med[sat][n]["tau"]), med[sat][n]["mu0"]] for n in low])
        rb = {}
        for m in ("A", "Q"):
            idx = [keys.index(f"delta_{n}_{m}") for n in low]
            y, Y = delta[idx], D[:, idx]; wm = w[idx]
            def coef(yy, X):
                Wx = X * wm[:, None]; return np.linalg.solve(X.T @ Wx, Wx.T @ yy)
            for tag, cols in (("L_only", [0, 1]), ("L_tau_mu0", [0, 1, 2, 3])):
                X = X0[:, cols]; c = coef(y, X); cb = np.array([coef(yy, X) for yy in Y])
                rb[f"{m}_{tag}"] = {"coef": c.tolist(), "ci95": [[float(np.percentile(cb[:, j], 2.5)), float(np.percentile(cb[:, j], 97.5))]
                                                             for j in range(len(cols))], "names": [["const", "1-L/Ldcc", "ln_tau", "mu0"][j] for j in cols]}
        out["radiance_only_test"] = rb
        res[sat] = out
        for h, v in out["single"].items():
            print(sat, h, {k: (round(x, 4) if isinstance(x, float) else [round(y, 4) for y in x]) for k, x in v.items()}, flush=True)
        for k, v in rb.items():
            print(sat, k, [(nm, round(c, 3), [round(x, 3) for x in ci]) for nm, c, ci in zip(v["names"], v["coef"], v["ci95"])], flush=True)
    (OUTD / "posthoc.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    stage, sats = sys.argv[1], sys.argv[2:] or ["aqua", "terra"]
    sys.path[:0] = [str(_d) for _d in sorted((ROOT / "scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
    {"medians": medians, "rt": lambda s: rt(), "trends": trends, "fit": fit, "posthoc": posthoc}[stage](sats)
