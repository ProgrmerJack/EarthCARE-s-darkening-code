"""P1-H (pre-registered 2026-10-30, docs/analysis_plan.md): quantitative spectral closure of the calibration-residual
hypothesis for the fixed-tau low-cloud dimming.

A residual delta in the wavelength-dependent CERES SW degradation correction, with DCC held flat by the Ed4 anchor,
predicts beta(scene - DCC) = -delta (G_scene - G_DCC), where G_s = sum_b f_bs g_b is the scene's reflected-SW share
weighted by the loss shape g. Hence kappa = (G_low - G_DCC) / (G_clear - G_DCC), and the largest share of the
observed low - DCC contrast a residual consistent with the clear - DCC contrast can explain is
C = kappa * beta(clear - DCC) / beta(low - DCC).

Three steps (run in order; each writes outputs/p1h/):
  1. .venv/bin/python scripts/low_cloud_dimming/p1h_spectral_closure.py medians aqua terra    -> scene_medians.json
     class-median tau, cos SZA and precipitable water (every 10th SSF file; same validity cuts as P1-E/P1-F)
  2. .tools/rtenv/bin/python scripts/low_cloud_dimming/p1h_spectral_closure.py rt              -> band_shares.json
     RRTMG SW band-resolved TOA upward flux (one-hot bndsolvar), shapes S1-S4, G and kappa per satellite
  3. .venv/bin/python scripts/low_cloud_dimming/p1h_spectral_closure.py combine aqua terra    -> <sat>[_tag].json
     C with bootstrap CI from the saved P1-F draws (outputs/p1f/<sat>[_tag]_draws.npz); decision per the plan
  4. (post-hoc) .venv/bin/python scripts/low_cloud_dimming/p1h_spectral_closure.py offset aqua terra [--tag T] -> offset_posthoc[T].json
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTD = ROOT / "outputs" / "p1h"
S0 = 1361.0
# RRTMG SW bands in Fortran order (bndsolvar index k <-> band 16 + k), wavenumber limits in cm-1
BANDS = [(2600, 3250), (3250, 4000), (4000, 4650), (4650, 5150), (5150, 6150), (6150, 7700), (7700, 8050),
         (8050, 12850), (12850, 16000), (16000, 22650), (22650, 29000), (29000, 38000), (38000, 50000), (820, 2600)]
SHAPES = {"S1_exp0.1": lambda l: np.exp(-(l - 0.2) / 0.1), "S2_exp0.2": lambda l: np.exp(-(l - 0.2) / 0.2),
          "S3_step0.5": lambda l: (l < 0.5).astype(float), "S4_lin0.2-0.7": lambda l: np.clip((0.7 - l) / 0.5, 0, 1)}


def band_mean(shape, b):
    """Shape averaged uniformly in wavelength over band b."""
    lo, hi = 1e4 / BANDS[b][1], 1e4 / BANDS[b][0]
    lam = np.linspace(lo, hi, 2001)
    return float(np.clip(SHAPES[shape](lam), 0, None).mean())


def medians(sats):
    import xarray as xr
    res = {}
    for sat in sats:
        r = {}
        for name, d, cls in [("clear", f"ssf_{sat}_clr", 3), ("low", f"ssf_{sat}", 1), ("dcc", f"ssf_{sat}", 2)]:
            files = sorted((ROOT / "data" / "extract" / d).glob(f"{d}_*.nc"))[::10]
            tau, mu, pw = [], [], []
            for f in files:
                with xr.open_dataset(f) as x:
                    if "fp" not in x.dims:
                        continue
                    ok = (x.cls == cls) & (x.sw_flux > 0) & (x.insol > 0) & (x.sw_rad > 0) & (x.img_0645 > 0)
                    if name != "clear":
                        ok = ok & (x.tau > 0)
                        tau.append(x.tau.values[ok.values])
                    mu.append(np.cos(np.deg2rad(x.sza.values[ok.values])))
                    pw.append(x.pw.values[ok.values])
            cat = lambda a: np.concatenate(a) if a else np.array([np.nan])
            r[name] = {"tau": float(np.nanmedian(cat(tau))) if tau else 0.0, "mu0": float(np.nanmedian(cat(mu))),
                       "pw_cm": float(np.nanmedian(cat(pw))), "n_files": len(files), "n_fp": int(cat(mu).size)}
            print(sat, name, r[name], flush=True)
        res[sat] = r
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "scene_medians.json").write_text(json.dumps(res, indent=1))


def rt():
    import climlab
    from climlab.radiation import RRTMG_SW
    state = climlab.column_state(num_lev=50, water_depth=1.)
    lev = state.Tatm.domain.axes["lev"].points
    dp = np.diff(state.Tatm.domain.axes["lev"].bounds) * 100.0                     # Pa per layer
    ab = {"CO2": 410e-6, "CH4": 1.9e-6, "N2O": 3.3e-7, "O2": 0.21, "CFC11": 0., "CFC12": 0., "CFC22": 0., "CCL4": 0.,
          "O3": 8e-6 * np.exp(-((np.log(lev) - np.log(10.)) / 1.2) ** 2) + 3e-8}   # analytic ozone, as in P1-D
    q0 = climlab.radiation.ManabeWaterVapor(state=state).q
    pw0 = float(np.sum(q0 * np.abs(dp)) / 9.81 / 10.0)                              # kg m-2 -> cm

    def up(scene, m, k=None):
        q = q0 * m["pw_cm"] / pw0
        cld = np.zeros_like(lev); clwp = np.zeros_like(lev); ciwp = np.zeros_like(lev)
        if scene == "low":                                                            # tau = 3 LWP / (2 rho_w r_e)
            cld = ((lev > 800) & (lev < 900)).astype(float); clwp = cld * m["tau"] * 2 * 14.0 / 3 / cld.sum()
        elif scene == "dcc":                                                          # Ebert-Curry visible tau
            cld = ((lev > 150) & (lev < 400)).astype(float); ciwp = cld * m["tau"] / (3.448e-3 + 2.431 / 30.0) / cld.sum()
        kw = {}
        if k is not None:
            b = np.zeros(14); b[k] = 1.0; kw = dict(isolvar=3, bndsolvar=b)
        rad = RRTMG_SW(state=state, specific_humidity=q, absorber_vmr=ab, cldfrac=cld, clwp=clwp, ciwp=ciwp,
                       r_liq=np.where(cld > 0, 14.0, 10.), r_ice=np.where(cld > 0, 30.0, 30.), coszen=m["mu0"],
                       insolation=S0 * m["mu0"], aldif=.06, aldir=.06, asdif=.06, asdir=.06, icld=1, irng=0, **kw)
        rad.compute_diagnostics()
        return float(rad.SW_flux_up[0])

    med = json.loads((OUTD / "scene_medians.json").read_text())
    gbar = {s: [band_mean(s, b) for b in range(14)] for s in SHAPES}
    res = {"bands_cm-1": BANDS, "shape_band_means": gbar, "pw_profile_cm": pw0}
    for sat, scenes in med.items():
        r = {}
        for scene, m in scenes.items():
            f = np.array([up(scene, m, k) for k in range(14)]); tot = up(scene, m)
            r[scene] = {"band_up_Wm2": f.tolist(), "total_up_Wm2": tot, "sum_check": float(f.sum() / tot),
                        "albedo": tot / (S0 * m["mu0"]), "share": (f / f.sum()).tolist()}
            print(sat, scene, f"albedo {r[scene]['albedo']:.3f}  band-sum/total {r[scene]['sum_check']:.4f}", flush=True)
        G = {s: {sc: float(np.dot(r[sc]["share"], gbar[s])) for sc in r} for s in SHAPES}
        kappa = {s: (G[s]["low"] - G[s]["dcc"]) / (G[s]["clear"] - G[s]["dcc"]) for s in SHAPES}
        for s in SHAPES:
            print(sat, s, {k: round(v, 4) for k, v in G[s].items()}, "kappa", round(kappa[s], 3), flush=True)
        res[sat] = {"scenes": r, "G": G, "kappa": kappa,
                    "kappa_shape_limited": bool(max(kappa.values()) > 2 * min(kappa.values()))}
    (OUTD / "band_shares.json").write_text(json.dumps(res, indent=1))


def combine(sats, tag=""):
    shares = json.loads((OUTD / "band_shares.json").read_text())
    for sat in sats:
        dr = np.load(ROOT / "outputs" / "p1f" / f"{sat}{tag}_draws.npz")
        est = json.loads((ROOT / "outputs" / "p1f" / f"{sat}{tag}.json").read_text())
        out = {"tag": tag, "metrics": {}}
        for w in ("Q0645", "Q0469", "ln_A"):                                          # Q0645 primary
            bc, bl = dr[f"clear-dcc_{w}"], dr[f"low-dcc_{w}"]
            ec, el = est[f"clear-dcc_{w}"]["pct_per_decade"], est[f"low-dcc_{w}"]["pct_per_decade"]
            m = {}
            for s, k in shares[sat]["kappa"].items():
                C, Cb = k * ec / el, k * bc / bl
                m[s] = {"kappa": k, "C": C, "ci95": [float(np.percentile(Cb, 2.5)), float(np.percentile(Cb, 97.5))]}
                print(f"{sat}{tag} {w:6s} {s:14s} kappa {k:6.3f}  C {C:+.3f} [{m[s]['ci95'][0]:+.3f}, {m[s]['ci95'][1]:+.3f}]", flush=True)
            fails = all(v["ci95"][1] < 0.5 for v in m.values())
            passes = any(v["ci95"][0] <= 1 <= v["ci95"][1] for v in m.values())
            m["decision"] = "closure fails" if fails else ("closure passes" if passes else "partial")
            out["metrics"][w] = m
            print(f"{sat}{tag} {w} decision: {m['decision']}", flush=True)
        (OUTD / f"{sat}{tag}.json").write_text(json.dumps(out, indent=1))


def offset(sats, tag=""):
    """POST-HOC (added 2026-10-30 after the pre-registered result): a zero-offset drift eps lowers every measured
    radiance by the same amount, so d ln L = -eps / L and kappa_off = (1/L_low - 1/L_dcc) / (1/L_clear - 1/L_dcc),
    with L proportional to the RRTMG reflected flux at each class-median geometry."""
    shares = json.loads((OUTD / "band_shares.json").read_text())
    res = {}
    for sat in sats:
        L = {sc: v["total_up_Wm2"] for sc, v in shares[sat]["scenes"].items()}
        k = (1 / L["low"] - 1 / L["dcc"]) / (1 / L["clear"] - 1 / L["dcc"])
        dr = np.load(ROOT / "outputs" / "p1f" / f"{sat}{tag}_draws.npz")
        est = json.loads((ROOT / "outputs" / "p1f" / f"{sat}{tag}.json").read_text())
        r = {"kappa_offset": k}
        for w in ("Q0645", "Q0469", "ln_A"):
            C = k * est[f"clear-dcc_{w}"]["pct_per_decade"] / est[f"low-dcc_{w}"]["pct_per_decade"]
            Cb = k * dr[f"clear-dcc_{w}"] / dr[f"low-dcc_{w}"]
            r[w] = {"C": C, "ci95": [float(np.percentile(Cb, 2.5)), float(np.percentile(Cb, 97.5))]}
            print(f"{sat}{tag} offset {w:6s} kappa {k:.3f}  C {C:+.3f} [{r[w]['ci95'][0]:+.3f}, {r[w]['ci95'][1]:+.3f}]")
        res[sat] = r
    (OUTD / f"offset_posthoc{tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    if cmd == "medians":
        medians(rest or ["aqua", "terra"])
    elif cmd == "rt":
        rt()
    elif cmd == "offset":
        tag = rest.pop(rest.index("--tag") + 1) if "--tag" in rest else ""
        offset([a for a in rest if a != "--tag"] or ["aqua", "terra"], tag)
    else:
        tag = rest.pop(rest.index("--tag") + 1) if "--tag" in rest else ""
        combine([a for a in rest if a != "--tag"] or ["aqua", "terra"], tag)
