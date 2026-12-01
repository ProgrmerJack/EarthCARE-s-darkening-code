"""P1-D (pre-specified 2026-10-29): radiative-transfer sensitivities of low-cloud reflected SW at FIXED RETRIEVED tau.

Run with the RRTMG environment: .tools/rtenv/bin/python scripts/low_cloud_dimming/p1d_rt_sensitivities.py
(conda-forge climlab 0.9.2 + climlab-rrtmg; environment in the setup notes).

Satellite optical depth is retrieved from visible reflectance, so "fixed tau" is emulated as fixed reflected flux in
RRTMG band 8 (12850-16000 cm-1, 0.625-0.778 um; isolated with isolvar=3/bndsolvar). For each perturbation, cloud
LWP is re-solved (bisection) so band-8 reflected flux matches the reference, and the broadband change is recorded.
Grid: tau_ref in {2, 5, 10, 20}; cos(SZA) in {0.3, 0.5, 0.7, 0.9}; liquid cloud 850-900 hPa; ocean albedo 0.06;
Manabe RH profile (climlab default) and a drier variant (q x 0.6). Reference r_e = 13.8 um (FBCT low-cloud mean).
Perturbations: r_e + 1 um; water vapour above the cloud (p < 850 hPa) x 1.07 (~ +1 K Clausius-Clapeyron).
Ozone: analytic profile (climlab's default ozone file host is unreachable); sensitivity to ozone checked separately.
Output: outputs/p1d/rt_sensitivities.json (fractions of TOA insolation per unit perturbation).
"""
import json
from pathlib import Path
import numpy as np
import climlab
from climlab.radiation import RRTMG_SW

ROOT = Path(__file__).resolve().parents[2]
STATE = climlab.column_state(num_lev=50, water_depth=1.)
LEV = STATE.Tatm.domain.axes["lev"].points
AB = {"CO2": 410e-6, "CH4": 1.9e-6, "N2O": 3.3e-7, "O2": 0.21, "CFC11": 0., "CFC12": 0., "CFC22": 0., "CCL4": 0.,
      "O3": 8e-6 * np.exp(-((np.log(LEV) - np.log(10.)) / 1.2) ** 2) + 3e-8}
Q0 = climlab.radiation.ManabeWaterVapor(state=STATE).q
CLD = ((LEV > 850) & (LEV < 900)).astype(float)
RE0, S0 = 13.8, 1361.0


def flux_up(lwp, re, mu, q, band=None):
    kw = {}
    if band is not None:
        b = np.zeros(14); b[band] = 1.0; kw = dict(isolvar=3, bndsolvar=b)
    rad = RRTMG_SW(state=STATE, specific_humidity=q, absorber_vmr=AB, cldfrac=CLD, clwp=CLD * lwp / CLD.sum(),
                   r_liq=np.where(CLD > 0, re, 10.), coszen=mu, insolation=S0 * mu,
                   aldif=.06, aldir=.06, asdif=.06, asdir=.06, icld=1, irng=0, **kw)
    rad.compute_diagnostics()
    return float(rad.SW_flux_up[0])


def lwp_for_band8(target, re, mu, q, lo=0.5, hi=2000.0):
    """Bisection on LWP so that band-8 reflected flux equals target (monotonic in LWP)."""
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        if flux_up(mid, re, mu, q, band=8) < target:
            lo = mid
        else:
            hi = mid
    return np.sqrt(lo * hi)


def main():
    res = {"grid": [], "notes": __doc__}
    for qname, qfac in [("manabe", 1.0), ("dry0.6", 0.6)]:
        q = Q0 * qfac
        q_wv = q * np.where(LEV < 850, 1.07, 1.0)
        for tau in (2, 5, 10, 20):
            lwp0 = tau * 2 * 1000.0 * RE0 * 1e-6 / 3 * 1000.0           # g m-2 starting guess, tau = 3 LWP / (2 rho_w r_e)
            for mu in (0.3, 0.5, 0.7, 0.9):
                b8 = flux_up(lwp0, RE0, mu, q, band=8)
                R0 = flux_up(lwp0, RE0, mu, q)
                lwp_re = lwp_for_band8(b8, RE0 + 1.0, mu, q)
                dR_re = flux_up(lwp_re, RE0 + 1.0, mu, q) - R0
                lwp_wv = lwp_for_band8(b8, RE0, mu, q_wv)
                dR_wv = flux_up(lwp_wv, RE0, mu, q_wv) - R0
                dR_re_naive = flux_up(lwp0 * (RE0 + 1) / RE0, RE0 + 1.0, mu, q) - R0   # nominal-tau (formula) constraint
                row = {"profile": qname, "tau": tau, "mu": mu, "R0_frac": R0 / (S0 * mu),
                       "dR_dre_frac_per_um": dR_re / (S0 * mu), "dR_dre_naive_frac_per_um": dR_re_naive / (S0 * mu),
                       "dR_dWV7pct_frac": dR_wv / (S0 * mu), "lwp_ratio_re": lwp_re / (lwp0 * (RE0 + 1) / RE0)}
                res["grid"].append(row)
                print(f"{qname:7s} tau {tau:2d} mu {mu:.1f}: R/S {row['R0_frac']:.3f}  dR/dre {100*row['dR_dre_frac_per_um']:+.3f} %/um "
                      f"(naive {100*row['dR_dre_naive_frac_per_um']:+.3f})  dR/dWV(+7%) {100*row['dR_dWV7pct_frac']:+.3f} %", flush=True)
    out = ROOT / "outputs" / "p1d"; out.mkdir(parents=True, exist_ok=True)
    (out / "rt_sensitivities.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
