"""G94 (docs/analysis_plan.md, pre-registered 2026-11-25T05:56:38Z; descriptive, no decision; registration committed in 5733f5b before this
script): per-kelvin values of the G88 components and G92 residuals (HadCRUT5 GMST trend over Jul 2003-Jun 2024, G13), and the G23
perfect-model mean error with and without EIS. The per-model zonal correlation is not computed: G23 stores no box-level E_m maps.
.venv/bin/python scripts/cloud_attribution/g94_energy_budget_fork.py -> outputs/g94/result.json
"""
import json, sys
from pathlib import Path
sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from darkening.config import OUT  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g94"; OD.mkdir(parents=True, exist_ok=True)
gm = json.loads((OUT / "g13" / "allcloud.json").read_text())["gmst_trend_K_per_dec"]["hadcrut5"]["slope"]
g88 = json.loads((OUT / "g88" / "result.json").read_text())["groups"]
g92 = json.loads((OUT / "g92" / "result.json").read_text())
p = json.loads((OUT / "g23" / "perfect_model.json").read_text())
perK = lambda x: x / gm
res = {"registration": "G94 (descriptive)", "gmst_trend_K_per_dec": gm,
       "g88_per_K": {g: {q: perK(v[q]["mean"]) for q in ("feedback", "aerosol", "unforced", "total")} for g, v in g88.items()},
       "unforced_shift_sounder_minus_sonde": {"W_m2_dec": g88["sounders"]["unforced"]["mean"] - g88["sonde_consistent"]["unforced"]["mean"],
                                              "per_K": perK(g88["sounders"]["unforced"]["mean"] - g88["sonde_consistent"]["unforced"]["mean"])},
       "g88_lowcloud_residual_after_ghg": {"W_m2_dec": g92["low_cloud"]["no_drift"]["residual_mean"], "per_K": perK(g92["low_cloud"]["no_drift"]["residual_mean"])},
       "g92_allcloud_residual": {k: {"W_m2_dec": g92["all_cloud"][k]["residual_member_mean"], "per_K": perK(g92["all_cloud"][k]["residual_member_mean"])}
                                 for k in ("no_drift", "primary_IAP", "largest_variant")},
       "g23_mean_error": {b: {"with_EIS": p["primary"][b]["mean_E"], "without_EIS": p["sensitivities"]["five_noEIS"]["bands"][b]["mean_E"],
                              "z_with": p["primary"][b]["z"], "z_without": p["sensitivities"]["five_noEIS"]["bands"][b]["z"]} for b in ("40-60S", "40-60N")},
       "not_computed": "per-model zonal correlation of E_m with own EIS excess: G23 stores no box-level E_m maps (would require rerunning G23)"}
(OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
runlog.write(OD, {"inputs": ["outputs/g13/allcloud.json", "outputs/g88/result.json", "outputs/g92/result.json", "outputs/g23/perfect_model.json"]}, {})
