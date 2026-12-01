"""Figure: process budget of the 2003-2022 absorbed-shortwave trend (P1-C), with the fixed-tau terms that the
footprint tests show are not separable from CERES-MODIS relative calibration marked.

Source: outputs/p1c/sw_budget.json (Terra+Aqua FBCT, Jul 2003 - Apr 2022, 60S-60N, global-scaled; nothing recomputed).
Bars: trend in W m-2 per decade (positive = more absorbed SW) with 95 % CIs. Colour = cloud-top level (validated
categorical slots 7, 5, 4 of the dataviz reference palette, distinct from the satellite colours of the footprint
figure); totals and clear-sky in neutral grey; brightness bars hatched (texture = second encoding, and marks the
terms built from CERES + MODIS that P1-E/P1-F could not separate from relative calibration).
Output: outputs/figures/fig_budget.{png,pdf}
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from darkening.config import OUT

LEVEL = {"low": "#6250d6", "mid": "#e87ba4", "high": "#eda100"}
GREY, INK, MUTED, GRID, SURF = "#8a8984", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def main():
    b = json.loads((OUT / "p1c" / "sw_budget.json").read_text())
    rows = [("EBAF absorbed SW (check)", b["ebaf_absorbed_sw_check"], GREY, ""),
            ("FBCT total", b["total"], GREY, ""),
            ("clear-sky", b["clear_sky"], GREY, "")]
    for lev in ("low", "mid", "high"):
        rows.append((f"{lev} cloud: cover / type mix", b[f"amount_{lev}"], LEVEL[lev], ""))
    for lev in ("low", "mid", "high"):
        rows.append((f"{lev} cloud: brightness at fixed type", b[f"brightness_{lev}"], LEVEL[lev], "////"))
    rows.append(("closure residual", b["residual"], GREY, ""))
    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor=SURF); ax.set_facecolor(SURF)
    n = len(rows)
    for i, (label, r, c, hatch) in enumerate(rows):
        y = n - 1 - i
        ax.barh(y, r["slope"], height=0.62, color=c, edgecolor=SURF if not hatch else c, hatch=hatch,
                lw=0 if not hatch else 0.0, alpha=1.0 if not hatch else 0.85)
        ax.errorbar(r["slope"], y, xerr=r["ci95"], color=INK, lw=1.1, capsize=0)
        ax.text(max(r["slope"] + r["ci95"], 0) + 0.015, y, f"{r['slope']:+.2f}", va="center", fontsize=7, color=MUTED)
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8, color=INK)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("absorbed shortwave trend, 2003–2022 (W m$^{-2}$ per decade, 60° S–60° N, global-scaled)", fontsize=8, color=MUTED)
    ax.set_title("Process budget of the darkening (CERES FluxByCldTyp, Terra+Aqua)", loc="left", fontsize=9, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=7, length=0)
    ax.text(0.99, 0.02, "hatched: built from CERES + MODIS at fixed retrieved type;\nnot separable from relative calibration (P1-E/F)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=MUTED)
    fig.tight_layout()
    out = OUT / "figures"; out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_budget.{ext}", dpi=200, facecolor=SURF)
    print("wrote", out / "fig_budget.png")


if __name__ == "__main__":
    main()
