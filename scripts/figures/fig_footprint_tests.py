"""Figure: CERES footprint tests of the fixed-tau low-cloud dimming, and the MODIS N_d cross-check.

Panels (95 % CIs from the saved results; nothing is recomputed here):
  a  fixed-tau trend of CERES broadband albedo by scene class, Aqua and Terra (outputs/p1e/*_components.json,
     outputs/p1f/aqua.json for clear ocean)
  b  low - DCC contrasts at fixed tau (albedo A, CERES/imager ratio Q645) for Aqua, Terra, NOAA-20
  c  ocean N_d trends 2012-2023 from the MODIS-VIIRS continuity product: Aqua MODIS vs SNPP VIIRS (same algorithm,
     same 13:30 orbit; pre-registered P1-G), with operational Terra MODIS as context (outputs/p1g/nd_continuity.json)
Palette: validated categorical slots 1-3 (dataviz reference palette); marker shape is a second encoding.
Output: outputs/figures/fig_footprint_tests.{png,pdf}
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from darkening.config import OUT

SAT = {"Aqua": ("#2a78d6", "o"), "Terra": ("#eb6834", "s"), "NOAA-20": ("#1baf7a", "D"), "SNPP": ("#eda100", "^")}
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load(p):
    f = OUT / p
    return json.loads(f.read_text()) if f.exists() else None


def ci(rec):
    v = rec["pct_per_decade"]; lo, hi = rec.get("ci95") or rec.get("ci95_pct_per_decade")
    return v, v - lo, hi - v


def dots(ax, rows, title):
    """rows: list of (label, {sat: rec}). One row per label, sats offset vertically."""
    ys = []
    for i, (label, recs) in enumerate(rows):
        y0 = len(rows) - 1 - i; ys.append(y0)
        for j, (sat, rec) in enumerate(recs.items()):
            if rec is None:
                continue
            v, el, eh = ci(rec); y = y0 + (0.18 if len(recs) > 1 else 0) - 0.36 * j / max(1, len(recs) - 1)
            c, m = SAT[sat]
            ax.errorbar(v, y, xerr=[[el], [eh]], fmt=m, color=c, ms=6, mec=SURF, mew=1.2, elinewidth=1.6, capsize=0)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], color=INK, fontsize=8)
    ax.set_xlabel("trend (% per decade)", color=MUTED, fontsize=8)
    ax.set_title(title, loc="left", fontsize=9, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=7, length=0)


def main():
    aq, te, n2 = load("p1e/ssf_aqua_components.json"), load("p1e/ssf_terra_components.json"), load("p1e/ssf_n20_components.json")
    fa, ft = load("p1f/aqua.json"), load("p1f/terra.json")
    g = load("p1g/nd_continuity.json")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), facecolor=SURF, gridspec_kw={"width_ratios": [1, 1, 1]})
    for ax in axes:
        ax.set_facecolor(SURF)
    dots(axes[0], [("clear ocean", {"Aqua": fa and fa["clear_ln_A"], "Terra": ft and ft["clear_ln_A"]}),
                   ("low liquid cloud", {"Aqua": aq["low_ln_A_fixtau"], "Terra": te["low_ln_A_fixtau"]}),
                   ("deep convective\n(calibration anchor)", {"Aqua": aq["dcc_ln_A_fixtau"], "Terra": te["dcc_ln_A_fixtau"]})],
         "a  CERES albedo at fixed optical depth")
    dots(axes[1], [("low − DCC, albedo", {"Aqua": aq["diff_ln_A_fixtau"], "Terra": te["diff_ln_A_fixtau"], "NOAA-20": n2["diff_ln_A_fixtau"]}),
                   ("low − DCC, CERES/imager", {"Aqua": aq["diff_Q645_fixtau"], "Terra": te["diff_Q645_fixtau"], "NOAA-20": n2["diff_Q645_fixtau"]})],
         "b  low-cloud-specific contrast")
    nd = lambda r: {"pct_per_decade": r["pct_per_decade"],
                    "ci95": [r["pct_per_decade"] - r["ci95_halfwidth"], r["pct_per_decade"] + r["ci95_halfwidth"]]}
    dots(axes[2], [("N_d, standard retrieval", {"Aqua": nd(g["cldprop_aqua_standard"]), "SNPP": nd(g["cldprop_snpp_standard"]),
                                                 "Terra": nd(g["mod08_m3_standard"])}),
                   ("N_d, 3.7 µm retrieval", {"Aqua": nd(g["cldprop_aqua_re37"]), "SNPP": nd(g["cldprop_snpp_re37"]),
                                               "Terra": nd(g["mod08_m3_re37"])})],
         "c  ocean droplet number, 2012–2023")
    handles = [plt.Line2D([], [], marker=m, color=c, ls="", ms=6, mec=SURF, label=s) for s, (c, m) in SAT.items()]
    fig.legend(handles=handles, loc="upper right", ncol=4, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = OUT / "figures"; out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_footprint_tests.{ext}", dpi=200, facecolor=SURF)
    print("wrote", out / "fig_footprint_tests.png")


if __name__ == "__main__":
    main()
