"""Figure: can a CERES spectral-calibration residual produce the fixed-tau low-cloud dimming? (P1-H)

Panels (95 % CIs from the saved results; nothing is recomputed here):
  a  observed low - DCC versus clear - DCC contrast in Q645 (outputs/p1f/<sat>[_tag].json), against the
     calibration-only prediction low - DCC = kappa * (clear - DCC): the spectral kappa range over loss shapes S1-S4
     (outputs/p1h/<sat>.json) and the post-hoc zero-offset kappa (outputs/p1h/offset_posthoc.json)
  b  C = share of the low - DCC contrast such a residual can explain, per satellite and specification: spectral
     (pre-registered; point = middle of the S1-S4 range, bar = widest CI over shapes) and zero offset (post-hoc)
Output: outputs/figures/fig_spectral_closure.{png,pdf}
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from darkening.config import OUT

SAT = {"aqua": ("Aqua", "#2a78d6", "o"), "terra": ("Terra", "#eb6834", "s")}
SPEC = {"": "pre-registered", "_season": "bin × month", "_to2019": "2003–2019"}
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load(p):
    return json.loads((OUT / p).read_text())


def style(ax, title):
    ax.set_facecolor(SURF)
    ax.set_title(title, loc="left", fontsize=9, color=INK)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=7, length=0)


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.8), facecolor=SURF, gridspec_kw={"width_ratios": [1.1, 1]})
    style(a, "a  low-cloud contrast vs clear-ocean contrast (Q645)")
    kap = [v["kappa"] for s in SAT for k, v in load(f"p1h/{s}.json")["metrics"]["Q0645"].items() if k != "decision"]
    koff = [load("p1h/offset_posthoc.json")[s]["kappa_offset"] for s in SAT]
    xs = [-2.0, 0.0]
    a.fill_between(xs, [min(kap) * x for x in xs], [max(kap) * x for x in xs], color=MUTED, alpha=0.25, lw=0,
                   label=f"spectral residual, κ = {min(kap):.2f}–{max(kap):.2f}")
    a.plot(xs, [max(koff) * x for x in xs], color=MUTED, ls="--", lw=1, label=f"zero-offset drift, κ ≈ {max(koff):.2f} (post-hoc)")
    a.plot(xs, xs, color=MUTED, ls=":", lw=1, label="low dims as much as clear ocean")
    for s, (name, c, m) in SAT.items():
        for tag, spec in SPEC.items():
            f = load(f"p1f/{s}{tag}.json")
            x, y = f["clear-dcc_Q0645"], f["low-dcc_Q0645"]
            xv, yv = x["pct_per_decade"], y["pct_per_decade"]
            main = tag == ""
            a.errorbar(xv, yv, xerr=[[xv - x["ci95"][0]], [x["ci95"][1] - xv]], yerr=[[yv - y["ci95"][0]], [y["ci95"][1] - yv]],
                       fmt=m, color=c, mfc=c if main else SURF, ms=6 if main else 4.5, mec=c, elinewidth=1.4 if main else 0.8,
                       alpha=1 if main else 0.8, capsize=0, label=f"{name}, {spec}" if main else None)
    a.axhline(0, color=MUTED, lw=0.8); a.axvline(0, color=MUTED, lw=0.8)
    a.set_xlim(-2.0, 0.1); a.set_ylim(-1.1, 0.1)
    a.set_xlabel("clear ocean − DCC (% per decade)", color=MUTED, fontsize=8)
    a.set_ylabel("low cloud − DCC, fixed τ (% per decade)", color=MUTED, fontsize=8)
    a.legend(loc="lower right", fontsize=6.5, frameon=False, labelcolor=INK)

    style(b, "b  share of the low-cloud contrast a calibration residual explains")
    ys, labels = [], []
    for i, (s, (name, c, m)) in enumerate(SAT.items()):
        for j, (tag, spec) in enumerate(SPEC.items()):
            y = -(i * 3.6 + j)
            r = {k: v for k, v in load(f"p1h/{s}{tag}.json")["metrics"]["Q0645"].items() if k != "decision"}
            cs = [v["C"] for v in r.values()]; mid = (min(cs) + max(cs)) / 2
            lo, hi = min(v["ci95"][0] for v in r.values()), max(v["ci95"][1] for v in r.values())
            b.errorbar(mid, y + 0.15, xerr=[[mid - lo], [hi - mid]], fmt=m, color=c, ms=6, mec=SURF, elinewidth=1.6, capsize=0)
            o = load(f"p1h/offset_posthoc{tag}.json")[s]["Q0645"]
            b.errorbar(o["C"], y - 0.2, xerr=[[o["C"] - o["ci95"][0]], [o["ci95"][1] - o["C"]]], fmt=m, color=c, mfc=SURF,
                       ms=5, mec=c, elinewidth=0.9, capsize=0)
            ys.append(y); labels.append(f"{name}, {spec}")
    b.axvline(0.5, color=MUTED, lw=0.8, ls="--"); b.axvline(1.0, color=MUTED, lw=0.8)
    b.text(0.51, 0.6, "decision threshold", color=MUTED, fontsize=6.5); b.text(1.01, 0.6, "full closure", color=MUTED, fontsize=6.5)
    b.set_yticks(ys); b.set_yticklabels(labels, fontsize=7, color=INK)
    b.set_xlim(0, 1.15); b.set_ylim(min(ys) - 0.8, 1.0)
    b.set_xlabel("C (filled: spectral residual, pre-registered; open: zero offset, post-hoc)", color=MUTED, fontsize=7)
    b.spines["left"].set_visible(False)
    fig.tight_layout()
    out = OUT / "figures"; out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_spectral_closure.{ext}", dpi=200, facecolor=SURF)
    print("wrote", out / "fig_spectral_closure.png")


if __name__ == "__main__":
    main()
