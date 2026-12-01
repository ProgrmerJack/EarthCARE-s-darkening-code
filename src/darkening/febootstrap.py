"""Fixed-effects trend slopes with a by-year block bootstrap, computed from per-(bin, year) sufficient statistics.

The slope of y on decimal year t with bin fixed effects (weights w = footprint counts), optionally controlling for a
covariate c, depends on the data only through within-bin weighted cross-products. Resampling years with replacement
(the by-year block bootstrap of scripts/p1e_ssf_test.py) multiplies each year's contribution to those sums by how
often the year is drawn, so a bootstrap draw is a matrix-vector product instead of a re-concatenation of the data.
Identical to re-fitting on the resampled rows (checked in scripts/p1e_diag_components.py against fe_slope_fast).
"""
import numpy as np
import pandas as pd

T0 = 2012.0                       # centring of decimal year (numerical conditioning only)


class FEStats:
    def __init__(self, g, var, cov=None, years=None):
        """g: rows of (bin, yr, year, n, var[, cov]) — one row per bin-day, as built by p1e prepare().
        years: common year axis (so several samples can share one set of bootstrap draws); default = years in g."""
        wcol = f"n_{var}" if f"n_{var}" in g else "n"        # per-variable valid counts when available
        d = pd.DataFrame({"bin": g["bin"].values, "yr": g["yr"].values, "w": g[wcol].values.astype(float),
                          "t": g["year"].values - T0, "y": g[var].values})
        d["c"] = g[cov].values if cov else 0.0
        d = d[np.isfinite(d.y) & np.isfinite(d.c) & (d.w > 0)]
        for a, b in [("t", "t"), ("t", "y"), ("t", "c"), ("c", "c"), ("c", "y")]:
            d[a + b] = d.w * d[a] * d[b]
        for a in ("t", "y", "c"):
            d["s" + a] = d.w * d[a]
        cols = ["w", "st", "sy", "sc", "tt", "ty", "tc", "cc", "cy"]
        agg = d.groupby(["bin", "yr"])[cols].sum()
        self.years = np.array(sorted(d.yr.unique()) if years is None else years)
        full = pd.MultiIndex.from_product([agg.index.levels[0], self.years], names=["bin", "yr"])
        agg = agg.reindex(full, fill_value=0.0)
        nb, ny = len(agg.index.levels[0]), len(self.years)
        self.S = {k: agg[k].values.reshape(nb, ny) for k in cols}      # [bin, year]
        self.cov = cov is not None

    def slope(self, m=None):
        """Slope per year for year multiplicities m (None = the observed sample)."""
        m = np.ones(len(self.years)) if m is None else m
        s = {k: v @ m for k, v in self.S.items()}
        W = np.where(s["w"] > 0, s["w"], np.inf)
        ctt = (s["tt"] - s["st"] ** 2 / W).sum(); cty = (s["ty"] - s["st"] * s["sy"] / W).sum()
        if not self.cov:
            return float(cty / ctt)
        ctc = (s["tc"] - s["st"] * s["sc"] / W).sum(); ccc = (s["cc"] - s["sc"] ** 2 / W).sum()
        ccy = (s["cy"] - s["sc"] * s["sy"] / W).sum()
        return float(np.linalg.solve([[ctt, ctc], [ctc, ccc]], [cty, ccy])[0])

    def multiplicities(self, rng, nboot):
        """Year-count vectors for nboot by-year resamples (same draws as rng.choice(years, len(years)))."""
        idx = {y: i for i, y in enumerate(self.years)}
        out = np.zeros((nboot, len(self.years)))
        for b in range(nboot):
            for y in rng.choice(self.years, len(self.years), replace=True):
                out[b, idx[y]] += 1
        return out


class FEMulti:
    """Weighted within-bin (fixed-effects) least squares of y on several regressors, from per-(bin, year) sums of
    w, w*x_i and w*x_i*x_j, so by-year bootstrap draws are again matrix-vector products. Column 0 of `cols` is y."""

    def __init__(self, g, cols, years):
        X = np.column_stack([g[c].values for c in cols]).astype(float)
        if "year" in cols:
            X[:, cols.index("year")] -= T0
        w = g["n"].values.astype(float)
        keep = np.isfinite(X).all(1)                    # complete cases for the joint regression
        X, w, g = X[keep], w[keep], g[keep]
        k = X.shape[1]
        feats = np.column_stack([w, w[:, None] * X] + [(w * X[:, i] * X[:, j])[:, None] for i in range(k) for j in range(k)])
        d = pd.DataFrame(feats); d["bin"] = g["bin"].values; d["yr"] = g["yr"].values
        agg = d.groupby(["bin", "yr"]).sum()
        full = pd.MultiIndex.from_product([agg.index.levels[0], years], names=["bin", "yr"])
        A = agg.reindex(full, fill_value=0.0).values.reshape(len(agg.index.levels[0]), len(years), -1)
        self.A, self.k, self.cols = A, k, list(cols)                 # [bin, year, feature]

    def cov(self, m=None):
        """Pooled within-bin weighted cross-product matrix for year multiplicities m."""
        m = np.ones(self.A.shape[1]) if m is None else m
        s = np.einsum("byf,y->bf", self.A, m)
        k = self.k; W = np.where(s[:, 0] > 0, s[:, 0], np.inf)
        S1 = s[:, 1:1 + k]; S2 = s[:, 1 + k:].reshape(-1, k, k)
        return (S2 - S1[:, :, None] * S1[:, None, :] / W[:, None, None]).sum(0)

    def solve(self, y, xs, m=None):
        """Coefficients of y on xs (names) with bin fixed effects."""
        C = self.cov(m); iy = self.cols.index(y); ix = [self.cols.index(x) for x in xs]
        return np.linalg.solve(C[np.ix_(ix, ix)], C[ix, iy])
