"""Directional nested GC, residual-orthogonalized GG, and validated BC tests."""
import numpy as np
from scipy import linalg, stats

from prepare import CFG, FS

BC_FREQ = np.arange(1, 50) * FS / 100
ALPHA = CFG["alpha"]
BANDS = dict(broadband=[0, FS / 2]) | CFG["bands_hz"]


def design(d, p):
    targets = d[p:]
    lagged = np.column_stack([d[p-i:len(d)-i] for i in range(1, p + 1)])
    return targets, np.column_stack((np.ones(len(targets)), lagged))


def fit_var(d, p, diagnostics=False):
    y, X = design(d, p)
    n = len(y)
    den = n - X.shape[1]
    gram = X.T @ X
    cholesky = linalg.cho_factor(gram)
    w = linalg.cho_solve(cholesky, X.T @ y)
    residual = y - X @ w
    S = residual.T @ residual / den
    inv = linalg.cho_solve(cholesky, np.eye(len(gram)))
    out = {"p": p, "n_rows": n, "coefficients": w, "sigma": S, "inv": inv, "den": den}
    coef = w[1:].reshape(p, 2, 2).transpose(0, 2, 1)
    companion = np.zeros((2*p, 2*p))
    companion[:2] = np.hstack(coef)
    companion[2:, :-2] = np.eye(2*p-2)
    out["max_root"] = float(np.max(np.abs(linalg.eigvals(companion))))
    out["innovations_r"] = S[0, 1] / np.sqrt(S[0, 0] * S[1, 1])
    if diagnostics:
        h = max(40, p + 8)
        c0 = residual.T @ residual / n
        c0inv = np.linalg.inv(c0)
        corr = [residual[j:].T @ residual[:-j] / n for j in range(1, h + 1)]
        Q = n*n*sum(np.trace(c.T @ c0inv @ c @ c0inv) / (n-j)
                    for j, c in enumerate(corr, start=1))
        out["portmanteau_p"] = stats.chi2.sf(Q, 4 * (h - p))
        out["portmanteau_lags"] = h

    for src, tgt in ((0, 1), (1, 0)):
        use = np.arange(1 + tgt, 2*p + 1, 2)
        smaller = np.r_[0, use]
        X0 = X[:, smaller]
        w0 = linalg.solve(X0.T @ X0, X0.T @ y[:, tgt], assume_a="pos")
        e0 = y[:, tgt] - X0 @ w0
        rss0, rss1 = e0 @ e0, residual[:, tgt] @ residual[:, tgt]
        g = float(np.log(rss0 / rss1))
        f = (rss0 / rss1 - 1) * den / p
        out[(src, tgt)] = dict(gc_strength=g, gc_F=f, gc_p=float(stats.f.sf(f, p, den)))
    return out


def spectral(fit, hz):
    p = fit["p"]
    phase = np.exp(-2j * np.pi * np.outer(np.arange(1, p+1), hz / FS))
    b = fit["coefficients"][1:].reshape(p, 4).T
    h11, h12, h21, h22 = (np.array([1, 0, 0, 1])[:, None] - b @ phase)[[3, 2, 1, 0]]
    h12, h21 = -h12, -h21
    s = fit["sigma"]
    r21 = np.abs(h21)**2 * s[0, 0] / (np.abs(h22+h21*s[0, 1]/s[1, 1])**2 * s[1, 1])
    r12 = np.abs(h12)**2 * s[1, 1] / (np.abs(h11+h12*s[0, 1]/s[0, 0])**2 * s[0, 0])
    rho2 = fit["innovations_r"]**2
    return [np.log1p((1-rho2)*v) for v in (r21, r12)]


def bc_test(fit, source, target):
    p = fit["p"]
    idx = np.arange(1 + source, 2*p+1, 2)
    w = fit["coefficients"][idx, target]
    cov = fit["inv"][np.ix_(idx, idx)] * fit["sigma"][target, target]
    if p <= 2:
        f = w @ linalg.solve(cov, w, assume_a="pos") / p
        return np.full(len(BC_FREQ), stats.f.sf(f, p, fit["den"]))
    theta = 2*np.pi*np.outer(BC_FREQ / FS, np.arange(1, p+1))
    R = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    diff = R @ w
    s = R @ cov @ R.transpose(0, 2, 1)
    f = (np.linalg.solve(s, diff[..., None])[..., 0] * diff).sum(axis=1) / 2
    return np.minimum(1, stats.f.sf(f, 2, fit["den"]) * len(BC_FREQ))


def var_outputs(d, p, observed):
    fit = fit_var(d, p, diagnostics=observed)
    grid = np.unique(np.r_[np.linspace(0, FS/2, 321), *map(np.asarray, BANDS.values())])
    curves = spectral(fit, grid)
    rows = []
    for ix, (src, tgt, direction) in enumerate(((0, 1, "forward"), (1, 0, "reverse"))):
        row = fit[(src, tgt)]
        row.update(direction=direction, var_order=p, regression_rows=fit["n_rows"], max_root=fit["max_root"],
                   innovation_r=fit["innovations_r"], instantaneous_r=float(np.corrcoef(d.T)[0, 1]))
        if observed:
            row.update(portmanteau_p=fit["portmanteau_p"], portmanteau_lags=fit["portmanteau_lags"])
        p_adj = bc_test(fit, src, tgt) if observed else None
        strengths = curves[ix]
        for band, (lo, hi) in BANDS.items():
            mask = (grid >= lo) & (grid <= hi)
            g = np.trapezoid(strengths[mask], grid[mask]) / (hi-lo)
            part = dict(band=band, gg_mean=float(g))
            if observed:
                bins = p_adj[(BC_FREQ >= lo) & (BC_FREQ <= hi)]
                part.update(gg_peak_hz=float(grid[mask][np.argmax(strengths[mask])]),
                            bc_min_p=float(bins.min()), bc_flag=bool(np.any(bins <= ALPHA)),
                            bc_bins=len(bins), gc_flag=row["gc_p"] <= ALPHA)
            rows.append(row | part)
    return rows, grid, curves
