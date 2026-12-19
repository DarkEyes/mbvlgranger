"""MB-VLGC as a model selection framework (H0 to H3).

Models for "X causes Y". Every model is a regression on the unfiltered target:
  H0  target lags only;
  H1  H0 + fixed lags of X (normal Granger causality); two variants, lags 1..p and lags 1..min(hmax, 60);
  H2  H0 + aligned terms of X with one delay path (Variable-Lag Granger causality);
  H3  H0 + aligned terms of X per octave band (multi-band).
An aligned term is s * x_b(t - d_t). The delay d_t >= 1 is learned from data before t only, by online
DTW or by trailing cross-correlation. The sign s is fixed from the first half.

Model choice (Step B): out-of-sample residual inside the first half of the record. The first half is
cut into four blocks. A block is predicted from the other three. Alignment type, window, and bands are
chosen on blocks 1 and 3. The two H1 variants, H2, and H3 are then compared on blocks 2 and 4.
The model with the minimum residual is selected.

Causation (Step A), tested on the second half only. "X causes Y" if one of three tests rejects:
  H1 with lags 1..p against H0, Clark-West test, level 0.0125;
  H1 with lags 1..min(hmax, 60) against H0, Clark-West test, level 0.0125;
  the better of H2 and H3 against 39 circularly shifted copies of X, level 0.025. The out-of-sample gain
  of the real source must exceed the gain of every copy. The copies use the same alignment types,
  windows, and bands as the real source. This test runs only when both H1 tests fail.
The levels add up to 0.05. Hence the framework detects whatever normal Granger causality detects at
level 0.0125, plus the relations that only an aligned model captures.

The only user input is hmax, the maximum delay in samples.
"""
import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats

import mbvlgc_v2 as v2
from mbvlgc_v3 import oos

Q = v2.Q
WINDOWS = (50, 150, 450)
N_SURR = 39

_C = r"""
#include <math.h>
void odtw(const double* y, const double* x, int n, int H, double lam, double s, int* lag) {
    double prev[H + 2], cur[H + 2];
    const double big = 1e18;
    for (int k = 0; k <= H + 1; k++) prev[k] = 0.0;
    prev[0] = big; prev[H + 1] = big;
    for (int i = 0; i < n; i++) {
        int kmax = i < H ? i : H;
        if (kmax < 1) { lag[i] = 1; continue; }
        for (int k = 0; k <= H + 1; k++) cur[k] = big;
        double run = big; double best = big; int arg = 1;
        for (int k = kmax; k >= 1; k--) {
            double d = y[i] - s * x[i - k];
            double m = prev[k] < prev[k - 1] ? prev[k] : prev[k - 1];
            run = d * d + lam * (m < run ? m : run);
            cur[k] = run;
        }
        for (int k = 1; k <= kmax; k++) if (cur[k] < best) { best = cur[k]; arg = k; }
        lag[i] = arg;
        for (int k = 0; k <= H + 1; k++) prev[k] = cur[k];
        prev[0] = big;
    }
}
"""


def _load_c():
    try:
        d = Path(tempfile.gettempdir()) / "mbvlgc_odtw"
        d.mkdir(exist_ok=True)
        so = d / "odtw.so"
        if not so.exists():
            (d / "odtw.c").write_text(_C)
            subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", str(so), str(d / "odtw.c")],
                           check=True, capture_output=True)
        lib = ctypes.CDLL(str(so))
        lib.odtw.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
                             ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_int)]
        return lib
    except Exception:
        return None


_LIB = _load_c()


def online_dtw(yb, xb, H, lam, s):
    """Past-only DTW delay path d_t in [1, H]. Uses compiled C when gcc is available."""
    n = len(yb)
    if _LIB is None:
        return v2.online_dtw(yb, xb, H, lam, np.full(n, s))
    yb = np.ascontiguousarray(yb, float)
    xb = np.ascontiguousarray(xb, float)
    lag = np.zeros(n, dtype=np.int32)
    dp = ctypes.POINTER(ctypes.c_double)
    _LIB.odtw(yb.ctypes.data_as(dp), xb.ctypes.data_as(dp), n, int(H), float(lam), float(s),
              lag.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    return np.r_[1, lag[:-1]].astype(int)


def lagged_stack(xb, H):
    n = len(xb)
    X = np.zeros((n, H))
    for k in range(1, H + 1):
        X[k:, k - 1] = xb[:n - k]
    return X


def rolling_corr(y, Xk, W):
    """corr over the window [t-W+1, t] of y(u) with x(u-k), for every t and every lag k."""
    def rs(a):
        c = np.cumsum(a, axis=0)
        out = c.copy()
        out[W:] = c[W:] - c[:-W]
        return out
    n = len(y)
    cnt = np.minimum(np.arange(1, n + 1), W)[:, None].astype(float)
    yc = y[:, None]
    sx, sy, sxx, syy, sxy = rs(Xk), rs(np.broadcast_to(yc, Xk.shape)), rs(Xk * Xk), rs(np.broadcast_to(yc * yc, Xk.shape)), rs(Xk * yc)
    cov = sxy - sx * sy / cnt
    den = (sxx - sx * sx / cnt) * (syy - sy * sy / cnt)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(den > 1e-12, cov / np.sqrt(np.maximum(den, 1e-300)), 0.0)
    c[:max(10, W // 2)] = 0.0
    return c


def first_half_sign(y, Xk, half):
    a, b = y[:half], Xk[:half]
    a = a - a.mean()
    b = b - b.mean(axis=0)
    cc = (a @ b) / np.sqrt((a @ a) * (b * b).sum(axis=0) + 1e-300)
    return 1.0 if cc[int(np.argmax(np.abs(cc)))] >= 0 else -1.0


def component(v, band, fs):
    """Causally filtered component (standardized) and the filter delay at the band center."""
    if band is None:
        return v2.std(v), 0.0
    c, g = v2.causal_band(v, band, fs)
    return v2.std(c), g


def terms_from_path(xb, d, s):
    n = len(xb)
    a = s * xb[np.clip(np.arange(n) - d, 0, None)]
    return np.column_stack([np.r_[np.zeros(i), a[:n - i]] for i in range(Q)])


def aligned(y, x, band, fs, hmax, half, align, w):
    """Aligned terms of one component for one alignment type and window."""
    xb, g = component(x, band, fs)
    Xk = lagged_stack(xb, hmax)
    if align == "ccf":
        s = first_half_sign(y, Xk, half)
        best = np.argmax(s * rolling_corr(y, Xk, w), axis=1)
        d = np.r_[1, best[:-1] + 1]
    else:
        yb, _ = component(y, band, fs)
        s = first_half_sign(yb, Xk, half)
        d = np.clip(online_dtw(yb, xb, hmax, 1 - 1 / w, s) - int(round(g)), 1, hmax)
    return terms_from_path(xb, d, s), d


def _sse(Xa, ya, Xb, yb):
    beta, *_ = np.linalg.lstsq(Xa, ya, rcond=None)
    r = yb - Xb @ beta
    return float(r @ r)


def _prepare(x, y, hmax):
    n = len(y)
    half = n // 2
    x = (x - x[:half].mean()) / x[:half].std()
    y = (y - y[:half].mean()) / y[:half].std()
    return x, y, n, half


def mbvlgc(source, target, fs=1.0, hmax=25, n_surr=N_SURR, seed=0):
    x, y, n, half = _prepare(np.asarray(source, float), np.asarray(target, float), hmax)
    windows = sorted({min(w, n // 4) for w in WINDOWS})
    L = min(hmax, 60)
    p = v2.select_order(x[:half], y[:half], min(25, hmax))
    start = max(p, L, Q) + hmax + max(windows) // 2
    rows = np.arange(start, n)
    tgt = y[rows]
    X0 = np.hstack([np.ones((len(rows), 1)), v2.lag_matrix(y, p)[rows - p]])
    first = len(rows) // 2
    cuts = np.linspace(0, first, 5).astype(int)
    idx = np.arange(first)

    def cv(X, blocks):
        """Squared forecast error on the given blocks of the first half; each fit uses the other blocks."""
        total = 0.0
        for k in blocks:
            ev = (idx >= cuts[k]) & (idx < cuts[k + 1])
            total += _sse(X[:first][~ev], tgt[:first][~ev], X[:first][ev], tgt[:first][ev])
        return total

    def best_candidate(band):
        best = None
        for align in ("ccf", "odtw"):
            for w in windows:
                t, d = aligned(y, x, band, fs, hmax, half, align, w)
                t = t[rows]
                sc = cv(np.hstack([X0, t]), (0, 2))
                if best is None or sc < best[0]:
                    best = (sc, align, w, t, d)
        return best

    base = cv(X0, (0, 2))
    bb = best_candidate(None)
    bands, _, _ = v2.octave_bands(n, fs, hmax, "hmax")
    per_band = [(band,) + best_candidate(band) for band in bands]
    kept = [c for c in per_band if c[1] < base] or [min(per_band, key=lambda c: c[1])]
    designs = {"H1_short": np.hstack([X0, v2.lag_matrix(x, p)[rows - p]]),
               "H1_long": np.hstack([X0, v2.lag_matrix(x, L)[rows - L]]),
               "H2": np.hstack([X0, bb[3]]),
               "H3": np.hstack([X0] + [c[4] for c in kept])}
    val = {k: cv(X, (1, 3)) for k, X in designs.items()}
    val0 = cv(X0, (1, 3))
    selected = min(val, key=val.get)
    aligned_best = min(("H2", "H3"), key=val.get)

    res = {}
    for k, X in designs.items():
        res[f"{k}_p"], res[f"{k}_gain"] = oos(tgt, X0, X)
    res.update(selected=selected[:2], selected_variant=selected, gain=res[f"{selected}_gain"],
               H1_p=min(res["H1_short_p"], res["H1_long_p"]), H1_gain=max(res["H1_short_gain"], res["H1_long_gain"]),
               order=p, n_bands=len(bands), kept_bands=len(kept),
               bb_alignment=f"{bb[1]}:{bb[2]}", band_alignments="|".join(f"{c[2]}:{c[3]}" for c in kept),
               val_gain={k: 1 - v / val0 for k, v in val.items()},
               surrogate_p=np.nan, surrogates_run=0, flag_by="none",
               delay_paths={"broadband": bb[4], **{str(c[0]): c[5] for c in kept}})
    if res["H1_p"] <= 0.0125:
        res.update(flag=True, flag_by="H1")
    else:
        rng = np.random.default_rng(seed)
        config = [(None, bb[1], bb[2])] if aligned_best == "H2" else [(c[0], c[2], c[3]) for c in kept]
        obs = res[f"{aligned_best}_gain"]
        count = 1
        for sft in rng.integers(n // 4, 3 * n // 4, n_surr):
            xs = np.roll(x, int(sft))
            cols = [X0] + [aligned(y, xs, band, fs, hmax, half, al, w)[0][rows] for band, al, w in config]
            count += oos(tgt, X0, np.hstack(cols))[1] >= obs
            if count > 1:                      # the real source no longer beats every copy
                break
        res["surrogate_p"] = count / (n_surr + 1) if count == 1 else np.nan
        res["surrogates_run"] = n_surr
        res["flag"] = bool(count == 1)
        res["flag_by"] = aligned_best if count == 1 else "none"
    res["plain_flag"] = bool(res["H1_long_p"] <= 0.05)
    res["plain_gain"] = res["H1_long_gain"]
    return res


def gg_bc(source, target, max_lag=25, alpha=0.05):
    """Granger-Geweke test with the Breitung-Candelon restrictions, as in Teddy's R audit script:
    bivariate VAR with intercept, order by the Schwarz criterion up to max_lag, Wald F test in the
    target equation at frequencies 0.01..0.49 cycles per sample, Bonferroni over distinct hypotheses."""
    x, y = np.asarray(source, float), np.asarray(target, float)
    n = len(y)
    p = v2.select_order(x, y, max_lag)
    tgt = y[p:]
    Xl, Yl = v2.lag_matrix(x, p), v2.lag_matrix(y, p)
    full = np.hstack([np.ones((n - p, 1)), Yl, Xl])
    beta, *_ = np.linalg.lstsq(full, tgt, rcond=None)
    resid = tgt - full @ beta
    df = (n - p) - full.shape[1]
    rss_full = float(resid @ resid)
    if rss_full <= 1e-20 or df <= 0:
        return dict(flag=None, order=p, min_p=np.nan)
    freqs = [None] if p <= 2 else [f / 100 for f in range(1, 50)]
    pvals = []
    for f in freqs:
        if f is None:
            null_basis = np.zeros((p, 0))
            rank = p
        else:
            ang = 2 * np.pi * f * np.arange(1, p + 1)
            qmat, _ = np.linalg.qr(np.column_stack([np.cos(ang), np.sin(ang)]), mode="complete")
            null_basis = qmat[:, 2:]
            rank = 2
        nuis = np.hstack([np.ones((n - p, 1)), Yl, Xl @ null_basis])
        b0, *_ = np.linalg.lstsq(nuis, tgt, rcond=None)
        r0 = tgt - nuis @ b0
        fstat = (float(r0 @ r0) - rss_full) * df / (rank * rss_full)
        pvals.append(float(stats.f.sf(fstat, rank, df)))
    padj = min(1.0, min(pvals) * len(pvals))
    return dict(flag=bool(padj <= alpha), order=p, min_p=padj)
