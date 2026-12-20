"""MB-VLGC: Multi-Band Variable-Lag Granger Causality as a model selection framework.

This file is the whole method. It needs NumPy and SciPy only, and it reads no other file.

Question: does a time series X cause a time series Y, in the sense that the past of X improves the
prediction of Y?

Models of Y (candidates):
  H0  the past of Y only;
  H1  H0 plus fixed lags of X (the standard Granger model);
  H2  H0 plus X shifted by one delay that varies over time (one delay path);
  H3  H0 plus one such term per frequency band of X (one delay path per band).

Steps for one direction:
  1. First half of the record. The delay estimator, its window, and the bands are chosen on blocks 1 and 3
     of 4 blocks. The model is chosen on blocks 2 and 4: the simplest model whose error is within one
     standard error of the smallest error.
  2. Second half of the record. The chosen model is tested out of sample against H0 (Clark-West statistic).
     For H2 and H3, the reference is the same statistic for 19 circularly shifted copies of X (level 0.05).
     For H1, the decision is the standard Granger F test on the whole record.
Both-directions rule: if the standard Granger test says yes in both directions, then H1 cannot tell the
direction. H1 is removed for this pair, and each direction is decided with H2 and H3 only.
Short records: the bands of H3 need at least 128 samples. For a shorter record, the framework chooses between
H1 and H2 only. A record that leaves fewer than 30 rows for the fits stops with a clear message.

The only required input besides the two series is hmax, the maximum delay in samples.
Option: p_value=True adds a p value per direction. It does not change any decision.

Use:
    from mbvlgc import mbvlgc_pair
    r = mbvlgc_pair(x, y, fs=1.0, hmax=60)
    r["flag_fwd"], r["reported_fwd"]     # decision and model for "x causes y"
    r["flag_rev"], r["reported_rev"]     # decision and model for "y causes x"

Run "python mbvlgc.py" for a small example.
"""
import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal, stats

__all__ = ["mbvlgc_pair", "granger_standard", "octave_bands", "max_order"]

Q = 3                       # number of aligned terms per component in H2 and H3
WINDOWS = (50, 150, 450)    # candidate windows (in samples) of the delay estimators
N_SURR = 19                 # number of circularly shifted copies of X in the test of H2 and H3
MIN_BANDS = 128             # shortest record with octave bands (one band whose period of 4 samples fits 32 times)
MIN_ROWS = 30               # fewest rows that must remain for the fits after the start of the record is set aside


# ---------------------------------------------------------------------------------------------------------
# Basic tools
# ---------------------------------------------------------------------------------------------------------
def std(v):
    """Series with mean 0 and standard deviation 1."""
    v = np.asarray(v, float)
    return (v - v.mean()) / v.std()


def lag_matrix(v, p):
    """Matrix whose column i holds v delayed by i samples, for i = 1, ..., p (rows p, ..., n - 1)."""
    n = len(v)
    return np.column_stack([v[p - i:n - i] for i in range(1, p + 1)])


def max_order(n, hmax):
    """Maximum order offered to the Schwarz criterion: hmax, but at most one tenth of the first half.
    The cap keeps the autoregression well posed on short records."""
    return max(1, min(int(hmax), (n // 2) // 10))


def select_order(x, y, pmax):
    """Order p of the bivariate autoregression of (x, y) with the smallest Schwarz criterion (BIC).
    The same p serves both directions."""
    data = np.column_stack([x, y])
    n = len(data)
    best = None
    target = data[pmax:]
    for p in range(1, pmax + 1):
        design = np.hstack([np.ones((n - pmax, 1))] +
                           [data[pmax - i:n - i] for i in range(1, p + 1)])
        beta, *_ = np.linalg.lstsq(design, target, rcond=None)
        resid = target - design @ beta
        sigma = resid.T @ resid / len(target)
        k = design.shape[1] * 2
        bic = np.log(np.linalg.det(sigma)) + k * np.log(len(target)) / len(target)
        if best is None or bic < best[0]:
            best = (bic, p)
    return best[1]


def _prepare(x, y, hmax):
    """Scale both series with the mean and the standard deviation of the first half only."""
    n = len(y)
    half = n // 2
    x = (x - x[:half].mean()) / x[:half].std()
    y = (y - y[:half].mean()) / y[:half].std()
    return x, y, n, half


# ---------------------------------------------------------------------------------------------------------
# Standard Granger test (H1)
# ---------------------------------------------------------------------------------------------------------
def f_in_sample(target, X0, X1):
    """p value of the F test of the larger regression X1 against the nested regression X0."""
    r0 = target - X0 @ np.linalg.lstsq(X0, target, rcond=None)[0]
    r1 = target - X1 @ np.linalg.lstsq(X1, target, rcond=None)[0]
    k = X1.shape[1] - X0.shape[1]
    df = len(target) - X1.shape[1]
    s1 = float(r1 @ r1)
    if s1 <= 1e-20:
        return 0.0
    return float(stats.f.sf(((r0 @ r0 - s1) / k) / (s1 / df), k, df))


def granger_standard(source, target, max_lag=25, alpha=0.05):
    """Normal Granger causality as in standard practice: order by the Schwarz criterion of the bivariate
    autoregression on the whole record (maximum lag max_lag), in-sample F test of the lags of X."""
    x, y = np.asarray(source, float), np.asarray(target, float)
    p = select_order(x, y, max_lag)
    tgt = y[p:]
    X0 = np.hstack([np.ones((len(tgt), 1)), lag_matrix(y, p)])
    pval = f_in_sample(tgt, X0, np.hstack([X0, lag_matrix(x, p)]))
    return dict(flag=bool(pval <= alpha), order=p, p=pval)


# ---------------------------------------------------------------------------------------------------------
# Frequency bands
# ---------------------------------------------------------------------------------------------------------
def causal_band(v, band, fs):
    """Component of v in one band, from a causal Butterworth filter of order 2 (it uses past samples only).
    band = (low, high) in the units of fs. None marks an open end (low-pass or high-pass).
    Returns the component and the delay of the filter (in samples) at the center of the band."""
    lo, hi = band
    if lo is None:                                   # low-pass component
        sos, fc = signal.butter(2, hi, fs=fs, btype="lowpass", output="sos"), hi / 2
    elif hi is None:                                 # high-pass component
        sos, fc = signal.butter(2, lo, fs=fs, btype="highpass", output="sos"), (lo + fs / 2) / 2
    else:
        sos, fc = signal.butter(2, band, fs=fs, btype="bandpass", output="sos"), float(np.sqrt(lo * hi))
    b, a = signal.sos2tf(sos)
    _, gd = signal.group_delay((b, a), w=[fc], fs=fs)
    return signal.sosfilt(sos, v), float(gd[0])


def octave_bands(n, fs, hmax, rule="hmax"):
    """Octave bands that cover the whole spectrum. No tuning and no knowledge of the data.

    Band k spans fs/2^(k+2) to fs/2^(k+1). The top band is a high-pass component. Bands are added
    while the longest period of the band, 2^(k+2) samples, fits at least 32 times in the record.
    Everything slower goes into one low-pass component.
    Returns the bands. The second and the third return value are not used by the method.
    """
    bands, hs, ws = [], [], []
    k = 0
    while 2 ** (k + 2) <= n / 32:
        period = 2 ** (k + 2)
        bands.append((fs / period, None if k == 0 else fs / 2 ** (k + 1)))
        hs.append(hmax if rule == "hmax" else max(2, min(period, hmax)))
        ws.append(min(max(100, 2 * hmax, 4 * period), n // 4))
        k += 1
    bands.append((None, fs / 2 ** (k + 1)))
    hs.append(hmax)
    ws.append(min(max(100, 2 * hmax, 4 * 2 ** (k + 2)), n // 4))
    return bands, hs, ws


def component(v, band, fs):
    """Causally filtered component (standardized) and the filter delay at the band center.
    band = None means the whole series."""
    if band is None:
        return std(v), 0.0
    c, g = causal_band(v, band, fs)
    return std(c), g


# ---------------------------------------------------------------------------------------------------------
# Delay estimators. Both use data before time t only.
# ---------------------------------------------------------------------------------------------------------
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
    """Compile the C version of the online alignment once. Without a C compiler, the Python version is used."""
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


def _online_dtw_python(yb, xb, H, lam, s):
    """Online dynamic time warping (DTW) in Python. Forward cost table over the delays k = 1..H with
    forgetting factor lam. Returns d_t = the best delay of row t - 1, so d_t uses data before t only."""
    n = len(yb)
    big = 1e18
    prev = np.zeros(H + 2)
    prev[0] = prev[H + 1] = big
    lag = np.ones(n, dtype=int)
    for i in range(n):
        kmax = min(H, i)                       # x index i-k must be >= 0
        if kmax < 1:
            continue
        ks = np.arange(1, kmax + 1)
        cost = (yb[i] - s[i] * xb[i - ks]) ** 2
        m = np.minimum(prev[1:kmax + 1], prev[0:kmax])     # same lag (diagonal), lag k-1 (advance y only)
        cur = np.full(H + 2, big)
        run = big
        for k in range(kmax, 0, -1):                        # lag k+1 on the same row (advance x only)
            run = cost[k - 1] + lam * min(m[k - 1], run)
            cur[k] = run
        lag[i] = int(np.argmin(cur[1:kmax + 1])) + 1
        prev = cur
        prev[0] = big
    return np.r_[1, lag[:-1]]


def online_dtw(yb, xb, H, lam, s):
    """Delay path d_t in [1, H] from online DTW with past data only. Uses compiled C when gcc is available."""
    n = len(yb)
    if _LIB is None:
        return _online_dtw_python(yb, xb, H, lam, np.full(n, s))
    yb = np.ascontiguousarray(yb, float)
    xb = np.ascontiguousarray(xb, float)
    lag = np.zeros(n, dtype=np.int32)
    dp = ctypes.POINTER(ctypes.c_double)
    _LIB.odtw(yb.ctypes.data_as(dp), xb.ctypes.data_as(dp), n, int(H), float(lam), float(s),
              lag.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    return np.r_[1, lag[:-1]].astype(int)


def lagged_stack(xb, H):
    """Matrix whose column k - 1 holds xb delayed by k samples, for k = 1, ..., H (zeros at the start)."""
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
    """Sign of the relation (+1 or -1), from the largest absolute correlation on the first half."""
    a, b = y[:half], Xk[:half]
    a = a - a.mean()
    b = b - b.mean(axis=0)
    cc = (a @ b) / np.sqrt((a @ a) * (b * b).sum(axis=0) + 1e-300)
    return 1.0 if cc[int(np.argmax(np.abs(cc)))] >= 0 else -1.0


def terms_from_path(xb, d, s):
    """The Q aligned terms: xb shifted by the delay path d, and the same series delayed by 1, ..., Q - 1."""
    n = len(xb)
    a = s * xb[np.clip(np.arange(n) - d, 0, None)]
    return np.column_stack([np.r_[np.zeros(i), a[:n - i]] for i in range(Q)])


def aligned(y, x, band, fs, hmax, half, align, w):
    """Aligned terms and delay path of one component of x.
    align = "ccf": the delay with the largest correlation in the trailing window of w samples.
    align = "odtw": online DTW with the forgetting factor 1 - 1/w."""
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


# ---------------------------------------------------------------------------------------------------------
# Out-of-sample test
# ---------------------------------------------------------------------------------------------------------
def _nw_var(u):
    """Variance of the mean of u with the Newey-West correction for autocorrelation."""
    m = len(u)
    u = u - u.mean()
    L = int(np.floor(4 * (m / 100) ** (2 / 9)))
    lrv = u @ u / m + 2 * sum((1 - k / (L + 1)) * (u[k:] @ u[:-k]) / m for k in range(1, L + 1))
    return max(float(lrv), 0.0) / m


def _t(f):
    v = _nw_var(f)
    return float(f.mean() / np.sqrt(v)) if v > 0 else (np.inf if f.mean() > 0 else -np.inf)


def oos_t(tgt, X0, X1, blocks=5):
    """Clark-West t statistic and out-of-sample gain on the second half of the rows (expanding fits).
    X0 is the smaller model and X1 is the larger model. gain = 1 - error of X1 / error of X0."""
    n = len(tgt)
    cuts = np.linspace(n // 2, n, blocks + 1).astype(int)
    f, s0, s1 = [], 0.0, 0.0
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        b0, *_ = np.linalg.lstsq(X0[:c0], tgt[:c0], rcond=None)
        b1, *_ = np.linalg.lstsq(X1[:c0], tgt[:c0], rcond=None)
        h0, h1 = X0[c0:c1] @ b0, X1[c0:c1] @ b1
        e0, e1 = tgt[c0:c1] - h0, tgt[c0:c1] - h1
        s0, s1 = s0 + e0 @ e0, s1 + e1 @ e1
        f.append(e0 ** 2 - e1 ** 2 + (h0 - h1) ** 2)
    return _t(np.concatenate(f)), (float(1 - s1 / s0) if s0 > 0 else 0.0)


# ---------------------------------------------------------------------------------------------------------
# The framework
# ---------------------------------------------------------------------------------------------------------
def _too_short(n, hmax, rows):
    return (f"The record is too short for this maximum delay: {n} samples with hmax = {hmax} leave {max(rows, 0)} rows "
            f"for the fits, and the framework needs at least {MIN_ROWS}. Use a longer record or a smaller hmax.")


def _direction(source, target, fs, hmax, seed, h1_removed, h1_yes, band_test=False, user_bands=None,
               p_value=False, n_shifts=99, h1_p=None):
    """Decision for "source causes target". h1_removed: the both-directions rule applies to this pair.
    h1_yes: the answer of the standard Granger test for this direction."""
    x, y, n, half = _prepare(np.asarray(source, float), np.asarray(target, float), hmax)
    windows = sorted({min(w, n // 4) for w in WINDOWS})
    p = select_order(x[:half], y[:half], max_order(n, hmax))
    start = max(p, Q) + hmax + max(windows) // 2
    rows = np.arange(start, n)
    if len(rows) < MIN_ROWS:
        raise ValueError(_too_short(n, hmax, len(rows)))
    tgt = y[rows]
    X0 = np.hstack([np.ones((len(rows), 1)), lag_matrix(y, p)[rows - p]])
    first = len(rows) // 2
    cuts = np.linspace(0, first, 5).astype(int)
    idx = np.arange(first)

    def cv_err(X, blocks):
        e = []
        for k in blocks:
            ev = (idx >= cuts[k]) & (idx < cuts[k + 1])
            beta, *_ = np.linalg.lstsq(X[:first][~ev], tgt[:first][~ev], rcond=None)
            e.append((tgt[:first][ev] - X[:first][ev] @ beta) ** 2)
        return np.concatenate(e)

    def best_candidate(band):
        best = None
        for align in ("ccf", "odtw"):
            for w in windows:
                t, d = aligned(y, x, band, fs, hmax, half, align, w)
                t = t[rows]
                sc = float(cv_err(np.hstack([X0, t]), (0, 2)).sum())
                if best is None or sc < best[0]:
                    best = (sc, align, w, t, d)
        return best

    base = float(cv_err(X0, (0, 2)).sum())
    bb = best_candidate(None)
    # Default: octave bands. Option: bands from the user as (low, high) in the units of fs; None marks an open end.
    # Short records: the octave bands need at least MIN_BANDS samples. Below this length, and without bands from the
    # user, H3 is not available, and the framework chooses between H1 and H2 (H2 only under the both-directions rule).
    if user_bands is not None:
        bands = list(user_bands)
    else:
        bands = octave_bands(n, fs, hmax, "hmax")[0] if n >= MIN_BANDS else []
    per_band = [(band,) + best_candidate(band) for band in bands]
    kept = ([c for c in per_band if c[1] < base] or [min(per_band, key=lambda c: c[1])]) if per_band else []
    designs = {"H1": np.hstack([X0, lag_matrix(x, p)[rows - p]]),
               "H2": np.hstack([X0, bb[3]])}
    if kept:
        designs["H3"] = np.hstack([X0] + [c[4] for c in kept])
    order = tuple(k for k in (("H2", "H3") if h1_removed else ("H1", "H2", "H3")) if k in designs)
    err = {k: cv_err(designs[k], (1, 3)) for k in order}
    best = min(order, key=lambda k: err[k].mean())
    selected = best
    for k in order:
        diff = err[k] - err[best]
        if k == best or diff.mean() <= np.sqrt(_nw_var(diff)):
            selected = k
            break
    t_sel, gain = oos_t(tgt, X0, designs[selected])
    if selected == "H1":
        flag = bool(h1_yes)
    else:
        rng = np.random.default_rng(seed)
        config = [(None, bb[1], bb[2])] if selected == "H2" else [(c[0], c[2], c[3]) for c in kept]
        flag = True
        for sft in rng.integers(n // 4, 3 * n // 4, N_SURR):
            xs = np.roll(x, int(sft))
            cols = [X0] + [aligned(y, xs, band, fs, hmax, half, al, w)[0][rows] for band, al, w in config]
            if oos_t(tgt, X0, np.hstack(cols))[0] >= t_sel:
                flag = False
                break
    # Bands of H3 as (low, high) in the units of fs. None marks an open end (low-pass or high-pass).
    # This value is an output only. The decision above does not use it.
    bands_h3 = [c[0] for c in kept] if selected == "H3" else []
    # Optional test per band (off by default, so it never changes a decision).
    # Question for band b: does band b improve the prediction beyond the other bands?
    # Statistic: Clark-West statistic of the model with all bands against the model without band b, on the
    # second half.
    # Reference: band b of 20 m - 1 circularly shifted copies of X, where m is the number of tested bands.
    # p value: (1 + number of copies with a statistic at least as large) / (20 m). A band passes at level
    # 0.05 / m (Bonferroni) if no copy reaches its statistic.
    # With bands from the user, the user asks a band question. The test then covers every band of the user and
    # is reported for a positive decision whether or not H3 is the selected model. With the default octave
    # bands, the test covers the bands of H3 and needs H3 as the selected model.
    band_p, tested = [], []
    if band_test and flag and (selected == "H3" or user_bands is not None):
        tested = per_band if user_bands is not None else kept
        m = len(tested)
        rng2 = np.random.default_rng(seed + 104729)
        for j, c in enumerate(tested):
            others = np.hstack([X0] + [k[4] for i, k in enumerate(tested) if i != j])
            t_real = oos_t(tgt, others, np.hstack([others, c[4]]))[0]
            ge = 0
            for sft in rng2.integers(n // 4, 3 * n // 4, 20 * m - 1):
                tb = aligned(y, np.roll(x, int(sft)), c[0], fs, hmax, half, c[2], c[3])[0][rows]
                ge += int(oos_t(tgt, others, np.hstack([others, tb]))[0] >= t_real)
            band_p.append((1 + ge) / (20 * m))
    # delay_path: the delay of H2 at every sample (in samples, between 1 and hmax), estimated from past data only.
    # Output only. The decision above does not use this return value.
    out = dict(flag=flag, selected=selected, reported=selected if flag else "H0", gain=gain, bands=bands_h3, band_p=band_p,
               tested_bands=[c[0] for c in tested], delay_path=np.asarray(bb[4]))
    # Optional p value of the selected model (off by default). This block runs after the decision and uses its own
    # random numbers. Hence, it never changes the decision or any other output.
    # H1: the p value of the standard Granger F test on the whole record.
    # H2 and H3: the statistic of the decision (Clark-West statistic of the selected model against H0 on the second
    # half) is compared with the same statistic for n_shifts circularly shifted copies of X.
    # p value = (1 + number of copies with a statistic at least as large) / (n_shifts + 1).
    if p_value:
        if selected == "H1":
            out["p_value"] = float(h1_p)
        else:
            rng3 = np.random.default_rng(seed + 15485863)
            config3 = [(None, bb[1], bb[2])] if selected == "H2" else [(c[0], c[2], c[3]) for c in kept]
            ge = 0
            for sft in rng3.integers(n // 4, 3 * n // 4, int(n_shifts)):
                xs = np.roll(x, int(sft))
                cols = [X0] + [aligned(y, xs, band, fs, hmax, half, al, w)[0][rows] for band, al, w in config3]
                ge += int(oos_t(tgt, X0, np.hstack(cols))[0] >= t_sel)
            out["p_value"] = (1 + ge) / (int(n_shifts) + 1)
    return out


def mbvlgc_pair(x, y, fs=1.0, hmax=25, seed=0, band_test=False, bands=None, p_value=False, n_shifts=99):
    """Decisions for "x causes y" (keys ending in _fwd) and "y causes x" (keys ending in _rev).

    Inputs:
      x, y       two series of equal length, sampled at the same times, without missing values. With fewer than
                 128 samples, H3 is not available, and the framework chooses between H1 and H2;
      fs         sampling rate (only the units of the bands depend on it);
      hmax       maximum delay in samples (the only required choice);
      seed       seed of the random shifts in the test;
      band_test  True adds a test per band (see band_p below);
      bands      optional list of bands (low, high) in the units of fs, in place of the octave bands;
      p_value    True adds a p value per direction (see p_value below). The decisions do not change;
      n_shifts   number of shifted copies of X for the p value of H2 and H3. The smallest p value is 1 / (n_shifts + 1).
    Outputs (per direction):
      flag          True if the framework claims this direction;
      selected      the chosen model, "H1", "H2", or "H3";
      reported      the chosen model if flag is True, otherwise "H0";
      gain          1 - (out-of-sample error of the chosen model) / (out-of-sample error of H0);
      bands         the bands of H3 when H3 is the chosen model;
      band_p        with band_test=True, one p value per tested band;
      tested_bands  the bands that band_p refers to;
      delay_path    the delay of H2 at every sample;
      p_value       with p_value=True, the p value of the chosen model against H0. For H1, it is the p value of the
                    standard Granger F test. For H2 and H3, it comes from n_shifts shifted copies of X. The decision
                    flag keeps its own test with 19 copies, so flag and p_value can disagree near 0.05.
    Outputs (per pair): h1_both (the both-directions rule applied), granger_p_fwd, granger_p_rev.
    """
    n = len(y)
    if len(x) != n:
        raise ValueError(f"x and y must have the same length (got {len(x)} and {n}).")
    rows = n - (Q + int(hmax) + min(max(WINDOWS), n // 4) // 2)       # the most rows that can remain for the fits
    if rows < MIN_ROWS:
        raise ValueError(_too_short(n, hmax, rows))
    pm = max_order(len(y), hmax)
    gf, gr = granger_standard(x, y, pm)["p"], granger_standard(y, x, pm)["p"]
    both = bool(gf <= 0.05 and gr <= 0.05)
    f = _direction(x, y, fs, hmax, seed, both, gf <= 0.05, band_test, bands, p_value, n_shifts, gf)
    r = _direction(y, x, fs, hmax, seed + 1, both, gr <= 0.05, band_test, bands, p_value, n_shifts, gr)
    out = dict(h1_both=both, granger_p_fwd=gf, granger_p_rev=gr)
    out.update({f"{k}_fwd": v for k, v in f.items()})
    out.update({f"{k}_rev": v for k, v in r.items()})
    return out


if __name__ == "__main__":
    # Small example: x causes y with a delay of 20 samples.
    rng = np.random.default_rng(0)
    x = rng.standard_normal(4000)
    y = np.r_[np.zeros(20), x[:-20]] + rng.standard_normal(4000)
    r = mbvlgc_pair(x, y, fs=1.0, hmax=60)
    print("x causes y:", r["flag_fwd"], r["reported_fwd"])
    print("y causes x:", r["flag_rev"], r["reported_rev"])
    print("median delay on the second half:", float(np.median(r["delay_path_fwd"][2000:])))
    print("C version of the online alignment in use:", _LIB is not None)
