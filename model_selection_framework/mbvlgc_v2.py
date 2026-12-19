"""MB-VLGC redesign prototype (v2).

R1  One regression on the unfiltered target. Only the source is split into band components,
    with a one-pass causal Butterworth filter (order 2).
R2  Delays learned from the past only, and at least one sample:
      ccf   trailing-window cross-correlation of the raw target with each source component;
      odtw  online DTW: forward cost table with forgetting, delay read from the previous row,
            never traced back from the end of the record.
R3  Out-of-sample test: expanding-window forecasts on the second half of the record (5 blocks),
    Clark-West statistic for nested models with a Newey-West variance, one-sided, level 0.05.

Model for X -> Y (rows t):
    restricted:  y_t ~ 1 + y_{t-1..t-p}
    full:        restricted + sum over bands b of a_b(t), a_b(t-1), ..., a_b(t-q+1),
                 where a_b(t) = s_b(t) * x_b(t - d_b(t)),  d_b(t) >= 1.
Comparators on the same rows and blocks: plain Granger with x_{t-1..t-p}, and with x_{t-1..t-L}
(L = min(H, 60)), which can represent any fixed delay up to L.
"""
import numpy as np
import pandas as pd
from scipy import signal, stats

from mbvlgc_direction import lag_matrix, select_order

Q = 3


def std(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / v.std()


def causal_band(v, band, fs):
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


def trailing_ccf(y, xb, H, W):
    """d_t in [1, H] and sign s_t from the window [t-W, t-1]."""
    n = len(y)
    ys, xs = pd.Series(y), pd.Series(xb)
    cors = np.column_stack([ys.rolling(W, min_periods=max(10, W // 2)).corr(xs.shift(k)).to_numpy()
                            for k in range(1, H + 1)])
    cors = np.nan_to_num(cors, nan=0.0, posinf=0.0, neginf=0.0)
    best = np.argmax(np.abs(cors), axis=1)
    sgn = np.sign(cors[np.arange(n), best])
    sgn[sgn == 0] = 1.0
    return np.r_[1, best[:-1] + 1], np.r_[1.0, sgn[:-1]]


def online_dtw(yb, xb, H, lam, s):
    """Forward DTW cost table in lag coordinates k = 1..H with forgetting factor lam.
    Returns d_t = argmin lag of row t-1, so d_t uses data before t only."""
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


def aligned_terms(y, x, bands, fs, H, W, align):
    """Columns a_b(t - i), i = 0..Q-1, for every band; plus the delay paths."""
    n = len(y)
    t = np.arange(n)
    comps = [(x, 0.0, None)] if bands is None else [(*causal_band(x, b, fs), b) for b in bands]
    hs = H if np.ndim(H) else [H] * len(comps)
    ws = W if np.ndim(W) else [W] * len(comps)
    cols, paths = [], []
    for (xb, g, b), h, w in zip(comps, hs, ws):
        xb = std(xb)
        if align == "ccf":
            d, s = trailing_ccf(y, xb, h, w)
        else:
            yb = y if b is None else std(causal_band(y, b, fs)[0])
            _, s = trailing_ccf(yb, xb, h, w)
            d = online_dtw(yb, xb, h, 1 - 1 / w, s)
            d = np.clip(d - int(round(g)), 1, h)
        a = s * xb[np.clip(t - d, 0, None)]
        cols += [np.r_[np.zeros(i), a[:n - i]] for i in range(Q)]
        paths.append(d)
    return np.column_stack(cols), paths


def clark_west(target, X0, X1, blocks=5):
    n = len(target)
    cuts = np.linspace(n // 2, n, blocks + 1).astype(int)
    f = []
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        b0, *_ = np.linalg.lstsq(X0[:c0], target[:c0], rcond=None)
        b1, *_ = np.linalg.lstsq(X1[:c0], target[:c0], rcond=None)
        h0, h1 = X0[c0:c1] @ b0, X1[c0:c1] @ b1
        e0, e1 = target[c0:c1] - h0, target[c0:c1] - h1
        f.append(e0 ** 2 - e1 ** 2 + (h0 - h1) ** 2)
    f = np.concatenate(f)
    m = len(f)
    u = f - f.mean()
    L = int(np.floor(4 * (m / 100) ** (2 / 9)))
    lrv = u @ u / m + 2 * sum((1 - k / (L + 1)) * (u[k:] @ u[:-k]) / m for k in range(1, L + 1))
    if lrv <= 0 or not np.isfinite(lrv):
        return 1.0 if f.mean() <= 0 else 0.0
    return float(stats.norm.sf(f.mean() / np.sqrt(lrv / m)))


def f_in_sample(target, X0, X1):
    r0 = target - X0 @ np.linalg.lstsq(X0, target, rcond=None)[0]
    r1 = target - X1 @ np.linalg.lstsq(X1, target, rcond=None)[0]
    k = X1.shape[1] - X0.shape[1]
    df = len(target) - X1.shape[1]
    s1 = float(r1 @ r1)
    if s1 <= 1e-20:
        return 0.0
    return float(stats.f.sf(((r0 @ r0 - s1) / k) / (s1 / df), k, df))


def octave_bands(n, fs, hmax, rule="hmax"):
    """Octave bands that cover the whole spectrum. No tuning and no knowledge of the data.

    Band k spans fs/2^(k+2) to fs/2^(k+1). The top band is a high-pass component. Bands are added
    while the longest period of the band, 2^(k+2) samples, fits at least 32 times in the record.
    Everything slower goes into one low-pass component.
    Delay limit per band:  rule "hmax"   -> the user's maximum delay hmax for every band;
                           rule "period" -> min(one period of the band's lowest frequency, hmax).
    Window per band: max(100, 2 hmax, 4 periods), at most a quarter of the record.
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


def test_configs(source, target, configs, fs=1.0, pmax=25):
    """p-values for source -> target: plain Granger (two orders) and every band configuration.
    configs: {name: (bands, H, W)}. All methods share the same rows and forecast blocks."""
    x, y = std(source), std(target)
    n = len(y)
    hmax = max(int(np.max(c[1])) for c in configs.values())
    wmax = max(int(np.max(c[2])) for c in configs.values())
    p = select_order(x, y, min(pmax, hmax))
    L = min(hmax, 60)
    start = max(p, L, Q) + hmax + wmax // 2
    rows = np.arange(start, n)
    tgt = y[rows]
    X0 = np.hstack([np.ones((len(rows), 1)), lag_matrix(y, p)[rows - p]])
    designs = {"plain": lag_matrix(x, p)[rows - p], "plain_long": lag_matrix(x, L)[rows - L]}
    for name, (bands, H, W) in configs.items():
        for align in ("ccf", "odtw"):
            designs[f"{name}_{align}"] = aligned_terms(y, x, bands, fs, H, W, align)[0][rows]
    out = {}
    for name, extra in designs.items():
        X1 = np.hstack([X0, extra])
        out[f"{name}_oos"] = clark_west(tgt, X0, X1)
        out[f"{name}_ins"] = f_in_sample(tgt, X0, X1)
    return out


def test_pair(source, target, bands=None, fs=1.0, H=25, W=100, pmax=25):
    """p-values for source -> target for every method. Lower than 0.05 means a flag."""
    return test_configs(source, target, {"v2": (bands, H, W)}, fs, pmax)
