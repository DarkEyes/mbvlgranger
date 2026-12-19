"""MB-VLGC v3: the redesign (v2) plus first-half learning of three choices.

Principle: every choice that the method cannot know in advance is learned on the first half of the
record, and the test runs on the second half.
  U1  alignment type per band: online DTW or trailing cross-correlation;
  U2  learning window per band: 50, 150, or 450 samples (at most a quarter of the record);
  U3  which bands enter the regression.
Selection: the first half is split 60/40. For each band and each of the six candidates, the model
"target lags + three aligned terms of that band" is fitted on the first part and scored by its squared
forecast error on the second part. A band keeps its best candidate. A band enters the final regression
if its best candidate beats the model without a source. If no band does, the single best band enters.
Sign: the sign of the relation in each band is fixed from the first half. (With a free sign per window,
the delay can jump by half a period to an anti-phase match, and the forecasts then break.)
Test: as in v2 (expanding-window forecasts on the second half, Clark-West, level 0.05).
The order p, the standardization, and all selections use first-half data only.

Comparators with the same rows and blocks:
  plain_long  fixed-lag Granger with lags 1..min(hmax, 60);
  plain_sel   fixed-lag Granger whose number of lags (p, 5, 10, 25, min(hmax, 60)) is chosen by the same
              first-half validation.
"""
import numpy as np
import pandas as pd
from scipy import stats

import mbvlgc_v2 as v2

Q = v2.Q
WINDOWS = (50, 150, 450)
ALPHA = 0.05


def _sse(Xa, ya, Xb, yb):
    beta, *_ = np.linalg.lstsq(Xa, ya, rcond=None)
    r = yb - Xb @ beta
    return float(r @ r)


def oos(tgt, X0, X1, blocks=5):
    """Clark-West p-value and out-of-sample gain on the second half of the rows."""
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
    f = np.concatenate(f)
    m = len(f)
    u = f - f.mean()
    L = int(np.floor(4 * (m / 100) ** (2 / 9)))
    lrv = u @ u / m + 2 * sum((1 - k / (L + 1)) * (u[k:] @ u[:-k]) / m for k in range(1, L + 1))
    gain = float(1 - s1 / s0) if s0 > 0 else 0.0
    if lrv <= 0 or not np.isfinite(lrv):
        return (0.0 if f.mean() > 0 else 1.0), gain
    return float(stats.norm.sf(f.mean() / np.sqrt(lrv / m))), gain


def trailing_ccf_fixed_sign(y, xb, H, W, s0):
    """d_t in [1, H] maximizing s0 * corr over the window [t-W, t-1]."""
    ys, xs = pd.Series(y), pd.Series(xb)
    cors = np.column_stack([ys.rolling(W, min_periods=max(10, W // 2)).corr(xs.shift(k)).to_numpy()
                            for k in range(1, H + 1)])
    best = np.argmax(s0 * np.nan_to_num(cors, nan=-2.0 * s0, posinf=0.0, neginf=0.0), axis=1)
    return np.r_[1, best[:-1] + 1]


def first_half_sign(y, xb, H, half):
    cc = np.array([np.corrcoef(y[k:half], xb[:half - k])[0, 1] for k in range(1, H + 1)])
    cc = np.nan_to_num(cc)
    return 1.0 if cc[int(np.argmax(np.abs(cc)))] >= 0 else -1.0


def candidates(y, x, bands, fs, hmax, windows, half):
    """{band index: {(alignment, window): (terms, delay path)}} with past-only delays >= 1."""
    n = len(y)
    t = np.arange(n)
    out = {}
    for bi, b in enumerate(bands):
        xb, g = v2.causal_band(x, b, fs)
        xb = v2.std(xb)
        yb = v2.std(v2.causal_band(y, b, fs)[0])
        out[bi] = {}
        s_raw = first_half_sign(y, xb, hmax, half)
        s_band = first_half_sign(yb, xb, hmax, half)
        for w in windows:
            paths = {"ccf": (trailing_ccf_fixed_sign(y, xb, hmax, w, s_raw), s_raw)}
            d2 = np.clip(v2.online_dtw(yb, xb, hmax, 1 - 1 / w, np.full(n, s_band)) - int(round(g)), 1, hmax)
            paths["odtw"] = (d2, s_band)
            for name, (dd, ss) in paths.items():
                a = ss * xb[np.clip(t - dd, 0, None)]
                terms = np.column_stack([np.r_[np.zeros(i), a[:n - i]] for i in range(Q)])
                out[bi][(name, w)] = (terms, dd)
    return out


def mbvlgc(source, target, fs=1.0, hmax=25):
    """Test source -> target. Returns p-values, flags, gains, and the first-half selections."""
    x, y = np.asarray(source, float), np.asarray(target, float)
    n = len(y)
    windows = sorted({min(w, n // 4) for w in WINDOWS})
    L = min(hmax, 60)
    half = n // 2
    x = (x - x[:half].mean()) / x[:half].std()
    y = (y - y[:half].mean()) / y[:half].std()
    p = v2.select_order(x[:half], y[:half], min(25, hmax))
    start = max(p, L, Q) + hmax + max(windows) // 2
    rows = np.arange(start, n)
    tgt = y[rows]
    X0 = np.hstack([np.ones((len(rows), 1)), v2.lag_matrix(y, p)[rows - p]])
    first = len(rows) // 2
    a_end = int(0.6 * first)
    A, B = slice(0, a_end), slice(a_end, first)
    base = _sse(X0[A], tgt[A], X0[B], tgt[B])

    bands, _, _ = v2.octave_bands(n, fs, hmax, "hmax")
    cand = candidates(y, x, bands, fs, hmax, windows, half)
    chosen = {}
    for bi, opts in cand.items():
        scores = {k: _sse(np.hstack([X0[A], v[0][rows][A]]), tgt[A], np.hstack([X0[B], v[0][rows][B]]), tgt[B])
                  for k, v in opts.items()}
        best = min(scores, key=scores.get)
        chosen[bi] = (best, scores[best])
    keep = [bi for bi, (_, s) in chosen.items() if s < base]
    if not keep:
        keep = [min(chosen, key=lambda bi: chosen[bi][1])]
    X1 = np.hstack([X0] + [cand[bi][chosen[bi][0]][0][rows] for bi in keep])
    p_mb, gain_mb = oos(tgt, X0, X1)

    lagx = {k: v2.lag_matrix(x, k)[rows - k] for k in sorted({p, 5, 10, 25, L}) if k <= L}
    scores = {k: _sse(np.hstack([X0[A], m[A]]), tgt[A], np.hstack([X0[B], m[B]]), tgt[B]) for k, m in lagx.items()}
    k_sel = min(scores, key=scores.get)
    p_long, gain_long = oos(tgt, X0, np.hstack([X0, lagx[L]]))
    p_sel, gain_sel = oos(tgt, X0, np.hstack([X0, lagx[k_sel]]))
    return dict(p_value=p_mb, flag=bool(p_mb <= ALPHA), gain=gain_mb,
                plain_long_p=p_long, plain_long_flag=bool(p_long <= ALPHA), plain_long_gain=gain_long,
                plain_sel_p=p_sel, plain_sel_flag=bool(p_sel <= ALPHA), plain_sel_gain=gain_sel,
                n_bands=len(bands), kept=len(keep),
                kept_alignments="|".join(f"{chosen[bi][0][0]}:{chosen[bi][0][1]}" for bi in keep),
                delay_paths={bi: cand[bi][chosen[bi][0]][1] for bi in keep}, bands=bands)
