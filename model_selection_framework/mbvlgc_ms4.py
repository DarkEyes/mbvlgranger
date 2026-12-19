"""MB-VLGC as a model selection framework, fourth version: one H1, one H2, one H3.

Models for "X causes Y". Every model is a regression on the unfiltered target:
  H0  target lags 1..p;
  H1  H0 + lags 1..p of X (normal Granger causality). The order p is chosen by the Schwarz criterion
      of the bivariate autoregression on the first half, with maximum lag hmax;
  H2  H0 + aligned terms of X with one delay path (Variable-Lag Granger causality);
  H3  H0 + aligned terms of X per octave band (multi-band).
An aligned term is s * x_b(t - d_t). The delay d_t >= 1 is learned from data before t only.
The version of H1 with lags 1..min(hmax, 60) is removed (decision by Chai, 18 December 2026: no standard
method fixes the order at the maximum delay).

Form (first half of the record, four blocks). Alignment type, window, and bands are chosen on blocks 1
and 3. H1, H2, and H3 are compared on blocks 2 and 4 by their squared forecast errors.
  "best"     the model with the minimum mean squared error;
  "selected" the simplest model (order H1 < H2 < H3) whose mean squared error exceeds the error of
             "best" by at most one standard error of the paired difference (Occam rule).

Causation (second half of the record), level 0.05.
  Decision "flag" (approved by Chai before the run): test of the selected model.
    H1: Clark-West test against H0.
    H2 or H3: the Clark-West statistic must exceed the statistics of 19 circularly shifted copies of X.
  Decision "flag_best" (recorded for comparison, added by Claude before the run): the same test applied
    to "best" instead of "selected". The reported form is still "selected".
"""
import numpy as np

import mbvlgc_v2 as v2
from mbvlgc_ms import WINDOWS, Q, aligned, _prepare
from mbvlgc_ms3 import _nw_var, _t, oos_t

N_SURR = 19


def max_order(n, hmax):
    """Maximum order offered to the Schwarz criterion: hmax, but at most one tenth of the first half.
    The cap keeps the autoregression well posed on short records. It is the same for every method.
    Added on 19 December 2026 for the runs on existing data. It does not change run_ladder3.py
    (4000 samples: the cap is 200, above hmax = 60)."""
    return max(1, min(int(hmax), (n // 2) // 10))

ORDER = ("H1", "H2", "H3")
T05 = 1.6448536269514722


def mbvlgc(source, target, fs=1.0, hmax=25, n_surr=N_SURR, seed=0, pmax=None):
    x, y, n, half = _prepare(np.asarray(source, float), np.asarray(target, float), hmax)
    windows = sorted({min(w, n // 4) for w in WINDOWS})
    p = v2.select_order(x[:half], y[:half], pmax or max_order(n, hmax))
    start = max(p, Q) + hmax + max(windows) // 2
    rows = np.arange(start, n)
    tgt = y[rows]
    X0 = np.hstack([np.ones((len(rows), 1)), v2.lag_matrix(y, p)[rows - p]])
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
    bands, _, _ = v2.octave_bands(n, fs, hmax, "hmax")
    per_band = [(band,) + best_candidate(band) for band in bands]
    kept = [c for c in per_band if c[1] < base] or [min(per_band, key=lambda c: c[1])]
    designs = {"H1": np.hstack([X0, v2.lag_matrix(x, p)[rows - p]]),
               "H2": np.hstack([X0, bb[3]]),
               "H3": np.hstack([X0] + [c[4] for c in kept])}

    err = {k: cv_err(X, (1, 3)) for k, X in designs.items()}
    err0 = cv_err(X0, (1, 3))
    best = min(ORDER, key=lambda k: err[k].mean())
    selected = best
    for k in ORDER:
        diff = err[k] - err[best]
        if k == best or diff.mean() <= np.sqrt(_nw_var(diff)):
            selected = k
            break

    stat = {k: oos_t(tgt, X0, X) for k, X in designs.items()}
    surr = {}

    def copies(model):
        if model not in surr:
            rng = np.random.default_rng(seed)
            config = [(None, bb[1], bb[2])] if model == "H2" else [(c[0], c[2], c[3]) for c in kept]
            out = []
            for sft in rng.integers(n // 4, 3 * n // 4, n_surr):
                xs = np.roll(x, int(sft))
                cols = [X0] + [aligned(y, xs, band, fs, hmax, half, al, w)[0][rows] for band, al, w in config]
                out.append(oos_t(tgt, X0, np.hstack(cols))[0])
            surr[model] = np.array(out)
        return surr[model]

    def decide(model):
        if model == "H1":
            return bool(stat["H1"][0] > T05)
        return bool(stat[model][0] > copies(model).max())

    flag = decide(selected)
    flag_best = decide(best)
    return dict(flag=flag, flag_best=flag_best, selected=selected, best=best,
                reported=selected if flag else "H0", reported_best=selected if flag_best else "H0",
                gain=stat[selected][1], gain_best=stat[best][1],
                H1_gain=stat["H1"][1], H2_gain=stat["H2"][1], H3_gain=stat["H3"][1],
                H1_t=stat["H1"][0], H2_t=stat["H2"][0], H3_t=stat["H3"][0], h1_flag=bool(stat["H1"][0] > T05),
                val_gain_H1=1 - err["H1"].mean() / err0.mean(), val_gain_H2=1 - err["H2"].mean() / err0.mean(),
                val_gain_H3=1 - err["H3"].mean() / err0.mean(),
                order=p, n_bands=len(bands), kept_bands=len(kept), surrogates_run=n_surr * len(surr),
                bb_alignment=f"{bb[1]}:{bb[2]}", band_alignments="|".join(f"{c[2]}:{c[3]}" for c in kept),
                delay_paths={"broadband": bb[4], **{str(c[0]): c[5] for c in kept}})


def granger_standard(source, target, max_lag=25, alpha=0.05):
    """Normal Granger causality as in standard practice: order by the Schwarz criterion of the bivariate
    autoregression on the whole record (maximum lag max_lag), in-sample F test of the lags of X."""
    x, y = np.asarray(source, float), np.asarray(target, float)
    p = v2.select_order(x, y, max_lag)
    tgt = y[p:]
    X0 = np.hstack([np.ones((len(tgt), 1)), v2.lag_matrix(y, p)])
    pval = v2.f_in_sample(tgt, X0, np.hstack([X0, v2.lag_matrix(x, p)]))
    return dict(flag=bool(pval <= alpha), order=p, p=pval)
