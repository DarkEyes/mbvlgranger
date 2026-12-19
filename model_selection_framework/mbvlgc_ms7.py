"""MB-VLGC framework with the both-directions rule (rule proposed by Chai, 19 December 2026).

Base: mbvlgc_ms4 (models H0 to H3, choice of the form with the Occam rule on the first half).
Rule, applied per pair (X, Y):
  1. Normal Granger causality (H1) is tested on the whole record in both directions at level 0.05
     (order by the Schwarz criterion, maximum order max_order(n, hmax)).
  2. If H1 says yes in both directions, then H1 cannot tell the direction. H1 is removed for this pair.
     In each direction the form is chosen between H2 and H3 only, and the chosen model is tested
     (Clark-West statistic against 19 circularly shifted copies of X, level 0.05).
  3. Otherwise the framework runs as in mbvlgc_ms4. If the selected form is H1, then the decision is
     the whole-record Granger test of step 1. If the selected form is H2 or H3, then the decision is
     the test of that model as in step 2.
The only user input is hmax, the maximum delay. Every method receives the same value.

Outputs added on 19 December 2026 (they do not change any decision; 153 saved decisions were checked):
  bands        the bands of H3 when H3 is the selected model;
  band_p       with band_test=True, a p value per tested band (see the comment in _direction);
  tested_bands the bands that band_p refers to: the bands of H3, or every band of the user if bands is given.
  delay_path   the delay path of H2, one value per sample.
Option added on 19 December 2026: bands=[(low, high), ...] replaces the octave bands by bands from the user.
All reported tables use the octave bands.
"""
import numpy as np

import mbvlgc_v2 as v2
from mbvlgc_ms import WINDOWS, Q, aligned, _prepare
from mbvlgc_ms3 import _nw_var, oos_t
from mbvlgc_ms4 import granger_standard, max_order

N_SURR = 19


def _direction(source, target, fs, hmax, seed, h1_removed, h1_yes, band_test=False, user_bands=None):
    x, y, n, half = _prepare(np.asarray(source, float), np.asarray(target, float), hmax)
    windows = sorted({min(w, n // 4) for w in WINDOWS})
    p = v2.select_order(x[:half], y[:half], max_order(n, hmax))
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
    # Default: octave bands. Option: bands from the user as (low, high) in the units of fs; None marks an open end.
    bands = list(user_bands) if user_bands is not None else v2.octave_bands(n, fs, hmax, "hmax")[0]
    per_band = [(band,) + best_candidate(band) for band in bands]
    kept = [c for c in per_band if c[1] < base] or [min(per_band, key=lambda c: c[1])]
    designs = {"H1": np.hstack([X0, v2.lag_matrix(x, p)[rows - p]]),
               "H2": np.hstack([X0, bb[3]]),
               "H3": np.hstack([X0] + [c[4] for c in kept])}
    order = ("H2", "H3") if h1_removed else ("H1", "H2", "H3")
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
    # Bands of H3 as (low, high) in cycles per sample times fs. None marks an open end (low-pass or high-pass).
    # Added on 19 December 2026 as an output only. The decision above does not use this value.
    bands_h3 = [c[0] for c in kept] if selected == "H3" else []
    # Optional test per band (off by default, so it never changes a decision).
    # Question for band b: does band b improve the prediction beyond the other bands of H3?
    # Statistic: Clark-West statistic of H3 against H3 without band b on the second half.
    # Reference: band b of 20 m - 1 circularly shifted copies of X, where m is the number of bands of H3.
    # p value: (1 + number of copies with a statistic at least as large) / (20 m). A band passes at level
    # 0.05 / m (Bonferroni) if no copy reaches its statistic.
    # With bands from the user, the user asks a band question. The test then covers every band of the user and
    # is reported for a positive decision whether or not H3 is the selected model (design of 19 December 2026,
    # evening). With the default octave bands, the test covers the bands of H3 and needs H3 as the selected model.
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
    return dict(flag=flag, selected=selected, reported=selected if flag else "H0", gain=gain, bands=bands_h3, band_p=band_p,
                tested_bands=[c[0] for c in tested], delay_path=np.asarray(bb[4]))


def mbvlgc_pair(x, y, fs=1.0, hmax=25, seed=0, band_test=False, bands=None):
    """Decisions for X -> Y ("fwd") and Y -> X ("rev")."""
    pm = max_order(len(y), hmax)
    gf, gr = granger_standard(x, y, pm)["p"], granger_standard(y, x, pm)["p"]
    both = bool(gf <= 0.05 and gr <= 0.05)
    f = _direction(x, y, fs, hmax, seed, both, gf <= 0.05, band_test, bands)
    r = _direction(y, x, fs, hmax, seed + 1, both, gr <= 0.05, band_test, bands)
    out = dict(h1_both=both, granger_p_fwd=gf, granger_p_rev=gr)
    out.update({f"{k}_fwd": v for k, v in f.items()})
    out.update({f"{k}_rev": v for k, v in r.items()})
    return out
