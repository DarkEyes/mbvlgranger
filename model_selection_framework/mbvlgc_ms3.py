"""MB-VLGC as a model selection framework, third version. One run records three decisions.

Models H0 to H3, the first-half choice of alignment type, window, and bands, and the Occam rule are the
same as in mbvlgc_ms2.py. This file changes only the test on the second half.

Background. In run_ladder.py, mbvlgc_ms2 detected fewer pairs than plain Granger with lags 1..60 at
coupling 0.25. Among the 106 missed pairs with a long or moving delay, 94 had H1 as the selected form
(the Occam rule fell back to H1, and the H1 variant with lags 1..p had no power), and 12 had H2 or H3.

Decisions recorded per pair (all at level 0.05):
  flag_raw   mbvlgc_ms2 as it was: H1 variant by squared error; H2 or H3 tested by the raw gain against
             19 circularly shifted copies of X.
  flag_cw    Change 1 (approved by Chai before the run): H2 or H3 are tested by the Clark-West statistic
             against the Clark-West statistics of the 19 shifted copies. Everything else as in flag_raw.
  flag_cw2   Change 1 and Change 2. Change 2: the H1 variant (lags 1..p or lags 1..min(hmax, 60)) is the
             variant with the larger Clark-West statistic on blocks 1 and 3 of the first half.
             The Occam rule then uses this H1 variant. Change 2 was added by Claude after the count above
             and before the run. It was not part of Chai's approval.
The Clark-West statistic is the t statistic of e0^2 - e1^2 + (f0 - f1)^2, where e0 and f0 are the forecast
error and the forecast of H0, and e1 and f1 are those of the larger model (Newey-West variance).
"""
import numpy as np

import mbvlgc_v2 as v2
from mbvlgc_ms import WINDOWS, Q, aligned, _prepare

N_SURR = 19
ORDER = ("H1", "H2", "H3")


def _nw_var(u):
    m = len(u)
    u = u - u.mean()
    L = int(np.floor(4 * (m / 100) ** (2 / 9)))
    lrv = u @ u / m + 2 * sum((1 - k / (L + 1)) * (u[k:] @ u[:-k]) / m for k in range(1, L + 1))
    return max(float(lrv), 0.0) / m


def _t(f):
    v = _nw_var(f)
    return float(f.mean() / np.sqrt(v)) if v > 0 else (np.inf if f.mean() > 0 else -np.inf)


def oos_t(tgt, X0, X1, blocks=5):
    """Clark-West t statistic and out-of-sample gain on the second half of the rows (expanding fits)."""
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

    def cv_parts(X, blocks):
        """Forecast errors and forecasts on the given blocks of the first half."""
        e, h = [], []
        for k in blocks:
            ev = (idx >= cuts[k]) & (idx < cuts[k + 1])
            beta, *_ = np.linalg.lstsq(X[:first][~ev], tgt[:first][~ev], rcond=None)
            h.append(X[:first][ev] @ beta)
            e.append(tgt[:first][ev] - h[-1])
        return np.concatenate(e), np.concatenate(h)

    def cv(X, blocks):
        e, _ = cv_parts(X, blocks)
        return float(e @ e)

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
    h1 = {"H1_short": np.hstack([X0, v2.lag_matrix(x, p)[rows - p]]),
          "H1_long": np.hstack([X0, v2.lag_matrix(x, L)[rows - L]])}
    aligned_designs = {"H2": np.hstack([X0, bb[3]]), "H3": np.hstack([X0] + [c[4] for c in kept])}

    # H1 variant: by squared error (as before) and by the Clark-West statistic (Change 2).
    e0, f0 = cv_parts(X0, (0, 2))
    cw13 = {}
    for k, X in h1.items():
        e1, f1 = cv_parts(X, (0, 2))
        cw13[k] = _t(e0 ** 2 - e1 ** 2 + (f0 - f1) ** 2)
    variant_mse = min(h1, key=lambda k: cv(h1[k], (0, 2)))
    variant_cw = max(h1, key=cw13.get)

    # Occam rule on blocks 2 and 4, once per H1 variant.
    err = {k: cv_parts(X, (1, 3))[0] ** 2 for k, X in {**h1, **aligned_designs}.items()}
    err0 = cv_parts(X0, (1, 3))[0] ** 2

    def occam(variant):
        e = {"H1": err[variant], "H2": err["H2"], "H3": err["H3"]}
        best = min(ORDER, key=lambda k: e[k].mean())
        for k in ORDER:
            diff = e[k] - e[best]
            if k == best or diff.mean() <= np.sqrt(_nw_var(diff)):
                return k, best
    sel_mse, best_mse = occam(variant_mse)
    sel_cw, best_cw = occam(variant_cw)

    # Second half: statistics of every model.
    stat = {k: oos_t(tgt, X0, X) for k, X in {**h1, **aligned_designs}.items()}
    T05 = 1.6448536269514722
    surr = {}

    def copies(model):
        if model not in surr:
            rng = np.random.default_rng(seed)
            config = [(None, bb[1], bb[2])] if model == "H2" else [(c[0], c[2], c[3]) for c in kept]
            out = []
            for sft in rng.integers(n // 4, 3 * n // 4, n_surr):
                xs = np.roll(x, int(sft))
                cols = [X0] + [aligned(y, xs, band, fs, hmax, half, al, w)[0][rows] for band, al, w in config]
                out.append(oos_t(tgt, X0, np.hstack(cols)))
            surr[model] = np.array(out)
        return surr[model]

    def decide(selected, variant, use_cw):
        if selected == "H1":
            return bool(stat[variant][0] > T05)
        c = copies(selected)
        return bool(stat[selected][0] > c[:, 0].max()) if use_cw else bool(stat[selected][1] > c[:, 1].max())

    flag_raw = decide(sel_mse, variant_mse, False)
    flag_cw = decide(sel_mse, variant_mse, True)
    flag_cw2 = decide(sel_cw, variant_cw, True)
    gain = lambda sel, var: stat[var][1] if sel == "H1" else stat[sel][1]
    return dict(flag_raw=flag_raw, flag_cw=flag_cw, flag_cw2=flag_cw2,
                selected=sel_mse, selected2=sel_cw, best_unpenalized=best_mse, best_unpenalized2=best_cw,
                reported_raw=sel_mse if flag_raw else "H0", reported_cw=sel_mse if flag_cw else "H0",
                reported_cw2=sel_cw if flag_cw2 else "H0",
                h1_variant=variant_mse, h1_variant2=variant_cw,
                gain=gain(sel_mse, variant_mse), gain2=gain(sel_cw, variant_cw),
                H1_short_gain=stat["H1_short"][1], H1_long_gain=stat["H1_long"][1], H2_gain=stat["H2"][1], H3_gain=stat["H3"][1],
                H1_short_t=stat["H1_short"][0], H1_long_t=stat["H1_long"][0], H2_t=stat["H2"][0], H3_t=stat["H3"][0],
                plain_short_flag=bool(stat["H1_short"][0] > T05), plain_long_flag=bool(stat["H1_long"][0] > T05),
                val_gain_H2=1 - err["H2"].mean() / err0.mean(), val_gain_H3=1 - err["H3"].mean() / err0.mean(),
                val_gain_H1_short=1 - err["H1_short"].mean() / err0.mean(), val_gain_H1_long=1 - err["H1_long"].mean() / err0.mean(),
                order=p, n_bands=len(bands), kept_bands=len(kept), surrogates_run=n_surr * len(surr))
