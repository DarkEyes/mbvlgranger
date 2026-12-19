"""MB-VLGC as a model selection framework, sixth version: both halves of the record are used for the test.

Base: mbvlgc_ms4 (H1 is normal Granger causality with the order chosen by the Schwarz criterion).
The models H0 to H3, the choice of the form with the Occam rule, and the tests are unchanged.

Change ("Upgrade 1", approved by Chai on 19 December 2026 before any run of this file).
  Run A: the first half chooses the form and the second half tests it (as in mbvlgc_ms4).
  Run B: the same procedure on the record rotated by half its length, so that the second half chooses
         the form and the first half tests it. Both series are rotated by the same amount.
  Each run tests at level 0.025: H1 by the Clark-West statistic (one-sided), H2 or H3 by the Clark-West
  statistic against 39 circularly shifted copies of X.
  Decision "flag": run A or run B says yes (Bonferroni, level 0.05 in total).
  Reported form: the form of the run that says yes. If both say yes, the form of the run with the
  larger out-of-sample gain.
Also returned for comparison: "flag_single", the decision of mbvlgc_ms4 on run A alone at level 0.05
(Clark-West one-sided 0.05 for H1; the first 19 shifted copies for H2 or H3).
"""
import numpy as np

import mbvlgc_v2 as v2
from mbvlgc_ms import WINDOWS, Q, aligned, _prepare
from mbvlgc_ms3 import _nw_var, oos_t
from mbvlgc_ms4 import max_order

ORDER = ("H1", "H2", "H3")
T05, T025 = 1.6448536269514722, 1.959963984540054


def _run(source, target, fs, hmax, seed):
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
    bands, _, _ = v2.octave_bands(n, fs, hmax, "hmax")
    per_band = [(band,) + best_candidate(band) for band in bands]
    kept = [c for c in per_band if c[1] < base] or [min(per_band, key=lambda c: c[1])]
    designs = {"H1": np.hstack([X0, v2.lag_matrix(x, p)[rows - p]]),
               "H2": np.hstack([X0, bb[3]]),
               "H3": np.hstack([X0] + [c[4] for c in kept])}
    err = {k: cv_err(X, (1, 3)) for k, X in designs.items()}
    best = min(ORDER, key=lambda k: err[k].mean())
    selected = best
    for k in ORDER:
        diff = err[k] - err[best]
        if k == best or diff.mean() <= np.sqrt(_nw_var(diff)):
            selected = k
            break
    t_sel, gain = oos_t(tgt, X0, designs[selected])
    if selected == "H1":
        return dict(selected=selected, gain=gain, flag05=bool(t_sel > T05), flag025=bool(t_sel > T025), order=p)
    rng = np.random.default_rng(seed)
    config = [(None, bb[1], bb[2])] if selected == "H2" else [(c[0], c[2], c[3]) for c in kept]
    beaten_at = None
    for i, sft in enumerate(rng.integers(n // 4, 3 * n // 4, 39)):
        xs = np.roll(x, int(sft))
        cols = [X0] + [aligned(y, xs, band, fs, hmax, half, al, w)[0][rows] for band, al, w in config]
        if oos_t(tgt, X0, np.hstack(cols))[0] >= t_sel:
            beaten_at = i
            break
    return dict(selected=selected, gain=gain, flag05=bool(beaten_at is None or beaten_at >= 19),
                flag025=bool(beaten_at is None), order=p)


def mbvlgc(source, target, fs=1.0, hmax=25, seed=0):
    x, y = np.asarray(source, float), np.asarray(target, float)
    half = len(y) // 2
    a = _run(x, y, fs, hmax, seed)
    b = _run(np.roll(x, -half), np.roll(y, -half), fs, hmax, seed + 1)
    flag = a["flag025"] or b["flag025"]
    yes = [r for r in (a, b) if r["flag025"]]
    form = max(yes, key=lambda r: r["gain"])["selected"] if yes else "H0"
    return dict(flag=bool(flag), reported=form, flag_single=a["flag05"],
                reported_single=a["selected"] if a["flag05"] else "H0",
                selected_a=a["selected"], selected_b=b["selected"], flag_a=a["flag025"], flag_b=b["flag025"],
                gain_a=a["gain"], gain_b=b["gain"], order_a=a["order"], order_b=b["order"])
