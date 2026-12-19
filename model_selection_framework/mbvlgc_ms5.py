"""MB-VLGC as a model selection framework, fifth version: PCMCI+ is the fixed-lag model H1.

Idea (approved by Chai on 19 December 2026 before any run of this file). PCMCI+ is a strong detector of
fixed-lag relations. H2 and H3 add a moving delay and bands on top of the fixed-lag model.

Models. Every model is a regression on the unfiltered target:
  H0  target lags 1..p (order p by the Schwarz criterion on the first half, as in mbvlgc_ms4);
  H1  H0 + the lags of X that PCMCI+ selects as links X(t - tau) -> Y(t) on the first half.
      If PCMCI+ selects no lag, then H1 uses the one lag with the smallest PCMCI+ p-value;
  H2  H0 + aligned terms of X with one delay path (unchanged);
  H3  H0 + aligned terms of X per octave band (unchanged).
PCMCI+ settings are those of the paper's notebook: partial correlation with analytic significance,
pc_alpha = 0.01, tau_min = 0, tau_max = hmax. A link at any lag 1..hmax counts as "X causes Y".

Form (first half, four blocks): unchanged. The simplest model within one standard error of the best
model is selected (order H1 < H2 < H3).

Causation. Two decisions are recorded. They differ only when H1 is the selected form.
  flag_pc    H1 selected: the PCMCI+ decision on the whole record (pc_alpha = 0.01, any lag).
  flag_bonf  H1 selected: the smallest PCMCI+ p-value over lags 1..hmax, multiplied by hmax, is at most
             0.05 (Bonferroni correction over the lags; family-wise level 0.05).
  H2 or H3 selected (both decisions): the Clark-West statistic on the second half must exceed the
             statistics of 19 circularly shifted copies of X (level 0.05), as in mbvlgc_ms4.
The same two PCMCI+ decisions on the whole record are also returned as baselines
(pcmci_flag and pcmci_bonf_flag).
"""
import contextlib
import io

import numpy as np

import mbvlgc_v2 as v2
from mbvlgc_ms import WINDOWS, Q, aligned, _prepare
from mbvlgc_ms3 import _nw_var, oos_t
from mbvlgc_ms4 import max_order

N_SURR = 19
ORDER = ("H1", "H2", "H3")


def pcmci_links(x, y, tau_max, pc_alpha=0.01):
    """PCMCI+ on (x, y). Returns the lags with a link X(t - tau) -> Y(t) and the p-values per lag."""
    from tigramite import data_processing as pp
    from tigramite.pcmci import PCMCI
    from tigramite.independence_tests.parcorr import ParCorr
    frame = pp.DataFrame(np.column_stack([x, y]), var_names=["X", "Y"])
    with contextlib.redirect_stdout(io.StringIO()):
        res = PCMCI(dataframe=frame, cond_ind_test=ParCorr(significance="analytic"), verbosity=0).run_pcmciplus(
            tau_min=0, tau_max=int(tau_max), pc_alpha=pc_alpha)
    graph, pmat = res["graph"], res["p_matrix"]
    lags = [tau for tau in range(1, int(tau_max) + 1) if graph[0, 1, tau] != ""]
    return lags, np.asarray(pmat[0, 1, 1:], float)


def mbvlgc(source, target, fs=1.0, hmax=25, n_surr=N_SURR, seed=0):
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

    # PCMCI+: lags for H1 from the first half; decisions from the whole record.
    lags_half, p_half = pcmci_links(x[:half], y[:half], hmax)
    h1_lags = lags_half or [1 + int(np.argmin(p_half))]
    lags_full, p_full = pcmci_links(x, y, hmax)
    pc_flag = bool(lags_full)
    bonf_flag = bool(np.nanmin(p_full) * hmax <= 0.05)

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
    designs = {"H1": np.hstack([X0, np.column_stack([x[rows - tau] for tau in h1_lags])]),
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
    aligned_flag, ran = None, 0
    if selected != "H1":
        rng = np.random.default_rng(seed)
        config = [(None, bb[1], bb[2])] if selected == "H2" else [(c[0], c[2], c[3]) for c in kept]
        aligned_flag = True
        for sft in rng.integers(n // 4, 3 * n // 4, n_surr):
            xs = np.roll(x, int(sft))
            cols = [X0] + [aligned(y, xs, band, fs, hmax, half, al, w)[0][rows] for band, al, w in config]
            ran += 1
            if oos_t(tgt, X0, np.hstack(cols))[0] >= stat[selected][0]:
                aligned_flag = False
                break
    flag_pc = pc_flag if selected == "H1" else aligned_flag
    flag_bonf = bonf_flag if selected == "H1" else aligned_flag
    return dict(flag_pc=bool(flag_pc), flag_bonf=bool(flag_bonf), selected=selected, best=best,
                reported_pc=selected if flag_pc else "H0", reported_bonf=selected if flag_bonf else "H0",
                pcmci_flag=pc_flag, pcmci_bonf_flag=bonf_flag, pcmci_lags=" ".join(map(str, lags_full)),
                h1_lags=" ".join(map(str, h1_lags)), gain=stat[selected][1],
                H1_gain=stat["H1"][1], H2_gain=stat["H2"][1], H3_gain=stat["H3"][1],
                val_gain_H1=1 - err["H1"].mean() / err0.mean(), val_gain_H2=1 - err["H2"].mean() / err0.mean(),
                val_gain_H3=1 - err["H3"].mean() / err0.mean(),
                order=p, n_bands=len(bands), kept_bands=len(kept), surrogates_run=ran,
                delay_paths={"broadband": bb[4], **{str(c[0]): c[5] for c in kept}})
