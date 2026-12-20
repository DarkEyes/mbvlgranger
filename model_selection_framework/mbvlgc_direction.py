"""Direction fixes for MB-VLGC, tested on the archived CAMELS inputs.

The alignment step is Teddy's archived notebook code, unchanged. This module
changes only what happens around it:

F1  shift=False      Source regressors are q_{t-1}, ..., q_{t-p}. No one-sample advance.
F2  causal=True      One-pass causal Butterworth filter (Teddy's "single_pass" mode).
F3  order="bic"      Regression order chosen by BIC of a bivariate VAR, shared by both directions.
F4  direction rule   Net score with a time-reversal check (see decide_direction).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

# Unzipped CAMELS_final_results_review.zip. Default: a folder of that name next to this file.
_HERE = Path(__file__).resolve().parent
_LOCAL = _HERE / "CAMELS_final_results_review"
# Inside the repository, the frozen CAMELS runner and its configuration lie in
# archive/real_world_camels/final_execution.
_PREV = _HERE.parent / "archive"
ARCH = Path(os.environ.get("CAMELS_ARCHIVE", _LOCAL if _LOCAL.exists() else (_PREV if _PREV.exists() else _HERE.parent) / "real_world_camels" / "final_execution"))
sys.path.insert(0, str(ARCH))
import runner  # noqa: E402  (Teddy's archived runner: config and notebook loader)

CONFIG = runner.CONFIG
PP = CONFIG["preprocessing"]
INNER = CONFIG["support"]["inner_trim_days_each_side"]
BANDS = ("high", "low", "broadband")
PMAX = {"high": 20, "low": 60, "broadband": 45}


def load_namespace():
    return runner.load_notebook(ARCH / "source" / "bandpass-granger.ipynb")


def deseason(values, dates):
    """Teddy's primary annual-cycle removal: intercept plus three annual harmonics."""
    day = (pd.to_datetime(dates) - pd.Timestamp(PP["annual_origin"])).days.to_numpy()
    phase = 2 * np.pi * day / PP["annual_period_days"]
    terms = [fn(h * phase) for h in range(1, PP["annual_harmonics"] + 1) for fn in (np.sin, np.cos)]
    design = np.column_stack([np.ones(len(dates)), *terms])
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def filter_band(anomaly, band, causal):
    edges = CONFIG["representations"][band]["cycles_per_day"]
    if edges is None:
        return anomaly
    sos = signal.butter(PP["filter_order"], edges, fs=1.0, btype="bandpass", output="sos")
    if causal:
        return signal.sosfilt(sos, anomaly, axis=0)
    return signal.sosfiltfilt(sos, anomaly, axis=0, padtype="odd")


def prepare(raw, dates, causal, reverse=False):
    """Return the standardized 5845-day fit slice for each band, columns (P, Q).

    reverse=True reverses raw time before deseasoning and filtering, so the
    whole pipeline runs on time-reversed data.
    """
    trim = PP["filter_edge_trim_each_side_days"]
    if reverse:
        raw, dates = raw[::-1], dates[::-1]
    anomaly = deseason(raw, dates)
    out = {}
    for band in BANDS:
        sliced = filter_band(anomaly, band, causal)[trim:-trim][INNER:-INNER]
        out[band] = runner.standardize(sliced)
    return out


def lag_matrix(v, p):
    n = len(v)
    return np.column_stack([v[p - i:n - i] for i in range(1, p + 1)])


def rss(design, target):
    beta, *_ = np.linalg.lstsq(design, target, rcond=None)
    r = target - design @ beta
    return float(r @ r)


def granger_test(y, q, p):
    """Nested OLS with intercept. Source regressors q_{t-1}, ..., q_{t-p}."""
    n = len(y)
    target = y[p:]
    ones = np.ones((n - p, 1))
    ylags = lag_matrix(y, p)
    qlags = lag_matrix(q, p)
    rss0 = rss(np.hstack([ones, ylags]), target)
    rss1 = rss(np.hstack([ones, ylags, qlags]), target)
    m = n - p
    df_den = m - 2 * p - 1
    f = ((rss0 - rss1) / p) / (rss1 / df_den)
    return dict(rss0=rss0, rss1=rss1, F=f, p_val=float(stats.f.sf(f, p, df_den)),
                gc=float(np.log(rss0 / rss1)), order=p, rows=m)


def select_order(x, y, pmax):
    """BIC of the bivariate VAR(p) on common rows; the same p serves both directions."""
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


def aligned_source(ns, y, x, horizon, allow_neg=True):
    """Teddy's notebook alignment (CCF anchor, DTW, hybrid). Returns nX and the anchor.

    allow_neg=False selects the notebook's nonnegative search, so both directions are warped.
    """
    model = ns["VLGrangerCausality"]()
    following = model.following_relation_analysis(y, x, horizon, 0.2, allow_neg)
    return np.asarray(following["nX"], dtype=float), following


def fit_direction(ns, y, x, horizon, order, shift, align=True, allow_neg=True):
    if align:
        q, following = aligned_source(ns, y, x, horizon, allow_neg)
        if shift and following["opt_delay"] != 0:
            q = np.concatenate([q[1:], [0.0]])  # the archived one-sample advance
        anchor = int(np.argmax(np.abs(following["ccf_out"]))) - horizon
        mean_lag = float(np.mean(following["opt_index_vec"]))
    else:
        q, anchor, mean_lag = x, None, None
    res = granger_test(y, q, order)
    res.update(anchor=anchor, mean_lag=mean_lag)
    return res


def increment_test(y, x, q, p):
    """Does the aligned source q add prediction beyond ordinary source lags x_{t-1..t-p}?"""
    n = len(y)
    target = y[p:]
    base = np.hstack([np.ones((n - p, 1)), lag_matrix(y, p), lag_matrix(x, p)])
    rss0 = rss(base, target)
    rss1 = rss(np.hstack([base, lag_matrix(q, p)]), target)
    df_den = (n - p) - 3 * p - 1
    f = ((rss0 - rss1) / p) / (rss1 / df_den)
    return dict(F=f, p_val=float(stats.f.sf(f, p, df_den)), gc=float(np.log(rss0 / rss1)), order=p)
