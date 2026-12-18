"""Load hash-verified notebook definitions and observe their actual fit inputs."""
import ast
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / "source"
OUT = HERE / "results"
CUR_HASH = "52ab60d5713cbc6a72ffd9551da50331c748bb74b5c055177a05a352c84a740e"
PRIMARY = "MB-VLGC (inclusive DTW, R auto order)"


def sha(path, algorithm="sha256"):
    return hashlib.new(algorithm, path.read_bytes()).hexdigest()


def load(source, cells):
    ns = {"__name__": "mb_vlgc_sensitivity", "np": np, "pd": pd}
    for index in cells:
        loc = f"notebook:cell[{index}]"
        tree = ast.parse(source[str(index)], filename=loc)
        tree.body = [n for n in tree.body if isinstance(
            n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)
        )]
        exec(compile(tree, loc, "exec"), ns)
    return ns


def source_cells(path):
    return json.loads(path.read_text())


def recorder(ns):
    parent = ns["VLGrangerCausality"]
    fits = []

    class Observer(parent):
        def analyze_causality(self, *args, **kw):
            self.raw = self.radius = self.anchor = None
            result = super().analyze_causality(*args, **kw)
            if "error" in result:
                raise ValueError(result["error"])
            fits.append((result, self.anchor, self.raw, self.radius, self.x, self.y, kw))
            return result

        def cross_correlation_analysis(self, Y, X, max_lag, *args, **kw):
            anchor, corr, values = super().cross_correlation_analysis(Y, X, max_lag, *args, **kw)
            self.x, self.y = X, Y
            self.anchor = dict(lag=anchor, corr=corr, values=values, horizon=max_lag,
                               allow_negative=kw.get("allow_neg_lag", True))
            return anchor, corr, values

        def dtw_variable_alignment(self, Y, X, window_size):
            self.raw = super().dtw_variable_alignment(Y, X, window_size)
            self.radius = window_size
            return self.raw

        def dtw_variable_alignment_forward(self, Y, X, window_size):
            self.raw = super().dtw_variable_alignment_forward(Y, X, window_size)
            self.radius = max(1, window_size)
            return self.raw

    ns["VLGrangerCausality"] = Observer
    return fits


def invoke(ns, fits, x, y, fs, **kwargs):
    fits.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = ns["vlf_granger"](x, y, fs, **kwargs)
    messages = [str(w.message) for w in caught]
    failures = [m for m in messages if any(x in m for x in
                ("DTW failed:", "Analysis failed:", "Insufficient data:", "Error processing band",
                 "Bandpass filtering failed"))]
    if failures:
        raise ValueError("; ".join(failures))
    assert isinstance(result["overall_causality"], (bool, np.bool_))
    return result, " | ".join(dict.fromkeys(messages))


def coordinates(selected, delay, order):
    """Return observed X indices for rows and every X column in the fitted H1 design."""
    idx = np.arange(len(selected))
    mapped = idx if delay < 0 else idx-selected
    if delay != 0:
        mapped = np.r_[mapped[1:], -1]
    rows = np.arange(order, len(selected))
    # X design terms use the warped row t−k, for k=1,...,order.
    source = mapped[rows[:, None] - np.arange(1, order+1)]
    assert (source >= 0).all() and (source < len(selected)).all()
    return rows, source


def timing(selected, delay, order, fit=None, anchor=None, x=None):
    rows, source = coordinates(selected, delay, order)
    offset = rows[:, None]-source
    first = offset[:, 0]
    if fit is not None:
        following = fit["following_result"]
        polarity = -1 if delay >= 0 and anchor["corr"] < 0 else 1
        expected = polarity*x[source]
        np.testing.assert_array_equal(fit["model_H1"].model.exog[:, 2::2], expected)
        assert fit["n_obs"] == len(rows) and len(following["nX"]) == len(selected)
    return dict(n_rows=len(rows), n_x_cells=offset.size,
                first_contemporaneous=int((first == 0).sum()), first_future=int((first < 0).sum()),
                any_contemporaneous_rows=int((offset == 0).any(axis=1).sum()),
                any_future_rows=int((offset < 0).any(axis=1).sum()),
                contemporaneous_cells=int((offset == 0).sum()), future_cells=int((offset < 0).sum()),
                min_offset=int(offset.min()), max_offset=int(offset.max()),
                median_first_offset=float(np.median(first)))


def pair_frame(a, b, keys):
    return a.merge(b, on=keys, suffixes=("_signed", "_restricted"), validate="one_to_one")
