"""The validated notebook estimator with a fixed regression order and signed horizon."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from dtaidistance import dtw
from scipy import stats

from prepare import CFG, ROOT, HERE, FS, sha
sys.path.append(str(ROOT / "mb_vlgc_search_sensitivity"))
from common import coordinates, load  # noqa: E402


class BandedDTW:
    """Compact DTAIDistance recurrence, with unchanged pruning and tie order."""

    def __init__(self, library):
        self.library = ctypes.CDLL(str(library))
        self.path = self.library.banded_path
        real = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
        integer = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
        self.path.argtypes = [real, real, ctypes.c_int, ctypes.c_int, ctypes.c_double, integer, integer]
        self.path.restype = ctypes.c_int

    def warping_paths(self, y, x, window, use_pruning):
        assert use_pruning and len(y) == len(x) and 1 <= window <= len(y)
        y, x = np.ascontiguousarray(y), np.ascontiguousarray(x)
        n = len(y)
        i, j = np.empty(2*n, dtype=np.int32), np.empty(2*n, dtype=np.int32)
        upper = dtw.ub_euclidean(y, x)**2
        size = self.path(y, x, n, window, upper, i, j)
        if not 0 < size <= 2*n:
            raise RuntimeError("Compact DTW path failed")
        return None, list(zip(i[size-1::-1], j[size-1::-1], strict=True))

    def best_path(self, path):
        return path


def build(out):
    source = HERE / "bootstrap_dtw.c"
    hash8 = sha(source)[:12]
    dest = out / f"dtw_{hash8}.dylib"
    if not dest.exists():
        tempfile = out / f"dtw_{hash8}.{os.getpid()}.dylib"
        subprocess.run(["clang", "-O3", "-fno-fast-math", "-ffp-contract=off", "-dynamiclib",
                        str(source), "-o", str(tempfile)], check=True)
        tempfile.replace(dest)
    return dest.resolve()


class NativeVL:
    def __init__(self, library=None):
        notebook = ROOT / "bandpass-granger.ipynb"
        assert sha(notebook) == CFG["notebook_sha256"]
        cells = json.loads(notebook.read_text())["cells"]
        self.ns = load({str(i): "".join(cells[i]["source"]) for i in (3, 5, 7)}, (3, 5, 7))
        if library:
            self.ns["dtw"] = BandedDTW(library)
        self.bank = self.ns["FrequencyBandVLGranger"]()
        base = self.ns["VLGrangerCausality"]

        class FixedOrderWithHorizon(base):
            def following_relation_analysis(self, Y, X, time_lag_window=None, lag_window=.2, allow_neg_lag=True):
                return super().following_relation_analysis(Y, X, self.horizon, lag_window, allow_neg_lag)

        self.model = FixedOrderWithHorizon()

    def filter(self, x, edges):
        values, info = self.bank.apply_bandpass_filter(x, *edges, FS)
        if not info["success"]:
            raise ValueError(f"Filter failure {edges}: {info.get('error')}")
        np.testing.assert_allclose(info["actual_frequencies"], edges, atol=1e-11, rtol=0)
        return values

    def fit(self, x, y, horizon, p, observed):
        self.model.horizon = horizon
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            model = self.model.analyze_causality(y, x, max_lag=p, auto_lag=False, allow_neg_lag=True,
                                                 alpha=CFG["alpha"], gamma=CFG["gamma"])
        notices = " | ".join(dict.fromkeys(str(w.message) for w in captured))
        if "error" in model or any(s in notices for s in ("DTW failed", "Analysis failed", "Insufficient")):
            raise ValueError(model.get("error", notices))
        f = model["following_result"]
        selected = f["opt_index_vec"]
        ccf = f["ccf_out"]
        anchor = int(np.argmax(np.abs(ccf))) - horizon
        full = model["model_H1"]
        if full.model.rank != 2*p+1 or not np.isfinite(ccf).all() or np.max(np.abs(selected)) > horizon:
            raise ValueError("Unusable rank or CCF/alignment values")
        p_tail = float(stats.f.sf(model["ftest"], p, full.df_resid))
        row = dict(vl_f=model["ftest"], vl_p_native=model["p_val"], vl_p_tail=p_tail,
                   vl_bic_ratio=model["BIC_diff_ratio"], vl_flag=model["XgCsY"] or model["XgCsY_ftest"],
                   horizon=horizon, vl_order=p)
        fixed_trim = max(CFG["horizons_samples"])
        t = np.arange(fixed_trim, len(x) - fixed_trim)
        lag = np.arange(-horizon, horizon + 1)
        windows = np.lib.stride_tricks.sliding_window_view(x, len(t))[
            np.arange(fixed_trim+horizon, fixed_trim-horizon-1, -1)
        ]
        yc = y[t] - y[t].mean()
        sums = windows.sum(axis=1)
        variance = np.einsum("ij,ij->i", windows, windows) - sums*sums / len(t)
        cc_ref = (windows @ yc) / np.sqrt(variance * (yc @ yc))
        best = min(range(len(lag)), key=lambda i: (-abs(cc_ref[i]), abs(lag[i]), lag[i]))
        ccf_abs = abs(cc_ref[best])
        row.update(ccf_abs=ccf_abs, anchor_samples=anchor, ccf_lag_samples=int(lag[best]))
        if not observed:
            return row, None

        delay = f["opt_delay"]
        rows, source = coordinates(selected, delay, p)
        shifted_sign = -1 if anchor >= 0 and ccf[anchor+horizon] < 0 else 1
        np.testing.assert_array_equal(full.model.exog[:, 2::2], shifted_sign*x[source])
        offsets = rows[:, None] - source
        q = np.quantile(selected, [.25, .5, .75])
        absr = np.abs(cc_ref)
        maxima = ((absr >= np.r_[-np.inf, absr[:-1]]) & (absr >= np.r_[absr[1:], -np.inf]) &
                  (absr >= ccf_abs - .01) & (np.abs(lag - lag[best]) >= 2))
        row.update(vl_n_rows=len(rows), fallback=anchor < 0, alignment_mean_samples=float(delay),
                   alignment_median_samples=float(q[1]), alignment_iqr_samples=float(q[2]-q[0]),
                   selected_zero_share=float(np.mean(selected == 0)), dtw_selected_share=float(f["VL_val"]),
                   anchor_r=float(ccf[anchor+horizon]), anchor_at_boundary=abs(anchor) == horizon,
                   same_row_x1_share=float(np.mean(offsets[:, 0] == 0)),
                   future_x_cell_share=float(np.mean(offsets < 0)),
                   effective_x1_median=float(np.median(offsets[:, 0])),
                   ccf_r=float(cc_ref[best]), ccf_rivals=int(maxima.sum()),
                   ccf_at_boundary=abs(lag[best]) == horizon, warnings=notices)
        return row, (selected.astype(np.int16), offsets[:, 0].astype(np.int16), lag, cc_ref)

    def fisher(self, rows):
        native = np.array([r["vl_p_native"] for r in rows])
        stable = np.array([max(r["vl_p_tail"], np.finfo(float).tiny) for r in rows])
        with np.errstate(divide="ignore"):
            p, _ = self.ns["fishers_combined_test"](native)
        return dict(mb_p_native=p, mb_flag=p <= CFG["alpha"], mb_statistic=float(-2*np.log(stable).sum()))
