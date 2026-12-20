"""Evaluate the two isolated MB order rules and the capped PCMCI+ baseline."""
import ast
import contextlib
import io
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path
from typing import Dict
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.io import loadmat

from generate import ROOT, CONFIG, digest

SOURCES = ROOT / "sources"
MB_METHODS = ("MB-VLGC old order", "MB-VLGC automatic")
BANDS = CONFIG["bands"]


def definitions(path, indices):
    cells = json.loads(path.read_text())["cells"]
    ns = dict(__name__="notebook_definitions", np=np, pd=pd, Dict=Dict)
    for i in indices:
        tree = ast.parse("".join(cells[i]["source"]))
        tree.body = [node for node in tree.body if isinstance(
            node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))]
        exec(compile(tree, f"{path.name}:cell[{i}]", "exec"), ns)
    return ns


def setup():
    global variants, pcmci, records, horizon
    records = []
    variants = {}
    for label, notebook in zip(MB_METHODS, ["synthetic_final/notebook_before.ipynb", "bandpass-granger.ipynb"]):
        ns = definitions(SOURCES / notebook, (3, 5, 7, 33))
        native = ns["VLGrangerCausality"]

        def trace_class(native, old):
            class Traced(native):
                def cross_correlation_analysis(self, *args, **kwargs):
                    result = super().cross_correlation_analysis(*args, **kwargs)
                    self.anchor = result[0]
                    return result

                def following_relation_analysis(self, Y, X, time_lag_window=None, **kwargs):
                    self.search = time_lag_window
                    return super().following_relation_analysis(Y, X, time_lag_window, **kwargs)

                def dtw_variable_alignment(self, Y, X, window_size):
                    self.bound = window_size
                    self.raw = super().dtw_variable_alignment(Y, X, window_size+int(old))
                    return self.raw

                def analyze_causality(self, *args, **kwargs):
                    self.bound = self.raw = self.anchor = self.search = None
                    fit = super().analyze_causality(*args, **kwargs)
                    records.append((fit, self.anchor, self.search, self.bound, self.raw))
                    return fit
            return Traced

        ns["VLGrangerCausality"] = trace_class(native, label == MB_METHODS[0])
        variants[label] = ns["vlf_granger"]
    ns = definitions(SOURCES / "bandpass-granger.ipynb", (30,))
    native_pcmci = ns["PCMCI"]

    class ExtendedPCMCI(native_pcmci):
        def run_pcmciplus(self, **kwargs):
            kwargs["tau_max"] = horizon
            return super().run_pcmciplus(**kwargs)

    ns["PCMCI"] = ExtendedPCMCI
    pcmci = ns["run_pcmci_analysis"]


def mb_fit(method, x, y, row, arrays):
    records.clear()
    started = time.perf_counter()
    error = ""
    bands = []
    result = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = variants[method](x, y, fs=CONFIG["fs"], max_lag=row.horizon,
                                      bands=BANDS, alpha=CONFIG["alpha"], gamma=CONFIG["gamma"],
                                      adaptive_lag=False, noise_aware=False, allow_neg_lag=True)
            if len(records) != len(BANDS):
                raise RuntimeError(f"Expected {len(BANDS)} band fits, captured {len(records)}")
            for j, (band, (fit, anchor, search, bound, raw)) in enumerate(zip(BANDS, records)):
                following = fit["following_result"]
                lag = np.asarray(following["opt_index_vec"])
                shift = following["opt_delay"] != 0
                if following["opt_delay"] < 0:
                    effective = np.zeros(row.n)
                elif not shift:
                    effective = np.r_[np.nan, lag[:-1] + 1]
                else:
                    effective = lag
                effective = effective.astype(float)
                effective[:fit["max_lag"]] = np.nan
                effective[np.arange(row.n) - effective < 0] = np.nan
                bands.append(dict(filename=row.filename, cohort=row.cohort, case=row.case, method=method,
                                  band=band, fit_order=fit["max_lag"], n_used=fit.get("n_obs"),
                                  nominal_horizon=row.horizon, ccf_search=search, ccf_anchor=anchor,
                                  dtw_bound=bound, p_value=fit["p_val"], bic_ratio=fit["BIC_diff_ratio"],
                                  individual_detection=bool(result["band_results"].iloc[j]["significant_individual"]),
                                  fit_error=fit.get("error", "") or ("" if "n_obs" in fit else "No regression fit")))
                prefix = f"{'old' if method == MB_METHODS[0] else 'auto'}_{j}"
                arrays[prefix+"_raw"] = np.full(row.n, np.nan) if raw is None else raw
                arrays[prefix+"_hybrid"] = lag
                arrays[prefix+"_effective"] = effective
            failed = [b["fit_error"] for b in bands if b["fit_error"]]
            if failed:
                error = "; ".join(failed)
            if not result["n_valid_bands"]:
                error = error or "No usable band estimates"
        except Exception as exc:
            error = str(exc)
    prediction = dict(method=method, predicted=None if error else result["overall_causality"],
                      error=error, p_value=result.get("combined_p_value"),
                      runtime_sec=time.perf_counter()-started,
                      warnings=" | ".join(dict.fromkeys(str(w.message) for w in caught)))
    return prediction, bands


def one(row):
    global horizon
    horizon = row.horizon
    path = ROOT / row.path
    assert digest(path) == row.sha256
    data = loadmat(path, simplify_cells=True)
    x, y = data["x"], data["y"]
    arrays, pred, bands = {}, [], []
    for method in MB_METHODS:
        p, b = mb_fit(method, x, y, row, arrays)
        pred.append(p)
        bands.extend(b)
    if row.actual:
        arrays["truth"] = data["delay_trajectories"]
        arrays["source_valid"] = data["source_indices"] >= 0
    np.savez_compressed(ROOT / "mb_paths" / Path(row.filename).stem, **arrays)
    if len(bands) == 6:
        for j in range(3):
            for key in ("raw", "hybrid"):
                np.testing.assert_array_equal(arrays[f"old_{j}_{key}"], arrays[f"auto_{j}_{key}"],
                    err_msg="Both variants must use identical alignment")
    stream = io.StringIO()
    started = time.perf_counter()
    with contextlib.redirect_stdout(stream), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = pcmci(x, y, max_lag=horizon, alpha=CONFIG["pcmci_alpha"])
            error = stream.getvalue().strip()
        except Exception as exc:
            result, error = {}, str(exc)
    pred.append(dict(method="PCMCI+", predicted=None if error else result["overall_causality"],
                     error=error, detected_lags=result.get("detected_lags"), p_value=result.get("combined_p_value"),
                     runtime_sec=time.perf_counter()-started,
                     warnings=" | ".join(dict.fromkeys(str(w.message) for w in caught))))
    return [dict(p,filename=row.filename,cohort=row.cohort,case=row.case) for p in pred], bands


if __name__ == "__main__":
    (ROOT / "mb_paths").mkdir(exist_ok=True)
    inputs = pd.read_csv(ROOT/"inputs.csv")
    setup()
    predictions, diagnostics = [], []
    with mp.get_context("fork").Pool(5) as pool:
        for i, (pred, bands) in enumerate(pool.imap_unordered(one, [SimpleNamespace(**row) for row in inputs.to_dict("records")], chunksize=1), 1):
            predictions.extend(pred)
            diagnostics.extend(bands)
            print(i, len(inputs), pred[0]["filename"], round(pred[-1]["runtime_sec"], 2), flush=True)
    pd.DataFrame(predictions).sort_values(["cohort","filename","method"]).to_csv(ROOT/"python_predictions.csv",index=False)
    pd.DataFrame(diagnostics).sort_values(["cohort","filename","method","band"]).to_csv(ROOT/"mb_band_fits.csv",index=False)
