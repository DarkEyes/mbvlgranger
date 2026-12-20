"""Run the frozen CAMELS protocol or exercise the same adapter on fixtures."""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from dtaidistance import dtw

from freeze import digest

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
ORDER = CONFIG["estimator"]["fixed_regression_order"]
DIRECTIONS = {"P_to_Q": (0, 1), "Q_to_P": (1, 0)}


class PathProbe:
    """Observe calls without changing the DTW implementation or its arguments."""

    def __init__(self):
        self.window = None
        self.last = None

    def warping_paths(self, y, x, *, window, use_pruning):
        self.window = window
        return dtw.warping_paths(y, x, window=window, use_pruning=use_pruning)

    def best_path(self, paths):
        self.last = dtw.best_path(paths)
        return self.last


def load_notebook(path):
    if digest(path) != CONFIG["estimator"]["notebook_sha256"]:
        raise ValueError("Authoritative notebook digest differs from the frozen digest")
    cells = json.loads(path.read_text())["cells"]
    namespace = {}
    for index in (3, 5):
        tree = ast.parse("".join(cells[index]["source"]))
        tree.body = [node for node in tree.body if isinstance(
            node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)
        )]
        exec(compile(tree, f"{path.name} cell {index}", "exec"), namespace)
    return namespace


def standardize(a):
    sd = a.std(axis=0)
    if not np.isfinite(a).all() or np.any(sd <= 0):
        raise ValueError("Nonfinite or constant input")
    return (a - a.mean(axis=0)) / sd


def correlation_reference(y, x, horizon, trim=45):
    t = np.arange(trim, len(y) - trim)
    lags = np.arange(-horizon, horizon + 1)
    correlations = np.array([np.corrcoef(y[t], x[t - lag])[0, 1] for lag in lags])
    if not np.isfinite(correlations).all():
        raise ValueError("Nonfinite reference CCF")
    winner = min(range(len(lags)), key=lambda i: (-abs(correlations[i]), abs(lags[i]), lags[i]))
    abs_r = np.abs(correlations)
    local = (abs_r >= np.r_[-np.inf, abs_r[:-1]]) & (abs_r >= np.r_[abs_r[1:], -np.inf])
    competitor = local & (abs_r >= abs_r[winner] - .01) & (np.abs(lags - lags[winner]) >= 2)
    summary = dict(ccf_delay=int(lags[winner]), ccf_r=float(correlations[winner]),
                   ccf_boundary=bool(abs(lags[winner]) == horizon),
                   ccf_competing_count=int(competitor.sum()), ccf_target_days=len(t))
    return summary, pd.DataFrame({"lag_days": lags, "r": correlations, "competing": competitor})


def fit(namespace, y, x, horizon, trim=45):
    probe = PathProbe()
    namespace["dtw"] = probe
    base = namespace["VLGrangerCausality"]

    class Adapter(base):
        def following_relation_analysis(self, Y, X, time_lag_window=None, lag_window=.2, allow_neg_lag=True):
            return super().following_relation_analysis(Y, X, horizon, lag_window, allow_neg_lag)

    model = Adapter()
    clock = perf_counter()
    status = dict(horizon_days=horizon, fit_status="failed", native_enhanced=False)
    trace = {}
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            result = model.analyze_causality(y, x, alpha=.05, max_lag=ORDER,
                                             gamma=.5, auto_lag=False, allow_neg_lag=True)
            if "error" in result:
                raise ValueError(result["error"])
            following = result["following_result"]
            native_ccf = np.asarray(following["ccf_out"])
            if not np.isfinite(native_ccf).all() or len(native_ccf) != 2 * horizon + 1:
                raise ValueError("Invalid notebook CCF")
            peak = int(np.argmax(np.abs(native_ccf)))
            anchor = peak - horizon
            signed_r = float(native_ccf[peak])
            hybrid = np.asarray(following["opt_index_vec"])
            idx = np.arange(len(y))
            if hybrid.shape != y.shape or np.any(np.abs(hybrid) > horizon):
                raise ValueError("Invalid selected hybrid support")
            if anchor < 0:
                if probe.window is not None or not np.all(hybrid == anchor):
                    raise ValueError("Negative anchor did not take native fallback")
                source_index = idx
                raw_caps = None
            else:
                if probe.window != anchor + 1 or not probe.last:
                    raise ValueError("Missing DTW path or incorrect inclusive window")
                path = np.asarray(probe.last)
                if (not np.array_equal(np.unique(path[:, 0]), idx)
                        or np.any(np.abs(path[:, 0] - path[:, 1]) > anchor)
                        or np.any(path < 0) or np.any(path >= len(y))
                        or np.any(hybrid < 0)):
                    raise ValueError("Invalid path or hybrid support")
                raw_caps = float(np.mean(np.abs(path[:, 0] - path[:, 1]) == anchor))
                source_index = idx - hybrid
            if np.any(source_index < 0) or np.any(source_index >= len(y)):
                raise ValueError("Selected source outside input")
            flipped = anchor >= 0 and signed_r < 0
            work_x = -x if flipped else x
            np.testing.assert_array_equal(following["nX"], work_x[source_index])
            h0, h1 = result["model_H0"], result["model_H1"]
            if (result["max_lag"] != ORDER or result["n_obs"] != len(y) - ORDER
                    or h0.model.rank != ORDER + 1 or h1.model.rank != 2 * ORDER + 1):
                raise ValueError("Wrong regression support, order or rank")
            np.testing.assert_array_equal(h0.model.endog, y[ORDER:])
            np.testing.assert_array_equal(h1.model.endog, y[ORDER:])
            targets = idx[ORDER:]
            reindex = int(following["opt_delay"] != 0)
            offsets = np.column_stack([
                targets - source_index[targets - lag + reindex] for lag in range(1, ORDER + 1)
            ])
            np.testing.assert_array_equal(h1.model.exog[:, 2::2], work_x[targets[:, None] - offsets])
            if np.any(offsets < 0):
                raise ValueError("Future source index in regression")
            rss0, rss1 = float(h0.ssr), float(h1.ssr)
            native_fields = ("ftest", "p_val", "BIC_H0", "BIC_H1", "BIC_diff_ratio",
                             "XgCsY", "XgCsY_ftest", "XgCsY_BIC", "max_lag", "n_obs")
            if not np.isfinite([rss0, rss1, *(result[key] for key in native_fields)]).all() or rss0 <= 0:
                raise ValueError("Invalid native fit statistics")
            characteristic = hybrid[trim:len(y) - trim]
            q25, median, q75 = np.quantile(characteristic, [.25, .5, .75])
            decision, confidence, criterion = model._enhanced_causality_decision(result)
            status.update({key: np.asarray(result[key]).item() for key in native_fields})
            status.update(fit_status="ok", native_enhanced=bool(decision),
                          native_confidence=confidence, native_criterion=criterion,
                          rss_restricted=rss0, rss_full=rss1, fractional_rss_gain=(rss0 - rss1) / rss0,
                          rank_restricted=int(h0.model.rank), rank_full=int(h1.model.rank),
                          anchor_days=anchor, anchor_r=signed_r, anchor_boundary=abs(anchor) == horizon,
                          dtw_radius_days=anchor if anchor >= 0 else None, dtw_library_window=probe.window,
                          dtw_abs_radius_path_cell_share=raw_caps, polarity_flip=flipped,
                          negative_anchor_fallback=anchor < 0, notebook_full_mean_days=following["opt_delay"],
                          notebook_variable_share=following["VL_val"],
                          characteristic_days=float(characteristic.mean()), timing_days=len(characteristic),
                          median_days=float(median), q25_days=float(q25), q75_days=float(q75),
                          iqr_days=float(q75 - q25), sd_days=float(characteristic.std()),
                          zero_day_share=float(np.mean(characteristic == 0)),
                          selected_abs_horizon_share=float(np.mean(np.abs(characteristic) == horizon)),
                          selected_dtw_radius_share=(float(np.mean(characteristic == anchor)) if anchor >= 0 else None),
                          effective_x1_zero_share=float(np.mean(offsets[:, 0] == 0)),
                          effective_x1_median_days=float(np.median(offsets[:, 0])))
            trace = dict(hybrid=hybrid, native_ccf=native_ccf, effective_x_offsets=offsets)
        except (ValueError, ArithmeticError, AssertionError, np.linalg.LinAlgError) as error:
            status.update(error=str(error))
    status["warnings"] = " | ".join(str(w.message) for w in captured)
    if any("DTW failed" in str(w.message) for w in captured):
        status.update(fit_status="failed", native_enhanced=False, error="Native DTW fallback")
        trace = {}
    status["elapsed_s"] = perf_counter() - clock
    return status, trace


def atomic_csv(table, path):
    temp = path.with_suffix(".tmp")
    table.to_csv(temp, index=False)
    temp.replace(path)


def analyze_basin(item):
    gauge, directory, out, notebook = item
    namespace = load_notebook(notebook)
    source = directory / f"{gauge}.npz"
    if digest(source) != CONFIG["staged_sha256"][gauge]:
        raise ValueError(f"Changed staged input: {gauge}")
    support = CONFIG["support"]
    inner = support["inner_trim_days_each_side"]
    trim = support["timing_trim_days_each_side"]
    fit_rows, decisions, references, ccf_values = [], [], [], []
    with np.load(source, allow_pickle=False) as d:
        dates = d["dates"][365 + inner:-365 - inner]
        data = {band: standardize(d[band][inner:-inner]) for band in CONFIG["representations"]}
    assert len(dates) == support["fit_days"] and str(dates[0]) == support["fit_start"]
    assert str(dates[-1]) == support["fit_end"]
    traces = {"fit_dates": dates, "regression_dates": dates[ORDER:],
              "timing_mask": (np.arange(len(dates)) >= trim) & (np.arange(len(dates)) < len(dates) - trim)}
    for direction, (source_idx, target_idx) in DIRECTIONS.items():
        for setting in ("primary", "shared"):
            band_results = {}
            for band, rep in CONFIG["representations"].items():
                if setting == "shared" and band == "broadband":
                    continue
                horizon = rep["search_limit_days"] if setting == "primary" else CONFIG["shared_horizon_days"]
                y, x = data[band][:, target_idx], data[band][:, source_idx]
                key = dict(gauge_id=gauge, direction=direction, setting=setting, band=band)
                row, trace = fit(namespace, y, x, horizon, trim)
                fit_rows.append(key | row)
                for name, arr in trace.items():
                    traces[f"{direction}__{setting}__{band}__{name}"] = arr
                if band != "broadband":
                    try:
                        ref, curve = correlation_reference(y, x, horizon, trim)
                        references.append(key | dict(status="ok") | ref)
                        ccf_values.append(curve.assign(**key))
                    except ValueError as error:
                        references.append(key | dict(status="failed", error=str(error)))
                    if row["fit_status"] == "ok":
                        band_results[band] = dict(analysis_success=True, quality="good",
                            causality=row["native_enhanced"], bic_ratio=row["BIC_diff_ratio"],
                            detected_delay=int(row["notebook_full_mean_days"]))
                else:
                    decisions.append(dict(gauge_id=gauge, direction=direction, setting=setting,
                        method="broadband_VLGC", detected=row["native_enhanced"], fit_status=row["fit_status"]))
            wrapper = namespace["FrequencyBandVLGranger"]()
            consistency = wrapper.assess_cross_band_consistency(band_results)
            combined = wrapper.make_overall_causality_decision(
                band_results, consistency, len(band_results), sum(v["causality"] for v in band_results.values()))
            complete = len(band_results) == 2
            decisions.append(dict(gauge_id=gauge, direction=direction, setting=setting, method="MB_VLGC",
                detected=bool(complete and combined["causality"]), fit_status="ok" if complete else "failed",
                native_partial_or_complete=bool(combined["causality"]), confidence=combined["confidence"],
                evidence_strength=combined["evidence_strength"], successful_bands=len(band_results)))
    assert len(fit_rows) == 10 and len(decisions) == 6 and len(references) == 8
    atomic_csv(pd.DataFrame(fit_rows), out / "basins" / f"{gauge}_fits.csv")
    atomic_csv(pd.DataFrame(decisions), out / "basins" / f"{gauge}_decisions.csv")
    atomic_csv(pd.DataFrame(references), out / "basins" / f"{gauge}_references.csv")
    atomic_csv(pd.concat(ccf_values, ignore_index=True) if ccf_values else pd.DataFrame(
        columns=["gauge_id", "direction", "setting", "band", "lag_days", "r", "competing"]),
        out / "basins" / f"{gauge}_ccf.csv")
    atomic_csv(pd.DataFrame(data["broadband"], columns=["x", "y"]), out / "gg_inputs" / f"{gauge}.csv")
    path = out / "trajectories" / f"{gauge}.npz"
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **traces)
    path.with_suffix(".tmp").replace(path)
    return gauge


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    if (receipt.get("confirmed_sent") is not True
            or receipt.get("protocol_sha256") != digest(HERE / "protocol.md")
            or receipt.get("config_sha256") != digest(HERE / "config.json")
            or not receipt.get("confirmation")):
        parser.error("A recorded confirmation that Teddy sent this exact protocol is required")
    load_notebook(args.notebook)
    gauges = sorted(CONFIG["staged_sha256"])
    for path in ("basins", "trajectories", "gg_inputs", "gg"):
        (args.out / path).mkdir(parents=True, exist_ok=True)
    write_json(args.out / "run_manifest.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": receipt["protocol_sha256"], "config_sha256": receipt["config_sha256"],
        "notebook_sha256": digest(args.notebook),
        "protocol_addendum_sha256": digest(HERE / "protocol_addendum.md"),
        "scripts_sha256": {name: digest(HERE / name) for name in ("runner.py", "gg.R", "report.py")},
        "receipt": receipt, "gauges": gauges,
        "python_versions": {p: importlib.metadata.version(p) for p in
                            ("numpy", "pandas", "scipy", "statsmodels", "dtaidistance", "matplotlib")},
        "workers": args.workers,
        "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
    })
    jobs = [(gauge, args.prepared, args.out, args.notebook) for gauge in gauges]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for gauge in pool.map(analyze_basin, jobs):
            print(f"Completed Python comparisons for {gauge}", flush=True)
    for suffix in ("fits", "decisions", "references", "ccf"):
        tables = [pd.read_csv(args.out / "basins" / f"{gauge}_{suffix}.csv", dtype={"gauge_id": str})
                  for gauge in gauges]
        atomic_csv(pd.concat(tables, ignore_index=True), args.out / f"{suffix}.csv")
    with (args.out / "gg.log").open("w") as log:
        subprocess.run(["Rscript", "--vanilla", str(HERE / "gg.R"), str(HERE / "config.json"),
                        str(args.out / "gg_inputs"), str(args.out / "gg"), str(args.workers)],
                       env=os.environ | {"LC_ALL": "C"}, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
