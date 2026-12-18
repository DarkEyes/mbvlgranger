"""Evaluate or rescore the two FIR alternatives on the frozen MB-VLGC-AO benchmark."""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
from importlib.metadata import version
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
import platform
import warnings
from zipfile import ZipFile

from scipy.io import loadmat
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "configuration.json").read_text())
REFERENCE = CONFIG["reference_filter"]
ALTERNATIVES = tuple(CONFIG["alternative_filters"])
METHOD = "MB-VLGC (inclusive DTW, R auto order)"
MEMBER_ROOT = "synthetic_final/"
TABLE_COLUMNS = ("fixed_lag", "paper_scaled_variable_lag", "spectrally_rich",
                 "multi_frequency_fixed", "multi_frequency_variable", "independent_noise")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_member(archive, name):
    return list(csv.DictReader(StringIO(archive.read(MEMBER_ROOT + name).decode())))


def indexed(rows):
    mapping = {row["filename"]: row for row in rows}
    require(len(mapping) == len(rows), "Duplicate frozen filenames")
    return mapping


def verify_sha(path, expected):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"SHA-256 mismatch: {path}")


def load_benchmark(directory, for_run):
    helper = directory / "benchmark_mb.py"
    release = json.loads((directory / "release_archive.json").read_text())
    require(release["original_benchmark_helper_sha256"] == CONFIG["batch1_benchmark_helper_sha256"], "Original helper provenance mismatch")
    verify_sha(helper, release["review_benchmark_helper_sha256"])
    verify_sha(directory / "mb_vlgc_configs.json", CONFIG["batch1_config_sha256"])
    spec = importlib.util.spec_from_file_location("frozen_batch1", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(release["original_archive_sha256"] == CONFIG["frozen_archive_sha256"], "Original archive provenance mismatch")
    verify_sha(module.ARCHIVE, release["review_archive_sha256"])
    if for_run:
        versions = {package: version(package) for package in CONFIG["dependencies"]}
        require(versions == CONFIG["dependencies"], f"Runtime version mismatch: {versions}")
    return module


def settings_for(module, row, method):
    regime = row["regime"]
    settings = module.benchmark_settings(regime, int(row["n"]))
    expected = CONFIG["regimes"][regime]
    horizon = expected["H"]
    if isinstance(horizon, str):
        horizon = round(0.20 * int(row["n"]))
    require(horizon == int(row["max_lag"]), f"Inventory horizon mismatch: {row['filename']}")
    require(settings == {
        "fs": CONFIG["sampling_hz"], "max_lag": horizon, "bands": expected["requested_bands_hz"],
        "alpha": CONFIG["alpha"], "gamma": CONFIG["gamma"], "allow_neg_lag": CONFIG["signed_search"],
        "combination_method": "fisher", "adaptive_lag": False, "noise_aware": False,
        "filter_method": REFERENCE,
    }, f"Unexpected frozen settings: {row['filename']}")
    require(module.CONFIG["effective_bands_hz"][regime] == expected["effective_bands_hz"],
            f"Effective bands mismatch: {regime}")
    return dict(settings, filter_method=method)


def inputs(archive, module):
    inventory = indexed(csv_member(archive, "dataset_hashes.csv"))
    stored = indexed([r for r in csv_member(archive, "predictions.csv") if r["method"] == METHOD])
    integrated = indexed([r for r in csv_member(archive, "integrated_verification_predictions.csv")
                          if r["method"] == METHOD])
    fits = {}
    for row in csv_member(archive, "mb_band_regressions_and_lags.csv"):
        fits.setdefault(row["filename"], []).append(row)
    expected_counts = Counter({key: v["n"] for key, v in CONFIG["regimes"].items()})
    require(Counter(r["regime"] for r in inventory.values()) == expected_counts, "Wrong frozen regime counts")
    require(inventory.keys() == stored.keys() == integrated.keys() == fits.keys(), "Incomplete frozen AO evidence")
    pairs = {}
    for case, row in inventory.items():
        saved, crosscheck = stored[case], integrated[case]
        for key in ("actual", "regime", "md5", "path", "max_lag", "n"):
            require(row[key] == saved[key], f"{case}: frozen prediction disagrees on {key}")
        require((row["actual"] == "True") == (row["regime"] != "random"), f"{case}: label and regime disagree")
        require(saved["predicted"] in ("True", "False") and saved["status"] == "success"
                and saved["predicted"] == crosscheck["predicted"] and crosscheck["error"] in ("", "NA"),
                f"{case}: unverified frozen prediction")
        settings = settings_for(module, row, REFERENCE)
        bands = settings["bands"]
        expected_bands = bands or {"unfiltered": ("NA", "NA")}
        band_rows = fits[case]
        require(len(band_rows) == len(expected_bands)
                and {r["band"] for r in band_rows} == expected_bands.keys(), f"{case}: archived routing differs")
        for fit in band_rows:
            require(fit["max_lag"] == row["max_lag"] and fit["n"] == row["n"], f"{case}: archived fit support mismatch")
            if bands:
                require([float(fit["low_hz"]), float(fit["high_hz"])] == expected_bands[fit["band"]],
                        f"{case}: archived band mismatch")
            else:
                require(fit["regression_bic_decision"] == saved["predicted"], f"{case}: archived BIC decision differs")
        data = archive.read(row["path"])
        require(hashlib.md5(data).hexdigest() == row["md5"], f"MAT MD5 mismatch: {case}")
        row["sha256"] = hashlib.sha256(data).hexdigest()
        mat = loadmat(BytesIO(data), simplify_cells=True, variable_names=["x", "y", "fs"])
        x, y, fs = mat["x"], mat["y"], float(mat["fs"])
        require(x.shape == y.shape == (int(row["n"]),) and fs == settings["fs"], f"{case}: shape or sampling mismatch")
        pairs[case] = (x, y)
    return inventory, stored, integrated, pairs


def prove_unfiltered_routes(module, inventory, pairs, stored):
    """Exercise real dispatch with a recorded synthetic return from the fitter."""
    namespace = module.benchmark_namespace("AO")
    active = {}
    calls = []

    class BroadbandProbe:
        def analyze_causality(self, y, x, **actual):
            require(x is active["x"] and y is active["y"], "Broadband dispatch changed input arrays")
            calls.append(actual)
            return {"XgCsY": active["prediction"]}

    class ForbiddenBandAnalyzer:
        def __init__(self):
            raise ValueError("The unfiltered branch instantiated a band analyzer")

    namespace["VLGrangerCausality"] = BroadbandProbe
    namespace["FrequencyBandVLGranger"] = ForbiddenBandAnalyzer
    probed = 0
    for case, row in inventory.items():
        if settings_for(module, row, REFERENCE)["bands"]:
            continue
        x, y = pairs[case]
        active.update(x=x, y=y, prediction=stored[case]["predicted"] == "True")
        for method in (REFERENCE, *ALTERNATIVES):
            calls.clear()
            settings = settings_for(module, row, method)
            result = namespace["vlf_granger"](x, y, **settings)
            require(result["method_used"] == "broadband_vlgc_no_bands"
                    and result["overall_causality"] == active["prediction"]
                    and calls == [dict(alpha=settings["alpha"], gamma=settings["gamma"],
                                       max_lag=settings["max_lag"], auto_lag=True,
                                       allow_neg_lag=settings["allow_neg_lag"])],
                    f"Broadband routing differs for {case}/{method}")
        probed += 1
    require(probed == 210, "Wrong number of verified unfiltered cases")
    return probed


def number_or_none(value):
    return float(value) if value is not None and math.isfinite(value) else None


def current_evaluator(module):
    namespace = module.benchmark_namespace("AO")
    band_class = namespace["FrequencyBandVLGranger"]
    model_class = namespace["VLGrangerCausality"]
    traces, fit_orders = [], []

    class DiagnosticAO(model_class):
        def analyze_causality(self, *args, **kwargs):
            result = super().analyze_causality(*args, **kwargs)
            fit_orders.append(result.get("max_lag"))
            return result

    class DiagnosticBand(band_class):
        def single_band_vl_granger(self, *args, **kwargs):
            fit_count = len(fit_orders)
            result = super().single_band_vl_granger(*args, **kwargs)
            traces.append({
                "requested_hz": list(result["frequency_band"]),
                "channels": result["filter_info"],
                "filter_success": result["filtering_success"],
                "analysis_success": result["analysis_success"],
                "regression_order": int(fit_orders[-1]) if len(fit_orders) > fit_count and fit_orders[-1] is not None else None,
                "band_p": number_or_none(result["p_value"]),
                "quality_flags": result["quality_flags"],
            })
            return result

    namespace["VLGrangerCausality"] = DiagnosticAO
    namespace["FrequencyBandVLGranger"] = DiagnosticBand

    def evaluate(case, row, x, y, method):
        settings = settings_for(module, row, method)
        traces.clear()
        fit_orders.clear()
        result, prediction, error = {}, None, ""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = namespace["vlf_granger"](x, y, **settings)
                if not result["n_valid_bands"]:
                    raise ValueError("No usable band estimates")
                prediction = bool(result["overall_causality"])
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        return dict(filename=case, filter_method=method, input_sha256=row["sha256"],
                    settings=settings, predicted=prediction, error=error,
                    combined_p=number_or_none(result.get("combined_p_value")),
                    n_valid_bands=result.get("n_valid_bands", 0), route=result.get("method_used"),
                    warnings=[str(item.message) for item in caught], band_traces=list(traces))
    return evaluate


def append_jsonl(handle, row):
    handle.write(json.dumps(row, allow_nan=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def run_fir(output, module, inventory, pairs):
    output.mkdir()
    evaluator = current_evaluator(module)
    cases = [case for case, row in inventory.items() if settings_for(module, row, REFERENCE)["bands"]]
    require(len(cases) == 90 and len(cases) * len(ALTERNATIVES) == CONFIG["maximum_new_dataset_evaluations"],
            "Wrong count of authorized FIR evaluations")
    with (output / "run_metadata.json").open("x") as fh:
        json.dump({"python": platform.python_version(), "platform": platform.platform(),
                   "versions": {p: version(p) for p in CONFIG["dependencies"]},
                   "blas_thread_limits": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")},
                   "configuration_sha256": hashlib.sha256((HERE / "configuration.json").read_bytes()).hexdigest(),
                   "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "new_evaluations_per_filter": len(cases)}, fh, indent=2)
        fh.write("\n")
    with (output / "attempts.jsonl").open("x") as attempts, (output / "fir_evaluation.jsonl").open("x") as results:
        for method in ALTERNATIVES:
            for i, case in enumerate(cases, 1):
                row = inventory[case]
                append_jsonl(attempts, {"filter_method": method, "filename": case, "input_sha256": row["sha256"]})
                append_jsonl(results, evaluator(case, row, *pairs[case], method))
                if i % 15 == 0:
                    print(f"{method}: {i}/{len(cases)} cases", flush=True)


def load_jsonl(path):
    with path.open() as fh:
        return [json.loads(line) for line in fh]


def write_csv(path, rows):
    with path.open("x", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_and_score(output, run_path, archive, module, inventory, stored, integrated):
    actual_run = load_jsonl(run_path / "fir_evaluation.jsonl")
    attempted = load_jsonl(run_path / "attempts.jsonl")
    fields = ("filter_method", "filename", "input_sha256")
    require([{k: r[k] for k in fields} for r in actual_run] == attempted, "FIR results differ from the attempt ledger")
    traces = {(r["filter_method"], r["filename"]): r for r in actual_run}
    expected = {(f, case) for f in ALTERNATIVES for case, row in inventory.items()
                if settings_for(module, row, REFERENCE)["bands"]}
    require(traces.keys() == expected and len(expected) == len(actual_run) == 180, "Incomplete or duplicate FIR jobs")
    predictions, summaries = [], []
    archive_table = next(r for r in csv_member(archive, "table_ii.csv") if r["method"] == METHOD)
    for method in (REFERENCE, *ALTERNATIVES):
        rows = []
        for case, row in inventory.items():
            expected_settings = settings_for(module, row, method)
            trace = traces.get((method, case))
            p = stored[case]["predicted"] == "True"
            combined_p = integrated[case]["p_value"]
            route = "frequency_bands_only" if expected_settings["bands"] else "broadband_vlgc_no_bands"
            diag = integrated[case]["warnings"]
            alerts = [] if diag in ("NA", "") else diag.split(" | ")
            error, filter_fallbacks, fit_failures, n_valid = "", None, None, None
            source = "frozen AO Butterworth"
            archive_warnings = True
            if trace is not None:
                require(trace["settings"] == expected_settings and trace["input_sha256"] == row["sha256"],
                        f"Run configuration/input mismatch for {case}/{method}")
                require(trace["route"] == route or trace["predicted"] is None, f"Unexpected filter route for {case}")
                p, combined_p, error, n_valid, alerts = (trace[k] for k in (
                    "predicted", "combined_p", "error", "n_valid_bands", "warnings"))
                band_traces = trace["band_traces"]
                require(len(band_traces) == len(expected_settings["bands"]) or p is None
                        or any(message.startswith("Error processing band ") for message in alerts),
                        f"Missing FIR band traces for {case}")
                band_labels = {tuple(v): k for k, v in expected_settings["bands"].items()}
                for band in band_traces:
                    key = band_labels[tuple(band["requested_hz"])]
                    for info in band["channels"].values():
                        require(info["filter_method"] == method
                                and info["actual_frequencies"] == CONFIG["regimes"][row["regime"]]["effective_bands_hz"][key],
                                f"{case}/{key}: unexpected FIR filter or effective cutoff")
                filter_fallbacks = sum(not band["channels"][channel]["success"]
                                       for band in band_traces for channel in ("X", "Y"))
                fit_failures = sum(not band["analysis_success"] for band in band_traces)
                source, archive_warnings = "new FIR AO evaluation", False
            elif method != REFERENCE:
                require(not expected_settings["bands"], "Unexpected decision reuse for a filtered FIR case")
                source = "reused frozen unfiltered AO"
            hard_band_errors = sum(message.startswith("Error processing band ") for message in alerts)
            rows.append(dict(filter_method=method, filename=case, regime=row["regime"], n=int(row["n"]),
                             horizon=int(row["max_lag"]), md5=row["md5"], sha256=row["sha256"],
                             actual=row["actual"] == "True", predicted=p, source=source, route=route,
                             combined_p=combined_p, n_valid_bands=n_valid, error=error,
                             raw_channel_fallbacks=filter_fallbacks,
                             archived_filter_fallback_warnings=(sum(message.startswith("Bandpass filtering failed")
                                                                    for message in alerts) if archive_warnings else None),
                             failed_band_fits=fit_failures, band_routing_errors=hard_band_errors,
                             dtw_fallback_warnings=sum(message.startswith(("DTW failed", "Forward-only DTW failed"))
                                                       for message in alerts),
                             warnings_json=json.dumps(alerts)))
        predictions.extend(rows)
        scored = [r for r in rows if r["predicted"] is not None]
        y, p = [r["actual"] for r in scored], [r["predicted"] for r in scored]
        tn, fp, fn, tp = map(int, confusion_matrix(y, p, labels=[False, True]).ravel())
        accuracy = float(accuracy_score(y, p))
        macro = float(f1_score(y, p, average="macro", labels=[False, True]))
        require(math.isclose(accuracy, (tp + tn)/len(scored)) and
                math.isclose(macro, (2*tp/(2*tp+fp+fn) + 2*tn/(2*tn+fp+fn))/2),
                "Exact-count metric check failed")
        regime = {}
        for key, config in CONFIG["regimes"].items():
            valid = [r for r in scored if r["regime"] == key]
            hits = sum(r["predicted"] == r["actual"] for r in valid)
            regime[key] = {"n": config["n"], "scored": len(valid), "correct": hits,
                           "accuracy": hits/len(valid) if valid else None}
        for field, value in {"overall_accuracy": accuracy, "macro_f1": macro,
                             **{key: stats["accuracy"] for key, stats in
                                zip(TABLE_COLUMNS, regime.values(), strict=True)}}.items():
            if method == REFERENCE:
                require(value == float(archive_table[field]), f"Frozen Table 2 mismatch: {field}")
        if method == REFERENCE:
            require(len(scored) == int(archive_table["n_scored"]), "Frozen Butterworth coverage differs")
        summaries.append(dict(filter_method=method, regime=regime, accuracy=accuracy, macro_f1=macro,
                              binary_f1=float(f1_score(y, p)), tp=tp, fn=fn, tn=tn, fp=fp,
                              n_expected=300, n_scored=len(scored),
                              new_evaluations=sum(r["source"] == "new FIR AO evaluation" for r in rows),
                              failed_cases=len(rows) - len(scored),
                              observed_archived_filter_fallback_warnings=sum(r["archived_filter_fallback_warnings"] or 0 for r in rows),
                              observed_new_raw_channel_fallbacks=sum(r["raw_channel_fallbacks"] or 0 for r in rows),
                              observed_new_failed_band_fits=sum(r["failed_band_fits"] or 0 for r in rows),
                              band_routing_errors=sum(r["band_routing_errors"] for r in rows),
                              dtw_fallback_warnings=sum(r["dtw_fallback_warnings"] for r in rows),
                              cases_with_warnings=sum(r["warnings_json"] != "[]" for r in rows)))
    reference_rows = {r["filename"]: r for r in predictions if r["filter_method"] == REFERENCE}
    for row in predictions:
        ref = reference_rows[row["filename"]]
        require(row["sha256"] == ref["sha256"], "Hash differs across column")
        if ref["route"] == "broadband_vlgc_no_bands":
            require(all(row[k] == ref[k] for k in ("route", "predicted", "combined_p", "actual", "horizon")),
                    f"Unfiltered AO decision differs: {row['filename']}")
    output.mkdir()
    write_csv(output / "predictions.csv", predictions)
    with (output / "metrics.json").open("x") as fh:
        json.dump(summaries, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print("Verified frozen Table 2 AO metrics, all input hashes, and the 210 shared decisions.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=HERE.parent)
    command = parser.add_subparsers(dest="operation", required=True)
    command.add_parser("verify-routing")
    command.add_parser("run-fir").add_argument("run_directory", type=Path)
    score = command.add_parser("score")
    score.add_argument("run_directory", type=Path)
    score.add_argument("output", type=Path)
    args = parser.parse_args()
    module = load_benchmark(args.benchmark_dir.resolve(), args.operation == "run-fir")
    with ZipFile(module.ARCHIVE) as archive:
        inventory, stored, integrated, pairs = inputs(archive, module)
        probed = prove_unfiltered_routes(module, inventory, pairs, stored)
        print(f"Verified 300 frozen inputs and AO decisions. Probed {probed} broadband routes under all filters without fitting.", flush=True)
        if args.operation == "run-fir":
            run_fir(args.run_directory, module, inventory, pairs)
        elif args.operation == "score":
            export_and_score(args.output, args.run_directory, archive, module, inventory, stored, integrated)


if __name__ == "__main__":
    main()
