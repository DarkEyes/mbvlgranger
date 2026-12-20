"""Verify the archived positive evidence and evaluate the frozen filtered controls."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
from pathlib import Path
import platform
import sys
from types import SimpleNamespace
import warnings
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import f as f_dist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEARCH = ROOT / "mb_vlgc_search_sensitivity"
SYNTH = ROOT / "synthetic_final"
FIXED = ROOT / "mb_vlgc_fixed_lag"
sys.path.insert(0, str(SEARCH))
from common import CUR_HASH, load, recorder, sha  # noqa: E402

BANDS = {"band_10hz": (1, 20), "band_40hz": (20, 60), "band_80hz": (60, 100)}
EFFECTIVE = {name: (max(1.25, lo), hi) for name, (lo, hi) in BANDS.items()}
MODES = {"signed": True, "nonnegative": False}
COHORTS = {"multifreq": 30, "multifreq_variable": 30, "random": 150}
H, FS, ALPHA, GAMMA = 25, 250, 0.05, 0.50
FILTER, FILTER_ORDER = "butter_zerophase", 4
FAILURE_WARNINGS = ("dtw failed:", "analysis failed:", "insufficient data:",
                    "bandpass filtering failed", "error extracting results")


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def read_json(path):
    return json.loads(path.read_text())


def verify_member(archive, root, relative):
    path = root / relative
    blob = archive.read(f"{root.name}/{relative}")
    assert blob == path.read_bytes(), path
    return hashlib.sha256(blob).hexdigest()


def nominal_f_test(row, size):
    p, f, order, n_obs = (row[k] for k in ("p_value", "f_statistic", "regression_order", "n_obs"))
    assert np.isfinite(p) and 0 <= p <= 1, f"Invalid p-value {p}"
    assert np.isfinite(f) and f >= 0, f"Invalid F statistic {f}"
    assert 1 <= order <= H and n_obs == size - order
    df_den = n_obs - 2 * order - 1
    assert df_den > 0 and np.isclose(p, 1 - f_dist.cdf(f, order, df_den), atol=8e-15, rtol=1e-12)


def base_row(case, mode, name, evidence):
    return dict(filename=case.filename, regime=case.regime, actual=case.actual,
                input_sha256=case.sha256, search_mode=mode, band=name,
                requested_low_hz=BANDS[name][0], requested_high_hz=BANDS[name][1],
                effective_low_hz=EFFECTIVE[name][0], effective_high_hz=EFFECTIVE[name][1],
                evidence=evidence, status="ok", warning="", error="")


def recover_positives(inputs):
    source = SEARCH / "source"
    pairs = read_csv(SEARCH / "results/band_fits_and_timing.csv").set_index(["filename", "band"])
    decisions = read_csv(SEARCH / "results/predictions.csv").set_index("filename")
    signed = read_csv(source / "signed_band_fits.csv").set_index(["filename", "band"])
    fixed = read_csv(source / "restricted_fixed_band_fits.csv").set_index(["filename", "frequency_hz"])
    audit = read_csv(FIXED / "results/diagnostics.csv").query("configuration == 'wide_25_nonnegative'")
    verified_columns = ["p_value", "f_stat", "fit_order", "n_used", "requested_low_hz", "requested_high_hz",
                        "effective_low_hz", "effective_high_hz", "alpha", "gamma", "filter_method", "filter_order",
                        "ccf_min", "ccf_max", "ccf_anchor", "dtw_mode", "dtw_min", "dtw_max", "dtw_call_window",
                        "r_ccf_peak", "regression_ccf_min", "regression_ccf_max", "evidence"]
    pd.testing.assert_frame_equal(fixed[verified_columns],
                                  audit.set_index(["filename", "frequency_hz"])[verified_columns],
                                  check_dtype=False, check_exact=True)
    assert fixed.evidence.eq("live_notebook").all()
    fixed_inputs = read_csv(FIXED / "source/inputs.csv").set_index("filename")
    for case in inputs[inputs.actual].itertuples(index=False):
        pred = decisions.loc[case.filename]
        expected_source = "verified_fixed_factorial" if case.regime == "multifreq" else "live"
        assert pred.restricted_source == expected_source
        assert pred.method_used_signed == pred.method_used_restricted == "frequency_bands_only"
        assert pd.isna(pred.warning_signed) and pd.isna(pred.warning_restricted)
        if expected_source == "verified_fixed_factorial":
            ref = fixed_inputs.loc[case.filename]
            assert (ref.md5, ref.sha256, ref.n, ref.fs) == (case.md5, case.sha256, case.n, FS)
        for name, hz in zip(BANDS, (10, 40, 80), strict=True):
            p = pairs.loc[case.filename, name]
            assert (p.regime, p.actual, p.nominal_horizon, p.n, p.fs) == (case.regime, True, H, case.n, FS)
            for mode, suffix in (("signed", "signed"), ("nonnegative", "restricted")):
                def col(key):
                    return p[f"{key}_{suffix}"]

                assert (col("nominal_low_hz"), col("nominal_high_hz")) == BANDS[name]
                assert (col("effective_low_hz"), col("effective_high_hz")) == EFFECTIVE[name]
                assert col("alignment_horizon") == H
                assert col("regression_order") == p.regression_order_signed
                anchor = int(col("ccf_anchor"))
                ran = bool(col("dtw_ran"))
                assert (-H if mode == "signed" else 0) <= anchor <= H and ran == (anchor >= 0)
                if mode == "signed":
                    evidence = "synthetic_final/mb_band_regressions_and_lags.csv"
                    a = signed.loc[case.filename, name]
                    assert (a.low_hz, a.high_hz) == BANDS[name] and (a.max_lag, a.n) == (H, case.n)
                elif expected_source == "verified_fixed_factorial":
                    evidence = "mb_vlgc_fixed_lag/results/diagnostics.csv#wide_25_nonnegative"
                    a = fixed.loc[case.filename, hz]
                    assert (a.requested_low_hz, a.requested_high_hz) == BANDS[name]
                    assert (a.effective_low_hz, a.effective_high_hz) == EFFECTIVE[name]
                    assert (a.alpha, a.gamma, a.filter_method, a.filter_order) == (ALPHA, GAMMA, FILTER, FILTER_ORDER)
                    assert (a.ccf_min, a.ccf_max, a.dtw_mode, a.dtw_min) == (0, H, "forward", 0)
                    assert a.dtw_executed and a.dtw_max == a.dtw_call_window == col("dtw_radius")
                    assert a.fit_order == max(1, a.r_ccf_peak) and (a.regression_ccf_min, a.regression_ccf_max) == (-H, H)
                else:
                    evidence = "mb_vlgc_search_sensitivity/results/band_fits_and_timing.csv#restricted"
                    a = None
                if a is not None:
                    assert (a.p_value, a.f_stat, a.fit_order, a.n_used) == (
                        col("p_value"), col("f_statistic"), col("regression_order"), col("n_rows"))
                row = base_row(case, mode, name, evidence)
                row.update(p_value=col("p_value"), f_statistic=col("f_statistic"),
                           regression_order=int(col("regression_order")), n_obs=int(col("n_rows")),
                           ccf_anchor=anchor, dtw_ran=ran, dtw_radius=col("dtw_radius"))
                nominal_f_test(row, case.n)
                yield row


def preflight():
    source = SEARCH / "source"
    notebook = ROOT / "bandpass-granger.ipynb"
    source_config = read_json(SEARCH / "configurations.json")
    signed_config = read_json(SYNTH / "config.json")
    provenance = read_json(source / "provenance.json")
    prior = read_json(source / "prior_reference.json")
    assert sha(notebook) == CUR_HASH == source_config["authoritative_notebook_sha256"]
    assert CUR_HASH == provenance["notebook_sha256"] == prior["notebook_sha256"]
    assert CUR_HASH == signed_config["source_sha256"][notebook.name]
    assert sha(SYNTH / "dataset_hashes.csv") == provenance["frozen_manifest_sha256"]
    assert sha(source / "signed_band_fits.csv") == provenance["signed_band_fits_sha256"]
    assert (source / "signed_band_fits.csv").read_bytes() == (SYNTH / "mb_band_regressions_and_lags.csv").read_bytes()
    assert signed_config["corrections"] == {
        "inclusive": "DTAIDistance receives window_size+1; existing alignment horizon and path retained",
        "order": "max(1, signed R CCF peak), selected separately at requested search horizon when auto_lag=True",
    }
    old = source_config["synthetic"]
    settings = dict(alpha=ALPHA, gamma=GAMMA, combination_method="fisher", adaptive_lag=False, noise_aware=False)
    assert old["fixed_constants"] == dict(settings, filter_method=FILTER)
    assert old["auto_lag"] and old["allow_neg_lag"] == {"signed": True, "restricted": False}
    assert old["filter_prototype_order"] == FILTER_ORDER
    signed_settings = signed_config["inherited_settings"]["original_pipeline"]["MB-VLGC"]
    for k, v in dict(settings, allow_neg_lag=True, max_lag=H, filter=FILTER).items():
        assert signed_settings[k] == v
    for regime in ("multifreq", "multifreq_variable"):
        assert {k: tuple(v) for k, v in old["band_plans"][regime].items()} == BANDS
        assert {k: tuple(v) for k, v in signed_config["frequency_bands_hz"][regime].items()} == BANDS
    cells = read_json(source / "current.json")
    notebook_cells = read_json(notebook)["cells"]
    assert cells == {str(i): "".join(notebook_cells[i]["source"]) for i in (3, 5, 7, 33)}
    assert cells == read_json(FIXED / "source/notebook_definitions.json")
    ns = load(cells, (3, 5, 7, 33))
    assert ns["get_bands_for_dataset"]("multifreq") == BANDS
    for key, edges in BANDS.items():
        assert ns["FrequencyBandVLGranger"]().design_bandpass_filter(*edges, FS)[1:] == EFFECTIVE[key]
    packages = {key: version(key) for key in prior["dependencies"]}
    assert packages == prior["dependencies"]

    manifest = read_csv(SYNTH / "dataset_hashes.csv")
    pd.testing.assert_frame_equal(manifest, read_csv(source / "inputs.csv"))
    inputs = manifest.loc[manifest.regime.isin(COHORTS), ["filename", "regime", "actual", "n", "md5", "max_lag", "path"]].copy()
    assert inputs.filename.is_unique and inputs.regime.value_counts().to_dict() == COHORTS
    assert inputs.actual.eq(inputs.regime.ne("random")).all() and inputs.max_lag.eq(H).all()
    bundles = {
        SEARCH: ("mb_vlgc_search_sensitivity_review.zip", ["benchmark.py", "common.py", "configurations.json",
                 "results/band_fits_and_timing.csv", "results/predictions.csv", "source/current.json",
                 "source/inputs.csv", "source/provenance.json", "source/prior_reference.json",
                 "source/sha256.json", "source/signed_band_fits.csv", "source/restricted_fixed_band_fits.csv"]),
        SYNTH: ("synthetic_final.zip", ["config.json", "dataset_hashes.csv", "mb_band_regressions_and_lags.csv"]),
        FIXED: ("mb_vlgc_fixed_lag_review.zip", ["run.py", "source/notebook_definitions.json", "source/inputs.csv",
                "results/reference_check.json", "results/diagnostics.csv"]),
    }
    source_hashes = {notebook.name: CUR_HASH}
    for root, (archive_name, members) in bundles.items():
        archive_path = ROOT / "research/frozen" / archive_name
        source_hashes[str(archive_path.relative_to(ROOT))] = sha(archive_path)
        with ZipFile(archive_path) as archive:
            for member in members:
                source_hashes[f"{root.name}/{member}"] = verify_member(archive, root, member)

    manifest_sha = read_json(source / "sha256.json")
    input_hashes = []
    with ZipFile(ROOT / "research/frozen/synthetic_final.zip") as frozen, ZipFile(
        ROOT / "research/frozen/mb_vlgc_search_sensitivity_review.zip"
    ) as search:
        for case in inputs.itertuples(index=False):
            relative = f"data/{case.filename}"
            digest = verify_member(frozen, SYNTH, relative)
            assert digest == verify_member(search, source.parent, f"source/{relative}") == manifest_sha[relative]
            path = ROOT / case.path
            assert path == SYNTH / relative and sha(path, "md5") == case.md5
            data = loadmat(path, simplify_cells=True)
            assert data["fs"] == FS and data["x"].shape == data["y"].shape == (case.n,)
            assert np.isfinite(data["x"]).all() and np.isfinite(data["y"]).all()
            input_hashes.append(digest)
    inputs["sha256"] = input_hashes
    inputs["fs"] = FS
    recovered = pd.DataFrame(recover_positives(inputs))
    assert Counter(zip(recovered.regime, recovered.search_mode)) == {
        (regime, mode): COHORTS[regime] * len(BANDS)
        for regime in ("multifreq", "multifreq_variable") for mode in MODES
    }
    assert not recovered.duplicated(["filename", "search_mode", "band"]).any()
    inputs.to_csv(HERE / "input_hashes.csv", index=False)
    recovered.to_csv(HERE / "archived_positive_bands.csv", index=False)
    config = dict(cohorts=COHORTS, requested_bands_hz=BANDS, effective_bands_hz=EFFECTIVE,
                  sampling_rate_hz=FS, filter=FILTER, filter_prototype_order=FILTER_ORDER, horizon=H,
                  regression_order=signed_config["corrections"]["order"], auto_lag=True,
                  dtw_inclusive=True, allow_neg_lag=MODES, alpha=ALPHA, gamma=GAMMA,
                  adaptive_lag=False, noise_aware=False, evidence="three nominal band-level F-test p-values",
                  fisher="chi-square survival function at -2 sum(log(p)), df=6",
                  bonferroni="min(1, 3 * min(p))", reject_if="aggregate p <= 0.05",
                  incomplete="Retain all inputs and band rows, abstain for both aggregations on any incomplete mode",
                  max_new_dataset_mode_evaluations=300, max_new_band_fits=900,
                  archived_positive_band_rows=len(recovered), missing_or_invalid_positive_band_rows=0,
                  notebook_cells=list(map(int, cells)), source_sha256=source_hashes,
                  environment=dict(python=platform.python_version(), platform=platform.platform(), packages=packages))
    (HERE / "configuration.json").write_text(json.dumps(config, indent=2) + "\n")
    print("Preflight verified 210 inputs and all 360 archived positive band rows. Zero new fits.", flush=True)
    return inputs, cells


def init_worker(cells):
    global ns, fits
    ns = load(cells, (3, 5, 7))
    fits = recorder(ns)


def fit_control(case):
    path = ROOT / case.path
    assert sha(path) == case.sha256
    data = loadmat(path, simplify_cells=True)
    rows = []
    for mode, signed in MODES.items():
        analyzer = ns["FrequencyBandVLGranger"]()
        for name, edges in BANDS.items():
            row = base_row(case, mode, name, "new_filtered_control")
            fits.clear()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    result = analyzer.single_band_vl_granger(
                        data["x"], data["y"], fs=FS, frequency_band=edges, filter_method=FILTER,
                        max_lag=H, alpha=ALPHA, gamma=GAMMA, allow_neg_lag=signed,
                    )
                    checks = " | ".join(str(w.message) for w in caught)
                    assert not any(flag in checks.lower() for flag in FAILURE_WARNINGS), checks
                    assert result["filtering_success"] and result["analysis_success"], result["quality_flags"]
                    fit, anchor, raw, radius, xf, yf, kw = fits[0]
                    assert len(fits) == 1 and result["full_vl_result"] is fit
                    for filt in result["filter_info"].values():
                        assert filt["success"] and filt["filter_method"] == FILTER and filt["filter_order"] == FILTER_ORDER
                        assert filt["actual_frequencies"] == EFFECTIVE[name] and filt["requested_frequencies"] == edges
                    assert kw == dict(alpha=ALPHA, gamma=GAMMA, max_lag=H, auto_lag=True, allow_neg_lag=signed)
                    assert fit["alpha"] == ALPHA and fit["gamma"] == GAMMA and "model_H1" in fit
                    assert anchor["horizon"] == H and anchor["allow_negative"] == signed
                    assert len(anchor["values"]) == (2 * H + 1 if signed else H + 1)
                    assert (raw is not None) == (anchor["lag"] >= 0)
                    if not signed:
                        assert raw is not None and np.min(raw) >= 0 and np.max(raw) <= radius
                    assert fit["p_val"] == result["p_value"] and fit["ftest"] == result["f_statistic"]
                    row.update(p_value=fit["p_val"], f_statistic=fit["ftest"], regression_order=fit["max_lag"],
                               n_obs=fit["n_obs"], ccf_anchor=anchor["lag"], dtw_ran=raw is not None, dtw_radius=radius,
                               filtered_x_sha256=hashlib.sha256(xf.tobytes()).hexdigest(),
                               filtered_y_sha256=hashlib.sha256(yf.tobytes()).hexdigest())
                    nominal_f_test(row, case.n)
                except Exception as exc:
                    row.update(status="invalid", error=f"{type(exc).__name__}: {exc or 'band validation failed'}")
            row["warning"] = " | ".join(dict.fromkeys(str(w.message) for w in caught))
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    inputs, cells = preflight()
    if args.preflight_only:
        return
    controls = inputs.loc[~inputs.actual]
    assert len(controls) * len(MODES) == 300 and len(BANDS) * 300 == 900
    rows = []
    with (HERE / "control_execution.jsonl").open("x") as checkpoint:
        with mp.get_context("fork").Pool(4, initializer=init_worker, initargs=(cells,)) as pool:
            cases = (SimpleNamespace(**row) for row in controls.to_dict("records"))
            for i, result in enumerate(pool.imap_unordered(fit_control, cases), 1):
                checkpoint.write(json.dumps(result, default=lambda v: v.item()) + "\n")
                checkpoint.flush()
                rows.extend(result)
                if i % 25 == 0:
                    print(f"Completed {i}/150 controls under both search modes", flush=True)
    frame = pd.DataFrame(rows).sort_values(["filename", "search_mode", "band"])
    assert len(frame) == 900 and not frame.duplicated(["filename", "search_mode", "band"]).any()
    frame.to_csv(HERE / "new_control_bands.csv", index=False)
    print(f"300 new dataset-mode evaluations, 900 band attempts, {(frame.status != 'ok').sum()} invalid band rows.")


if __name__ == "__main__":
    main()
