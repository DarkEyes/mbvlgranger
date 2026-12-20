"""Evaluate the frozen reference, then run the seven remaining fixed-lag settings."""
import argparse
import ast
import hashlib
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import sosfreqz

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
FREQS = {10: 15, 40: 8, 80: 4}
FS = 250
ALPHA, GAMMA = 0.05, 0.5
METHOD = "butter_zerophase"
FROZEN = "wide_25_signed"
BASELINE = "narrow_20_nonnegative"
CONFIGS = tuple(f"{band}_{n}_{sign}" for band, n, sign in product(
    ("narrow", "wide"), (20, 25), ("nonnegative", "signed")
))
METHODS = ("hybrid", "ccf", "raw_dtw")
COMMON_MARGIN = 25


def definitions():
    ns = {"__name__": "mb_vlgc_fixed_lag_notebook", "np": np, "pd": pd}
    for index, source in json.loads((SOURCE / "notebook_definitions.json").read_text()).items():
        where = f"bandpass-granger.ipynb:cell[{index}]"
        tree = ast.parse(source, filename=where)
        tree.body = [node for node in tree.body if isinstance(
            node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)
        )]
        exec(compile(tree, where, "exec"), ns)
    return ns


def config(ns, name):
    width, horizon, sign = name.split("_")
    cuts = ns["get_bands_for_dataset"]("multifreq")
    if width == "narrow":
        cuts = dict(zip(cuts, ((8, 12), (38, 42), (74, 83)), strict=True))
    return cuts, int(horizon), sign == "signed"


def install_recorders(ns):
    """Observe the unmodified band and DTW functions through their usual entry point."""
    analyzer = ns["VLGrangerCausality"]
    band_analyzer = ns["FrequencyBandVLGranger"]
    captured = []

    class Trace(analyzer):
        def cross_correlation_analysis(self, Y, X, max_lag, allow_neg_lag=True):
            self.y, self.x = Y, X
            self.ccf_settings = max_lag, allow_neg_lag
            self.ccf = super().cross_correlation_analysis(Y, X, max_lag, allow_neg_lag)
            return self.ccf

        def capture_path(self, function, Y, X, window_size):
            def on_profile(frame, event, _value):
                if event == "return" and frame.f_code is function.__func__.__code__:
                    state = frame.f_locals
                    self.path = state.get("path", [])
                    self.window = state.get("w", window_size)

            previous = sys.getprofile()
            sys.setprofile(on_profile)
            try:
                return function(Y, X, window_size)
            finally:
                sys.setprofile(previous)

        def dtw_variable_alignment(self, Y, X, window_size):
            self.raw = self.capture_path(super().dtw_variable_alignment, Y, X, window_size)
            return self.raw

        def dtw_variable_alignment_forward(self, Y, X, window_size):
            self.raw = self.capture_path(super().dtw_variable_alignment_forward, Y, X, window_size)
            return self.raw

        def analyze_causality(self, *args, **kwargs):
            self.path, self.raw, self.window = [], None, None
            self.fit_settings = kwargs.copy()
            return super().analyze_causality(*args, **kwargs)

    class TraceBand(band_analyzer):
        def single_band_vl_granger(self, *args, **kwargs):
            result = super().single_band_vl_granger(*args, **kwargs)
            captured.append((result, self.vl_granger.x, self.vl_granger.y,
                             self.vl_granger.ccf, self.vl_granger.ccf_settings,
                             self.vl_granger.fit_settings, self.vl_granger.raw,
                             self.vl_granger.window, self.vl_granger.path))
            return result

    ns["VLGrangerCausality"] = Trace
    ns["FrequencyBandVLGranger"] = TraceBand
    return captured


def sanity(ns):
    # An irregular probe with two polarity choices and both lead/lag directions.
    x = np.random.default_rng(37491).normal(size=150)
    y = np.r_[np.zeros(7), x[:-7]]
    cases = []
    fn = ns["VLGrangerCausality"]().cross_correlation_analysis
    for target, source, polarity, lag in ((y, x, 1, 7), (x, y, 1, -7),
                                          (-y, x, -1, 7), (x, -y, -1, -7)):
        for signed in (False, True):
            anchor, corr, _ = fn(target, source, 20, signed)
            if signed or lag > 0:
                assert anchor == lag and np.isclose(corr, polarity)
            else:
                assert anchor >= 0 and abs(corr) < 0.5
            cases.append(dict(true_lag=lag, source_polarity=polarity,
                              signed=signed, ccf_anchor=anchor, signed_correlation=corr))
    return pd.DataFrame(cases)


def invariant_row(ns, cfg, frequency, truth, cuts, H, signed, x, y, raw, hybrid, ccf, window, path):
    anchor, corr, scores = ccf
    t = np.arange(len(x))
    grid = np.arange(-H if signed else 0, H + 1)
    assert np.isfinite(scores).all() and anchor == grid[np.argmax(abs(scores))]
    assert np.isclose(scores[grid == anchor][0], corr)
    assert len(raw) == len(hybrid) == len(t) and np.isfinite(hybrid).all()
    ran = window is not None
    assert ran == (anchor >= 0) == np.isfinite(raw).all()
    expected_window = (anchor if signed else max(1, anchor)) if ran else None
    assert window == expected_window
    low = -window if ran and signed else 0 if ran else None
    if ran:
        assert raw.min() >= low and raw.max() <= window
        if path is not None:
            assert np.array_equal(path[[0, -1]], [[0, 0], [len(t)-1, len(t)-1]])
            assert np.isin(np.diff(path, axis=0), (0, 1)).all()
            assert np.diff(path, axis=0).sum(axis=1).min() >= 1
            assert (path[:, 0] - path[:, 1]).min() >= low
            assert (path[:, 0] - path[:, 1]).max() <= window
            latest = np.full(len(t), -1)
            np.maximum.at(latest, path[:, 0], path[:, 1])
            assert (latest >= 0).all()
            np.testing.assert_array_equal(raw, t - latest)
        # Independently reconstruct the choice with filtered source samples.
        x_work = -x if corr < 0 else x
        dtw_lag = np.maximum(raw.astype(int), 0)
        ccf_ok = t >= anchor
        assert (t >= dtw_lag).all()
        src_dtw = t - dtw_lag
        src_ccf = np.maximum(t - anchor, 0)
        prefer_dtw = ~ccf_ok | (abs(y - x_work[src_dtw]) < abs(y - x_work[src_ccf]))
        np.testing.assert_array_equal(hybrid, np.where(prefer_dtw, dtw_lag, anchor))
    else:
        np.testing.assert_array_equal(hybrid, anchor)
    coeffs, low_hz, high_hz = ns["FrequencyBandVLGranger"]().design_bandpass_filter(*cuts, FS, 4)
    _, gain = sosfreqz(coeffs, worN=np.array([low_hz, high_hz]), fs=FS)
    np.testing.assert_allclose(abs(gain)**2, [0.5, 0.5], atol=1e-12)
    fit_peak = ns["r_ccf_peak"](y, x, H)
    assert max(1, min(H, len(t)//4)) == H
    lag_error = anchor - truth
    cycle = FS / frequency
    return dict(configuration=cfg, frequency_hz=frequency, truth=truth, period_samples=cycle,
                requested_low_hz=cuts[0], requested_high_hz=cuts[1], effective_low_hz=low_hz,
                effective_high_hz=high_hz, filter_order=4, filter_method=METHOD,
                ccf_min=grid[0], ccf_max=grid[-1], ccf_anchor=anchor, anchor_correlation=corr,
                correlation_at_truth=scores[grid == truth][0],
                ccf_abs_advantage_over_truth=abs(corr)-abs(scores[grid == truth][0]),
                dtw_executed=ran, dtw_min=low, dtw_max=window,
                dtw_call_window=window+1 if ran and signed else window,
                dtw_mode=("signed" if signed else "forward") if ran else "bypassed_negative",
                dtw_raw_min=np.nanmin(raw) if ran else None, dtw_raw_max=np.nanmax(raw) if ran else None,
                truth_in_dtw_window=low <= truth <= window if ran else None,
                r_ccf_peak=fit_peak, regression_ccf_min=-H, regression_ccf_max=H,
                anchor_error=lag_error, anchor_error_in_periods=lag_error/cycle,
                nearest_nonzero_half_cycles=round(2*lag_error/cycle),
                half_cycle_residual=abs(lag_error - round(2*lag_error/cycle)*cycle/2))


def with_valid(traces, truth):
    t = np.arange(len(traces["hybrid"]))
    traces["target_index"] = t
    traces["truth"] = np.full(len(t), truth)
    traces["eligible"] = t >= truth
    traces["common"] = (t >= COMMON_MARGIN) & (t < len(t)-COMMON_MARGIN)
    for method in METHODS:
        source = t - traces[method]
        traces[f"{method}_valid"] = (source >= 0) & (source < len(t))
        if traces[f"{method}_valid"].any():
            assert traces[f"{method}_valid"][traces["common"]].all()


def live(ns, captured, data, cfg):
    bands, H, signed = config(ns, cfg)
    x, y = data["x"], data["y"]
    captured.clear()
    with warnings.catch_warnings():
        # Fisher's diagnostic can log(0) for underflowed band p-values.
        warnings.filterwarnings("ignore", message="divide by zero encountered in log", category=RuntimeWarning)
        result = ns["vlf_granger"](x, y, FS, max_lag=H, bands=bands, alpha=ALPHA,
                                   gamma=GAMMA, combination_method="fisher", adaptive_lag=False,
                                   noise_aware=False, allow_neg_lag=signed, filter_method=METHOD)
    assert len(captured) == result["n_valid_bands"] == 3
    for frequency, cuts, observed, band in zip(
        FREQS, bands.values(), captured, result["band_results"].itertuples(), strict=True
    ):
        r, xb, yb, ccf, ccf_settings, fit_settings, raw, window, path = observed
        assert r["filtering_success"] and r["analysis_success"]
        assert ccf_settings == (H, signed) and fit_settings == dict(
            max_lag=H, allow_neg_lag=signed, gamma=GAMMA, alpha=ALPHA, auto_lag=True)
        fit = r["full_vl_result"]
        following = fit["following_result"]
        hybrid = following["opt_index_vec"]
        raw = np.full(len(y), np.nan) if raw is None else raw
        row = invariant_row(ns, cfg, frequency, FREQS[frequency], cuts, H, signed, xb, yb,
                            raw, hybrid, ccf, window, np.array(path) if path else None)
        for channel in ("X", "Y"):
            info = r["filter_info"][channel]
            assert info["filter_order"] == 4 and info["filter_method"] == METHOD
            np.testing.assert_allclose(info["actual_frequencies"],
                                       (row["effective_low_hz"], row["effective_high_hz"]))
        assert band.max_lag_used == H and fit["max_lag"] == max(1, row["r_ccf_peak"])
        assert fit["n_obs"] == len(y) - fit["max_lag"]
        assert band.significant_individual == (fit["p_val"] <= ALPHA or fit["BIC_diff_ratio"] >= GAMMA)
        assert band.detected_lag == int(following["opt_delay"])
        assert following["opt_delay"] == hybrid.mean()
        if row["ccf_anchor"] < 0:
            np.testing.assert_array_equal(following["nX"], xb)
            np.testing.assert_array_equal(fit["model_H1"].model.exog[:, 2], xb[fit["max_lag"]:])
        else:
            assert len(path) > 0
        row.update(fit_order=fit["max_lag"], n_used=fit["n_obs"], p_value=fit["p_val"],
                   bic_ratio=fit["BIC_diff_ratio"], f_stat=fit["ftest"],
                   bic_h0=fit["BIC_H0"], bic_h1=fit["BIC_H1"], alignment_mean_delay=following["opt_delay"],
                   rss0=fit["model_H0"].ssr, rss1=fit["model_H1"].ssr, legacy_integer=band.detected_lag,
                   evidence="live_notebook")
        yield row, dict(hybrid=hybrid, raw_dtw=raw, ccf=np.full(len(y), ccf[0]),
                        ccf_lags=np.arange(row["ccf_min"], H+1), ccf_scores=ccf[2],
                        path_target_source=np.asarray(path, dtype=int).reshape(-1, 2))


def saved(ns, data, filename, archived):
    cuts, H, signed = config(ns, FROZEN)
    filterer = ns["FrequencyBandVLGranger"]()
    with np.load(SOURCE / "frozen" / f"{Path(filename).stem}.npz") as traces:
        for f, (band, limits) in zip(FREQS, cuts.items(), strict=True):
            reg = archived.loc[(filename, band)]
            xb, yb = (filterer.apply_bandpass_filter(data[k], *limits, FS) for k in ("x", "y"))
            for _, info in (xb, yb):
                assert info["success"]
                np.testing.assert_allclose(info["requested_frequencies"], (reg.low_hz, reg.high_hz))
            x, y = xb[0], yb[0]
            ccf = ns["VLGrangerCausality"]().cross_correlation_analysis(y, x, H, signed)
            assert ccf[0] == reg.ccf_peak
            hybrid, raw = traces[f"{f}_hybrid"], traces[f"{f}_raw_dtw"]
            window = int(reg.dtw_bound_inclusive) if reg.raw_dtw_available else None
            row = invariant_row(ns, FROZEN, f, FREQS[f], limits, H, signed, x, y,
                                raw, hybrid, ccf, window, None)
            assert max(1, row["r_ccf_peak"]) == reg.fit_order
            assert reg.n_used == len(y) - reg.fit_order
            assert hybrid.mean() == reg.alignment_mean_delay or np.isclose(hybrid.mean(), reg.alignment_mean_delay)
            for key in ("fit_order", "n_used", "p_value", "bic_ratio", "f_stat", "bic_h0", "bic_h1",
                        "rss0", "rss1", "alignment_mean_delay"):
                row[key] = reg[key]
            row.update(legacy_integer=int(hybrid.mean()), evidence="frozen_export")
            yield row, dict(hybrid=hybrid, raw_dtw=raw, ccf=np.full(len(y), ccf[0]),
                            ccf_lags=np.arange(-H, H+1), ccf_scores=ccf[2])


def validate_reference(ns, captured, output, inputs, archived):
    old = pd.read_csv(SOURCE / "prior/fixed_per_realization.csv")
    old = old.query("method == 'MB hybrid'").set_index(["dataset_id", "frequency_hz"])
    means = {f: [] for f in FREQS}
    for i, entry in enumerate(inputs):
        filename, data = entry
        result = list(saved(ns, data, filename, archived))
        if i in {0, 6, 14, 22, 29}:
            check = list(live(ns, captured, data, FROZEN))
            for (a, av), (b, bv) in zip(result, check, strict=True):
                for m in METHODS:
                    np.testing.assert_array_equal(av[m], bv[m])
                for key in ("fit_order", "n_used", "ccf_anchor", "p_value", "bic_ratio", "f_stat",
                            "bic_h0", "bic_h1", "rss0", "rss1"):
                    np.testing.assert_allclose(a[key], b[key], rtol=1e-10, atol=1e-12)
        for r, traces in result:
            f = r["frequency_hz"]
            previous = old.loc[(Path(filename).stem, f)]
            np.testing.assert_allclose([r["effective_low_hz"], r["effective_high_hz"]],
                                       [previous.filter_low_hz, previous.filter_high_hz])
            with_valid(traces, FREQS[f])
            keep = traces["eligible"] & traces["hybrid_valid"]
            median = np.median(traces["hybrid"][keep])
            err = abs(median-FREQS[f])
            assert err == old.loc[(Path(filename).stem, f), "median_abs_error"]
            means[f].append(err)
    maes = [float(np.mean(v)) for v in means.values()]
    np.testing.assert_array_equal(np.round(maes, 2), [21.63, 11.43, 11.13])
    print(f"Frozen reference verified before the factorial: {maes}", flush=True)
    (output / "reference_check.json").write_text(json.dumps(dict(
        native_representative_mae=maes, live_frozen_fit_probes=15, archived_frozen_band_fits_reused=90,
        notebook_sha256=json.loads((SOURCE / "provenance.json").read_text())["source_sha256"][
            "bandpass-granger.ipynb"],
        dependencies={name: version(name) for name in (
            "numpy", "pandas", "scipy", "statsmodels", "dtaidistance", "matplotlib")}
    ), indent=2) + "\n")


def run(output):
    for name, expected in json.loads((SOURCE / "sha256.json").read_text()).items():
        assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == expected, name
    output.mkdir(parents=True, exist_ok=True)
    trajectory_dir = output / "trajectories"
    trajectory_dir.mkdir(exist_ok=True)
    ns = definitions()
    captured = install_recorders(ns)
    sanity(ns).to_csv(output / "ccf_sign_checks.csv", index=False)
    archived = pd.read_csv(SOURCE / "frozen_regressions.csv").set_index(["filename", "band"])
    inputs = []
    for r in pd.read_csv(SOURCE / "inputs.csv").itertuples():
        path = SOURCE / "data" / r.filename
        assert hashlib.md5(path.read_bytes()).hexdigest() == r.md5
        data = loadmat(path, simplify_cells=True)
        assert len(data["x"]) == len(data["y"]) == r.n and data["fs"] == r.fs == FS
        assert list(data["true_lags"]) == list(FREQS.values()) and list(data["frequencies"]) == list(FREQS)
        inputs.append((r.filename, data))
    validate_reference(ns, captured, output, inputs, archived)
    diagnostic_rows = []
    for filename, data in inputs:
        bundle = {}
        for cfg in CONFIGS:
            result = saved(ns, data, filename, archived) if cfg == FROZEN else live(ns, captured, data, cfg)
            for row, traces in result:
                f = row["frequency_hz"]
                row.update(filename=filename, n=len(data["y"]), alpha=ALPHA, gamma=GAMMA,
                           significant=row["p_value"] <= ALPHA or row["bic_ratio"] >= GAMMA,
                           coupling_coefficient=data["coupling_coeffs"][list(FREQS).index(f)])
                diagnostic_rows.append(row)
                with_valid(traces, FREQS[f])
                bundle.update({f"{cfg}__{f}__{k}": v for k, v in traces.items()})
        np.savez_compressed(trajectory_dir / f"{Path(filename).stem}.npz", **bundle)
        print(f"Completed {filename}", flush=True)
    assert len(diagnostic_rows) == 720
    pd.DataFrame(diagnostic_rows).to_csv(output / "diagnostics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    run(parser.parse_args().output)
