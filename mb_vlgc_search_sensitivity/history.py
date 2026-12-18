"""Reproduce June 3, and isolate the two alignment/regression changes in memory."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from common import OUT, SRC, invoke, load, recorder, source_cells

BANDS = {"low": (1, 30), "medium": (31, 70), "high": (61, 100)}
FREQS = (10, 40, 80)
TRUTH = (15, 8, 4)
SETTINGS = dict(max_lag=20, alpha=.01, gamma=.6, combination_method="fisher",
                adaptive_lag=False, noise_aware=False)

WINDOW_CURRENT = "window=window_size + 1"
WINDOW_OLD = "window=window_size"
ORDER_CURRENT = """if auto_lag:
            max_lag = r_regression_order(Y, X, regression_search_horizon)"""
ORDER_OLD = """if auto_lag and following_result['opt_delay'] > 0:
            max_lag = max(max_lag, min(abs(following_result['opt_delay']), T // 4))"""


def replaced(source, old, new):
    assert source.count(old) == 1
    return source.replace(old, new)


def variants():
    legacy = source_cells(SRC/"june03_definitions.json")
    modern = source_cells(SRC/"current.json")
    yield "june03_original", legacy, {}
    for name, window, order in [
        ("current_both_reverted", False, False), ("window_only", True, False),
        ("order_only", False, True), ("current", True, True),
    ]:
        cells = modern.copy()
        if not window:
            cells["3"] = replaced(cells["3"], WINDOW_CURRENT, WINDOW_OLD)
        if not order:
            cells["3"] = replaced(cells["3"], ORDER_CURRENT, ORDER_OLD)
        yield name, cells, dict(allow_neg_lag=True, filter_method="butter_zerophase")


def check_source_overlap(selected, truth):
    t = np.arange(len(selected))
    native = (t >= truth) & (t-selected >= 0) & (t-selected < len(t))
    common = (t >= 25) & (t < len(t)-25)
    assert native[common].all()
    return native, common


def alignment_stats(lags, support, truth):
    x = lags[support]
    assert len(x)
    return dict(n_targets=len(x), lag_median=np.median(x), lag_mean=x.mean(),
                pointwise_mae=np.abs(x-truth).mean())


def execute(name, cells, extra, inputs, archived):
    ns = load(cells, (3, 5, 7))
    fits = recorder(ns)
    by_record = {}
    for filename in inputs:
        d = loadmat(SRC/"data"/filename, simplify_cells=True)
        np.testing.assert_array_equal(d["true_lags"], TRUTH)
        result, warnings = invoke(ns, fits, d["x"], d["y"], d["fs"], bands=BANDS, **SETTINGS, **extra)
        assert not warnings or all("divide by zero encountered in log" in m for m in warnings.split(" | "))
        assert len(fits) == result["n_valid_bands"] == 3
        observations = []
        for (f, truth, edges, band, trace) in zip(
            FREQS, TRUTH, BANDS.values(), result["band_results"].itertuples(), fits, strict=True
        ):
            fit, anchor, raw, radius, x, y, kw = trace
            assert anchor["horizon"] == 20 and anchor["allow_negative"]
            assert len(anchor["values"]) == 41 and anchor["lag"] == np.abs(anchor["values"]).argmax()-20
            assert (raw is None) == (anchor["lag"] < 0)
            former_api = name in ("june03_original", "current_both_reverted", "order_only")
            raw = np.full(len(x), np.nan) if raw is None else raw
            called_window = None if radius is None else radius + (not former_api)
            admissible_radius = None if called_window is None else (
                len(x)-1 if called_window == 0 else called_window-1)
            if admissible_radius is not None:
                assert np.abs(raw).max() <= admissible_radius
            selected = fit["following_result"]["opt_index_vec"]
            full = fit["following_result"]["opt_delay"]
            assert band.detected_lag == int(full) and full == selected.mean()
            assert band.significant_individual == (fit["p_val"] <= .01 or fit["BIC_diff_ratio"] >= .6)
            if name in ("june03_original", "current_both_reverted", "window_only"):
                assert fit["max_lag"] == 20
            else:
                assert fit["max_lag"] == ns["r_regression_order"](y, x, 20)
            native, common = check_source_overlap(selected, truth)
            eff_low, eff_high = ns["FrequencyBandVLGranger"]().design_bandpass_filter(*edges, d["fs"])[1:]
            row = dict(filename=filename, frequency_hz=f, truth=truth, variant=name, n=len(x),
                       effective_low_hz=eff_low, effective_high_hz=eff_high, ccf_anchor=anchor["lag"],
                       signed_corr=anchor["corr"], dtw_ran=radius is not None, dtw_call_window=called_window,
                       dtw_admissible_radius=admissible_radius, fit_order=fit["max_lag"], p_value=fit["p_val"],
                       bic_ratio=fit["BIC_diff_ratio"], significant=band.significant_individual,
                       overall_predicted=bool(result["overall_causality"]), legacy_integer=int(full),
                       hybrid_full_mean=full, raw_median_common=np.median(raw[common]),
                       native_coverage=native.sum()/(len(x)-truth))
            row.update({"common_"+k: v for k, v in alignment_stats(selected, common, truth).items()})
            row.update({"native_"+k: v for k, v in alignment_stats(selected, native, truth).items()})
            if name == "june03_original":
                old = archived.loc[filename, f]
                assert band.detected_lag == old.lag_integer, (filename, f, band.detected_lag, old.lag_integer)
                assert band.significant_individual == old.significant, (filename, f)
            observations.append((row, raw, selected, anchor["values"], native, common))
        by_record[filename] = observations
    return by_record


def bridge(inputs, results):
    rows = []
    for filename in inputs:
        name = Path(filename).stem
        original, current = (results[variant][filename] for variant in ("june03_original", "current"))
        p = SRC/"frozen_traces"/f"{name}_restricted.npz"
        with np.load(p) as prior:
            for i, f in enumerate(FREQS):
                for row in (original[i][0], current[i][0]):
                    rows.append(dict(filename=filename, frequency_hz=f, stage=row["variant"],
                                     representative_error=abs(row["common_lag_median"]-row["truth"]),
                                     pointwise_mae=row["common_pointwise_mae"]))
                for cfg in ("wide_20_signed", "wide_25_signed"):
                    lags = prior[f"{cfg}__{f}__hybrid"]
                    _, support = check_source_overlap(lags, TRUTH[i])
                    np.testing.assert_array_equal(support, original[i][-1])
                    a = alignment_stats(lags, support, TRUTH[i])
                    rows.append(dict(filename=filename, frequency_hz=f, stage=cfg,
                                     representative_error=abs(a["lag_median"]-TRUTH[i]),
                                     pointwise_mae=a["pointwise_mae"]))
    return pd.DataFrame(rows)


def main():
    folder = OUT/"june03_trajectories"
    folder.mkdir(parents=True, exist_ok=True)
    archived = pd.read_csv(SRC/"june03_saved.csv").set_index(["filename", "frequency_hz"])
    inputs = sorted(archived.index.get_level_values("filename").unique())
    results = {}
    for name, source, opt in variants():
        results[name] = execute(name, source, opt, inputs, archived)
        print(f"{name} completed", flush=True)
    records = []
    for filename in inputs:
        bundle = {}
        for i, f in enumerate(FREQS):
            baseline = results["june03_original"][filename][i]
            for name, fits in results.items():
                row, raw, hybrid, ccf, valid, common = fits[filename][i]
                records.append(row)
                np.testing.assert_array_equal(ccf, baseline[3])
                assert row["ccf_anchor"] == baseline[0]["ccf_anchor"]
                if name == "current_both_reverted":
                    for a, b in zip((raw, hybrid), baseline[1:3], strict=True):
                        np.testing.assert_array_equal(a, b)
                    for k in ("p_value", "bic_ratio"):
                        np.testing.assert_allclose(row[k], baseline[0][k], rtol=1e-10, atol=1e-12)
                    assert row["significant"] == baseline[0]["significant"]
                equivalent = "window_only" if name == "current" else "june03_original" if name == "order_only" else None
                if equivalent:
                    for a, b in zip((raw, hybrid), results[equivalent][filename][i][1:3], strict=True):
                        np.testing.assert_array_equal(a, b)
                prefix = f"{f}__{name}__"
                for key, val in dict(raw_dtw=raw, hybrid=hybrid, native=valid, common=common).items():
                    bundle[prefix+key] = val
            bundle[f"{f}__ccf"] = baseline[3]
        np.savez_compressed(folder/f"{Path(filename).stem}.npz", **bundle)
    pd.DataFrame(records).to_csv(OUT/"june03_per_band.csv", index=False)
    bridge(inputs, results).to_csv(OUT/"history_bridge_per_band.csv", index=False)


if __name__ == "__main__":
    main()
