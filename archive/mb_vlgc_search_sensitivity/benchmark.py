"""Repeat MB-VLGC on frozen inputs with only its search flag changed."""
from functools import partial
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.io import loadmat

from common import OUT, SRC, coordinates, invoke, load, pair_frame, recorder, sha, source_cells, timing

SETTINGS = dict(alpha=.05, gamma=.5, combination_method="fisher", adaptive_lag=False,
                noise_aware=False, filter_method="butter_zerophase")


def initialize():
    global ns, fits, signed_fits, fixed_fits, archived
    ns = load(source_cells(SRC/"current.json"), (3, 5, 7, 33))
    fits = recorder(ns)
    signed_fits = pd.read_csv(SRC/"signed_band_fits.csv", float_precision="round_trip").set_index(
        ["filename", "band"])
    fixed_fits = pd.read_csv(SRC/"restricted_fixed_band_fits.csv", float_precision="round_trip").set_index(
        ["filename", "frequency_hz"])
    archived = pd.read_csv(SRC/"signed_predictions.csv", float_precision="round_trip").set_index("filename")


def run_fit(data, plan, H, signed):
    x, y, fs = data["x"], data["y"], data["fs"]
    result, warnings = invoke(ns, fits, x, y, fs, bands=plan, max_lag=H,
                              allow_neg_lag=signed, **SETTINGS)
    assert len(fits) == (len(plan) if plan else 1)
    fi = list(result["band_results"].itertuples()) if plan else [None]
    labels = plan or {"unfiltered": (None, None)}
    for (label, edges), trace, decision in zip(labels.items(), fits, fi, strict=True):
        f, a, raw, radius, xf, yf, kw = trace
        assert a["allow_negative"] == signed and kw["allow_neg_lag"] == signed and kw["auto_lag"]
        assert a["horizon"] == min(H, len(x)//4) and len(a["values"]) == (
            2*a["horizon"]+1 if signed else a["horizon"]+1)
        assert a["lag"] >= 0 or signed
        assert (raw is not None) == (a["lag"] >= 0)
        assert f["max_lag"] == ns["r_regression_order"](yf, xf, H)
        if not signed:
            assert np.min(raw) >= 0
        selected = f["following_result"]["opt_index_vec"]
        scalar = f["following_result"]["opt_delay"]
        status = f["p_val"] <= SETTINGS["alpha"] or f["BIC_diff_ratio"] >= SETTINGS["gamma"]
        if decision is not None:
            assert status == decision.significant_individual
        row = dict(band=label, nominal_low_hz=edges[0], nominal_high_hz=edges[1],
                   regression_order=f["max_lag"], alignment_horizon=a["horizon"],
                   ccf_anchor=a["lag"], dtw_ran=raw is not None, dtw_radius=radius, p_value=f["p_val"],
                   bic_ratio=f["BIC_diff_ratio"], f_statistic=f["ftest"], significant=status,
                   alignment_mean=scalar, **timing(selected, scalar, f["max_lag"], f, a, xf))
        if plan:
            low, high = ns["FrequencyBandVLGranger"]().design_bandpass_filter(*edges, fs)[1:]
            row.update(effective_low_hz=low, effective_high_hz=high)
        yield row, selected, raw
    yield dict(predicted=bool(result["overall_causality"]), p_value=result["combined_p_value"],
               method_used=result["method_used"], warning=warnings), None, None


def archived_signed(r, data, plan, H):
    x = data["x"]
    bands = plan or {"unfiltered": (None, None)}
    with np.load(SRC/"frozen_traces"/f"{Path(r.filename).stem}.npz") as arrays:
        for band, cuts in bands.items():
            a = signed_fits.loc[(r.filename, band)]
            assert a.n == len(x) and a.max_lag == H
            pref = a.trajectory_prefix
            selected = arrays[f"{pref}_hybrid"]
            raw = arrays[f"{pref}_raw_dtw"]
            first_export = arrays[f"{pref}_effective_regressor_1"]
            rows, sources = coordinates(selected, a.alignment_mean_delay, int(a.fit_order))
            np.testing.assert_array_equal(rows-sources[:, 0], first_export[rows])
            assert a.n_used == len(rows) and bool(a.raw_dtw_available) == np.isfinite(raw).any()
            d = dict(band=band, nominal_low_hz=cuts[0], nominal_high_hz=cuts[1],
                     regression_order=int(a.fit_order), alignment_horizon=min(H, len(x)//4),
                     ccf_anchor=int(a.ccf_peak), dtw_ran=bool(a.raw_dtw_available),
                     dtw_radius=a.dtw_bound_inclusive, p_value=a.p_value, bic_ratio=a.bic_ratio,
                     f_statistic=a.f_stat, significant=a.p_value <= SETTINGS["alpha"] or a.bic_ratio >= SETTINGS["gamma"],
                     alignment_mean=a.alignment_mean_delay,
                     **timing(selected, a.alignment_mean_delay, int(a.fit_order)))
            if plan:
                low, high = ns["FrequencyBandVLGranger"]().design_bandpass_filter(*cuts, data["fs"])[1:]
                d.update(effective_low_hz=low, effective_high_hz=high)
            yield d, selected, raw
    a = archived.loc[r.filename]
    yield dict(predicted=bool(a.predicted), p_value=a.p_value,
               method_used="frequency_bands_only" if plan else "broadband_vlgc_no_bands",
               warning=a.warnings), None, None


def archived_fixed(r, data, plan, H):
    assert r.regime == "multifreq" and H == 25 and data["fs"] == 250
    with np.load(SRC/"frozen_traces"/f"{Path(r.filename).stem}_restricted.npz") as arrays:
        pv = []
        for band, hz in zip(plan, (10, 40, 80), strict=True):
            a = fixed_fits.loc[(r.filename, hz)]
            prefix = f"wide_25_nonnegative__{hz}__"
            selected = arrays[prefix+"hybrid"]
            raw = arrays[prefix+"raw_dtw"]
            assert (a.requested_low_hz, a.requested_high_hz) == plan[band]
            assert a.ccf_min == 0 and a.ccf_max == H and a.filter_method == SETTINGS["filter_method"]
            assert a.alpha == SETTINGS["alpha"] and a.gamma == SETTINGS["gamma"]
            assert a.dtw_executed and a.dtw_mode == "forward" and a.filter_order == 4
            pv.append(a.p_value)
            yield dict(band=band, nominal_low_hz=a.requested_low_hz, nominal_high_hz=a.requested_high_hz,
                       effective_low_hz=a.effective_low_hz, effective_high_hz=a.effective_high_hz,
                       regression_order=int(a.fit_order), alignment_horizon=H, ccf_anchor=int(a.ccf_anchor),
                       dtw_ran=True, dtw_radius=int(a.dtw_max), p_value=a.p_value, bic_ratio=a.bic_ratio,
                       f_statistic=a.f_stat, significant=bool(a.significant), alignment_mean=a.alignment_mean_delay,
                       **timing(selected, a.alignment_mean_delay, int(a.fit_order))), selected, raw
    with np.errstate(divide="ignore"):
        p, _ = ns["fishers_combined_test"](np.array(pv))
    yield dict(predicted=bool(p <= SETTINGS["alpha"]), p_value=p, method_used="frequency_bands_only",
               warning=""), None, None


def parity(cached, live):
    for (a, ax, ar), (b, bx, br) in zip(cached, live, strict=True):
        for key in a:
            if key == "warning":
                continue
            if isinstance(a[key], (int, float, np.number)) and key not in ("predicted", "significant"):
                np.testing.assert_allclose(a[key] if a[key] is not None else np.nan,
                                           b[key] if b[key] is not None else np.nan,
                                           rtol=1e-9, atol=1e-12, err_msg=key)
            else:
                assert a[key] == b[key], (key, a, b)
        if ax is not None:
            np.testing.assert_array_equal(ax, bx)
            np.testing.assert_array_equal(ar if ar is not None else np.full(len(ax), np.nan),
                                          br if br is not None else np.full(len(bx), np.nan))


def case(r):
    path = SRC/"data"/r.filename
    assert sha(path, "md5") == r.md5
    data = loadmat(path, simplify_cells=True)
    assert len(data["x"]) == len(data["y"]) == r.n
    plan = ns["get_bands_for_dataset"]("multifreq" if r.regime == "multifreq_variable" else r.regime)
    H = int(r.max_lag)
    signed = list(archived_signed(r, data, plan, H))
    source = "live"
    if r.regime == "multifreq":
        restricted = list(archived_fixed(r, data, plan, H))
        source = "verified_fixed_factorial"
        if path.stem.endswith(("_001", "_007", "_015", "_023", "_030")):
            parity(restricted, list(run_fit(data, plan, H, False)))
    else:
        restricted = list(run_fit(data, plan, H, False))
    if path.stem.endswith("_001"):
        parity(signed, list(run_fit(data, plan, H, True)))
    assert [a[0]["regression_order"] for a in signed[:-1]] == [a[0]["regression_order"] for a in restricted[:-1]]
    for a, b in zip(signed[:-1], restricted[:-1], strict=True):
        for k in ("band", "alignment_horizon", "regression_order", "nominal_low_hz", "nominal_high_hz",
                  "effective_low_hz", "effective_high_hz"):
            assert a[0].get(k) == b[0].get(k)
    tag = dict(filename=r.filename, regime=r.regime, actual=r.actual, nominal_horizon=H, n=r.n, fs=data["fs"])
    pred = pair_frame(pd.DataFrame([dict(tag, **signed[-1][0])]),
                      pd.DataFrame([dict(tag, restricted_source=source, **restricted[-1][0])]), list(tag))
    keys = ["filename", "regime", "actual", "nominal_horizon", "n", "fs", "band"]
    bands = pair_frame(pd.DataFrame([dict(tag, **a[0]) for a in signed[:-1]]),
                       pd.DataFrame([dict(tag, **a[0]) for a in restricted[:-1]]), keys)
    return pred, bands


def main():
    OUT.mkdir(exist_ok=True)
    for path, digest in source_cells(SRC/"sha256.json").items():
        assert sha(SRC/path) == digest, path
    inputs = pd.read_csv(SRC/"inputs.csv")
    preds, bands = [], []
    with mp.get_context("fork").Pool(4, initializer=initialize) as pool:
        for i, (prediction, band) in enumerate(pool.imap_unordered(case, (SimpleNamespace(**row) for row in inputs.to_dict("records"))), 1):
            preds.append(prediction)
            bands.append(band)
            if i % 30 == 0:
                print(f"{i}/300 verified pairs", flush=True)
    pred = pd.concat(preds).sort_values("filename")
    pred["agreement"] = pred.predicted_signed.eq(pred.predicted_restricted)
    band = pd.concat(bands).sort_values(["filename", "band"])
    assert len(pred) == 300 and len(band) == 450
    pred.to_csv(OUT/"predictions.csv", index=False)
    band.to_csv(OUT/"band_fits_and_timing.csv", index=False)


if __name__ == "__main__":
    main()
