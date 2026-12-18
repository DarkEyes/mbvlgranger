"""Audit coverage, reported decisions, numerical trace consistency and optional full replay."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, f as f_dist
from statsmodels.stats.multitest import multipletests

from prepare import CFG, digest


def check_variable(out):
    total = 0
    for stage, expected_decisions, expected_fits in (("broadband", 24, 24), ("bands", 48, 96)):
        d = pd.read_csv(out / f"vl_{stage}_decisions.csv")
        fits = pd.read_csv(out / f"vl_{stage}_fits.csv")
        assert len(d) == expected_decisions and len(fits) == expected_fits
        assert (d.status == "ok").all() and (fits.status == "ok").all()
        fields = ["case", "variant", "horizon", "direction", "search", "partition"]
        for key, group in fits.groupby(fields, sort=False):
            for row in group.itertuples(index=False):
                filename = f"{row.case}_{row.variant}_{row.horizon}_{row.direction}_{row.partition}_{row.search}_{row.band}"
                check_trace(out, row, filename)
                assert row.enhanced_flag == (row.f_flag or row.bic_ratio_flag)
            adjusted = multipletests(group.p_value, method="holm")[1]
            np.testing.assert_allclose(adjusted, group.holm_p, rtol=1e-12, atol=1e-15)
            mask = np.logical_and.reduce([d[k] == v for k, v in zip(fields, key, strict=True)])
            (result,) = d[mask].itertuples(index=False)
            if stage == "bands":
                p = 1 - chi2.cdf(-2 * np.log(group.p_value).sum(), 2 * len(group))
                np.testing.assert_allclose(result.native_p, p, atol=1e-14, rtol=1e-11)
                assert result.decision == (p <= CFG["alpha"])
            else:
                (single,) = group.itertuples(index=False)
                assert result.decision == single.enhanced_flag and result.native_wrapper_flag == single.bic_ratio_flag
        timing = d[d.search == "nonnegative"]
        assert len(timing) == (4 if stage == "broadband" else 8)
        assert (timing.direction == "forward").all() and (timing.role == "timing").all()
        for row in timing.itertuples(index=False):
            assert row.variant == CFG["cases"][row.case]["nonnegative_variant"]
        total += len(fits)

    screen = pd.read_csv(out / "cross_screening.csv")
    cross = pd.read_csv(out / "cross_fits.csv")
    assert len(screen) == 3 and len(cross) == screen.eligible.sum() * 32
    assert set(cross.case) == set(screen.loc[screen.eligible, "case"])
    assert (screen.eligible == (screen.power_pass & screen.cycles_pass & screen.overlap_pass)).all()
    assert (cross.status == "ok").all()
    for _, pair_set in cross.groupby(["case", "direction", "horizon", "trim_per_end"]):
        assert len(pair_set) == 4
        adjusted = multipletests(pair_set.p_value, method="holm")[1]
        np.testing.assert_allclose(adjusted, pair_set.holm_p, rtol=1e-12, atol=1e-15)
        for row in pair_set.itertuples(index=False):
            filename = f"{row.case}_{row.variant}_{row.horizon}_{row.direction}_cross_{row.trim_per_end}_{row.source_band}_{row.target_band}"
            check_trace(out, row, filename)

    total += len(cross)
    assert len(list((out / "alignment").glob("*.npz"))) == total
    print(f"Verified signed and timing coverage, decisions and all {total} VLGC traces ({len(cross)} component-pair fits).")


def check_trace(out, row, filename):
    with np.load(out / "alignment" / f"{filename}.npz") as trace:
        x, y, selected = (trace[k] for k in ("source", "target", "selected_lag"))
        rows, source, offsets = (trace[k] for k in ("target_rows", "source_rows", "effective_offsets"))
        align = trace["aligned_source_rows"]
        signed = getattr(row, "search", "signed") == "signed"
        assert len(y) == len(x) == len(selected) == row.input_rows
        assert len(rows) == row.n_rows and (np.abs(selected) <= row.horizon).all()
        assert signed or (selected >= 0).all()
        np.testing.assert_array_equal(offsets, rows[:, None] - source)
        assert (offsets[:, 0] == 0).sum() == row.first_contemporaneous
        assert (offsets < 0).sum() == row.future_cells
        lags = np.arange(1, row.regression_order + 1)
        np.testing.assert_array_equal(source, trace["shifted_source_rows"][rows[:, None] - lags])
        mapped = np.arange(len(x)) if row.fallback else np.arange(len(x)) - selected
        np.testing.assert_array_equal(align, mapped)
        flipped = not row.fallback and row.anchor_r < 0
        np.testing.assert_array_equal(trace["aligned_source"], (-1 if flipped else 1) * x[align])
        np.testing.assert_allclose([selected.mean(), np.median(selected), np.diff(np.quantile(selected, [.25, .75]))[0]],
                                   [row.lag_mean_samples, row.lag_median_samples, row.lag_iqr_samples],
                                   rtol=1e-12, atol=1e-12)
        for term, params, saved in (
            (y[rows[:, None] - lags], trace["coefficients_h0"], trace["residual_h0"]),
            (np.stack([y[rows[:, None] - lags], (-1 if flipped else 1) * x[source]], axis=2)
             .reshape(len(rows), -1), trace["coefficients_h1"], trace["residual_h1"]),
        ):
            np.testing.assert_allclose(y[rows] - (params[0] + term @ params[1:]), saved, rtol=1e-9, atol=1e-10)
        rss0 = np.sum(trace["residual_h0"]**2)
        rss1 = np.sum(trace["residual_h1"]**2)
        f = (rss0 - rss1) / rss1 * row.df_den / row.regression_order
        np.testing.assert_allclose(f, row.f_stat, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(1 - f_dist.cdf(f, row.regression_order, row.df_den), row.p_value, atol=1e-13)


def check_gg(out):
    inputs = pd.read_csv(out / "inputs.csv")
    for i in inputs.itertuples(index=False):
        assert digest(out / "inputs" / i.filename) == i.input_sha256
    d = pd.read_csv(out / "diag.csv")
    results = pd.read_csv(out / "gc_gg.csv")
    assert len(d) == 15 and len(results) == 150
    assert (d.status == "ok").all() and d.stable.all()
    assert (d.native_inference_status == "ok").all() and d.native_spectrum_max_error.max() < 1e-10
    for (fit_id, direction), rows in results.groupby(["fit_id", "direction"]):
        bc = pd.read_csv(out / "gg_curves" / f"{fit_id}_{direction}_bc.csv")
        spec = pd.read_csv(out / "gg_curves" / f"{fit_id}_{direction}_spectrum.csv")
        assert len(rows) == 5 and len(bc) == 49 and bc.abs_f_difference.max() < 1e-7
        for row in rows.itertuples(index=False):
            a, b = row.low_cycles_per_sample, row.high_cycles_per_sample
            bins = bc[(bc.frequency_cycles_per_sample >= a) & (bc.frequency_cycles_per_sample <= b)]
            assert len(bins) == row.bc_bins and bins.reject.sum() == row.bc_positive_bins
            assert bins.reject.any() == row.gg_bc_flag
            assert (row.gc_p <= CFG["alpha"]) == row.gc_flag
            values = spec[(spec.frequency >= a) & (spec.frequency <= b)]
            samples = values[values.native_grid]
            assert len(samples) == row.native_bins and samples.native_adjusted.sum() == row.native_adjusted_bins
            assert samples.native_adjusted.any() == row.gg_native_flag
            np.testing.assert_allclose(np.trapezoid(values.gg, values.frequency) / (b - a), row.gg_mean,
                                       rtol=1e-12, atol=1e-15)
    print("Verified 15 broadband fits, 30 directional spectra and BC grids, and 150 GC/GG rows.")


def compare_replay(out, replay):
    paths = sorted(p.relative_to(out) for p in out.rglob("*") if p.is_file())
    replay_paths = sorted(p.relative_to(replay) for p in replay.rglob("*")
                          if p.is_file() and p.relative_to(replay).parts[0] != "logs")
    assert paths == replay_paths
    equal = 0
    for path in paths:
        if digest(out / path) == digest(replay / path):
            equal += 1
            continue
        assert path.name in {"diag.csv", "vl_broadband_decisions.csv", "vl_bands_decisions.csv"}
        left, right = [pd.read_csv(folder / path).drop(columns="elapsed_s") for folder in (out, replay)]
        pd.testing.assert_frame_equal(left, right, check_exact=True)
    print(f"Clean replay verified {len(paths)} files, with {equal} byte matches and only elapsed times differing.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    check_variable(args.out)
    check_gg(args.out)
    if args.replay is not None:
        compare_replay(args.out, args.replay)
