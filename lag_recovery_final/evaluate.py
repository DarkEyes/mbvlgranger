"""Score frozen and supplementary lag trajectories from the repository root."""
import hashlib
from importlib.metadata import version
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
FINAL = Path("synthetic_final")
PROP = Path("variable_lag_proportion")
CFG = json.loads((ROOT / "config.json").read_text())
FROZEN = json.loads((FINAL / "config.json").read_text())
PROPORTION = json.loads((PROP / "config.json").read_text())
sys.path.insert(0, "mb_vlgc_benchmark")
import run_notebook as loader

MB = "MB-VLGC"
BB = "Broadband VLGC (notebook)"
R = "Broadband VLGC (native R)"
GCC = "Global CCF"
SCC = "Sliding CCF"
COMMON = [(MB, "effective"), (BB, "effective"), (R, "effective"),
          (GCC, "estimate"), (SCC, "estimate")]


def hash_file(path, algo="sha256"):
    return hashlib.new(algo, Path(path).read_bytes()).hexdigest()


def masked(values, keep):
    return np.where(keep, values, np.nan)


def source_valid(lag):
    source = np.arange(len(lag)) - lag
    return (source >= 0) & (source < len(lag))


def effective_from_selected(selected, mean, order):
    t = np.arange(len(selected))
    if mean < 0:
        lag = np.zeros(len(selected))
    elif mean == 0:
        lag = np.r_[np.nan, selected[:-1] + 1]
    else:
        lag = selected
    return masked(lag, t >= order)


def capture_class(ns):
    native = ns["VLGrangerCausality"]

    class Capture(native):
        raw = None
        bound = np.nan

        def dtw_variable_alignment(self, y, x, window_size):
            self.bound = window_size
            self.raw = super().dtw_variable_alignment(y, x, window_size)
            return self.raw

        def cross_correlation_analysis(self, *args, **kwargs):
            result = super().cross_correlation_analysis(*args, **kwargs)
            self.peak = result[0]
            return result

    return Capture


def capture(capture_type, x, y, horizon, fit_model=False, check_design=False):
    analyzer = capture_type()
    with warnings.catch_warnings(record=True) as messages:
        if fit_model:
            fit = analyzer.analyze_causality(Y=y, X=x, max_lag=horizon, auto_lag=True,
                                            alpha=FROZEN["alpha"], gamma=FROZEN["gamma"],
                                            allow_neg_lag=True)
            following = fit["following_result"]
            order = fit["max_lag"]
            assert fit["n_obs"] == len(y) - order
        else:
            following = analyzer.following_relation_analysis(y, x, max(1, min(horizon, len(y) // 4)))
            order = analyzer.analyze_causality.__globals__["r_regression_order"](y, x, horizon)
        selected = following["opt_index_vec"]
        mean = following["opt_delay"]
        effective = effective_from_selected(selected, mean, order)
        if check_design:
            n_x = following["nX"]
            design_x = n_x if mean == 0 else np.r_[n_x[1:], 0]
            _, _, design = analyzer.create_regression_matrices(y, design_x, order)
            source = np.arange(order, len(y)) - effective[order:].astype(int)
            expected_x = x[source]
            if mean >= 0 and analyzer.peak >= 0:
                corr = following["ccf_out"][analyzer.peak + max(1, min(horizon, len(y) // 4))]
                if corr < 0:
                    expected_x = -expected_x
            np.testing.assert_array_equal(design[:, 1], expected_x)
    assert all("DTW failed:" not in str(m.message) for m in messages)
    raw = np.full(len(y), np.nan) if analyzer.raw is None else analyzer.raw
    if analyzer.raw is not None:
        assert np.abs(raw).max() <= analyzer.bound
        assert np.all(np.diff(np.arange(len(y)) - raw) >= 0)
    return {"raw": raw, "selected": selected, "effective": effective}, {
        "peak": analyzer.peak, "bound": analyzer.bound, "mean": mean, "order": order
    }, fit if fit_model else None


def correlations(x, y, horizon):
    """Pearson correlations over available pairs for global and local target rows."""
    n = len(y)
    t = np.arange(n)
    lags = np.array([0, *(lag for i in range(1, horizon + 1) for lag in (-i, i))])
    source = t[None, :] - lags[:, None]
    valid = (source >= 0) & (source < n)
    xv = np.where(valid, (x - x.mean())[source.clip(0, n - 1)], 0)
    yv = np.where(valid, (y - y.mean())[None, :], 0)
    radius = CFG["ccf"]["window_samples"] // 2
    lo, hi = (t - radius).clip(0), (t + radius + 1).clip(max=n)
    sums = []
    for term in (valid, xv, yv, xv * xv, yv * yv, xv * yv):
        cumulative = np.pad(np.cumsum(term, axis=1), ((0, 0), (1, 0)))
        sums.append(np.column_stack((cumulative[:, -1], cumulative[:, hi] - cumulative[:, lo])))
    count, sx, sy, xx, yy, xy = sums
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = xy - sx * sy / count
        vx, vy = xx - sx * sx / count, yy - sy * sy / count
        # Cumulative subtraction can give a flat held window a spurious variance.
        tolerance = 64 * np.finfo(float).eps
        informative = (vx > tolerance * xx[:, :1]) & (vy > tolerance * yy[:, :1])
        denom = np.sqrt(np.maximum(0, vx) * np.maximum(0, vy))
        strength = np.where(informative & (count >= CFG["ccf"]["minimum_pairs"]),
                            np.abs(cov / denom), -np.inf)
    strength[:, 1:] = np.where(valid, strength[:, 1:], -np.inf)
    best = np.argmax(strength, axis=0)
    lag = masked(lags[best], np.isfinite(strength[best, np.arange(n + 1)]))
    global_lag = np.full(n, lag[0])
    if np.isfinite(lag[0]):
        assert abs(lag[0]) <= horizon
    return global_lag, lag[1:]


def ground_truth(row, d, maps):
    t = np.arange(row.n)
    if row.cohort == "proportion":
        block = maps[row.dataset_id]
        np.testing.assert_array_equal(block.t, t)
        source = block.source_index.to_numpy()
        base = PROPORTION["base_delay"]
        held = block.held_block.to_numpy(dtype=bool)
        np.testing.assert_array_equal(source, d["sourceIndices"])
        np.testing.assert_array_equal(t - source, d["delays"])
        np.testing.assert_array_equal(t - source, block.delay)
        np.testing.assert_allclose(np.r_[d["sourcePrehistory"], d["x"]][source + base],
                                   d["y"] - d["targetNoise"], atol=1e-14, rtol=0)
        return {"unfiltered": (source, held, base, source >= 0, np.nan)}
    if row.regime == "variable":
        source = d["source_indices"]
        base = int(row.lag)
        lo = int(row.hold_start_raw) - base - 1
        hi = int(row.hold_end_raw) - base
        held = (t >= lo) & (t < hi)
        np.testing.assert_array_equal(d["switch_points"], [0, lo, hi, row.n])
        np.testing.assert_array_equal(source, np.where(held, int(row.held_source_raw) - base - 1, t - base))
        np.testing.assert_array_equal(d["variable_lags"], t - source)
        np.testing.assert_array_equal(d["y"][held], d["x"][source[held]])
        return {"unfiltered": (source, held, base, source >= 0, 1.0)}
    if row.regime.startswith("multifreq"):
        bands = {}
        for i, (f, base, coupling) in enumerate(zip(d["frequencies"], d["true_lags"], d["coupling_coeffs"])):
            held = np.zeros(row.n, dtype=bool)
            source = t - base
            if row.regime == "multifreq_variable":
                start, duration = d["hold_starts"][i], d["hold_durations"][i]
                held[start:start + duration] = True
                source[held] = start - base
                np.testing.assert_array_equal(source, d["source_indices"][i])
                np.testing.assert_array_equal(t - source, d["delay_trajectories"][i])
            bands[f"band_{f}hz"] = (source, held, base, source >= 0, coupling)
        return bands
    base = int(d["metadata"]["true_lag"])
    coupling = d["metadata"]["coupling_coeff"]
    if row.regime == "basic":
        np.testing.assert_allclose(d["y"][base:], coupling * d["x"][:-base], rtol=1e-13)
    band_names = ["signal", "other"] if row.regime == "broadband" else ["unfiltered"]
    return {band: (t - base, np.zeros(row.n, dtype=bool), base, t >= base, coupling)
            for band in band_names}


def archived_arrays(archive, reg):
    prefix = reg.trajectory_prefix
    selected = archive[f"{prefix}_hybrid"]
    raw = archive[f"{prefix}_raw_dtw"]
    t = np.arange(len(selected))
    assert reg.n_used == len(t) - reg.fit_order
    assert np.isfinite(raw).any() == reg.raw_dtw_available
    if reg.raw_dtw_available:
        assert np.abs(raw).max() <= reg.dtw_bound_inclusive
        assert np.all(np.diff(t - raw) >= 0)
    else:
        assert reg.ccf_peak < 0
    effective = masked(archive[f"{prefix}_effective_regressor_1"], t >= reg.fit_order)
    np.testing.assert_array_equal(effective, effective_from_selected(selected, reg.alignment_mean_delay,
                                                                    reg.fit_order))
    return {"raw": raw, "selected": selected, "effective": effective}, {
        "peak": reg.ccf_peak, "bound": reg.dtw_bound_inclusive, "mean": reg.alignment_mean_delay,
        "order": reg.fit_order
    }


def score(est, truth, scope):
    valid = scope & np.isfinite(est) & source_valid(est)
    error = est[valid] - truth[valid]
    return int(scope.sum()), int(valid.sum()), np.abs(error).sum(), np.square(error).sum()


def save_metrics(frame, filename):
    frame = frame.copy()
    frame["coverage"] = frame.n_valid / frame.n_eligible.replace(0, np.nan)
    frame["mae_samples"] = frame.sum_abs_error / frame.n_valid.replace(0, np.nan)
    frame["rmse_samples"] = np.sqrt(frame.sum_squared_error / frame.n_valid.replace(0, np.nan))
    frame.to_csv(ROOT / filename, index=False, float_format="%.9g")


def plot_examples(examples, inputs):
    plot_dir = ROOT / "plots"
    plot_dir.mkdir(exist_ok=True)
    colors = {MB: "#007474", BB: "#80529c", GCC: "#916000", SCC: "#2464ae"}
    styles = {MB: "-", BB: "--", GCC: "-.", SCC: "-"}
    plotted_methods = [pair for pair in COMMON if pair[0] != R]
    figures = [(cohort, label, rows, False) for (cohort, label), rows in examples.items()]
    figures.append(("frozen", "multifreq_variable", examples["frozen", "multifreq_variable"], True))
    for cohort, label, rows, zoom in figures:
        nrows = len(rows)
        fig, axs = plt.subplots(nrows, 2, figsize=(13, 2.05 * nrows + 1.6), squeeze=False)
        for i, (key, source, held, eligible, estimates) in enumerate(rows):
            t = np.arange(len(source))
            edges = np.flatnonzero(np.diff(np.r_[False, held, False]))
            start, end = (max(0, edges[0] - 20), min(len(t) - 1, edges[-1] + 20)) if zoom else (0, len(t) - 1)
            visible = slice(start, end + 1)
            for j, (ax, stages) in enumerate(zip(axs[i], [[(MB, s) for s in ("raw", "selected", "effective")],
                                                        plotted_methods])):
                ax.step(t[visible], masked(t - source, eligible)[visible], where="post", color="#1b2431",
                        lw=2.0, zorder=5, label="Generator")
                for method, stage in stages:
                    est = estimates[(method, stage)]
                    if j == 0:
                        color = {"raw": "#b56a5b", "selected": "#709855", "effective": colors[MB]}[stage]
                        name = stage.capitalize()
                    else:
                        color, name = colors[method], method
                    ax.step(t[visible], masked(est, source_valid(est))[visible], where="post", color=color, alpha=.86,
                            linestyle=styles[method], lw=1, label=name)
                for start, stop in edges.reshape(-1, 2):
                    ax.axvspan(start, stop, color="#f1c75b", alpha=.22, linewidth=0)
                ax.axhline(0, color="#ced2d7", lw=.7, zorder=0)
                ax.set_xlim(t[visible][0], t[visible][-1])
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(axis="y", color="#e8eaee", lw=.6)
                if j == 0:
                    band = key["band"].replace("band_", "").replace("hz", " Hz")
                    condition = f"{key['proportion']:.0%} non-base" if cohort == "proportion" else band
                    ax.set_ylabel(f"{condition}\nLag (samples)")
                if i == nrows - 1:
                    ax.set_xlabel("Target index (zero-based)")
        for j, title in enumerate(["MB-VLGC alignment stages", "First regressor and CCF baselines"]):
            axs[0, j].set_title(title, loc="left", fontweight="bold", pad=34)
            axs[0, j].legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncols=3,
                             fontsize=7, frameon=False, borderaxespad=0)
        identifier = rows[0][0]["dataset_id"]
        if cohort == "proportion":
            title = f"Variable-lag proportion  /  {label.upper()} trial {inputs.at[identifier, 'trial']:.0f}"
        else:
            title = identifier.replace("_", " ")
        if zoom:
            title += "  /  hold intervals"
        fig.suptitle(title, x=.065, ha="left", fontsize=15, fontweight="bold", y=.988)
        fig.tight_layout(rect=(0, 0, 1, .94))
        suffix = "_holds" if zoom else ""
        fig.savefig(plot_dir / f"{cohort}_{label}{suffix}.png", dpi=160, bbox_inches="tight", pad_inches=.12)
        plt.close(fig)


def main():
    inventory = pd.read_csv(FINAL / "dataset_hashes.csv")
    assert len(inventory) == 300
    for row in inventory.itertuples():
        assert hash_file(row.path, "md5") == row.md5
    assert hash_file(CFG["notebook"]) == FROZEN["source_sha256"][CFG["notebook"]]
    assert hash_file(FINAL / "dataset_hashes.csv") == FROZEN["source_sha256"][str(FINAL / "dataset_hashes.csv")]
    frozen = inventory[inventory.regime.isin(CFG["frozen_regimes"]) & inventory.actual].copy()
    frozen = frozen.assign(cohort="frozen", dataset_id=frozen.filename.str.removesuffix(".mat"))
    prop = pd.read_csv(PROP / "datasets.csv").query("actual").copy()
    prop = prop.assign(cohort="proportion", regime="proportion", max_lag=PROPORTION["max_lag"])
    inputs = pd.concat([frozen, prop], ignore_index=True).set_index("dataset_id", drop=False)
    assert len(frozen) == 150 and len(prop) == 180 and inputs.index.is_unique
    inputs[["dataset_id", "cohort", "regime", "model", "trial", "actual_variable_proportion",
            "path", "n", "max_lag", "md5"]].to_csv(ROOT / "inputs.csv", index=False)
    subprocess.run(["Rscript", "--vanilla", str(ROOT / "export_native.R")],
                   env={**os.environ, "LC_ALL": "en_US.UTF-8"}, check=True)
    native = pd.read_csv(ROOT / "native_vlgc.csv.gz")
    native_groups = dict(tuple(native.groupby("dataset_id", sort=False)))

    selected_examples = set()
    for _, group in frozen.groupby("regime"):
        selected_examples.add(group.sort_values(["n", "filename"]).iloc[(len(group) - 1) // 2].dataset_id)
    selected_examples.update(prop.loc[prop.trial.eq(prop.groupby("model").trial.transform("min")), "dataset_id"])
    mb_regs = pd.read_csv(FINAL / "mb_band_regressions_and_lags.csv")
    regressions = dict(tuple(mb_regs.groupby("filename", sort=False)))
    prop_maps = dict(tuple(pd.read_csv(PROP / "delay_maps.csv").groupby("dataset_id", sort=False)))
    prop_predictions = pd.read_csv(PROP / "notebook_predictions.csv")
    fits = prop_predictions[prop_predictions.method.eq(FROZEN["primary_mb"])].set_index("dataset_id")
    ns = loader.load_definitions(tuple(CFG["notebook_cells"]))
    capture_type = capture_class(ns)
    band_filter = ns["FrequencyBandVLGranger"]()

    rng = np.random.default_rng(461)
    test_x = rng.normal(size=250)
    test_y = np.r_[rng.normal(size=7), -test_x[:-7]]
    full, local = correlations(test_x, test_y, 25)
    assert (full == 7).all() and (local[7:] == 7).all()
    for center in (0, 100, 249):
        radius = CFG["ccf"]["window_samples"] // 2
        t = np.arange(max(0, center - radius), min(250, center + radius + 1))
        pairs = []
        for lag in range(-25, 26):
            source = t - lag
            valid = (source >= 0) & (source < 250)
            if 0 <= center - lag < 250 and valid.sum() >= CFG["ccf"]["minimum_pairs"]:
                pairs.append((abs(np.corrcoef(test_x[source[valid]], test_y[t[valid]])[0, 1]), lag))
        assert (local[center] == max(pairs)[1]) if pairs else np.isnan(local[center])
    assert np.isnan(correlations(np.ones(250), test_y, 25)[0]).all()
    flat_test = test_y.copy()
    flat_test[45:205] = 1
    assert np.isnan(correlations(test_x, flat_test, 25)[1][125])

    counts = ["n_eligible", "n_valid", "sum_abs_error", "sum_squared_error"]
    measures = []
    contrast = []
    diags = []
    examples = {}
    example_index = []
    provenance = []
    trace_dir = ROOT / "trajectories"
    trace_dir.mkdir(exist_ok=True)
    live_checks = 0
    for i, row in enumerate(inputs.itertuples(index=False), 1):
        assert hash_file(row.path, "md5") == row.md5
        d = loadmat(row.path, simplify_cells=True)
        n = row.n
        t = np.arange(n)
        x, y, fs = d["x"], d["y"], float(d["fs"])
        assert len(x) == len(y) == n
        truths = ground_truth(row, d, prop_maps)
        record = native_groups[row.dataset_id]
        np.testing.assert_array_equal(record.t, t)
        native_selected = record.selected.to_numpy(dtype=float)
        native_effective = record.effective.to_numpy(dtype=float)
        native_peak = record.ccf_peak.iloc[0]
        native_selected = masked(native_selected, native_peak >= 0)
        if row.cohort == "frozen":
            archive_path = FINAL / "lag_trajectories" / f"{row.dataset_id}.npz"
            regressions_by_band = regressions[row.filename].set_index("band")
            assert set(regressions_by_band.index) == set(truths)
            provenance.append({"dataset_id": row.dataset_id, "mb_export": str(archive_path),
                               "sha256": hash_file(archive_path)})
        if row.cohort == "proportion":
            broadband, bb_info, check = capture(capture_type, x, y, row.max_lag, fit_model=True, check_design=True)
            reference = fits.loc[row.dataset_id]
            assert bb_info["order"] == reference.fit_order and check["n_obs"] == reference.n_used
            np.testing.assert_allclose(check["BIC_diff_ratio"], reference.bic_ratio, rtol=1e-10, atol=1e-12)
        elif list(truths) != ["unfiltered"]:
            broadband, bb_info, _ = capture(capture_type, x, y, row.max_lag, check_design=True)
        output = {}
        bands_scored = {}
        for band, (source, held, base, eligible, coupling) in truths.items():
            truth = t - source
            if row.cohort == "frozen":
                reg = regressions_by_band.loc[band]
                with np.load(archive_path) as archive:
                    mb, info = archived_arrays(archive, reg)
                    if "ground_truth_delay" in archive:
                        exported = archive["ground_truth_delay"]
                        expected = exported if band == "unfiltered" else exported[float(band[5:-2]) == d["frequencies"]][0]
                        np.testing.assert_array_equal(truth, expected)
                if band == "unfiltered":
                    broadband, bb_info = mb, info
                if np.isfinite(reg.low_hz):
                    xb, x_info = band_filter.apply_bandpass_filter(x, reg.low_hz, reg.high_hz, fs)
                    yb, y_info = band_filter.apply_bandpass_filter(y, reg.low_hz, reg.high_hz, fs)
                    assert x_info["success"] and y_info["success"]
                    low, high = x_info["actual_frequencies"]
                else:
                    xb, yb = x, y
                    low = high = np.nan
                if row.dataset_id in selected_examples:
                    probe, probe_info, _ = capture(capture_type, xb, yb, row.max_lag, check_design=True)
                    for stage, values in mb.items():
                        np.testing.assert_array_equal(values, probe[stage])
                    np.testing.assert_allclose(list(info.values()), list(probe_info.values()), atol=1e-12)
                    live_checks += 1
            else:
                mb, info = broadband, bb_info
                xb, yb = x, y
                low = high = np.nan
            global_ccf, sliding_ccf = correlations(xb, yb, row.max_lag)
            estimates = {(MB, stage): value for stage, value in mb.items()}
            estimates.update({(BB, stage): value for stage, value in broadband.items()})
            estimates.update({(R, "selected"): native_selected, (R, "effective"): native_effective,
                              (GCC, "estimate"): global_ccf, (SCC, "estimate"): sliding_ccf})

            label = row.regime if row.cohort == "frozen" else row.model
            key = dict(dataset_id=row.dataset_id, cohort=row.cohort, regime=row.regime, band=band,
                       model=row.model if isinstance(row.model, str) else "all",
                       proportion=row.actual_variable_proportion)
            if row.dataset_id in selected_examples:
                examples.setdefault((row.cohort, label), []).append((key, source, held, eligible, estimates))
                example_index.append(key)
            bands_scored[band] = (truth, eligible, held, estimates)
            for scope, active in (("all", eligible), ("held", eligible & held), ("nonbase", eligible & (truth != base))):
                if not active.any():
                    continue
                shared = active.copy()
                for method_stage in COMMON:
                    est = estimates[method_stage]
                    shared &= np.isfinite(est) & source_valid(est)
                for (method, stage), est in estimates.items():
                    measures.append(dict(key, scope=scope, support="available", method=method, stage=stage,
                                         **dict(zip(counts, score(est, truth, active)))))
                    if (method, stage) in COMMON:
                        measures.append(dict(key, scope=scope, support="common", method=method, stage=stage,
                                             **dict(zip(counts, score(est, truth, shared)))))
                diags.append(dict(key, scope=scope, eligible=active.sum(), fit_order=info["order"],
                                  ccf_peak=info["peak"], dtw_bound=info["bound"],
                                  broadband_ccf_peak=bb_info["peak"], native_ccf_peak=native_peak,
                                  native_fit_order=record.fit_order.iloc[0],
                                  effective_low_hz=low, effective_high_hz=high, coupling=coupling,
                                  raw_available=np.isfinite(mb["raw"]).any(),
                                  truth_above_bound=int(np.sum(active & (truth > info["bound"]))),
                                  truth_above_nominal=int(np.sum(active & (truth > row.max_lag))),
                                  selected_equals_ccf=int(np.sum(active & (mb["selected"] == info["peak"]))),
                                  effective_nonpast=int(np.sum(active & (mb["effective"] <= 0))),
                                  global_ccf_peak=global_ccf[0]))
            prefix = f"{band}__"
            output.update({prefix + field: values for field, values in
                           dict(source=source, truth=truth, held=held, eligible=eligible).items()})
            for (method, stage), values in estimates.items():
                slug = {MB: "mb", BB: "bb", R: "native", GCC: "global_ccf", SCC: "sliding_ccf"}[method]
                output[f"{prefix}{slug}_{stage}"] = values

        if row.regime.startswith("multifreq"):
            for band_a, band_b in combinations(bands_scored, 2):
                ta, ea, ha, sa = bands_scored[band_a]
                tb, eb, hb, sb = bands_scored[band_b]
                for scope, active in (("all", ea & eb), ("held_either", ea & eb & (ha | hb))):
                    if not active.any():
                        continue
                    for method_stage in COMMON:
                        a, b = sa[method_stage], sb[method_stage]
                        valid = active & source_valid(a) & source_valid(b)
                        err = (a - b - ta + tb)[valid]
                        distinct = valid & (ta != tb)
                        ordered = distinct & (np.sign(a - b) == np.sign(ta - tb))
                        contrast.append(dict(dataset_id=row.dataset_id, regime=row.regime, band_a=band_a,
                                             band_b=band_b, scope=scope, method=method_stage[0],
                                             n_eligible=active.sum(), n_valid=valid.sum(),
                                             sum_abs_error=np.abs(err).sum(), sum_squared_error=np.square(err).sum(),
                                             n_distinct=distinct.sum(), n_ordered=ordered.sum()))
        np.savez_compressed(trace_dir / f"{row.dataset_id}.npz", **output)
        if i % 30 == 0:
            print(f"Scored {i}/{len(inputs)} datasets", flush=True)

    m = pd.DataFrame(measures)
    save_metrics(m, "dataset_metrics.csv")
    keys = ["cohort", "regime", "band", "model", "proportion", "scope", "support", "method", "stage"]
    pooled = m[m.model.ne("all")].assign(model="pooled")
    m = pd.concat([m, pooled])
    groups = m.groupby(keys, dropna=False, sort=True)
    summary = groups[counts].sum().join(groups.dataset_id.nunique().rename("n_datasets")).reset_index()
    save_metrics(summary, "metrics.csv")
    pd.DataFrame(diags).to_csv(ROOT / "diagnostics.csv", index=False)
    pd.DataFrame(provenance).to_csv(ROOT / "reused_exports.csv", index=False)
    pd.DataFrame(example_index).to_csv(ROOT / "plot_examples.csv", index=False)
    pairwise = pd.DataFrame(contrast)
    save_metrics(pairwise, "dataset_band_contrasts.csv")
    contrast_keys = ["regime", "band_a", "band_b", "scope", "method"]
    pairwise = pairwise.groupby(contrast_keys)[counts + ["n_distinct", "n_ordered"]].sum().reset_index()
    pairwise["ordering_accuracy"] = pairwise.n_ordered / pairwise.n_distinct.replace(0, np.nan)
    save_metrics(pairwise, "band_contrasts.csv")
    plot_examples(examples, inputs)
    sources = [CFG["notebook"], FINAL / "dataset_hashes.csv", FINAL / "data/dataset_metadata.json",
               FINAL / "mb_band_regressions_and_lags.csv", FINAL / "config.json",
               FINAL / "evaluate_notebook.py", PROP / "generate.R", PROP / "config.json",
               PROP / "datasets.csv", PROP / "delay_maps.csv", PROP / "notebook_predictions.csv",
               "synthetic_revision/generate.py", "gg_differentiation/vlgc_paper_replication/generate.R",
               "gg_differentiation/vlgc_paper_replication/pack.py", "lag_failure_diagnostics/r_installed_source.txt"]
    (ROOT / "verification.json").write_text(json.dumps({
        "frozen_mat_hashes_checked": len(inventory), "frozen_causal_datasets_scored": len(frozen),
        "proportion_causal_datasets_scored": len(prop),
        "frozen_exports_verified_against_live_alignment": live_checks,
        "supplementary_order_rows_and_bic_checks": len(prop),
        "source_sha256": {str(path): hash_file(path) for path in sources},
        "python": sys.version, "native_VLTimeCausality": "0.1.5",
        "python_dependencies": {p: version(p) for p in (
            "numpy", "pandas", "scipy", "statsmodels", "dtaidistance", "matplotlib")}
    }, indent=2) + "\n")
    print(f"Verified {live_checks} live frozen band traces and {len(prop)} archived supplementary regressions.")


if __name__ == "__main__":
    main()
