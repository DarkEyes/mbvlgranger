"""Reproduce the Section 5.3 lag tables and figures from archived outputs."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "synthetic_final"
RECOVERY = ROOT / "lag_recovery_final"
CONTROLLED = ROOT / "lag_recovery_controlled" / "results"
BANDS = {10: 15, 40: 8, 80: 4}
FS = 250
METHODS = {
    "MB hybrid": "mb_selected",
    "MB raw DTW": "mb_raw",
    "MB first predictor": "mb_effective",
    "Broadband hybrid": "bb_selected",
    "Broadband raw DTW": "bb_raw",
    "Broadband first predictor": "bb_effective",
    "Band CCF anchor": "anchor",
}
METRICS = [
    "lag_mean", "lag_median", "trajectory_sd", "trajectory_iqr", "mean_bias",
    "median_bias", "mean_abs_error", "median_abs_error", "pointwise_mae",
    "median_error_pct_delay", "median_error_pct_period", "pointwise_pct_delay",
    "pointwise_pct_period", "coverage",
]
SEED = 20261214
N_BOOT = 10000


def boot_means(values):
    """Columnwise realization means and pointwise percentile intervals."""
    array = np.asarray(values, dtype=float)
    valid = np.isfinite(array)
    counts = valid.sum(axis=0)
    means = np.divide(np.nansum(array, axis=0), counts,
                      out=np.full(array.shape[1], np.nan), where=counts > 0)
    lower = np.full_like(means, np.nan)
    upper = lower.copy()
    if len(array):
        indices = np.random.default_rng(SEED).integers(len(array), size=(N_BOOT, len(array)))
        for column in np.flatnonzero(counts > 1):
            draws = array[indices, column]
            count = np.isfinite(draws).sum(axis=1)
            sampled = np.nansum(draws[count > 0], axis=1) / count[count > 0]
            lower[column], upper[column] = np.quantile(sampled, [0.025, 0.975])
    return means, lower, upper


def proportion(hits, total):
    """Wilson 95% interval for a binary realization-level outcome."""
    if total == 0:
        return np.nan, np.nan, np.nan
    z = 1.959963984540054
    p = hits / total
    denominator = 1 + z**2 / total
    middle = (p + z**2 / (2 * total)) / denominator
    half_width = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return p, max(0, middle - half_width), min(1, middle + half_width)


def valid_source(lags, eligible):
    source = np.arange(len(lags)) - lags
    return eligible & np.isfinite(lags) & (source >= 0) & (source < len(lags))


def trace_metrics(lags, mask, eligible_count, truth, period):
    valid = lags[mask]
    result = dict(n_eligible=eligible_count, n_valid=len(valid),
                  coverage=len(valid) / eligible_count)
    if not len(valid):
        return result
    mean, median = np.mean(valid), np.median(valid)
    q1, q3 = np.quantile(valid, [0.25, 0.75])
    median_error = abs(median - truth)
    mae = np.mean(abs(valid - truth))
    return dict(result, lag_mean=mean, lag_median=median,
                trajectory_sd=np.std(valid), trajectory_iqr=q3-q1,
                mean_bias=mean-truth, median_bias=median-truth,
                mean_abs_error=abs(mean-truth), median_abs_error=median_error,
                pointwise_mae=mae, median_error_pct_delay=100*median_error/truth,
                median_error_pct_period=100*median_error/period,
                pointwise_pct_delay=100*mae/truth, pointwise_pct_period=100*mae/period)


def fixed_realizations():
    manifest_path = FINAL / "dataset_hashes.csv"
    manifest = pd.read_csv(manifest_path)
    assert len(manifest) == 300
    frozen_config = json.loads((FINAL / "config.json").read_text())
    for path in (manifest_path, ROOT / "bandpass-granger.ipynb"):
        expected = frozen_config["source_sha256"][str(path.relative_to(ROOT))]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
    cohort = manifest.loc[manifest.regime.eq("multifreq")].sort_values("filename")
    assert cohort.filename.tolist() == [f"multifreq_{i:03d}.mat" for i in range(1, 31)]
    fits = pd.read_csv(FINAL / "mb_band_regressions_and_lags.csv").set_index(["filename", "band"])
    diagnostics = pd.read_csv(RECOVERY / "diagnostics.csv")
    diagnostics = diagnostics.loc[diagnostics.scope.eq("all")].set_index(["dataset_id", "band"])
    rows, comparisons, order_rows, examples = [], [], [], {}
    example_id = cohort.sort_values(["n", "filename"]).iloc[(len(cohort)-1)//2].filename[:-4]
    for case in cohort.itertuples(index=False):
        assert hashlib.md5((ROOT / case.path).read_bytes()).hexdigest() == case.md5, case.filename
        dataset = Path(case.filename).stem
        traces, flags, eligibility = {}, {}, {}
        with (np.load(RECOVERY / "trajectories" / f"{dataset}.npz") as archive,
              np.load(FINAL / "lag_trajectories" / f"{dataset}.npz") as export):
            for frequency, truth in BANDS.items():
                band = f"band_{frequency}hz"
                reg = fits.loc[(case.filename, band)]
                diag = diagnostics.loc[(dataset, band)]
                assert int(reg.n) == case.n and reg.ccf_peak == diag.ccf_peak
                t = np.arange(case.n)
                data = {key: archive[f"{band}__{key}"] for key in set(METHODS.values()) - {"anchor"}}
                data["anchor"] = np.full(case.n, reg.ccf_peak)
                eligible = archive[f"{band}__eligible"]
                np.testing.assert_array_equal(eligible, t >= truth)
                np.testing.assert_array_equal(archive[f"{band}__truth"], np.full(case.n, truth))
                np.testing.assert_array_equal(archive[f"{band}__source"], t - truth)
                for field, exported in {"mb_selected": "hybrid", "mb_raw": "raw_dtw",
                                        "mb_effective": "effective_regressor_1"}.items():
                    original = export[f"{reg.trajectory_prefix}_{exported}"].astype(float)
                    if field == "mb_effective":
                        original[t < reg.fit_order] = np.nan
                    np.testing.assert_array_equal(data[field], original)
                assert np.isfinite(data["mb_raw"]).any() == reg.raw_dtw_available
                assert np.isfinite(data["mb_effective"]).sum() == reg.n_used
                np.testing.assert_allclose(data["mb_selected"].mean(), reg.alignment_mean_delay)
                if reg.ccf_peak < 0:
                    assert np.all(data["mb_selected"] == reg.ccf_peak)
                    assert np.all(data["mb_effective"][t >= reg.fit_order] == 0)
                # The frozen notebook band_results rule, independent of the combined test.
                significant = reg.p_value <= frozen_config["alpha"] or reg.bic_ratio >= frozen_config["gamma"]
                flags[frequency] = significant
                eligibility[frequency] = eligible
                tags = dict(dataset_id=dataset, frequency_hz=frequency, truth=truth,
                            period_samples=FS/frequency, p_value=reg.p_value, bic_ratio=reg.bic_ratio,
                            significant=significant, ccf_anchor=int(reg.ccf_peak), fit_order=int(reg.fit_order),
                            raw_path_available=reg.raw_dtw_available,
                            filter_low_hz=diag.effective_low_hz, filter_high_hz=diag.effective_high_hz)
                traces[frequency] = data
                masks = {key: valid_source(lags, eligible) for key, lags in data.items()}
                for method, key in METHODS.items():
                    rows.append(dict(tags, method=method, **trace_metrics(
                        data[key], masks[key], eligible.sum(), truth, FS/frequency)))
                for left, right in [
                    ("mb_selected", "bb_selected"), ("mb_effective", "bb_effective"),
                    ("mb_raw", "bb_raw"), ("mb_selected", "anchor"),
                ]:
                    shared = masks[left] & masks[right]
                    comparison = dict(tags, method=left, reference=right,
                                      n_eligible=eligible.sum(), n_shared=shared.sum())
                    if shared.any():
                        for side, key in [("mb", left), ("ref", right)]:
                            values = data[key][shared]
                            comparison[f"{side}_median_abs_error"] = abs(np.median(values)-truth)
                            comparison[f"{side}_pointwise_mae"] = np.mean(abs(values-truth))
                    comparisons.append(comparison)
                if dataset == example_id:
                    examples[frequency] = (dataset, truth, {
                        key: np.where(masks[key], data[key], np.nan) for key in data
                    })
            groups = [(10, 40), (10, 80), (40, 80), tuple(BANDS)]
            for frequencies in groups:
                # Use common target support across bands so a one-trace comparator
                # cannot acquire an artificial ordering from band-specific edge masks.
                eligible = np.logical_and.reduce([eligibility[f] for f in frequencies])
                for method, key in METHODS.items():
                    series = [traces[f][key] for f in frequencies]
                    shared = np.logical_and.reduce([valid_source(lags, eligible) for lags in series])
                    order_row = dict(dataset_id=dataset, method=method,
                                     bands=" > ".join(map(str, frequencies)),
                                     significant=all(flags[f] for f in frequencies),
                                     n_shared_targets=shared.sum())
                    if shared.any():
                        if method.startswith("Broadband"):
                            for lags in series[1:]:
                                np.testing.assert_array_equal(lags[shared], series[0][shared])
                        for representative, summarize in [("median", np.median), ("mean", np.mean)]:
                            gaps = np.diff([summarize(lags[shared]) for lags in series])
                            order_row[f"{representative}_correct"] = float(np.all(gaps < 0))
                            order_row[f"{representative}_ties"] = float(np.any(gaps == 0))
                    order_rows.append(order_row)
    return (pd.DataFrame(rows), pd.DataFrame(comparisons), pd.DataFrame(order_rows), examples)


def scopes(rows):
    return [("All", rows), ("Significant", rows.loc[rows.significant])]


def add_intervals(result, group, metrics):
    estimates = boot_means(group[metrics])
    for names, values in zip(("", "_lo", "_hi"), estimates):
        result.update({f"{metric}{names}": value for metric, value in zip(metrics, values)})


def fixed_summary(rows):
    output = []
    for scope, selected in scopes(rows):
        for (method, frequency), group in selected.groupby(["method", "frequency_hz"]):
            scored = group.loc[group.n_valid.gt(0)]
            result = dict(scope=scope, method=method, frequency_hz=frequency, truth=BANDS[frequency],
                          period_samples=FS/frequency, n_total=len(group), n_scored=len(scored),
                          n_significant=int(group.significant.sum()), n_valid=int(group.n_valid.sum()),
                          n_eligible=int(group.n_eligible.sum()))
            add_intervals(result, group, METRICS)
            for representative in ("mean", "median"):
                for tolerance in (1, 2):
                    metric = f"{representative}_within_{tolerance}"
                    errors = scored[f"{representative}_abs_error"]
                    hits = int(errors.le(tolerance + 1e-12).sum())
                    result[f"{metric}_hits"] = hits
                    for support, denominator in (("scored", len(scored)), ("all", len(group))):
                        stem = f"{metric}_{support}"
                        result[stem], result[f"{stem}_lo"], result[f"{stem}_hi"] = proportion(hits, denominator)
            output.append(result)
    return pd.DataFrame(output)


def paired_summary(rows):
    metrics = ["median_abs_error", "pointwise_mae"]
    for name in metrics:
        rows[f"delta_{name}"] = rows[f"mb_{name}"] - rows[f"ref_{name}"]
    columns = [f"{prefix}_{metric}" for prefix in ("mb", "ref", "delta") for metric in metrics]
    output = []
    for scope, selected in scopes(rows):
        for (method, reference, frequency), group in selected.groupby(["method", "reference", "frequency_hz"]):
            result = dict(scope=scope, method=method, reference=reference, frequency_hz=frequency,
                          n_total=len(group), n_scored=int(group.n_shared.gt(0).sum()),
                          n_shared=int(group.n_shared.sum()), n_eligible=int(group.n_eligible.sum()))
            add_intervals(result, group, columns)
            output.append(result)
    return pd.DataFrame(output)


def order_summary(rows):
    output = []
    for scope, selected in scopes(rows):
        for (method, bands), group in selected.groupby(["method", "bands"]):
            result = dict(scope=scope, method=method, bands=bands, n_total=len(group),
                          n_scored=int(group.n_shared_targets.gt(0).sum()))
            for representative in ("mean", "median"):
                hits = int(group[f"{representative}_correct"].sum())
                result[f"{representative}_hits"] = hits
                result[f"{representative}_ties"] = int(group[f"{representative}_ties"].sum())
                for support, n in (("scored", result["n_scored"]), ("all", len(group))):
                    stem = f"{representative}_{support}"
                    result[stem], result[f"{stem}_lo"], result[f"{stem}_hi"] = proportion(hits, n)
            output.append(result)
    return pd.DataFrame(output)


def legacy_summary():
    detailed = json.loads((ROOT / "lag_detection_detailed_results.json").read_text())
    summary = pd.read_csv(ROOT / "lag_detection_summary.csv").set_index("frequency_band")
    notebook = json.loads((ROOT / "bandpass-granger.ipynb").read_text())
    cell = next(c for c in notebook["cells"] if "def analyze_multifreq_lag_detection" in "".join(c["source"]))
    output = "".join(line for item in cell["outputs"] for line in item.get("text", []))
    names = re.findall(r"Analyzing \d+/30: (multifreq_\d+\.mat)", output)
    assert len(names) == len(set(names)) == 30
    rows = []
    for band, stats in detailed["statistics"].items():
        archived = summary.loc[band]
        lags = np.array(stats["all_detected_lags"])
        flags = np.array(stats["significant_flags"])
        printed = re.findall(rf"\({band}\): lag=([+-]?[\d.]+), significant=(True|False)", output)
        np.testing.assert_array_equal(lags, [float(lag) for lag, _ in printed])
        np.testing.assert_array_equal(flags, [flag == "True" for _, flag in printed])
        truth = stats["true_lag"]
        errors = abs(lags-truth)
        valid = np.isfinite(lags)
        positive_significant = valid & flags & (lags > 0)
        np.testing.assert_array_equal(np.where(positive_significant, errors, np.inf), stats["all_errors"])
        for scope, mask in (("all", valid), ("significant", valid & flags),
                            ("significant positive", positive_significant)):
            mean, sd = lags[mask].mean(), lags[mask].std()
            mae, error_sd = errors[mask].mean(), errors[mask].std()
            if scope == "all":
                np.testing.assert_allclose([mean, sd], [archived.detected_lag_mean, archived.detected_lag_std])
            elif scope == "significant":
                np.testing.assert_allclose([mean, sd], [archived.detected_lag_mean_significant,
                                                        archived.detected_lag_std_significant])
            else:
                np.testing.assert_allclose([mae, error_sd], [archived.absolute_error_mean, archived.absolute_error_std])
            rows.append(dict(band=band, scope=scope, n=int(mask.sum()), included_datasets=" ".join(np.array(names)[mask]),
                             truth=truth, estimate_mean=mean, estimate_sd=sd, mae=mae, error_sd=error_sd))
    return pd.DataFrame(rows)


def variable_summary():
    archive = pd.read_csv(CONTROLLED / "metrics.csv")
    selected = archive.loc[
        archive.comparison.eq("method") & archive.scope.isin(["full", "hold"]) &
        (archive.series_a.eq("mb:nominal_all") |
         (archive.condition.eq("frozen") & archive.series_a.isin(["mb:effective", "mb:selected"])))
    ].copy()
    assert len(selected) == 30
    return selected


def publication_tables(summary, variable, output):
    def interval(row, key):
        return f"{getattr(row, key):.2f} [{getattr(row, key+'_lo'):.2f}, {getattr(row, key+'_hi'):.2f}]"

    fixed = summary.loc[summary.method.eq("MB hybrid")]
    lines = [
        "# Table 4. Fixed frequency-specific delay recovery",
        "",
        "| Cohort | Carrier | True lag | n | Estimated lag [95% CI] | Bias [95% CI] | Representative MAE [95% CI] | Trajectory MAE [95% CI] | Within 1 / 2 | Coverage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in fixed.itertuples(index=False):
        estimates = [interval(row, metric) for metric in
                     ("lag_median", "median_bias", "median_abs_error", "pointwise_mae")]
        fields = [row.scope, f"{row.frequency_hz} Hz", str(row.truth), str(row.n_total), *estimates,
                  f"{100*row.median_within_1_all:.1f}% / {100*row.median_within_2_all:.1f}%",
                  f"{100*row.coverage:.1f}%"]
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend([
        "",
        "Lags and errors are in samples (4 ms/sample). Estimated lag is the mean of realization-level medians of the signed hybrid alignment output, including its signed CCF fallback. Bias is estimated minus true lag. Representative MAE is the mean absolute error of those medians. Trajectory MAE averages pointwise absolute errors within each realization, then across realizations. Coverage is the mean fraction of eligible targets with an in-record estimated source index. Each bracket gives a pointwise 95% realization-bootstrap CI. The significant subset uses the notebook's band rule (F-test p ≤ 0.05 or BIC ratio ≥ 0.5). Within 1 / 2 gives the percentages of realizations within one and two samples of truth.",
        "",
        "### Raw latest-source DTW paths",
        "",
        "| Cohort | Carrier | Paths / cohort | Estimated lag [95% CI] | Representative MAE [95% CI] | Trajectory MAE [95% CI] | Within 1 / 2, whole cohort |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary.loc[summary.method.eq("MB raw DTW")].itertuples(index=False):
        estimates = [interval(row, metric) for metric in ("lag_median", "median_abs_error", "pointwise_mae")]
        fields = [row.scope, f"{row.frequency_hz} Hz", f"{row.n_scored}/{row.n_total}", *estimates,
                  f"{100*row.median_within_1_all:.1f}% / {100*row.median_within_2_all:.1f}%"]
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend([
        "",
        "Raw-path errors and estimated lags use available paths. A realization without a path contributes zero coverage and cannot count as within tolerance in the whole-cohort column. Every available path covered all eligible targets.",
    ])
    (output / "fixed_delay_table.md").write_text("\n".join(lines) + "\n")
    lines = [
        "# Variable-delay trajectory recovery",
        "",
        "| Archived condition and lag output | Carrier | Full-record MAE, MB / broadband | Holding-interval MAE, MB / broadband |",
        "|---|---:|---:|---:|",
    ]
    selections = [
        ("frozen", "mb:selected", "Frozen variable · hybrid"),
        ("frozen", "mb:effective", "Frozen variable · first predictor"),
        ("frozen", "mb:nominal_all", "Frozen variable · raw ±25 diagnostic"),
        ("matched_abrupt", "mb:nominal_all", "Matched abrupt · raw ±25 diagnostic"),
        ("gradual", "mb:nominal_all", "Gradual · raw ±25 diagnostic"),
    ]
    def pair(row):
        return f"{row.mae_a:.2f} / {row.mae_b:.2f}"

    for condition, stage, label in selections:
        for frequency in BANDS:
            table = variable.loc[variable.condition.eq(condition) & variable.series_a.eq(stage)
                                 & variable.band.eq(f"band_{frequency}hz")].set_index("scope")
            lines.append(f"| {label} | {frequency} Hz | {pair(table.loc['full'])} | {pair(table.loc['hold'])} |")
    lines.extend([
        "",
        "All entries are in samples, averaged equally across contributing realizations on shared valid targets. Frozen holds keep the source index constant, so their true delay ramps. Matched abrupt and gradual holds have the same flat, 50-sample non-base plateau. The common ±25 raw-path diagnostic runs DTW for both signs of the anchor and has full eligible coverage. This diagnostic configuration differs from the deployed notebook. The accompanying CSV gives contributing counts, coverage and bootstrap intervals for both estimates and their paired difference.",
    ])
    (output / "variable_delay_table.md").write_text("\n".join(lines) + "\n")


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.svg", metadata={"Date": None})
    fig.savefig(output / f"{name}.png", dpi=220)
    plt.close(fig)


def plots(rows, examples, output):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.20, "svg.hashsalt": "mb-vlgc-table4"})
    names = ["MB hybrid", "MB raw DTW", "MB first predictor", "Broadband hybrid", "Band CCF anchor"]
    colors = ["#147e78", "#7965a8", "#db682e", "#495e78", "#a34b64"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharex=True, sharey=True, layout="constrained")
    for (frequency, truth), ax in zip(BANDS.items(), axes):
        ax.axvline(truth, color="#222222", lw=1.5, ls="--", zorder=1)
        ax.axvspan(truth - 2, truth + 2, color="#222222", alpha=.07, lw=0)
        for i, (method, color) in enumerate(zip(names, colors)):
            group = rows.loc[rows.frequency_hz.eq(frequency) & rows.method.eq(method)]
            levels = i + np.linspace(-.19, .19, len(group))
            for flag in (False, True):
                mask = group.significant.to_numpy() == flag
                ax.scatter(group.lag_median.to_numpy()[mask], levels[mask], s=19,
                           facecolor=color if flag else "none", edgecolor=color, linewidth=.7,
                           alpha=.85, zorder=2)
            ax.text(.97, i, f"{group.n_valid.gt(0).sum()}/30",
                    transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8,
                    color=color, bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ax.set_title(f"{frequency} Hz · true lag {truth}")
        ax.set_yticks(range(len(names)), names)
        ax.set_ylim(len(names) - .55, -.55)
        ax.set_xlim(-27, 33)
        ax.set_xticks([-25, -15, -5, 5, 15, 25])
        ax.set_xlabel("Median lag (samples)")
    fig.suptitle("Fixed delays across 30 realizations per band", fontweight="bold")
    fig.supxlabel("Filled markers indicate significant band detections. Counts show realizations with an estimate.",
                  fontsize=9)
    save_figure(fig, output, "fixed_delay_estimates")

    fig, axes = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True, layout="constrained")
    for (frequency, (dataset, truth, data)), ax in zip(examples.items(), axes):
        t = np.arange(len(data["mb_selected"])) / FS
        ax.hlines(truth, (truth/FS), t[-1], label="True delay", color="#1f2226", ls="--", lw=1.4)
        for method, color in zip(names, colors):
            if method in ("MB hybrid", "MB raw DTW", "MB first predictor", "Band CCF anchor"):
                ax.step(t, data[METHODS[method]], where="post", label=method, color=color,
                        ls=":" if method == "Band CCF anchor" else "-", lw=1.0, alpha=.9)
        ax.set_title(f"{frequency} Hz", loc="left", fontsize=11, fontweight="bold")
        ax.set_ylim(-28, 28)
        ax.set_xlim(0, t[-1])
        ax.set_ylabel("Lag (samples)")
        if not np.isfinite(data["mb_raw"]).any():
            ax.text(.98, .94, "No DTW path (negative anchor)", transform=ax.transAxes,
                    ha="right", va="top", fontsize=9)
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, 1.35), ncols=5, frameon=False, fontsize=8)
    axes[-1].set_xlabel("Target time (s)")
    fig.suptitle(f"Fixed-delay trajectories · {dataset}", fontweight="bold")
    save_figure(fig, output, "fixed_delay_trajectories")


def variable_plot(output):
    example = (CONTROLLED / "plot_example.txt").read_text().split()[0]
    fig, axes = plt.subplots(3, 2, figsize=(11, 6.5), sharey=True, layout="constrained")
    for column, (condition, field, heading) in enumerate([
        ("frozen", "selected", "Frozen variable · hybrid output"),
        ("gradual", "nominal_all", "Gradual · raw DTW diagnostic (±25)"),
    ]):
        with np.load(CONTROLLED / "trajectories" / f"{example}__{condition}.npz") as data:
            for index, frequency in enumerate(BANDS):
                ax = axes[index, column]
                t = data["t"]
                held = t[data["held"][index]]
                left, right = max(0, held[0] - 25), min(t[-1], held[-1] + 25)
                visible = (t >= left) & (t <= right)
                ax.axvspan(0, held[-1]-held[0]+1, color="#dadee5", alpha=.6, lw=0)
                trajectories = [
                    (data["truth"][index], "True delay", "#1f2226", 2.0),
                    (data[f"band_{frequency}hz__{field}"], "MB-VLGC", "#147e78", 1.3),
                    (data[f"bb__{field}"], "Broadband VLGC", "#a34b64", 1.1),
                ]
                eligible = data["eligible"][index]
                for values, label, color, width in trajectories:
                    keep = valid_source(values, eligible)
                    ax.step(t[visible] - held[0], np.where(keep, values, np.nan)[visible],
                            where="post", label=label, color=color, lw=width)
                ax.set_title(f"{heading}\n{frequency} Hz" if index == 0 else f"{frequency} Hz",
                             loc="left", fontsize=10, fontweight="bold")
                ax.set_xlim(left - held[0], right - held[0])
                if column == 0:
                    ax.set_ylabel("Lag (samples)")
    for ax in axes[-1]:
        ax.set_xlabel("Samples from hold onset")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    fig.supxlabel(f"{example} · shading indicates the generator's holding interval", fontsize=9)
    save_figure(fig, output, "variable_delay_holds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    figure_dir = output / "plots"
    figure_dir.mkdir(exist_ok=True)
    rows, paired, ordering, examples = fixed_realizations()
    assert len(rows) == 30 * len(BANDS) * len(METHODS)
    assert len(ordering) == 30 * 4 * len(METHODS)
    assert rows.loc[rows.method.eq("MB hybrid"), "n_valid"].gt(0).all()
    scored = rows.loc[rows.n_valid.gt(0)]
    for estimate in ("mean", "median"):
        np.testing.assert_allclose(scored[f"{estimate}_abs_error"], scored[f"{estimate}_bias"].abs())
    assert (scored.pointwise_mae + 1e-12 >= scored.mean_abs_error).all()
    summary = fixed_summary(rows)
    comparison = paired_summary(paired)
    order = order_summary(ordering)
    legacy = legacy_summary()
    variable = variable_summary()
    outputs = {
        "fixed_per_realization": rows, "fixed_summary": summary,
        "comparison_per_realization": paired, "comparison_summary": comparison,
        "ordering_per_realization": ordering, "ordering_summary": order,
        "legacy_recomputed": legacy, "variable_delay_source_metrics": variable,
    }
    for name, frame in outputs.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    publication_tables(summary, variable, output)
    plots(rows, examples, figure_dir)
    variable_plot(figure_dir)


if __name__ == "__main__":
    main()
