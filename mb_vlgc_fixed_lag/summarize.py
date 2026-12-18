"""Summarize fixed-lag accuracy, paired effects, mechanism diagnostics, and legacy reporting."""
import argparse
from itertools import combinations, permutations, product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run import BASELINE, CONFIGS, FREQS, FROZEN, FS, HERE, METHODS, SOURCE

SEED, N_BOOT = 20261214, 10000
ERRORS = ("representative_mae", "pointwise_mae")
METRICS = ("lag_mean", "lag_median", "sd", "iqr", "mean_bias", "median_bias", *ERRORS,
           "native_coverage", "representative_pct_truth", "representative_pct_period",
           "pointwise_pct_truth", "pointwise_pct_period")
FACTORS = ("wider_bands", "longer_horizon", "signed_search")
SETTINGS = dict(zip(product((0, 1), repeat=3), CONFIGS, strict=True))


def estimate(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 2:
        return (values[0] if n else np.nan, np.nan, np.nan)
    sample = np.random.default_rng(SEED).integers(n, size=(N_BOOT, n))
    low, high = np.quantile(values[sample].mean(axis=1), [.025, .975])
    return values.mean(), low, high


def interval(numerator, denominator):
    if not denominator:
        return np.nan, np.nan, np.nan
    p = numerator/denominator
    z = 1.959963984540054
    scale = 1+z*z/denominator
    center = (p+z*z/(2*denominator))/scale
    margin = z*np.sqrt(p*(1-p)/denominator+z*z/(4*denominator**2))/scale
    return p, max(0, center-margin), min(1, center+margin)


def with_ci(prefix, estimates):
    return dict(zip((prefix, f"{prefix}_lo", f"{prefix}_hi"), estimates, strict=True))


def metrics(values, truth, period):
    if not len(values):
        return {k: np.nan for k in METRICS if k != "native_coverage"}
    mean, med = values.mean(), np.median(values)
    absolute = abs(med-truth)
    mae = np.mean(abs(values-truth))
    q1, q3 = np.quantile(values, [.25, .75])
    return dict(lag_mean=mean, lag_median=med, sd=values.std(), iqr=q3-q1, mean_bias=mean-truth,
                median_bias=med-truth, representative_mae=absolute, pointwise_mae=mae,
                representative_pct_truth=100*absolute/truth, representative_pct_period=100*absolute/period,
                pointwise_pct_truth=100*mae/truth, pointwise_pct_period=100*mae/period)


def dataset_metrics(diags, output):
    scored = []
    for filename, runs in diags.groupby("filename"):
        with np.load(output / "trajectories" / f"{Path(filename).stem}.npz") as arrays:
            for r in runs.itertuples():
                key = f"{r.configuration}__{r.frequency_hz}__"
                eligible = arrays[key+"eligible"]
                common = arrays[key+"common"]
                for method in METHODS:
                    series = arrays[key+method]
                    native = arrays[key+method+"_valid"] & eligible
                    for scope, denominator, mask in [
                        ("native", eligible, native), ("common", common, native & common)
                    ]:
                        targets = arrays[key+"target_index"][mask]
                        assert scope != "common" or len(targets) in (0, common.sum())
                        scored.append(dict(filename=filename, configuration=r.configuration,
                                           frequency_hz=r.frequency_hz, method=method, truth=r.truth,
                                           support=scope, significant=r.significant, n_valid=len(targets),
                                           n_eligible=denominator.sum(), native_coverage=native.sum()/eligible.sum(),
                                           first_target=targets[0] if len(targets) else np.nan,
                                           last_target=targets[-1] if len(targets) else np.nan,
                                           **metrics(series[mask], r.truth, r.period_samples)))
    df = pd.DataFrame(scored)
    assert len(df) == 4320
    return df


def summary(rows):
    records = []
    for key, group in rows.groupby(["configuration", "frequency_hz", "method", "support"], sort=False):
        for subset, cases in [("all", group), ("significant", group[group.significant])]:
            n = len(cases)
            observed = int(cases.n_valid.gt(0).sum())
            result = dict(zip(("configuration", "frequency_hz", "method", "support"), key),
                          subset=subset, n=n, n_scored=observed, n_missing=n-observed)
            for k in METRICS:
                result.update(with_ci(k, estimate(cases[k])))
            for tolerance in (1, 2):
                hits = int(cases.representative_mae.le(tolerance).sum())
                result[f"hits_{tolerance}"] = hits
                result.update(with_ci(f"hit_rate_{tolerance}", interval(hits, n)))
                result.update(with_ci(f"hit_rate_{tolerance}_available", interval(hits, observed)))
            records.append(result)
    return pd.DataFrame(records)


def ordering(rows):
    records = []
    common = rows.query("support == 'common'")
    for (cfg, method, name), group in common.groupby(["configuration", "method", "filename"]):
        bands = group.set_index("frequency_hz")
        for members in [(10, 40, 80), *combinations(FREQS, 2)]:
            selected = bands.loc[list(members)]
            lags = selected.lag_median.to_numpy()
            available = np.isfinite(lags).all()
            correct = bool((np.diff(lags)<0).all()) if available else False
            records.append(dict(configuration=cfg, method=method, filename=name,
                                comparison=">".join(map(str, members)), available=available,
                                significant=selected.significant.all(), correct=correct,
                                tied=available and (len(np.unique(lags)) < len(lags))))
    per_realization = pd.DataFrame(records)
    results = []
    for key, group in per_realization.groupby(["configuration", "method", "comparison"]):
        for subset, cases in [("all", group), ("significant", group[group.significant])]:
            n, scored, hits = len(cases), cases.available.sum(), cases.correct.sum()
            results.append(dict(zip(("configuration", "method", "comparison"), key),
                                subset=subset, n=n, n_scored=scored, n_correct=hits, n_tied=cases.tied.sum(),
                                **with_ci("order_rate", interval(hits, n)),
                                **with_ci("order_rate_available", interval(hits, scored))))
    return per_realization, pd.DataFrame(results)


def contrast(record, values):
    return dict(record, n=values.count(), **with_ci("difference", estimate(values)))


def paired_ordering(per_realization):
    results = []
    for (method, comparison), group in per_realization.groupby(["method", "comparison"]):
        complete_cohort = group.pivot(index="filename", columns="configuration", values="correct").astype(int)
        availability = group.pivot(index="filename", columns="configuration", values="available")
        for cfg in CONFIGS:
            if cfg == FROZEN:
                continue
            difference = 100*(complete_cohort[cfg]-complete_cohort[FROZEN])
            jointly_available = availability[cfg] & availability[FROZEN]
            for subset, values in [("all", difference), ("both_available", difference[jointly_available])]:
                results.append(contrast(dict(configuration=cfg, reference=FROZEN, method=method,
                                             comparison=comparison, subset=subset,
                                             units="percentage_points"), values))
    return pd.DataFrame(results)


def factorial(rows):
    common = rows.query("support == 'common' and method == 'hybrid'")
    result, paired = [], []
    for f, group in common.groupby("frequency_hz"):
        for metric in ERRORS:
            values = group.pivot(index="filename", columns="configuration", values=metric)
            assert not values.isna().any().any()
            x = {k: values[v] for k, v in SETTINGS.items()}
            header = dict(frequency_hz=f, metric=metric)
            total = x[(1, 1, 1)]-x[(0, 0, 0)]
            result.append(contrast(dict(header, contrast_type="total", effect="frozen_minus_June_settings"), total))
            for size in (1, 2, 3):
                for dimensions in combinations(range(3), size):
                    signs = {k: np.prod([2*k[i]-1 for i in dimensions]) for k in x}
                    interaction = sum(signs[k]*x[k] for k in x)/2**(3-size)
                    name = " × ".join(FACTORS[i] for i in dimensions)
                    result.append(contrast(dict(header, contrast_type="factorial", effect=name), interaction))
            contributions = [0, 0, 0]
            for order in permutations(range(3)):
                state = [0, 0, 0]
                for i in order:
                    before = x[tuple(state)]
                    state[i] = 1
                    contributions[i] = contributions[i] + (x[tuple(state)]-before)/6
            np.testing.assert_allclose(sum(contributions), total, atol=1e-12)
            for i, name in enumerate(FACTORS):
                result.append(contrast(dict(header, contrast_type="attributed_change", effect=name),
                                       contributions[i]))
                for fixed in SETTINGS:
                    if fixed[i] == 0:
                        changed = list(fixed)
                        changed[i] = 1
                        high, low = SETTINGS[tuple(changed)], SETTINGS[fixed]
                        result.append(contrast(dict(header, contrast_type="simple", effect=name,
                                                    high=high, low=low), values[high]-values[low]))
            for cfg in CONFIGS:
                if cfg != FROZEN:
                    pair = values[cfg]-values[FROZEN]
                    result.append(contrast(dict(header, contrast_type="versus_frozen", effect=cfg,
                                                high=cfg, low=FROZEN), pair))
                    paired.extend(dict(header, configuration=cfg, filename=filename, difference=delta)
                                  for filename, delta in pair.items())
    return pd.DataFrame(result), pd.DataFrame(paired)


def method_effects(rows):
    result = []
    for (cfg, f), group in rows.query("support == 'common'").groupby(["configuration", "frequency_hz"]):
        for scope, cases in [("all", group), ("significant", group[group.significant])]:
            for metric in ERRORS:
                values = cases.pivot(index="filename", columns="method", values=metric)
                for left, right in combinations(METHODS, 2):
                    diffs = values.get(left, pd.Series(index=values.index, dtype=float)) - values.get(
                        right, pd.Series(index=values.index, dtype=float))
                    result.append(contrast(dict(configuration=cfg, frequency_hz=f, subset=scope,
                                                metric=metric, left=left, right=right), diffs))
    return pd.DataFrame(result)


def branch_diagnostics(diag, rows):
    common = rows.query("method == 'hybrid' and support == 'common'")
    fitted = diag.merge(common[["filename", "configuration", "frequency_hz", *ERRORS]], validate="one_to_one")
    paired = []
    detail = []
    for (cfg, f), a in fitted[fitted.configuration.str.endswith("_signed")].groupby(
        ["configuration", "frequency_hz"]
    ):
        other = cfg.removesuffix("_signed")+"_nonnegative"
        pair = a.merge(fitted.query("configuration == @other"), on=["filename", "frequency_hz"],
                       suffixes=("_signed", "_nonnegative"), validate="one_to_one")
        pair["branch"] = np.where(pair.ccf_anchor_signed < 0, "negative_bypass", "same_nonnegative_anchor")
        keep = pair.branch.eq("same_nonnegative_anchor")
        np.testing.assert_array_equal(pair.ccf_anchor_signed[keep], pair.ccf_anchor_nonnegative[keep])
        for metric in ERRORS:
            pair[f"{metric}_signed_minus_nonnegative"] = pair[f"{metric}_signed"]-pair[f"{metric}_nonnegative"]
            for branch, sub in pair.groupby("branch"):
                values = sub[f"{metric}_signed_minus_nonnegative"]
                paired.append(dict(contrast(dict(configuration=cfg, frequency_hz=f, branch=branch,
                                                metric=metric), values),
                                   signed_mean=sub[f"{metric}_signed"].mean(),
                                   nonnegative_mean=sub[f"{metric}_nonnegative"].mean(),
                                   contribution_per_30=values.sum()/len(pair)))
        detail.append(pair[[c for c in pair if c in ("filename", "frequency_hz", "branch")
                            or c.startswith(("configuration", "ccf_anchor", *ERRORS))]])
    diagnostics = []
    for (cfg, f), group in fitted.groupby(["configuration", "frequency_hz"]):
        for branch, sub in [("all", group), ("negative_bypass", group[group.ccf_anchor.lt(0)]),
                            ("dtw_executed", group[group.dtw_executed])]:
            nonzero = sub.nearest_nonzero_half_cycles.ne(0)
            alias = nonzero & sub.half_cycle_residual.le(0.75)
            diagnostics.append(dict(configuration=cfg, frequency_hz=f, branch=branch,
                                    n=len(sub), n_negative=sub.ccf_anchor.lt(0).sum(),
                                    n_truth_outside_window=(sub.dtw_executed & sub.truth_in_dtw_window.eq(False)).sum(),
                                    n_anchor_at_truth=sub.anchor_error.eq(0).sum(),
                                    n_near_half_or_full_cycle=alias.sum(),
                                    n_near_full_cycle=(alias & sub.nearest_nonzero_half_cycles.mod(2).eq(0)).sum(),
                                    mean_ccf_abs_advantage=sub.ccf_abs_advantage_over_truth.mean()))
    return pd.DataFrame(paired), pd.concat(detail, ignore_index=True), pd.DataFrame(diagnostics)


def historical(rows, diagnostics):
    flags = diagnostics[["filename", "configuration", "frequency_hz", "legacy_integer",
                         "alignment_mean_delay", "significant", "fit_order"]].copy()
    hybrid = rows.query("support == 'native' and method == 'hybrid'")
    cols = ["filename", "configuration", "frequency_hz", "lag_mean", "lag_median"]
    flags = flags.merge(hybrid[cols], validate="one_to_one")
    checks, result = [], []
    archived_json = pd.read_json(SOURCE / "lag_detection_detailed_results.json", typ="series")["statistics"]
    for label in ("june03", "june04"):
        a = pd.read_csv(SOURCE / f"{label}_saved.csv")
        for f, old in a.groupby("frequency_hz", sort=False):
            if label == "june04":
                stat = archived_json[old.band.iloc[0]]
                np.testing.assert_array_equal(old.lag_integer, stat["all_detected_lags"])
                expected_error = np.where(old.significant & old.lag_integer.gt(0),
                                          abs(old.lag_integer-FREQS[f]), np.inf)
                np.testing.assert_array_equal(expected_error, stat["all_errors"])
            old = old.assign(configuration=label).rename(columns={"lag_integer": "legacy_integer"})
            if label == "june04":
                new = flags.query("configuration == @BASELINE and frequency_hz == @f")
                comparison = old.merge(new, on=["filename", "frequency_hz"], suffixes=("_old", "_current"),
                                       validate="one_to_one")
                comparison["same_integer"] = comparison.legacy_integer_old.eq(comparison.legacy_integer_current)
                comparison["same_significance"] = comparison.significant_old.eq(comparison.significant_current)
                checks.append(comparison)
            flags = pd.concat([flags, old], ignore_index=True)
    for (cfg, f), group in flags.groupby(["configuration", "frequency_hz"]):
        for estimator in ("lag_median", "lag_mean", "alignment_mean_delay", "legacy_integer"):
            available = group[group[estimator].notna()]
            if available.empty:
                continue
            for subset, selected in [
                ("all", available), ("significant", available[available.significant]),
                ("positive", available[available[estimator].gt(0)]),
                ("significant_positive", available[available.significant & available[estimator].gt(0)])
            ]:
                vals = selected[estimator]
                ae = abs(vals-FREQS[f])
                result.append(dict(configuration=cfg, frequency_hz=f, estimator=estimator,
                                   subset=subset, n=len(vals), estimate_mean=vals.mean(),
                                   estimate_sd=vals.std(ddof=0), error_sd=ae.std(ddof=0),
                                   **with_ci("mae", estimate(ae))))
    return pd.DataFrame(result), pd.concat(checks, ignore_index=True)


def comparison(summary_rows, order_rows, diag):
    summary = summary_rows.query("method == 'hybrid' and subset == 'all'")
    order = order_rows.query("method == 'hybrid' and subset == 'all' and comparison == '10>40>80'")
    result = []
    for cfg in CONFIGS:
        record = dict(configuration=cfg, strict_order=int(order.query("configuration == @cfg").n_correct.iloc[0]))
        for f in FREQS:
            a = summary.query("configuration == @cfg and frequency_hz == @f").set_index("support")
            d = diag.query("configuration == @cfg and frequency_hz == @f")
            for support in ("common", "native"):
                for metric in ERRORS:
                    record.update({f"{f}hz_{support}_{k}": a.loc[support, k]
                                   for k in (metric, f"{metric}_lo", f"{metric}_hi")})
            record[f"{f}hz_native_coverage"] = a.loc["native", "native_coverage"]
            record[f"{f}hz_native_hits_1"] = a.loc["native", "hits_1"]
            record[f"{f}hz_native_hits_2"] = a.loc["native", "hits_2"]
            record[f"{f}hz_negative_anchors"] = d.ccf_anchor.lt(0).sum()
        result.append(record)
    return pd.DataFrame(result)


def figures(output, scored, diagnostics):
    folder = output / "plots"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "axes.grid": True, "grid.alpha": .22, "svg.hashsalt": "mb-vlgc-fixed-lag"})
    labels = [cfg.replace("_", " · ") for cfg in CONFIGS]
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.2), layout="constrained", sharey=True)
    for (f, truth), ax in zip(FREQS.items(), axes):
        ax.axvspan(truth-2, truth+2, color="#1a756e", alpha=.12)
        ax.axvline(truth, color="#1a756e", linestyle="--", linewidth=1.4)
        for i, cfg in enumerate(CONFIGS):
            q = scored.query("configuration == @cfg and frequency_hz == @f and support == 'common' and method == 'hybrid'")
            q = q.sort_values("filename")
            for flag in (True, False):
                keep = q.significant.eq(flag)
                ax.scatter(q.lag_median[keep], (i+np.linspace(-.22, .22, len(q)))[keep],
                           s=15, facecolors="#28476e" if flag else "none", edgecolors="#28476e", linewidths=.65)
        ax.set(title=f"{f} Hz · true lag {truth}", xlabel="Realization median lag (samples)", xlim=(-27, 27))
        ax.set_yticks(range(8), labels=labels)
    axes[0].invert_yaxis()
    fig.suptitle("Hybrid lag estimates across the eight configurations", fontweight="bold")
    fig.supxlabel("Shading marks ±2 samples around truth. Filled markers indicate significant band detections.", fontsize=9)
    save(fig, folder / "hybrid_estimates")

    # Choose by record length, with filename as a deterministic tie-break.
    records = diagnostics[["filename", "n"]].drop_duplicates().sort_values(["n", "filename"])
    sample = records.iloc[(len(records)-1)//2].filename
    fig, axes = plt.subplots(3, 3, figsize=(13, 7.2), layout="constrained", sharex=True, sharey=True)
    cols = [(FROZEN, "Frozen reference"), ("wide_25_nonnegative", "Frozen bands, nonnegative search"),
            (BASELINE, "June alignment settings")]
    colors = {"hybrid": "#183e65", "ccf": "#c1633c", "raw_dtw": "#298073"}
    with np.load(output / "trajectories" / f"{Path(sample).stem}.npz") as bundle:
        for j, (cfg, heading) in enumerate(cols):
            for i, f in enumerate(FREQS):
                ax = axes[i, j]
                k = f"{cfg}__{f}__"
                t = bundle[k+"target_index"]/FS
                eligible = bundle[k+"eligible"]
                ax.plot(t[eligible], bundle[k+"truth"][eligible], "--", color="#222222", lw=1.2, label="Truth")
                for m in ("raw_dtw", "hybrid", "ccf"):
                    ok = eligible & bundle[k+m+"_valid"]
                    if ok.any():
                        ax.step(t, np.where(ok, bundle[k+m], np.nan), where="post", color=colors[m],
                                ls=":" if m == "ccf" else "-", lw=.9, label={"raw_dtw":"Raw DTW",
                                "hybrid":"Hybrid", "ccf":"CCF"}[m])
                    elif m == "raw_dtw":
                        ax.text(.97, .08, "DTW bypassed", transform=ax.transAxes, ha="right", fontsize=8)
                if i == 0:
                    ax.set_title(heading)
                if j == 0:
                    ax.set_ylabel(f"{f} Hz lag (samples)")
                if i == 2:
                    ax.set_xlabel("Target time (s)")
                ax.set_ylim(-27, 27)
    axes[0, 2].legend(loc="lower right", ncols=2, frameon=False, fontsize=8)
    fig.suptitle(f"Fixed-delay trajectories · {Path(sample).stem}", fontweight="bold")
    save(fig, folder / "lag_trajectories")


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=180)
    fig.savefig(path.with_suffix(".svg"), metadata={"Date": None})
    plt.close(fig)


def main(output):
    diagnostics = pd.read_csv(output / "diagnostics.csv")
    rows = dataset_metrics(diagnostics, output)
    summed = summary(rows)
    ordering_rows, order = ordering(rows)
    fac, paired = factorial(rows)
    branches, branch_rows, anchors = branch_diagnostics(diagnostics, rows)
    history, history_june = historical(rows, diagnostics)
    outputs = dict(per_realization=rows, summary=summed, ordering_per_realization=ordering_rows,
                   ordering=order, ordering_paired_vs_frozen=paired_ordering(ordering_rows),
                   factorial_contrasts=fac, paired_vs_frozen=paired,
                   paired_methods=method_effects(rows), branch_contrasts=branches, branch_pairs=branch_rows,
                   anchor_diagnostics=anchors, reporting_audit=history, june04_parity=history_june,
                   eight_configurations=comparison(summed, order, diagnostics))
    for name, df in outputs.items():
        df.to_csv(output / f"{name}.csv", index=False)
    figures(output, rows, diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    main(parser.parse_args().output)
