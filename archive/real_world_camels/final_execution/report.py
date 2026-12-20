"""Validate, summarize, and plot the frozen CAMELS outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr

from runner import CONFIG, HERE, DIRECTIONS


def load(path):
    return pd.read_csv(path, dtype={"gauge_id": str, "huc_02": str})


def require_keys(table, keys, expected):
    actual = list(table[keys].itertuples(index=False, name=None))
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(f"Missing, duplicate or unexpected rows in {keys}")


def ordering(table, value, valid_column, valid_value, cohorts):
    forward = table.loc[table.direction.eq("P_to_Q")].copy()
    forward[value] = forward[value].where(forward[valid_column].eq(valid_value))
    rows = []
    for setting in ("primary", "shared"):
        current = forward[forward.setting.eq(setting)].pivot(index="gauge_id", columns="band", values=value)
        current = current.reindex(cohorts.gauge_id)[["high", "low"]].rename(
            columns={"high": "high_days", "low": "low_days"})
        current["difference_days"] = current.low_days - current.high_days
        current["complete"] = current.difference_days.notna()
        current["ordered"] = current.difference_days.ge(1)
        current["negative_member"] = current[["high_days", "low_days"]].lt(0).any(axis=1) & current.complete
        rows.append(current.reset_index().assign(setting=setting))
    return pd.concat(rows, ignore_index=True)


def reverse_bounds(positive, failed, total, target):
    lower, upper = positive / total, (positive + failed) / total
    outcome = "met" if upper <= target else "missed" if lower > target else "inconclusive"
    return dict(failure_lower=lower, failure_upper=upper, outcome=outcome,
                threshold_met=None if outcome == "inconclusive" else outcome == "met",
                threshold_sensitive_to_failures=outcome == "inconclusive")


def benchmark_summary(root, fits, decisions):
    groups = ["gauge_id", "direction", "setting"]
    rows = []
    alpha = CONFIG["estimator"]["legacy_alpha_diagnostic"]
    target = CONFIG["predictions"]["P2_reverse_max"]
    for key, group in fits.groupby(groups):
        identity = dict(zip(groups, key))
        bands = group.set_index("band").reindex(["high", "low"])
        p_values = bands.p_val.where(bands.fit_status.eq("ok")).to_numpy(dtype=float)
        count = int((np.isfinite(p_values) & (p_values >= 0) & (p_values <= 1)).sum())
        statistic = combined = detected = None
        if count == 2:
            with np.errstate(divide="ignore"):
                statistic = float(-2 * np.log(p_values).sum())
            combined = 1 - chi2.cdf(statistic, df=4)
            detected = bool(combined <= alpha)
        rows.append(identity | dict(method="MB_VLGC", high_p_value=p_values[0],
                    low_p_value=p_values[1], fisher_statistic=statistic, fisher_p_value=combined,
                    valid_band_count=count, benchmark_detected=detected))
        for row in group.loc[group.band.eq("broadband")].itertuples():
            rows.append(identity | dict(method="broadband_VLGC", bic_ratio=row.BIC_diff_ratio,
                        benchmark_detected=(bool(row.XgCsY) if row.fit_status == "ok"
                                            and np.isfinite(row.BIC_diff_ratio) else None)))
    flags = decisions.rename(columns={"detected": "primary_detected", "fit_status": "primary_fit_status"})
    data = pd.DataFrame(rows).merge(
        flags[groups + ["method", "primary_detected", "primary_fit_status"]],
        on=groups + ["method"], validate="one_to_one")
    data["benchmark_fit_status"] = np.where(data.benchmark_detected.notna(), "ok", "failed")
    complete = data.benchmark_detected.notna() & data.primary_fit_status.eq("ok")
    data["agreement_when_both_available"] = data.benchmark_detected.eq(data.primary_detected).where(complete)
    data.to_csv(root / "benchmark_decisions.csv", index=False)
    summary_rows = []
    for (setting, direction, method), group in data.groupby(["setting", "direction", "method"]):
        n = len(group)
        positives = int(group.benchmark_detected.eq(True).sum())
        failures = int(group.benchmark_detected.isna().sum())
        usable = group.agreement_when_both_available.notna()
        bounds = reverse_bounds(positives, failures, n, target)
        outcome = bounds["outcome"] if direction == "Q_to_P" and method == "MB_VLGC" else None
        summary_rows.append(dict(setting=setting, direction=direction, method=method, selected=n,
                                 positive=positives, negative_successful=n-positives-failures, failures=failures,
                                 rate_all=positives/n, failure_lower=bounds["failure_lower"],
                                 failure_upper=bounds["failure_upper"], P2_outcome=outcome,
                                 primary_and_benchmark_available=int(usable.sum()),
                                 agree=int(group.agreement_when_both_available.eq(True).sum()),
                                 disagree=int(group.agreement_when_both_available.eq(False).sum())))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(root / "benchmark_detection_summary.csv", index=False)
    pairs = data.query("setting == 'primary' and direction == 'P_to_Q'").pivot(
        index="gauge_id", columns="method", values="benchmark_detected")
    pairs.to_csv(root / "benchmark_paired_forward_detection.csv")
    n = len(pairs)
    mb = pairs.MB_VLGC.eq(True)
    bb = pairs.broadband_VLGC.eq(True)
    advantage = (int(mb.sum()) - int(bb.sum())) / n
    p1_target = CONFIG["predictions"]["P1_forward_min"]
    p5a_target = CONFIG["predictions"]["P5a_advantage_min"]
    comparison = dict(selected=n, paired_complete=int(pairs.notna().all(axis=1).sum()),
                      mb_positive=int(mb.sum()), broadband_positive=int(bb.sum()),
                      only_mb=int((mb & pairs.broadband_VLGC.eq(False)).sum()),
                      only_broadband=int((bb & pairs.MB_VLGC.eq(False)).sum()),
                      P1_rate=float(mb.sum()/n), P1_target=p1_target, P1_met=bool(mb.sum()/n >= p1_target),
                      P5a_advantage=advantage, P5a_target=p5a_target, P5a_met=advantage >= p5a_target)
    pd.DataFrame([comparison]).to_csv(root / "benchmark_forward_comparison.csv", index=False)
    return summary, comparison


def summarize(root):
    fits, decisions, refs = (load(root / f"{name}.csv") for name in ("fits", "decisions", "references"))
    gg = load(root / "gg/gg_bands.csv")
    cohort = load(HERE / "cohort.csv")
    gauges = set(cohort.gauge_id)
    assert len(gauges) == 30
    expected = {(g, d, s, b) for g in gauges for d in DIRECTIONS for s in ("primary", "shared")
                for b in ("high", "low", "broadband") if b != "broadband" or s == "primary"}
    keys = ["gauge_id", "direction", "setting", "band"]
    require_keys(fits, keys, expected)
    require_keys(refs, keys, {r for r in expected if r[-1] != "broadband"})
    require_keys(decisions, ["gauge_id", "direction", "setting", "method"], {
        (g, d, s, m) for g in gauges for d in DIRECTIONS for s in ("primary", "shared")
        for m in ("MB_VLGC", "broadband_VLGC") if m != "broadband_VLGC" or s == "primary"})
    require_keys(gg, ["gauge_id", "direction", "band"], {
        (g, d, b) for g in gauges for d in DIRECTIONS for b in ("high", "low", "broadband")})
    benchmark = benchmark_summary(root, fits, decisions)
    assert set(p.stem for p in (root / "trajectories").glob("*.npz")) == gauges
    for g, group in fits.groupby("gauge_id"):
        with np.load(root / "trajectories" / f"{g}.npz", allow_pickle=False) as trace:
            assert np.count_nonzero(trace["timing_mask"]) == CONFIG["support"]["timing_days"]
            for fit_row in group.itertuples():
                if fit_row.fit_status != "ok":
                    continue
                key = f"{fit_row.direction}__{fit_row.setting}__{fit_row.band}__"
                assert len(trace[key + "hybrid"]) == CONFIG["support"]["fit_days"]
                assert trace[key + "effective_x_offsets"].shape == (CONFIG["support"]["regression_rows"], 3)
                np.testing.assert_allclose(trace[key + "hybrid"][trace["timing_mask"]].mean(),
                                           fit_row.characteristic_days, atol=1e-12)
    alignment = ordering(fits, "characteristic_days", "fit_status", "ok", cohort)
    ccf_order = ordering(refs, "ccf_delay", "status", "ok", cohort)
    alignment.to_csv(root / "hybrid_ordering.csv", index=False)
    ccf_order.to_csv(root / "ccf_ordering.csv", index=False)
    gains = alignment.merge(ccf_order, on=["gauge_id", "setting"], suffixes=("_hybrid", "_ccf"),
                           validate="one_to_one")
    gains["difference_of_contrasts_days"] = gains.difference_days_hybrid - gains.difference_days_ccf
    gains.to_csv(root / "timing_comparisons.csv", index=False)
    detect_summary = decisions.groupby(["setting", "direction", "method"]).agg(
        selected=("gauge_id", "size"),
        positive=("detected", "sum"),
        failures=("fit_status", lambda x: x.ne("ok").sum())).reset_index()
    detect_summary["negative_successful"] = detect_summary.selected - detect_summary.positive - detect_summary.failures
    detect_summary["rate_all"] = detect_summary.positive / detect_summary.selected
    detect_summary["possible_rate_if_all_failed_were_positive"] = (
        detect_summary.positive + detect_summary.failures) / detect_summary.selected
    detect_summary.to_csv(root / "detection_summary.csv", index=False)

    available = fits.loc[fits.fit_status.eq("ok")]
    fit_summary = available.groupby(["setting", "direction", "band"]).agg(
        available=("gauge_id", "size"), mean_days=("characteristic_days", "mean"),
        median_days=("characteristic_days", "median"),
        q25_days=("characteristic_days", lambda x: x.quantile(.25)),
        q75_days=("characteristic_days", lambda x: x.quantile(.75)),
        median_trajectory_iqr_days=("iqr_days", "median"),
        negative_anchors=("negative_anchor_fallback", "sum"),
        polarity_flips=("polarity_flip", "sum"), anchor_caps=("anchor_boundary", "sum"),
        median_selected_cap_share=("selected_abs_horizon_share", "median"),
        median_dtw_radius_path_share=("dtw_abs_radius_path_cell_share", "median"),
        median_effective_x1_zero_share=("effective_x1_zero_share", "median"))
    full_groups = fits.groupby(["setting", "direction", "band"]).size().rename("selected")
    fit_summary = full_groups.to_frame().join(fit_summary).reset_index()
    fit_summary["available"] = fit_summary.available.fillna(0).astype(int)
    fit_summary["failed"] = fit_summary.selected - fit_summary.available
    fit_summary.to_csv(root / "timing_summary.csv", index=False)

    gg_summary = gg.groupby(["direction", "band"]).agg(
        selected=("gauge_id", "size"),
        spectra_available=("spectrum_status", lambda x: x.eq("ok").sum()),
        inference_available=("inference_status", lambda x: x.eq("ok").sum()),
        pointwise_positive=("native_pointwise_any", lambda x: x.eq(True).sum()),
        bonferroni_positive=("native_bonferroni_any", lambda x: x.eq(True).sum())).reset_index()
    gg_summary.to_csv(root / "gg_summary.csv", index=False)
    primary_forward = decisions[(decisions.direction == "P_to_Q") & (decisions.setting == "primary")]
    paired = primary_forward.pivot(index="gauge_id", columns="method", values="detected")
    paired_status = primary_forward.pivot(index="gauge_id", columns="method", values="fit_status")
    pairs = pd.DataFrame({
        "MB_detected": paired.MB_VLGC,
        "broadband_detected": paired.broadband_VLGC,
        "MB_status": paired_status.MB_VLGC,
        "broadband_status": paired_status.broadband_VLGC,
    })
    pairs.to_csv(root / "paired_forward_detection.csv")
    missing = int(pairs.MB_status.ne("ok").sum()), int(pairs.broadband_status.ne("ok").sum())
    forward = int(paired.MB_VLGC.sum())
    broadband = int(paired.broadband_VLGC.sum())
    reverse_mb = decisions.query("direction == 'Q_to_P' and setting == 'primary' and method == 'MB_VLGC'")
    reverse = int(reverse_mb.detected.sum())
    reverse_failed = int(reverse_mb.fit_status.ne("ok").sum())
    n = len(gauges)
    advantage = forward - broadband
    minimum_advantage = advantage - missing[1]
    maximum_advantage = advantage + missing[0]
    p = CONFIG["predictions"]
    rows = [
        dict(prediction="P1", numerator=forward, denominator=n, coverage=n-missing[0],
             estimate=forward/n, target=p["P1_forward_min"], threshold_met=forward/n >= p["P1_forward_min"],
             threshold_sensitive_to_failures=forward < 21 <= forward + missing[0]),
        dict(prediction="P2", numerator=reverse, denominator=n, coverage=n-reverse_failed,
             estimate=reverse/n, target=p["P2_reverse_max"], failed=reverse_failed,
             negative_successful=n-reverse-reverse_failed,
             **reverse_bounds(reverse, reverse_failed, n, p["P2_reverse_max"])),
    ]
    for setting, cohort_order in alignment.groupby("setting", sort=False):
        ordered, complete = int(cohort_order.ordered.sum()), int(cohort_order.complete.sum())
        rows.append(dict(prediction="P3" if setting == "primary" else "P3_shared",
                         numerator=ordered, denominator=n, coverage=complete, estimate=ordered/n,
                         target=p["P3_ordered_min"], threshold_met=ordered/n >= p["P3_ordered_min"],
                         threshold_sensitive_to_failures=ordered < 18 <= ordered+n-complete))
    bfi_data = alignment.query("setting == 'primary'")[["gauge_id", "low_days"]].merge(
        cohort[["gauge_id", "baseflow_index"]], on="gauge_id", validate="one_to_one").dropna()
    rho = (float(spearmanr(bfi_data.low_days, bfi_data.baseflow_index).statistic)
           if bfi_data.low_days.nunique() >= 2 and bfi_data.baseflow_index.nunique() >= 2 else np.nan)
    rows.extend([
        dict(prediction="P4", denominator=n, coverage=len(bfi_data), estimate=rho, target=p["P4_exploratory_rho_target"],
             threshold_met=bool(rho >= p["P4_exploratory_rho_target"]) if np.isfinite(rho) else None),
        dict(prediction="P5a", numerator=advantage, denominator=n,
             coverage=int(pairs[["MB_status", "broadband_status"]].eq("ok").all(axis=1).sum()),
             estimate=advantage/n, target=p["P5a_advantage_min"], threshold_met=advantage/n >= p["P5a_advantage_min"],
             threshold_sensitive_to_failures=minimum_advantage < 2 <= maximum_advantage),
    ])
    predictions = pd.DataFrame(rows).set_index("prediction")
    predictions.to_csv(root / "predictions.csv")
    refs.to_csv(root / "reference_summary.csv", index=False)
    return cohort, fits, refs, gg, predictions, detect_summary, gg_summary, alignment, gains, pairs, benchmark


def representative_figures(root, cohort, fits, refs, gg):
    plots = root / "figures"
    plots.mkdir(exist_ok=True)
    ccf = load(root / "ccf.csv")
    colors = {"high": "#2f6490", "low": "#a25032", "broadband": "#525e58"}
    for example in cohort[cohort.representative].itertuples():
        gauge = example.gauge_id
        fig, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
        fig.suptitle(f"{gauge} · {example.gauge_name} · BFI {example.baseflow_index:.3f}")
        with np.load(root / "trajectories" / f"{gauge}.npz", allow_pickle=False) as trace:
            mask = trace["timing_mask"]
            for i, direction in enumerate(DIRECTIONS):
                for band in colors:
                    sel = fits[(fits.gauge_id == gauge) & (fits.direction == direction) &
                               (fits.band == band) & (fits.setting == "primary")].iloc[0]
                    key = f"{direction}__primary__{band}__hybrid"
                    if key in trace:
                        axes[0, i].plot(trace["fit_dates"][mask], trace[key][mask],
                                        color=colors[band], lw=.6, alpha=.7,
                                        label=f"{band} mean {sel.characteristic_days:.2f} d")
                        axes[0, i].axhline(sel.characteristic_days, color=colors[band], lw=1)
                    else:
                        axes[0, i].plot([], [], color=colors[band], label=f"{band} fit failed")
                    curve = ccf.query("gauge_id == @gauge and direction == @direction and band == @band")
                    for setting, style in (("primary", "-"), ("shared", "--")):
                        points = curve[curve.setting.eq(setting)]
                        if len(points):
                            axes[1, i].plot(points.lag_days, points.r, style, color=colors[band],
                                            label=f"{band}, {setting}", alpha=.85)
                        peak = refs.query("gauge_id == @gauge and direction == @direction and band == @band and setting == @setting")
                        if len(peak) and peak.iloc[0].status == "ok":
                            axes[1, i].scatter(peak.ccf_delay, peak.ccf_r, color=colors[band],
                                               marker="o" if setting == "primary" else "x", s=20)
                path = root / "gg" / f"{gauge}_{direction}_spectrum.csv"
                summary = gg.query("gauge_id == @gauge and direction == @direction and band == 'broadband'").iloc[0]
                if path.exists():
                    spectrum = load(path)
                    axes[2, i].plot(spectrum.cycles_per_day, spectrum.gg, color="#253445", label="GG")
                    if summary.inference_status == "ok":
                        axes[2, i].axhline(summary.bonferroni_cutoff, color="#4a4a4a",
                                           ls="--", label="Native Bonferroni cutoff")
                    for band in ("high", "low"):
                        edges = CONFIG["representations"][band]["cycles_per_day"]
                        axes[2, i].axvspan(*edges, color=colors[band], alpha=.15)
                    axes[2, i].set_xscale("log")
                else:
                    axes[2, i].text(.5, .5, "GG spectrum unavailable", transform=axes[2, i].transAxes, ha="center")
                axes[0, i].set_title(direction.replace("P_to_Q", "Precipitation → discharge").replace("Q_to_P", "Discharge → precipitation"))
                axes[0, i].set_ylabel("Selected hybrid alignment (days)")
                axes[1, i].set(xlabel="Signed lag (days)", ylabel="Common-support Pearson r")
                axes[2, i].set(xlabel="Frequency (cycles/day)", ylabel="GG spectral magnitude")
                for ax in axes[:, i]:
                    ax.grid(alpha=.15)
                    handles, labels = ax.get_legend_handles_labels()
                    if handles:
                        ax.legend(handles, labels, fontsize=8, loc="best")
        fig.savefig(plots / f"{gauge}.png", dpi=160)
        plt.close(fig)


def findings(root, data):
    cohort, fits, refs, gg, predictions, detection, gg_summary, alignment, gains, pairs, benchmark = data
    lines = [
        "# CAMELS-US case study findings",
        "",
        "The frozen sample contains 30 catchments, 10 in each BFI tertile, across 13 HUC2 regions. "
        "All rates below use the full cohort unless a different denominator is given. Native MB-VLGC and "
        "broadband decisions are nominal algorithmic outputs after adaptive alignment.",
        "",
        "## Detection",
        "",
    ]
    p1 = predictions.loc["P1"]
    outcome = "met" if p1.threshold_met else "missed"
    lines.append(f"- **P1 {outcome}.** Forward MB-VLGC detected {int(p1.numerator)}/30 ({p1.estimate:.1%}) "
                 f"with {int(p1.coverage)}/30 completed fits. The prespecified target was {p1.target:.0%}.")
    p2 = predictions.loc["P2"]
    lines.append(f"- **P2 {p2.outcome}.** Reverse MB-VLGC gave {int(p2.numerator)} positive and "
                 f"{int(p2.negative_successful)} negative decisions, with {int(p2.failed)} failures. "
                 f"The failure bounds were {p2.failure_lower:.1%}–{p2.failure_upper:.1%} "
                 f"across 30 catchments against the {p2.target:.0%} ceiling.")
    lines.append("- Reverse predictability is a diagnostic for retrospective analysis. Shared drivers, "
                 "persistence, filtering and target-adaptive alignment can contribute to it.")
    p5 = predictions.loc["P5a"]
    only_mb = int((pairs.MB_detected & ~pairs.broadband_detected).sum())
    only_bb = int((~pairs.MB_detected & pairs.broadband_detected).sum())
    outcome = "met" if p5.threshold_met else "missed"
    lines.append(f"- **P5a {outcome}.** MB-VLGC's forward detection advantage was {100*p5.estimate:+.1f} "
                 f"percentage points against the +5-point target. MB-VLGC alone gave {only_mb} positives "
                 f"and broadband alone gave {only_bb}, with {int(p5.coverage)}/30 paired completions.")
    bench_summary, bench_comparison = benchmark
    bench_p2 = bench_summary.query("setting == 'primary' and direction == 'Q_to_P' and method == 'MB_VLGC'").iloc[0]
    bench_p1_outcome = "met" if bench_comparison["P1_met"] else "missed"
    bench_p5_outcome = "met" if bench_comparison["P5a_met"] else "missed"
    lines.extend(["", "### Supplementary benchmark-consistent decisions", "",
        f"- **P1 {bench_p1_outcome}.** Fisher MB-VLGC gave {bench_comparison['mb_positive']}/30 forward positives. "
        f"The legacy BIC-ratio comparison gave {bench_comparison['broadband_positive']}/30 broadband positives.",
        f"- **P2 {bench_p2.P2_outcome}.** Fisher MB-VLGC reverse gave {bench_p2.positive} positives, "
        f"{bench_p2.negative_successful} successful negatives and {bench_p2.failures} failures. "
        f"The failure bounds were {bench_p2.failure_lower:.1%}–{bench_p2.failure_upper:.1%}.",
        f"- **P5a {bench_p5_outcome}.** The supplementary forward detection advantage was "
        f"{100*bench_comparison['P5a_advantage']:+.1f} percentage points, "
        f"with {bench_comparison['paired_complete']}/30 paired completions.",
        "", "### GG spectral evidence", ""])
    for row in gg_summary.itertuples():
        lines.append(f"- GG {row.direction}, {row.band}: {row.bonferroni_positive}/{row.inference_available} "
                     f"usable native Bonferroni-option positive and {row.pointwise_positive}/{row.inference_available} "
                     f"pointwise positive, with spectra for {row.spectra_available}/30.")
    lines.extend(["", "## Temporal characterization", ""])
    for setting, key in (("primary", "P3"), ("shared", "P3_shared")):
        row = predictions.loc[key]
        outcome = "met" if row.threshold_met else "missed"
        comparison = gains[gains.setting.eq(setting)]
        count = int(comparison.ordered_ccf.sum())
        ccf_complete = int(comparison.complete_ccf.sum())
        negatives = int((comparison.ordered_hybrid & comparison.negative_member_hybrid).sum())
        lines.append(f"- **{key.replace('_', ' ')} {outcome}.** The hybrid low-minus-high alignment was at least "
                     f"one day in {int(row.numerator)}/30 ({row.estimate:.1%}), with {int(row.coverage)}/30 "
                     f"complete pairs and {negatives} ordered pairs involving a negative alignment. "
                     f"CCF ordered {count}/30 with {ccf_complete}/30 complete pairs.")
    p4 = predictions.loc["P4"]
    rho = f"{p4.estimate:.3f}" if np.isfinite(p4.estimate) else "undefined"
    lines.append(f"- **P4 exploratory.** Spearman rho was {rho} against the original 0.20 target, "
                 f"using {int(p4.coverage)}/30 BFI and low-band alignment pairs.")
    for band, group in fits.query("setting == 'primary' and direction == 'P_to_Q' and fit_status == 'ok'").groupby("band"):
        lines.append(f"- {band.title()} median characteristic alignment was {group.characteristic_days.median():.2f} "
                     f"days, with median within-basin IQR {group.iqr_days.median():.2f} days. "
                     f"{int(group.anchor_boundary.sum())}/{len(group)} eligible anchors hit the search boundary "
                     f"and {int(group.negative_anchor_fallback.sum())}/{len(group)} used the negative-anchor fallback.")
    comparison = gains[gains.setting.eq("primary")]
    differences = comparison.difference_of_contrasts_days.dropna()
    changed = (int(differences.abs().ge(1).sum()), len(differences))
    ambiguous = int(refs.query("setting == 'primary' and direction == 'P_to_Q'").ccf_competing_count.gt(0).sum())
    ordered_under_both = int((comparison.ordered_hybrid & comparison.ordered_ccf).sum())
    lines.extend(["", "## P5b. Added temporal information", "",
        f"Primary ordering agreed positively between CCF and the hybrid in {ordered_under_both}/30 "
        f"basins. The two low-minus-high contrasts differed by at least one day in {changed[0]}/{changed[1]} "
        f"paired comparisons. Competing CCF peaks occurred in {ambiguous}/60 primary forward band curves.",
        "",
        "The hybrid trajectories and regression-offset arrays show the selected alignment's dispersion and "
        "the source dates used by the regression. The figures show the three prespecified gauges. "
        "Short-timescale rainfall–flow responses and slower storage dynamics provide a physical basis for "
        "examining the timescale contrast. Both the common-support CCF and the hybrid depend on the same daily "
        "inputs, and a statistical alignment can reflect shared subannual forcing or filter effects. "
        "[Carey et al. 2013](https://doi.org/10.1002/wrcr.20469) · "
        "[Zabaleta and Antigüedad 2013](https://doi.org/10.5194/hess-17-211-2013) · "
        "[Kirchner 2009](https://doi.org/10.1029/2008WR006912)",
        "",
    ])
    changed_status = predictions.index[predictions.threshold_sensitive_to_failures.eq(True)].tolist()
    if changed_status:
        lines.extend(["Threshold comparisons sensitive to failed fits: " + ", ".join(changed_status) + ".", ""])
    (root / "findings.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    data = summarize(args.results)
    representative_figures(args.results, *data[:4])
    findings(args.results, data)
    print(json.dumps({"figures": 3, "fit_rows": len(data[1]), "reference_rows": len(data[2]),
                      "gg_band_rows": len(data[3])}))


if __name__ == "__main__":
    main()
