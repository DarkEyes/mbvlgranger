"""Paired classification, timing, and historical lag summaries."""
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from common import OUT, PRIMARY, SRC

METRICS = ("accuracy", "sensitivity", "specificity", "precision", "binary_f1", "macro_f1", "false_positive_rate")
MODES = ("signed", "restricted")
N_BOOT = 20000
SEED = 20261214
PANELS = {"comprehensive": None, "multi_frequency_fixed": ("multifreq", "random"),
          "multi_frequency_variable": ("multifreq_variable", "random"),
          "multi_frequency_pooled": ("multifreq", "multifreq_variable", "random")}


def ratio(a, b, empty=np.nan):
    return np.divide(a, b, out=np.full(np.asarray(a).shape, empty, dtype=float), where=b != 0)


def classification(truth, pred):
    tp = np.sum(truth & pred, axis=-1)
    tn = np.sum(~truth & ~pred, axis=-1)
    fp = np.sum(~truth & pred, axis=-1)
    fn = np.sum(truth & ~pred, axis=-1)
    binary_f1 = ratio(2*tp, 2*tp+fp+fn, 0)
    negative_f1 = ratio(2*tn, 2*tn+fp+fn, 0)
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, accuracy=ratio(tp+tn, tp+tn+fp+fn),
                sensitivity=ratio(tp, tp+fn), specificity=ratio(tn, tn+fp),
                precision=ratio(tp, tp+fp, 0), binary_f1=binary_f1,
                macro_f1=(binary_f1+negative_f1)/2, false_positive_rate=ratio(fp, fp+tn))


def bootstrap_indices(frame, strata):
    random = np.random.default_rng(SEED)
    groups = frame.reset_index(drop=True).groupby(strata, sort=True).indices
    return np.concatenate([ids[random.integers(len(ids), size=(N_BOOT, len(ids)))]
                           for ids in groups.values()], axis=1)


def bounds(array):
    values = np.asarray(array)
    return np.quantile(values[np.isfinite(values)], [.025, .975]) if np.isfinite(values).any() else (np.nan, np.nan)


def exact(a, b):
    return binomtest(a, n=a+b, p=.5).pvalue if a+b else 1.


def paired_classifier(frame, tag):
    truth = frame.actual.to_numpy()
    old, new = (frame[f"predicted_{m}"].to_numpy() for m in MODES)
    successes = [classification(truth, estimates) for estimates in (old, new)]
    sampled = bootstrap_indices(frame, "regime")
    dist_old = classification(truth[sampled], old[sampled])
    dist_new = classification(truth[sampled], new[sampled])
    gains = int(((old != truth) & (new == truth)).sum())
    losses = int(((old == truth) & (new != truth)).sum())
    common = int((old == new).sum())
    changes = dict(scope=tag, n=len(frame), agree=common, signed_correct_restricted_wrong=losses,
                   signed_wrong_restricted_correct=gains, exact_mcnemar_p=exact(gains, losses),
                   negative_to_positive=int((~old & new).sum()), positive_to_negative=int((old & ~new).sum()),
                   new_false_positives=int((~truth & ~old & new).sum()),
                   removed_false_positives=int((~truth & old & ~new).sum()))
    report = [dict(scope=tag, mode=m, n=len(frame), **s) for m, s in zip(MODES, successes, strict=True)]
    intervals = []
    for metric in METRICS:
        low, high = bounds(dist_new[metric]-dist_old[metric])
        intervals.append(dict(scope=tag, metric=metric, signed=successes[0][metric],
                              restricted=successes[1][metric],
                              change=successes[1][metric]-successes[0][metric], ci_low=low, ci_high=high))
    return report, changes, intervals


def benchmark():
    pred = pd.read_csv(OUT/"predictions.csv")
    bands = pd.read_csv(OUT/"band_fits_and_timing.csv")
    assert pred.predicted_signed.notna().all() and pred.predicted_restricted.notna().all()
    main = pd.read_csv(SRC/"frozen_table_i.csv").query("method == @PRIMARY").set_index("panel")
    membership = pd.read_csv(SRC/"frozen_matched_membership.csv").set_index("filename")
    scopes = [(name, pred if g is None else pred[pred.regime.isin(g)]) for name, g in PANELS.items()]
    count = len(scopes)
    scopes += [(f"regime:{r}", group) for r, group in pred.groupby("regime")]
    scopes += [(name+":manuscript_matched", frame[frame.filename.map(membership.all_methods_scored)])
               for name, frame in scopes[:count]]
    summary, disagreements, ci = [], [], []
    for name, frame in scopes:
        results, paired, intervals = paired_classifier(frame, name)
        summary.extend(results)
        disagreements.append(paired)
        ci.extend(intervals)
        if name in main.index:
            for key, target in (("accuracy", "accuracy"), ("sensitivity", "recall"),
                                ("binary_f1", "binary_f1"), ("macro_f1", "macro_f1"),
                                ("precision", "precision"), ("n", "n_scored")):
                np.testing.assert_allclose(results[0][key], main.loc[name, target])
    pd.DataFrame(summary).to_csv(OUT/"detection_metrics.csv", index=False)
    pd.DataFrame(disagreements).to_csv(OUT/"disagreements.csv", index=False)
    pd.DataFrame(ci).to_csv(OUT/"paired_detection_intervals.csv", index=False)
    write_band_detection(bands)
    write_timing(bands, pred)
    pred.loc[~pred.agreement].to_csv(OUT/"disagreeing_predictions.csv", index=False)


def write_band_detection(bands):
    rows = []
    for (regime, band), g in bands.groupby(["regime", "band"]):
        a, b = (g[f"significant_{m}"].to_numpy() for m in MODES)
        gain, lost = int((~a & b).sum()), int((a & ~b).sum())
        idx = bootstrap_indices(g, "regime")
        lo, hi = bounds((b.astype(int)-a.astype(int))[idx].mean(axis=1))
        rows.append(dict(regime=regime, band=band, n=len(g), signed=int(a.sum()), restricted=int(b.sum()),
                         gained=gain, lost=lost, paired_change=(gain-lost)/len(g), ci_low=lo, ci_high=hi,
                         exact_mcnemar_p=exact(gain,lost)))
    pd.DataFrame(rows).to_csv(OUT/"band_significant_counts.csv", index=False)


def write_timing(bands, pred):
    rows, case_rows = [], []
    for scope, group in [("all", bands), *bands.groupby("regime")]:
        for mode in MODES:
            p = lambda col: group[f"{col}_{mode}"]
            rows_n, cells_n = int(p("n_rows").sum()), int(p("n_x_cells").sum())
            row = dict(scope=scope, mode=mode, n_fits=len(group), fitted_rows=rows_n, x_cells=cells_n,
                       negative_anchors=int(p("ccf_anchor").lt(0).sum()),
                       datasets_with_contemporaneous=int(group.loc[p("any_contemporaneous_rows").gt(0),
                                                                    "filename"].nunique()),
                       datasets_with_future=int(group.loc[p("any_future_rows").gt(0), "filename"].nunique()),
                       fits_with_contemporaneous=int(p("any_contemporaneous_rows").gt(0).sum()),
                       fits_with_future=int(p("any_future_rows").gt(0).sum()))
            for k in ("first_contemporaneous", "first_future", "any_contemporaneous_rows", "any_future_rows",
                      "contemporaneous_cells", "future_cells"):
                row[k] = int(p(k).sum())
                row[f"{k}_rate"] = row[k] / (cells_n if k.endswith("_cells") else rows_n)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"timing_summary.csv", index=False)
    controls = bands.query("regime == 'random'").merge(pred[["filename", "predicted_signed",
                                                             "predicted_restricted"]], on="filename")
    for (previous, current, negative), group in controls.groupby(
        ["predicted_signed", "predicted_restricted", controls.ccf_anchor_signed.lt(0).rename("negative")]):
        case_rows.append(dict(signed_positive=previous, restricted_positive=current,
                              signed_negative_anchor=negative, n=len(group),
                              mean_bic_ratio_signed=group.bic_ratio_signed.mean(),
                              mean_bic_ratio_restricted=group.bic_ratio_restricted.mean(),
                              median_order=group.regression_order_signed.median(),
                              signed_current_x_fits=int(group.first_contemporaneous_signed.gt(0).sum()),
                              restricted_current_x_fits=int(group.first_contemporaneous_restricted.gt(0).sum())))
    pd.DataFrame(case_rows).to_csv(OUT/"controls_branch_diagnostics.csv", index=False)


def lag_report():
    history = pd.read_csv(OUT/"june03_per_band.csv")
    records, effects = [], []
    for freq, by_f in history.groupby("frequency_hz"):
        ref = by_f.query("variant == 'june03_original'").set_index("filename")
        cur = by_f.query("variant == 'current'").set_index("filename")
        shared_sig = ref.significant & cur.significant
        for variant, group in by_f.groupby("variant"):
            g = group.set_index("filename")
            truth = g.truth.iloc[0]
            for stat in ("legacy_integer", "hybrid_full_mean", "common_lag_mean", "common_lag_median"):
                values = g[stat]
                for scope, mask in {
                    "all": values.notna(), "own_significant": g.significant,
                    "June03_significant": ref.significant, "both_significant": shared_sig,
                    "own_positive": values.gt(0), "own_significant_positive": g.significant & values.gt(0),
                }.items():
                    estimate = values[mask]
                    absolute = (estimate-truth).abs()
                    records.append(dict(frequency_hz=freq, variant=variant, lag_statistic=stat, scope=scope,
                                        n=len(estimate), lag_mean=estimate.mean(), lag_sd=estimate.std(ddof=0),
                                        absolute_error_mean=absolute.mean(), absolute_error_sd=absolute.std(ddof=0),
                                        median=estimate.median(), q1=estimate.quantile(.25), q3=estimate.quantile(.75),
                                        common_pointwise_mae=g.loc[mask, "common_pointwise_mae"].mean()))
        for k in ("common_pointwise_mae", "common_lag_median", "significant", "legacy_integer"):
            table = by_f.pivot(index="filename", columns="variant", values=k).astype(float)
            if k in ("common_lag_median", "legacy_integer"):
                table = (table-ref.truth.iloc[0]).abs()
            for name, a, b in [
                ("window_under_old_order", "window_only", "june03_original"),
                ("order_under_old_window", "order_only", "june03_original"),
                ("window_under_new_order", "current", "order_only"),
                ("order_under_new_window", "current", "window_only"),
                ("current_minus_original", "current", "june03_original")
            ]:
                diff = (table[a]-table[b]).to_numpy()
                idx = np.random.default_rng(SEED).integers(len(diff), size=(N_BOOT, len(diff)))
                lo, hi = bounds(diff[idx].mean(axis=1))
                effects.append(dict(frequency_hz=freq, contrast=name, metric=k, n=len(diff),
                                    difference=diff.mean(), n_changed=int((diff != 0).sum()), ci_low=lo, ci_high=hi))
    pd.DataFrame(records).to_csv(OUT/"june03_lag_summary.csv", index=False)
    pd.DataFrame(effects).to_csv(OUT/"june03_paired_effects.csv", index=False)
    stages = pd.read_csv(OUT/"history_bridge_per_band.csv")
    bridge = []
    for f, g in stages.groupby("frequency_hz"):
        for metric in ("representative_error", "pointwise_mae"):
            table = g.pivot(index="filename", columns="stage", values=metric)
            order = ("june03_original", "current", "wide_20_signed", "wide_25_signed")
            idx = np.random.default_rng(SEED).integers(len(table), size=(N_BOOT, len(table)))
            for previous, after in zip(order, order[1:]):
                diff = (table[after]-table[previous]).to_numpy()
                lo, hi = bounds(diff[idx].mean(axis=1))
                bridge.append(dict(frequency_hz=f, metric=metric, stage=after, previous=previous,
                                   previous_error=table[previous].mean(), error=table[after].mean(),
                                   difference=diff.mean(), ci_low=lo, ci_high=hi))
    pd.DataFrame(bridge).to_csv(OUT/"history_bridge_summary.csv", index=False)


def november_checks():
    november = {
        10: {"restricted": [10.5, 13., 14.], "unrestricted": [13., 13., 14.]},
        40: {"restricted": [4., 5., 6.], "unrestricted": [4., 7., 7.]},
        80: {"restricted": [2., 2., 2.], "unrestricted": [3., 3., 3.]},
    }
    results = []
    for label in ("june03", "june04"):
        rows = pd.read_csv(SRC/f"{label}_saved.csv")
        for f, g in rows.groupby("frequency_hz"):
            for scope, values in [("all", g.lag_integer), ("positive", g[g.lag_integer.gt(0)].lag_integer),
                                  ("significant", g[g.significant].lag_integer),
                                  ("significant_positive", g[g.significant & g.lag_integer.gt(0)].lag_integer)]:
                quantiles = values.quantile([.25, .50, .75]).to_numpy()
                results.append(dict(candidate=label, frequency_hz=f, subset=scope, n=len(values),
                                    q1=quantiles[0], median=quantiles[1], q3=quantiles[2],
                                    matches_restricted=np.array_equal(quantiles, november[f]["restricted"]),
                                    matches_unrestricted=np.array_equal(quantiles, november[f]["unrestricted"])))
    pd.DataFrame(results).to_csv(OUT/"november_archive_fingerprints.csv", index=False)


if __name__ == "__main__":
    benchmark()
    lag_report()
    november_checks()
