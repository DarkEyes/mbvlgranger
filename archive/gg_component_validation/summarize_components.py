"""Replay controlled and CAMELS component summaries from saved predictions."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SYN = HERE / "b_synthetic"
CAMELS = HERE / "c_camels"
FIGURES = HERE / "figures"
BANDS = ("high", "low")


def summarize(block, lag_unit):
    successful = block[block.fit_status.eq("ok")]
    return dict(n=len(block), usable=len(successful), failed=len(block)-len(successful),
                native_positive=int(successful.native_enhanced.sum()),
                nominal_positive=int(successful.p_val.le(.05).sum()),
                strict_legacy_bic_positive=int(successful.XgCsY.sum()),
                ordinary_bic_positive=int(successful.XgCsY_BIC.sum()),
                median_BIC_ratio=successful.BIC_diff_ratio.median(),
                median_nominal_p=successful.p_val.median(),
                median_F=successful.ftest.median(),
                median_characteristic_lag=successful[f"characteristic_{lag_unit}"].median(),
                median_within_case_IQR=successful[f"iqr_{lag_unit}"].median(),
                median_anchor=successful[f"anchor_{lag_unit}"].median(),
                median_reference_ccf_lag=successful.ccf_delay.median(),
                negative_anchors=int(successful.negative_anchor_fallback.sum()),
                ccf_boundary=int(successful.ccf_boundary.sum()),
                reference_available=int(successful.reference_status.eq("ok").sum()),
                median_effective_x1_zero_share=successful.effective_x1_zero_share.median(),
                regression_rows_min=successful.n_obs.min(), regression_rows_max=successful.n_obs.max())


def plot_panels(blocks, title, field, subtitle, out):
    fig, axs = plt.subplots(1, len(blocks), figsize=(4*len(blocks), 3.7), layout="constrained", squeeze=False)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    for ix, (ax, (label, frame)) in enumerate(zip(axs.ravel(), blocks, strict=True)):
        entries = frame.set_index(["source_band", "target_band"])
        grid = np.array([[entries.loc[(s, t), field] / entries.loc[(s, t), "n"] for t in BANDS] for s in BANDS])
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=1)
        ax.set(xticks=[0, 1], xticklabels=["High", "Low"], yticks=[0, 1], yticklabels=["High", "Low"],
               xlabel="Target component", title=label)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        if ix == 0:
            ax.set_ylabel("Source component")
        for i, s in enumerate(BANDS):
            for j, t in enumerate(BANDS):
                row = entries.loc[(s, t)]
                color = "white" if grid[i, j] > .63 else "#182e43"
                ax.text(j, i - .10, f"{int(row[field])}/{int(row.n)}", color=color, fontsize=16,
                        weight="bold", ha="center", va="center")
                ax.text(j, i + .15, subtitle(row), color=color, fontsize=9, ha="center", va="center")
    fig.savefig(FIGURES / out, dpi=200)
    plt.close(fig)


def synthetic():
    f = pd.read_csv(SYN / "fits.csv")
    assert len(f) == 360 and f.fit_attempted.sum() == 360 and f.case_id.nunique() == 90
    assert f.groupby("case_id").size().eq(4).all()
    f["matching_control"] = f.cohort.eq("independent") & f.profile_match
    groups = []
    for label, cols in (("by_truth", ["cohort", "truth"]), ("matrix", ["cohort", "source_band", "target_band"]),
                        ("by_profile_matrix", ["cohort", "profile_source", "profile_target", "source_band", "target_band"])):
        for key, g in f.groupby(cols):
            data = g[g.fit_status.eq("ok")]
            rss = data.loc[data.native_enhanced, ["interior_rss_gain", "endpoint_rss_gain"]]
            groups.append(dict(summary=label) | dict(zip(cols, key, strict=True)) | summarize(g, "samples") |
                          dict(ground_truth_intended=int(g.truth.eq("intended").sum()),
                               native_true_positive=int((g.native_enhanced & g.truth.eq("intended")).sum()),
                               native_false_positive=int((g.native_enhanced & ~g.truth.eq("intended")).sum()),
                               native_false_negative=int((~g.native_enhanced & g.truth.eq("intended")).sum()),
                               native_true_negative=int((~g.native_enhanced & ~g.truth.eq("intended")).sum()),
                               matched_controls=int(g.matching_control.sum()),
                               bonferroni_positive=int(g.bonferroni_reject.sum()),
                               holm_positive=int(g.holm_reject.sum()),
                               positive_with_interior_rss_gain=int(rss.interior_rss_gain.gt(0).sum()),
                               positive_with_no_endpoint_rss_gain=int(rss.endpoint_rss_gain.le(0).sum()),
                               median_positive_endpoint_gain_share=(rss.endpoint_rss_gain / rss.sum(axis=1)).median()))
    table = pd.DataFrame(groups)
    table.to_csv(SYN / "component_summary.csv", index=False)
    tests = []
    details = table[table.summary.eq("by_profile_matrix")]
    alignment = []
    for (cohort, source, target), g in f[f.truth.eq("intended")].groupby(["cohort", "source_band", "target_band"]):
        controls = f[f.matching_control & f.source_band.eq(source) & f.target_band.eq(target)]
        other = details[details.cohort.eq(cohort) & details.profile_source.eq(source) & details.profile_target.eq(target) &
                        ~(details.source_band.eq(source) & details.target_band.eq(target))]
        p = g.native_enhanced.mean()
        max_other = (other.native_positive / other.n).max()
        tests.append(dict(cohort=cohort, source_band=source, target_band=target, detected=int(g.native_enhanced.sum()),
                          n=len(g), matched_control_detections=int(controls.native_enhanced.sum()),
                          matched_control_n=len(controls), largest_unintended_rate=max_other,
                          detection_acceptance=bool(p > .5 and p > max_other and p > controls.native_enhanced.mean())))
        diff = g.active_hybrid_mae - g.active_ccf_mae
        alignment.append(dict(cohort=cohort, source_band=source, target_band=target, paired=len(g),
                              median_hybrid_mae=g.active_hybrid_mae.median(), median_ccf_mae=g.active_ccf_mae.median(),
                              median_paired_difference=diff.median(), lower_hybrid_error=int(diff.lt(0).sum()),
                              equal_error=int(diff.eq(0).sum()), lower_ccf_error=int(diff.gt(0).sum()),
                              median_power_weighted_hybrid_error=g.power_weighted_hybrid_mae.median(),
                              median_power_weighted_ccf_error=g.power_weighted_ccf_mae.median(),
                              median_effective_x1_error=g.active_effective_x1_mae.median(),
                              median_true_lags_above_anchor_share=g.active_anchor_below_truth_share.median(),
                              fallback=int(g.negative_anchor_fallback.sum())))
    pd.DataFrame(tests).to_csv(SYN / "intended_pair_acceptance.csv", index=False)
    pd.DataFrame(alignment).to_csv(SYN / "alignment_summary.csv", index=False)
    e = pd.read_csv(SYN / "spectral_audit.csv")
    e["raw_intended"] = e.raw_low.where(e.designed_band.eq("low"), e.raw_high)
    e["raw_unintended"] = e.raw_high.where(e.designed_band.eq("low"), e.raw_low)
    e["coupled_intended"] = e.main_low.where(e.designed_band.eq("low"), e.main_high)
    e["coupled_unintended"] = e.main_high.where(e.designed_band.eq("low"), e.main_low)
    cols = ["raw_intended", "raw_unintended", "coupled_intended", "coupled_unintended", "main_peak_hz",
            "main_leak_power_vs_intended", "main_leak_power_vs_opposite_nuisance", "endpoint_share_main_filtered",
            "endpoint_share_main_leakage", "endpoint_share_observed_intended"]
    e.groupby(["cohort", "role", "designed_band"])[cols].agg(["min", "median", "max"]).stack(0, future_stack=True).to_csv(
        SYN / "spectral_summary.csv")
    raw = table[table.summary.eq("matrix")]
    plot_panels([(label, raw[raw.cohort.eq(key)]) for key, label in
                 [("same", "Same-band cases"), ("cross", "Cross-band cases"), ("independent", "Independent controls")]],
                "Synthetic component-pair decisions", "native_positive",
                lambda row: (f"{int(row.native_true_positive)}/{int(row.ground_truth_intended)} intended detected"
                             if row.ground_truth_intended else "0 intended cases"), "synthetic_matrix.png")
    alignment_plot()


def alignment_plot():
    fig, axs = plt.subplots(3, 1, figsize=(9.4, 7), layout="constrained")
    cases = [("same_low_low_01", "low_to_low", "Same band, low → low"),
             ("cross_low_high_01", "low_to_high", "Cross-band, low → high"),
             ("cross_high_low_01", "high_to_low", "Cross-band, high → low")]
    fit = pd.read_csv(SYN / "fits.csv")
    for ax, (key, pair, label) in zip(axs, cases, strict=True):
        with np.load(SYN / "inputs" / f"{key}.npz") as data, np.load(SYN / "trajectories" / f"{key}.npz") as tr:
            x = np.arange(len(data["mapping"]))
            truth = np.where(data["active"], x - data["mapping"], np.nan)
            ax.plot(x / 250, tr[f"{pair}__hybrid"], color="#146e75", lw=.9, label="Hybrid lag")
            ax.plot(x / 250, truth, color="#c75136", lw=1.65, label="Generating lag on packets")
            row = fit[fit.case_id.eq(key) & (fit.source_band + "_to_" + fit.target_band).eq(pair)].iloc[0]
            ax.axhline(row.ccf_delay, color="#565b67", linestyle="--", lw=1, label="Signed CCF peak")
        ax.set(ylabel="Lag (samples)", title=label, xlim=(.75, 7.45))
        ax.grid(axis="y", alpha=.21)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncols=3, fontsize=9)
    axs[-1].set_xlabel("Target time (s)")
    fig.savefig(FIGURES / "synthetic_alignment.png", dpi=200)
    plt.close(fig)


def camels():
    f = pd.read_csv(CAMELS / "fits.csv", dtype={"gauge_id": str})
    assert len(f) == 240 and f.fit_attempted.sum() == 120 and f.groupby("gauge_id").size().eq(8).all()
    group_fields = ["direction", "source_band", "target_band"]
    rows = []
    for key, g in f.groupby(group_fields):
        rows.append(dict(zip(group_fields, key, strict=True)) | summarize(g, "days") |
                    dict(new=int(g.fit_attempted.sum()),
                         median_rss_gain=g.fractional_rss_gain.median(),
                         negative_lag=int(g.characteristic_days.lt(0).sum()),
                         positive_lag=int(g.characteristic_days.gt(0).sum()),
                         zero_lag=int(g.characteristic_days.eq(0).sum())))
    table = pd.DataFrame(rows)
    table.to_csv(CAMELS / "component_summary.csv", index=False)
    fields = ["native_enhanced", "p_val", "BIC_diff_ratio", "characteristic_days", "iqr_days",
              "ccf_delay", "anchor_days", "negative_anchor_fallback", "n_obs", "fit_status"]
    g = f.set_index(["gauge_id"] + group_fields)[fields].unstack(group_fields)
    g.columns = ["_".join(col[1:]) + "__" + col[0] for col in g.columns]
    g.to_csv(CAMELS / "basin_summary.csv")
    plot_panels([("Precipitation → streamflow", table[table.direction.eq("P_to_Q")]),
                 ("Streamflow → precipitation", table[table.direction.eq("Q_to_P")])],
                "CAMELS component-pair decisions", "native_positive",
                lambda row: f"median lag {row.median_characteristic_lag:+.2f} d", "camels_matrix.png")


if __name__ == "__main__":
    synthetic()
    camels()
