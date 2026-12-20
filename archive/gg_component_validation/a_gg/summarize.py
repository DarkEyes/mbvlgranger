"""Integrate the observed GG curves and match frozen decisions and fits."""
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.io import loadmat
from scipy.stats import f as f_dist, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CAMELS = ROOT / "real_world_camels/final_execution/results"
SYN = ROOT / "synthetic_final"
FIGURES = HERE.parent / "figures"
BANDS = {
    "synthetic": {"band_10hz": (1.25, 20), "band_40hz": (20, 60), "band_80hz": (60, 100)},
    "camels": {"high": (1/10, 1/3), "low": (1/240, 1/30), "broadband": (0, .5)},
}
DIRECTIONS = {"P_to_Q": "x_to_y", "Q_to_P": "y_to_x"}
SYN_BC = "GG (analytical BC)"
SYN_BOOT = "GG (bootstrap)"


def average(f, values, low, high):
    keep = np.r_[True, np.diff(f) > 1e-12]
    f, values = f[keep], values[keep]
    interior = (f > low + 1e-12) & (f < high - 1e-12)
    assert f[0] <= low + 1e-12 and f[-1] >= high - 1e-12 and np.all(np.diff(f) > 0)
    grid = np.r_[low, f[interior], high]
    curve = np.r_[np.interp(low, f, values), values[interior], np.interp(high, f, values)]
    return np.trapezoid(curve, grid) / (high - low), len(grid)


def window(f, low, high):
    return (f >= low - 1e-12) & (f <= high + 1e-12)


def parse_frequencies(value):
    if pd.isna(value) or not str(value).strip():
        return np.empty(0)
    return np.array(str(value).split(";"), dtype=float)


def bc_from_coefficients(case, beta, p):
    """Recover the frozen Wald statistics without estimating another VAR."""
    raw = loadmat(ROOT / case.path)
    xy = np.column_stack([raw["x"].ravel(), raw["y"].ravel()])
    index = np.arange(p, len(xy))
    design = np.column_stack([xy[index[:, None] - np.arange(1, p + 1)].reshape(-1, 2*p),
                              np.ones(len(index))])
    expected = [name for j in range(1, p + 1) for name in (f"x.l{j}", f"y.l{j}")] + ["const"]
    assert beta.term.tolist() == expected
    beta = beta.coefficient.to_numpy()
    residuals = xy[index, 1] - design @ beta
    df = len(index) - design.shape[1]
    r = np.linalg.qr(design, mode="r")
    r_inverse = np.linalg.solve(r, np.eye(len(beta)))
    cause = np.arange(0, 2*p, 2)
    projection = r_inverse[cause]
    covariance = (residuals @ residuals / df) * (projection @ projection.T)
    freq = np.arange(1, 50) / 100
    rank = min(2, p)
    statistics = []
    for f in freq if p > 2 else freq[:1]:
        angle = 2 * np.pi * f * np.arange(1, p + 1)
        r = np.linalg.qr(np.column_stack([np.cos(angle), np.sin(angle)]))[0].T if p > 2 else np.eye(p)
        difference = r @ beta[cause]
        whiten = np.linalg.solve(np.linalg.cholesky(r @ covariance @ r.T), difference)
        statistics.append(whiten @ whiten / rank)
    statistics = np.asarray(statistics)
    raw_p = f_dist.sf(statistics, rank, df)
    adjusted = np.minimum(1, raw_p * len(statistics))
    return pd.DataFrame(dict(frequency_cycles_per_sample=freq, df_numerator=rank, df_denominator=df,
                             f_stat=np.broadcast_to(statistics, freq.shape),
                             p_raw=np.broadcast_to(raw_p, freq.shape),
                             p_adjusted=np.broadcast_to(adjusted, freq.shape),
                             reject=np.broadcast_to(adjusted <= .05, freq.shape)))


def synthetic_archives(inventory, fits):
    methods = pd.read_csv(SYN / "predictions.csv", keep_default_na=True)
    methods = methods[methods.filename.isin(inventory.case_id) & methods.method.isin([SYN_BC, SYN_BOOT])]
    assert len(methods) == 420
    methods.to_csv(HERE / "synthetic_native_case_decisions.csv", index=False)
    m = methods.set_index(["filename", "method"])
    historical = pd.read_csv(ROOT / "granger_geweke_audit/predictions.csv").set_index("filename")
    historical_md5 = pd.read_csv(ROOT / "granger_geweke_audit/input_md5.csv").set_index("path")
    newer = pd.read_csv(ROOT / "synthetic_revision/full_benchmark/bootstrap_predictions.csv")
    newer = newer[newer.cohort.eq("revised")].set_index("filename")
    jobs = pd.read_csv(ROOT / "synthetic_revision/full_benchmark/jobs.csv")
    jobs = jobs[jobs.cohort.eq("revised") & jobs.method.eq(SYN_BOOT)].set_index("filename")
    older_bc = pd.read_csv(ROOT / "granger_geweke_bc_audit/frequency_tests.csv")
    newer_bc = pd.read_csv(ROOT / "synthetic_revision/gg_frequency_tests.csv")
    old_bc_orders = pd.read_csv(ROOT / "granger_geweke_bc_audit/predictions.csv").set_index("filename")
    old_groups = older_bc.groupby("filename")
    new_groups = newer_bc.groupby("filename")
    coeffs = pd.read_csv(HERE / "var_coefficients.csv", dtype={"case_id": str})
    coeffs = coeffs[coeffs.equation.eq("y")].groupby("case_id")
    rows, all_points = [], []
    for c in inventory.itertuples(index=False):
        filename = c.case_id
        bc, bootstrap = m.loc[(filename, SYN_BC)], m.loc[(filename, SYN_BOOT)]
        match_old = (f"vlgranger_test_data/{filename}" in historical_md5.index
                     and historical_md5.loc[f"vlgranger_test_data/{filename}", "md5"] == bc.md5)
        groups = old_groups if match_old else new_groups
        points = groups.get_group(filename).copy() if filename in groups.groups else None
        if points is not None:
            bc_evidence = "archived"
        elif pd.notna(bc.predicted) and fits.loc[filename, "status"] == "ok":
            points = bc_from_coefficients(c, coeffs.get_group(filename), int(fits.loc[filename, "var_order"]))
            if pd.notna(bc.p_value):
                np.testing.assert_allclose(points.p_adjusted.min(), bc.p_value, atol=1e-10, rtol=1e-7)
            bc_evidence = "reconstructed_from_frozen_spec_fit"
        else:
            bc_evidence = "unavailable"
        if points is not None:
            assert len(points) == 49 and bool(points.reject.any()) == bc.predicted
            all_points.append(points.assign(filename=filename, evidence=bc_evidence))
        if match_old:
            base = historical.loc[filename]
            boot_adj = parse_frequencies(base.bonferroni_freq_x_to_y)
            boot_point = parse_frequencies(base.pointwise_freq_x_to_y)
            boot_point_available = pd.notna(base.bootstrap_pointwise_predicted)
            reverse_available = pd.notna(base.bootstrap_reverse)
            reverse_point_available = pd.notna(base.bootstrap_pointwise_reverse)
            boot_reverse = parse_frequencies(base.bonferroni_freq_y_to_x)
            reverse_point = parse_frequencies(base.pointwise_freq_y_to_x)
            boot_available = pd.notna(base.bootstrap_predicted)
            source = "granger_geweke_audit"
            order = old_bc_orders.loc[filename, "bc_var_order"]
            sum_f, sum_r = base.original_sum_x_to_y, base.original_sum_y_to_x
        else:
            assert jobs.loc[filename, "md5"] == bootstrap.md5
            base = newer.loc[filename]
            boot_adj = parse_frequencies(base.significant_frequencies)
            boot_point = np.empty(0)
            boot_point_available = False
            reverse_available = reverse_point_available = False
            boot_reverse = reverse_point = np.empty(0)
            boot_available = pd.notna(base.predicted)
            source = "synthetic_revision/full_benchmark"
            order = bc.fit_order
            sum_f, sum_r = np.nan, np.nan
        assert boot_available == pd.notna(bootstrap.predicted)
        if boot_available:
            assert (len(boot_adj) > 0) == bootstrap.predicted
        for band, (low, high) in BANDS["synthetic"].items():
            select = (points[window(points.frequency_cycles_per_sample * c.fs, low, high)]
                      if points is not None else None)
            rows.append(dict(case_id=filename, band=band, direction="X_to_Y", bc_status=bc.status, bc_case_any=bc.predicted, bc_evidence=bc_evidence,
                             bc_var_order=order,
                             bc_bins=len(select) if select is not None else np.nan,
                             bc_min_adjusted_p=select.p_adjusted.min() if select is not None else np.nan,
                             bc_band_any=select.reject.any() if select is not None else np.nan,
                             bootstrap_status=bootstrap.status, bootstrap_case_any=bootstrap.predicted,
                             bootstrap_seed=base.bootstrap_seed if match_old else base.seed,
                             bootstrap_forward_cutoff=base.bonferroni_cutoff_x_to_y if match_old else base.threshold,
                             bootstrap_native_band_any=window(boot_adj * c.fs, low, high).any() if boot_available else np.nan,
                             bootstrap_pointwise_band_any=window(boot_point * c.fs, low, high).any() if boot_point_available else np.nan,
                             legacy_native_forward_sum=sum_f, legacy_native_reverse_sum=sum_r,
                             source=source))
            if reverse_available:
                rows.append(dict(case_id=filename, band=band, direction="Y_to_X", source=source,
                                 bootstrap_status="success", bootstrap_case_any=base.bootstrap_reverse,
                                 bootstrap_seed=base.bootstrap_seed,
                                 bootstrap_reverse_cutoff=base.bonferroni_cutoff_y_to_x,
                                 bootstrap_native_band_any=window(boot_reverse * c.fs, low, high).any(),
                                 bootstrap_pointwise_band_any=window(reverse_point * c.fs, low, high).any()
                                 if reverse_point_available else np.nan))
    pd.concat(all_points, ignore_index=True).to_csv(HERE / "synthetic_bc_points.csv.gz", index=False)
    return pd.DataFrame(rows)


def main():
    inventory = pd.read_csv(HERE / "inputs.csv", dtype={"case_id": str})
    fits = pd.read_csv(HERE / "model_fits.csv", dtype={"case_id": str}).set_index("case_id")
    assert len(fits) == len(inventory) and fits.fit_attempted.sum() == 240
    synthetic = synthetic_archives(inventory[inventory.dataset.eq("synthetic")], fits)
    archived = pd.read_csv(CAMELS / "gg/gg_bands.csv", dtype={"gauge_id": str})
    archived = archived.set_index(["gauge_id", "direction", "band"])
    rows, parity = [], []
    with ZipFile(ROOT / "research/frozen/CAMELS_final_results_review.zip") as camels_zip:
        for d in inventory.itertuples(index=False):
            model = fits.loc[d.case_id]
            ok = model.status == "ok"
            if ok:
                curve = pd.read_csv(HERE / "curves" / f"{d.case_id}.csv.gz")
                f = curve.f_cycles_per_sample.to_numpy() * d.fs
                native_grid = curve.on_native_grid.to_numpy()
                forward = "P_to_Q" if d.dataset == "camels" else "X_to_Y"
                reverse = "Q_to_P" if d.dataset == "camels" else "Y_to_X"
            else:
                forward, reverse = ("P_to_Q", "Q_to_P") if d.dataset == "camels" else ("X_to_Y", "Y_to_X")
            for direction, suffix in ((forward, "x_to_y"), (reverse, "y_to_x")):
                if ok:
                    gg = curve[f"gg_{suffix}"].to_numpy()
                    native = curve[f"native_{suffix}"].to_numpy().copy()
                    assert np.all(gg <= native + 1e-14) and np.all(gg >= 0)
                    if d.dataset == "camels":
                        path = CAMELS / "gg" / f"{d.case_id}_{direction}_spectrum.csv"
                        assert path.read_bytes() == camels_zip.read(f"results/gg/{path.name}")
                        saved = pd.read_csv(path)
                        np.testing.assert_allclose(f[native_grid], saved.cycles_per_day, atol=1e-14, rtol=0)
                        np.testing.assert_allclose(native[native_grid], saved.gg, atol=1e-9, rtol=1e-8)
                        assert model.var_order == archived.loc[(d.case_id, direction, "broadband"), "var_order"]
                        parity.append(dict(case_id=d.case_id, direction=direction, check="all_native_grid_samples",
                                           count=len(saved), max_abs_difference=max(abs(native[native_grid] - saved.gg))))
                        native[native_grid] = saved.gg
                    else:
                        ref = synthetic[(synthetic.case_id == d.case_id) & (synthetic.band == "band_10hz") & synthetic.direction.eq("X_to_Y")].iloc[0]
                        order = ref.bc_var_order
                        if pd.notna(order):
                            assert model.var_order == order
                        field = f"legacy_native_{'forward' if suffix == 'x_to_y' else 'reverse'}_sum"
                        expected = ref[field]
                        if pd.notna(expected):
                            observed = native[native_grid].sum()
                            np.testing.assert_allclose(observed, expected, rtol=1e-7, atol=1e-8)
                            parity.append(dict(case_id=d.case_id, direction=direction, check="native_grid_sum",
                                               count=int(native_grid.sum()), max_abs_difference=abs(observed - expected)))
                for band, (low, high) in BANDS[d.dataset].items():
                    row = dict(dataset=d.dataset, case_id=d.case_id, regime=d.regime, direction=direction,
                               band=band, unit="Hz" if d.fs == 250 else "cycles/day", lower=low, upper=high,
                               fit_status=model.status, var_order=model.var_order, residual_rho_squared=model.rho2,
                               max_root=model.max_root, stable_var=bool(model.max_root < 1) if ok else None)
                    if ok:
                        row["standard_gg_mean"], row["integration_grid_points"] = average(f, gg, low, high)
                        row["native_curve_mean"], _ = average(f, native, low, high)
                        if band == "band_10hz":
                            row["standard_gg_requested_1_to_20_hz_mean"], _ = average(f, gg, 1, high)
                            row["native_requested_1_to_20_hz_mean"], _ = average(f, native, 1, high)
                    if d.dataset == "camels":
                        ref = archived.loc[(d.case_id, direction, band)]
                        for field in ("native_pointwise_any", "native_bonferroni_any", "pointwise_cutoff",
                                      "bonferroni_cutoff", "frequency_count", "inference_status", "seed",
                                      "nonstationarity_rate", "mean_bootstrap_order"):
                            row[field] = ref[field]
                        if ok:
                            use = window(saved.cycles_per_day, low, high)
                            assert int(use.sum()) == ref.frequency_count
                            assert saved.native_pointwise[use].any() == ref.native_pointwise_any
                            assert saved.native_bonferroni[use].any() == ref.native_bonferroni_any
                    rows.append(row)
    pd.DataFrame(parity).to_csv(HERE / "native_spectrum_parity.csv", index=False)
    all_bands = pd.DataFrame(rows)
    camels = all_bands[all_bands.dataset.eq("camels")].dropna(axis=1, how="all")
    v = pd.read_csv(CAMELS / "fits.csv", dtype={"gauge_id": str}).rename(columns={"gauge_id": "case_id"})
    fields = ["case_id", "direction", "band", "fit_status", "horizon_days", "p_val", "BIC_diff_ratio",
              "characteristic_days", "anchor_days", "native_enhanced", "negative_anchor_fallback"]
    for setting in ("primary", "shared"):
        camels = camels.merge(v.loc[v.setting.eq(setting), fields].rename(
            columns={k: f"mb_{setting}_{k}" for k in fields[3:]}),
            on=fields[:3], how="left", validate="one_to_one")
    camels.to_csv(HERE / "camels_band_results.csv", index=False)
    syn = all_bands[all_bands.dataset.eq("synthetic")].dropna(axis=1, how="all")
    ids = ["case_id", "band"]
    syn = syn.merge(synthetic, on=ids + ["direction"], how="left", validate="one_to_one")
    mb = pd.read_csv(ROOT / "a3_multiband_sensitivity/band_pvalues.csv").rename(columns={"filename": "case_id"})
    mb = mb[mb.search_mode.eq("signed")]
    mb_cols = ["p_value", "f_statistic", "regression_order", "n_obs", "ccf_anchor", "dtw_ran", "dtw_radius"]
    extra = pd.read_csv(SYN / "mb_band_regressions_and_lags.csv").rename(columns={"filename": "case_id"})
    extra_cols = ["bic_ratio", "alignment_mean_delay", "retained_effective_lag_median"]
    matched = mb[ids + mb_cols].merge(extra[ids + extra_cols], on=ids, how="left", validate="one_to_one")
    matched["nominal_p_le_05"] = matched.p_value <= .05
    cols = mb_cols + extra_cols + ["nominal_p_le_05"]
    matched["direction"] = "X_to_Y"
    syn = syn.merge(matched.rename(columns={k: f"mb_{k}" for k in cols}), on=ids + ["direction"],
                    how="left", validate="one_to_one")
    syn["actual"] = syn.regime.ne("random")
    syn.to_csv(HERE / "synthetic_band_results.csv", index=False)
    summaries(syn, camels)


def summaries(syn, camels):
    def continuous(g):
        return dict(pairs=len(g), strength_available=g.standard_gg_mean.notna().sum(),
                    gg_median=g.standard_gg_mean.median(), gg_q25=g.standard_gg_mean.quantile(.25),
                    gg_q75=g.standard_gg_mean.quantile(.75), native_median=g.native_curve_mean.median())

    def decisions(g, fields):
        return {name: value for f in fields for name, value in
                ((f + "_available", int(g[f].notna().sum())),
                 (f + "_positive", int(g[f].dropna().astype(bool).sum())))}

    sr = []
    for (direction, regime, band), g in syn.groupby(["direction", "regime", "band"]):
        sr.append(dict(direction=direction, regime=regime, band=band) | continuous(g) |
                  decisions(g, ["bc_band_any", "bootstrap_native_band_any", "bootstrap_pointwise_band_any",
                                "mb_nominal_p_le_05"]))
    pd.DataFrame(sr).to_csv(HERE / "synthetic_band_summary.csv", index=False)
    au = []
    fwd = syn[syn.direction.eq("X_to_Y")]
    for band in BANDS["synthetic"]:
        for regime in ("multifreq", "multifreq_variable"):
            g = fwd[fwd.band.eq(band) & fwd.regime.isin([regime, "random"])].dropna(subset=["standard_gg_mean", "mb_f_statistic"])
            stable = g[g.stable_var.eq(True)]
            au.append(dict(band=band, positive_regime=regime, n=len(g), gg_auc=roc_auc_score(g.actual, g.standard_gg_mean),
                           mb_f_stat_auc=roc_auc_score(g.actual, g.mb_f_statistic),
                           stable_var_n=len(stable), gg_auc_stable_var=roc_auc_score(stable.actual, stable.standard_gg_mean),
                           mb_f_stat_auc_stable_var=roc_auc_score(stable.actual, stable.mb_f_statistic),
                           spearman_strength_vs_mb_f=spearmanr(g.standard_gg_mean, g.mb_f_statistic).statistic))
    pd.DataFrame(au).to_csv(HERE / "synthetic_threshold_free.csv", index=False)
    cr = []
    for (direction, band), g in camels.groupby(["direction", "band"]):
        ccf = g[["standard_gg_mean", "mb_primary_BIC_diff_ratio"]].dropna()
        cr.append(dict(direction=direction, band=band,
                       spearman_strength_vs_mb_bic=spearmanr(*ccf.to_numpy().T).statistic) | continuous(g) |
                  decisions(g, ["native_pointwise_any", "native_bonferroni_any", "mb_primary_native_enhanced",
                                "mb_shared_native_enhanced"]))
    pd.DataFrame(cr).to_csv(HERE / "camels_band_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), layout="constrained")
    ax = axes[0]
    positions, data, colors = [], [], []
    for i, band in enumerate(BANDS["synthetic"]):
        for j, regime in enumerate(("random", "multifreq", "multifreq_variable")):
            positions.append(i * 4 + j)
            data.append(fwd.loc[fwd.band.eq(band) & fwd.regime.eq(regime), "standard_gg_mean"].dropna())
            colors.append(("#879c9b", "#168477", "#e18b56")[j])
    boxes = ax.boxplot(data, positions=positions, widths=.76, patch_artist=True, showfliers=True,
                       flierprops={"marker": "+", "markersize": 3, "alpha": .45, "markeredgecolor": "#425b59"},
                       medianprops={"color": "#192f2d", "linewidth": 1.5})
    for box, color in zip(boxes["boxes"], colors, strict=True):
        box.set_facecolor(color)
    ax.set_xticks([1, 5, 9], ["1.25–20", "20–60", "60–100"])
    ax.set(xlabel="Frequency band (Hz)", ylabel="Frequency-averaged GG", title="Synthetic X → Y")
    ax.legend(boxes["boxes"][:3], ["Independent", "Fixed lag", "Variable lag"], frameon=False, fontsize=8)
    ax = axes[1]
    for i, band in enumerate(("high", "low", "broadband")):
        basin = camels[camels.band.eq(band)].pivot(index="case_id", columns="direction", values="standard_gg_mean")
        for pair in basin.itertuples(index=False):
            ax.plot([i - .15, i + .15], pair, color="#8da6a3", alpha=.35, lw=.7)
        ax.scatter(np.repeat(i - .15, len(basin)), basin.P_to_Q, s=8, color="#168477")
        ax.scatter(np.repeat(i + .15, len(basin)), basin.Q_to_P, s=8, color="#cc6c3a")
    ax.set_xticks(range(3), ["High", "Low", "Broadband"])
    ax.set(ylabel="Frequency-averaged GG", title="CAMELS, paired within basin")
    ax.scatter([], [], color="#168477", label="P → Q")
    ax.scatter([], [], color="#cc6c3a", label="Q → P")
    ax.legend(frameon=False)
    for ax in axes:
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURES / "gg_strength.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
