"""Score signed lag traces on matched target rows and independent realizations."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def measures(truth, scope, trace_a, trace_b=None):
    t = np.arange(len(truth))
    valid_a = scope & np.isfinite(trace_a) & (t - trace_a >= 0) & (t - trace_a < len(t))
    valid_b = valid_a if trace_b is None else (
        scope & np.isfinite(trace_b) & (t - trace_b >= 0) & (t - trace_b < len(t)))
    shared = valid_a & valid_b
    n = int(shared.sum())
    return dict(eligible=int(scope.sum()), valid_a=int(valid_a.sum()), valid_b=int(valid_b.sum()),
                shared=n, excluded=int(scope.sum()) - n,
                mae_a=np.abs(trace_a[shared] - truth[shared]).mean() if n else np.nan,
                mae_b=np.abs(trace_b[shared] - truth[shared]).mean() if n and trace_b is not None else np.nan)


def period_rows(row, band, method, stage, scope, mask, estimate, truth, cfg):
    error = (estimate - truth)[mask & np.isfinite(estimate)]
    period = row.fs / int(band.split("_")[1][:-2])
    cycles = error / period
    nearest_integer = np.round(cycles).astype(int)
    nearest_half = np.round(cycles * 2).astype(int)
    large = np.abs(cycles) >= 0.5
    integer_match = large & (np.abs(cycles - nearest_integer) <= cfg["period_tolerance_cycles"])
    half_match = (nearest_half % 2 != 0) & (
        np.abs(cycles - nearest_half / 2) <= cfg["period_tolerance_cycles"])
    return dict(case=row.case, condition=row.condition, band=band, method=method, stage=stage,
                scope=scope, n=len(error), large=int(large.sum()), whole_cycle=int(integer_match.sum()),
                half_cycle=int(half_match.sum()), signed_cycle_counts=" ".join(
                    f"{k}:{(nearest_integer[integer_match] == k).sum()}"
                    for k in np.unique(nearest_integer[integer_match])))


def aggregate(frame, draws, seed):
    rng = np.random.default_rng(seed)
    group_cols = ["comparison", "condition", "band", "scope", "series_a", "series_b"]
    output = []
    for keys, group in frame.groupby(group_cols, sort=True):
        valid = group[group.shared > 0].sort_values("case")
        a, b = valid.mae_a.to_numpy(), valid.mae_b.to_numpy()
        entry = dict(zip(group_cols, keys))
        entry.update(cases=len(group), cases_scored=len(valid))
        for col in ("eligible", "valid_a", "valid_b", "shared", "excluded"):
            entry[col] = int(group[col].sum())
        for col in ("valid_a", "valid_b", "shared"):
            entry[f"coverage_{col}"] = entry[col] / entry["eligible"] if entry["eligible"] else np.nan
        entry["cases_a_better"] = int((a < b).sum())
        entry["cases_tied"] = int((a == b).sum())
        resamples = rng.integers(len(valid), size=(draws, len(valid))) if len(valid) > 1 else None
        for measure, values in [("mae_a", a), ("mae_b", b), ("delta_a_minus_b", a-b)]:
            finite = len(values) and np.isfinite(values).all()
            entry[measure] = values.mean() if finite else np.nan
            interval = np.quantile(values[resamples].mean(axis=1), [0.025, 0.975]) if (
                finite and resamples is not None) else [np.nan, np.nan]
            entry[f"{measure}_lo"], entry[f"{measure}_hi"] = interval
        output.append(entry)
    return pd.DataFrame(output)


def unpack(data, i, band):
    key = band if band != "unfiltered" else "bb"
    series = {}
    for method, name in [("mb", key), ("bb", "bb")]:
        for stage in ("anchor", "nominal_gated", "nominal_all", "envelope_all", "effective", "selected"):
            if f"{name}__{stage}" in data:
                series[f"{method}:{stage}"] = data[f"{name}__{stage}"]
    valid = data["eligible"][i]
    scopes = dict(full=valid, hold=valid & data["held"][i], transition=valid & data["transition"][i])
    return data["truth"][i], scopes, series


def summarize(out, manifest, cfg):
    rows, periods = [], []

    def add(row, band, scope, comparison, a, b, stats):
        rows.append(dict(case=row.case, condition=row.condition, band=band, scope=scope,
                         comparison=comparison, series_a=a, series_b=b, **stats))

    for row in manifest.itertuples(index=False):
        with np.load(out / "trajectories" / f"{row.case}__{row.condition}.npz") as data:
            bands = [f"band_{f}hz" for f in data["frequencies_hz"]] or ["unfiltered"]
            for i, band in enumerate(bands):
                truth, scopes, series = unpack(data, i, band)
                for scope, mask in scopes.items():
                    for key, trace in series.items():
                        add(row, band, scope, "available", key, "", measures(truth, mask, trace))
                        method, stage = key.split(":")
                        if band != "unfiltered" and stage in ("anchor", "nominal_all"):
                            periods.append(period_rows(row, band, method, stage, scope, mask, trace, truth, cfg))
                    for stage in ("anchor", "effective", "selected", "nominal_gated", "nominal_all"):
                        a, b = f"mb:{stage}", f"bb:{stage}"
                        if a in series and band != "unfiltered":
                            add(row, band, scope, "method", a, b, measures(truth, mask, series[a], series[b]))
                    methods = ("mb", "bb") if band != "unfiltered" else ("bb",)
                    for method in methods:
                        a, b = f"{method}:nominal_gated", f"{method}:anchor"
                        add(row, band, scope, "window", a, b, measures(truth, mask, series[a], series[b]))
                        a, b = f"{method}:nominal_all", f"{method}:nominal_gated"
                        add(row, band, scope, "gate", a, b, measures(truth, mask, series[a], series[b]))
                    if band == "unfiltered":
                        a, b = "bb:envelope_all", "bb:nominal_all"
                        add(row, band, scope, "scaled_envelope", a, b, measures(truth, mask, series[a], series[b]))

                if row.condition == "gradual":
                    with np.load(out / "trajectories" / f"{row.case}__matched_abrupt.npz") as abrupt:
                        other_truth, other_scopes, other_series = unpack(abrupt, i, band)
                    for scope, mask in scopes.items():
                        np.testing.assert_array_equal(mask, other_scopes[scope])
                        for key, trace in series.items():
                            # Absolute errors are on the identical target rows with each generator's own truth.
                            stats = measures(truth, mask, trace, other_series[key])
                            common = mask & np.isfinite(trace) & np.isfinite(other_series[key])
                            common &= (data["t"] - trace >= 0) & (data["t"] - trace < len(truth))
                            common &= ((data["t"] - other_series[key] >= 0)
                                       & (data["t"] - other_series[key] < len(truth)))
                            assert common.sum() == stats["shared"]
                            if common.any():
                                stats["mae_b"] = np.abs(other_series[key][common] - other_truth[common]).mean()
                            add(row, band, scope, "schedule", key, key, stats)

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "dataset_metrics.csv", index=False)
    aggregate(frame, cfg["bootstrap_draws"], cfg["bootstrap_seed"]).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(periods).to_csv(out / "period_diagnostics.csv", index=False)


def plot(out, manifest):
    baseline = manifest.query("regime == 'multifreq_variable' and condition == 'frozen'").sort_values(["n", "case"])
    row = baseline.iloc[(len(baseline) - 1) // 2]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    conditions = ["frozen", "matched_abrupt", "gradual"]
    labels = ["Frozen hold-and-release", "Matched abrupt schedule", "Gradual schedule"]
    for i, band in enumerate(("band_10hz", "band_40hz", "band_80hz")):
        for detail in (False, True):
            fig, axs = plt.subplots(3, 1, figsize=(9.5, 6.5), sharex=True, sharey=True)
            for ax, condition, label in zip(axs, conditions, labels):
                with np.load(out / "trajectories" / f"{row.case}__{condition}.npz") as data:
                    t, truth = data["t"], data["truth"][i]
                    held, transition = data["held"][i], data["transition"][i]
                    for mask, color, span_label in [(held, "#f4e6bc", "Generator hold / plateau"),
                                                     (transition, "#e0eef4", "Transition")]:
                        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
                        for j, (a, b) in enumerate(edges.reshape(-1, 2)):
                            ax.axvspan(a, b, color=color, alpha=.65, lw=0,
                                       label=span_label if not j else None)
                    ax.axhline(0, color="#a6adb5", lw=.6, zorder=0)
                    ax.step(t, np.where(data["eligible"][i], truth, np.nan), where="post",
                            color="#181c22", lw=1.4, zorder=5, label="Generator delay")
                    ax.step(t, data[f"{band}__nominal_all"], where="post",
                            color="#00727b", lw=.95, label="MB-VLGC")
                    ax.step(t, data["bb__nominal_all"], where="post",
                            color="#a2442c", ls="--", lw=.95, label="Broadband VLGC")
                    ax.set_title(label, loc="left", fontsize=10)
                    if detail and condition == "gradual":
                        block = np.flatnonzero(held | transition)
                        ax.set_xlim(max(0, block[0] - 15), min(len(t)-1, block[-1] + 15))
            axs[-1].set_xlabel("Target sample (250 Hz)")
            fig.supylabel("Signed lag (samples)")
            fig.suptitle(f"{band.split('_')[1][:-2]} Hz · case {row.case.rsplit('_', 1)[1]} · inclusive ±25 sample window",
                         x=.095, ha="left", fontsize=13)
            handles, names = axs[-1].get_legend_handles_labels()
            fig.legend(handles, names, loc="upper left", bbox_to_anchor=(.09, .947), ncol=5,
                       frameon=False, handlelength=1.8, columnspacing=1.3)
            fig.subplots_adjust(top=.84, bottom=.10, left=.09, right=.98, hspace=.43)
            folder = out / "plots"
            folder.mkdir(exist_ok=True)
            for fmt in ("svg", "png"):
                fig.savefig(folder / f"{band}_{'detail' if detail else 'full'}.{fmt}", dpi=300)
            plt.close(fig)
    (out / "plot_example.txt").write_text(f"{row.case} (lower median length, then filename)\n")
