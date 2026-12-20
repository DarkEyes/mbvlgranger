"""Verify the paired design and summarize detection, specificity and coverage."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.io import loadmat

OUT = Path("variable_lag_proportion")
CFG = json.loads((OUT / "config.json").read_text())
FROZEN = json.loads(Path(CFG["frozen_config"]).read_text())
METHODS = [name for name in FROZEN["methods"] if name != "GG (bootstrap)"]
PRIMARY = FROZEN["primary_mb"]
LEVELS = pd.DataFrame({"hold_count": CFG["held_block_counts"]})
N_BLOCKS = CFG["n"] // CFG["block_size"]
LEVELS["nominal_hold_proportion"] = LEVELS.hold_count / N_BLOCKS
LEVELS["actual_variable_proportion"] = LEVELS.hold_count * (CFG["block_size"] - 1) / CFG["n"]
LEVEL_COLUMNS = LEVELS.columns.tolist()
SCORE_TYPES = {
    **{method: "BIC improvement ratio" for method in METHODS if method.startswith(("MB-", "VLGC"))},
    "GC": "BIC improvement ratio",
    "GG (analytical BC)": "Minimum Bonferroni-adjusted BC p-value",
    "PCMCI+ (notebook)": "Minimum linked-lag p-value (1 if no links)",
    "PCMCI+ (default alpha)": "Minimum linked-lag p-value (1 if no links)",
    "TE": "Forward/reverse TE ratio",
    "VLTE": "Forward/reverse TE ratio",
}


def verify_data(data):
    count = CFG["trials_per_model"]
    assert data.dataset_id.is_unique
    assert data.groupby(["model", "actual"]).size().to_dict() == {
        (model, actual): count * (len(LEVELS) if actual else 1)
        for model in CFG["models"] for actual in (False, True)
    }
    assert data[data.actual].groupby(["model", "hold_count"]).size().eq(count).all()
    assert data[~data.actual][LEVEL_COLUMNS + ["min_delay", "max_delay"]].isna().all().all()
    maps = pd.read_csv(OUT / "delay_maps.csv")
    assert set(maps.dataset_id) == set(data.loc[data.actual, "dataset_id"])
    by_dataset = maps.groupby("dataset_id")
    block = np.arange(CFG["n"]) // CFG["block_size"]
    for _, pair in data.groupby("pair_id"):
        control, = pair[~pair.actual].itertuples(index=False)
        pairs = pair[pair.actual].sort_values("hold_count")
        assert set(pairs.independent_id) == {control.dataset_id}
        prev = set()
        control_x = loadmat(control.path, simplify_cells=True)["x"]
        for row in pairs.itertuples(index=False):
            mat = loadmat(row.path, simplify_cells=True)
            expected = LEVELS.loc[LEVELS.hold_count == row.hold_count].iloc[0]
            assert row.actual_variable_proportion == expected.actual_variable_proportion
            assert row.nominal_hold_proportion == expected.nominal_hold_proportion
            held = set() if pd.isna(row.held_blocks) else set(map(int, str(row.held_blocks).split()))
            assert len(held) == row.hold_count and prev.issubset(held)
            prev = held
            mapping = by_dataset.get_group(row.dataset_id)
            np.testing.assert_array_equal(mapping.t, np.arange(CFG["n"]))
            np.testing.assert_array_equal(mapping.block, block)
            np.testing.assert_array_equal(mapping.held_block, np.isin(block, list(held)))
            source = np.where(mapping.held_block, block * CFG["block_size"], mapping.t) - CFG["base_delay"]
            np.testing.assert_array_equal(mapping.source_index, source)
            np.testing.assert_array_equal(mat["sourceIndices"], source)
            np.testing.assert_array_equal(mapping.delay, mapping.t - source)
            np.testing.assert_array_equal(mat["delays"], mapping.delay)
            assert (mapping.delay.min(), mapping.delay.max()) == (row.min_delay, row.max_delay)
            assert (mapping.delay != CFG["base_delay"]).mean() == row.actual_variable_proportion
            prehistory = len(mat["sourcePrehistory"])
            assert prehistory == CFG["base_delay"]
            assert min(source) >= -prehistory and max(source) < CFG["n"]
            np.testing.assert_array_equal(mapping.raw_r_index, 1 + source + prehistory)
            np.testing.assert_array_equal(mat["x"], control_x)
            if row.hold_count == 0:
                paired_noise = mat["targetNoise"]
                paired_prehistory = mat["sourcePrehistory"]
            np.testing.assert_array_equal(mat["targetNoise"], paired_noise)
            np.testing.assert_array_equal(mat["sourcePrehistory"], paired_prehistory)
            full_x = np.r_[mat["sourcePrehistory"], mat["x"]]
            np.testing.assert_array_equal(mat["y"], CFG["coupling"] * full_x[source + prehistory] + paired_noise)
    print(f"Verified {len(data)} datasets and {len(maps)} delay-map rows.")


def predictions(data):
    preds = pd.concat([pd.read_csv(OUT / name) for name in
                       ("notebook_predictions.csv", "r_predictions.csv")], ignore_index=True)
    assert set(preds.method) == set(METHODS)
    assert set(preds.dataset_id) == set(data.dataset_id)
    assert not preds.duplicated(["dataset_id", "method"]).any()
    assert len(preds) == len(data) * len(METHODS)
    assert preds.error.isna().eq(preds.predicted.notna()).all()
    assert preds.fit_order.dropna().between(1, CFG["max_lag"]).all()
    preds["predicted"] = preds.predicted.astype("boolean")
    preds["score_type"] = preds.method.map(SCORE_TYPES)
    preds["max_search_lag"] = CFG["max_lag"]
    preds.loc[preds.method == "TE", "max_search_lag"] = np.nan
    return data.merge(preds, on="dataset_id", validate="one_to_many").sort_values(["dataset_id", "method"])


def summarize(rows):
    positives = rows[rows.actual]
    controls = rows[~rows.actual].drop(columns=LEVEL_COLUMNS).merge(LEVELS, how="cross")
    paired = pd.concat([positives, controls], ignore_index=True)
    paired = pd.concat([paired, paired.assign(model="pooled")], ignore_index=True)
    result = []
    for keys, cases in paired.groupby(["model", *LEVEL_COLUMNS, "method"]):
        pos, neg = (cases[cases.actual == is_positive].predicted for is_positive in (True, False))
        tp, fn, tn, fp = pos.sum(), pos.eq(False).sum(), neg.eq(False).sum(), neg.sum()
        p, q = pos.count(), neg.count()
        order_stats = {}
        for label, is_positive in (("causal", True), ("control", False)):
            orders = cases.loc[cases.actual == is_positive, "fit_order"].dropna()
            for stat in ("min", "median", "max"):
                order_stats[f"{label}_order_{stat}"] = getattr(orders, stat)() if len(orders) else np.nan
        result.append(dict(zip(["model", *LEVEL_COLUMNS, "method"], keys),
            tp=tp, fn=fn, tn=tn, fp=fp, causal_attempts=len(pos), control_attempts=len(neg),
            causal_evaluated=p, control_evaluated=q, sensitivity=tp/p if p else np.nan,
            specificity=tn/q if q else np.nan, causal_coverage=p/len(pos),
            control_coverage=q/len(neg), coverage=(p+q)/(len(pos)+len(neg)), **order_stats))
    return pd.DataFrame(result)


def plot(metrics):
    # The two PCMCI+ variants are identical at the installed default alpha.
    styles = [
        (PRIMARY, "Integrated MB-VLGC", "#005f73", "o", "-", 2.6),
        ("VLGC (original)", "Original R VLGC", "#d55e00", "s", "--", 2.0),
        ("GC", "Conventional GC", "#7b3294", "v", "-", 2.0),
        ("GG (analytical BC)", "Analytical GG", "#253e91", "D", "--", 2.5),
        ("MB-VLGC (original)", "Original MB-VLGC", "#b9770e", "+", ":", 1.5),
        ("MB-VLGC (inclusive DTW)", "MB-VLGC (inclusive DTW)", "#b35672", "x", "-.", 1.5),
        ("VLGC (corrected)", "Corrected R VLGC", "#30976c", "^", "-.", 1.6),
        ("PCMCI+ (notebook)", "PCMCI+ (both alpha settings)", "#6b5d50", "P", ":", 1.8),
        ("TE", "TE", "#6d7277", "<", "--", 1.5),
        ("VLTE", "VLTE", "#3894b6", ">", ":", 1.7),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.985, bottom=.32, top=.83, wspace=.09)
    fig.suptitle("Causal detection as the variable-lag share increases", fontsize=17,
                 fontweight="bold", x=.08, ha="left", y=.977)
    fig.text(.08, .91, "15 paired causal realizations per source model and hold condition",
             fontsize=11, color="#4b5563")
    for ax, model, title in zip(axes, CFG["models"], ("Gaussian sources", "AR(1) sources")):
        for method, label, color, marker, line, width in styles:
            series = metrics[(metrics.model == model) & (metrics.method == method)]
            ax.plot(series.actual_variable_proportion, series.sensitivity, label=label,
                    color=color, marker=marker, linestyle=line, linewidth=width,
                    markersize=5.7, markerfacecolor="white", markeredgewidth=1.2)
        ax.set_title(title, loc="left", pad=9, fontweight="bold")
        ax.set_xticks(LEVELS.actual_variable_proportion)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlim(-.04, .99)
        ax.set_ylim(-.045, 1.045)
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Detection sensitivity")
    fig.supxlabel("Samples with a delay other than 5", y=.207, fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .035), ncol=5,
               frameon=False, fontsize=9, columnspacing=1.5)
    fig.savefig(OUT / "sensitivity.png", dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    manifest = pd.read_csv(OUT / "datasets.csv")
    verify_data(manifest)
    rows = predictions(manifest)
    rows.to_csv(OUT / "predictions.csv", index=False, na_rep="NA")
    metrics = summarize(rows)
    assert len(metrics) == 3 * len(LEVELS) * len(METHODS)
    metrics.to_csv(OUT / "metrics.csv", index=False, na_rep="NA")
    alias = metrics[metrics.method.str.startswith("PCMCI+")].drop(columns="method")
    assert len(alias.drop_duplicates()) * 2 == len(alias)
    plot(metrics)
    print(f"Summarized {len(rows)} unique dataset-method attempts, "
          f"including {rows.predicted.isna().sum()} missing decisions.")
