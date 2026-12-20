"""Join verified individual predictions and produce the paper tables and counts."""
import hashlib
import json
import platform
from pathlib import Path

import pandas as pd

from freeze import AUDIT, OUT, freeze

BC = Path("granger_geweke_bc_audit")
METHODS = [
    "MB-VLGC", "PCMCI+ (notebook)", "GC", "VLGC", "TE", "VLTE",
    "GG (analytical BC)", "PCMCI+ (default alpha)", "GG (bootstrap)",
]
REGIMES = {
    "basic": "fixed_lag", "variable": "variable_lag", "broadband": "spectrally_rich",
    "multifreq": "multi_frequency", "random": "independent_noise",
}
KEYS = ["filename", "regime", "n", "actual"]
CONFIG_SOURCES = [
    Path("bandpass-granger.ipynb"), Path("simulated_dataset.r"),
    Path("domain_informed_results.csv"),
    AUDIT / "input_md5.csv", AUDIT / "predictions.csv", AUDIT / "config.json",
    BC / "predictions.csv", BC / "input_md5.csv", BC / "config.json",
]


def save(frame, filename):
    frame.to_csv(OUT / filename, index=False, na_rep="NA")


def rate(numerator, denominator, zero=None):
    return numerator / denominator if denominator else zero


def score(frame):
    total = len(frame)
    scored = frame[frame.predicted.notna()]
    tp, tn, fp, fn = (
        int((scored.actual.eq(actual) & scored.predicted.eq(predicted)).sum())
        for actual, predicted in [(True, True), (False, False), (False, True), (True, False)]
    )
    n = len(scored)
    assert tp + tn + fp + fn == n
    positive_f1 = rate(2 * tp, 2 * tp + fp + fn, 0)
    negative_f1 = rate(2 * tn, 2 * tn + fp + fn, 0)
    return dict(
        n_total=total, n_scored=n, n_missing=total - n, tp=tp, tn=tn, fp=fp, fn=fn,
        accuracy=rate(tp + tn, n), precision=rate(tp, tp + fp, 0) if n else None,
        recall=rate(tp, tp + fn, 0) if n else None, binary_f1=positive_f1 if n else None,
        macro_f1=(positive_f1 + negative_f1) / 2 if n else None,
        false_positive_rate=rate(fp, fp + tn), coverage=rate(n, total),
    )


def prior_predictions(inventory, metadata_hash, directory, method, prediction, error):
    raw = pd.read_csv(directory / "predictions.csv").sort_values("filename").reset_index(drop=True)
    manifest = pd.read_csv(directory / "input_md5.csv").set_index("path")["md5"]
    assert all(manifest["vlgranger_test_data/" + r.filename] == r.md5
               for r in inventory.itertuples())
    assert manifest["vlgranger_test_data/dataset_metadata.json"] == metadata_hash
    pd.testing.assert_frame_equal(raw[KEYS], inventory[KEYS])
    rows = raw[["filename", prediction, error]].rename(columns={prediction: "predicted", error: "error"})
    return rows.assign(method=method, source=str(directory / "predictions.csv"))


def build_predictions(inventory, metadata_hash):
    nb = pd.read_csv(OUT / "notebook_predictions.csv").assign(source="bandpass-granger.ipynb")
    cached = pd.read_csv("domain_informed_results.csv").set_index("filename")
    mb = nb.method.eq("MB-VLGC")
    if cached.index.is_unique and set(cached.index) == set(inventory.filename):
        ordered = cached.loc[inventory.filename]
        current = nb[mb].set_index("filename").loc[inventory.filename, "predicted"]
        if (ordered.dataset_type.to_numpy() == inventory.regime.to_numpy()).all() and (
            ordered.expected.to_numpy() == inventory.actual.to_numpy()
        ).all() and current.notna().all() and (current == ordered.predicted).all():
            nb.loc[mb, "predicted"] = nb.loc[mb, "filename"].map(cached.predicted)
            nb.loc[mb, "source"] = "domain_informed_results.csv (verified by notebook rerun)"
    r = pd.read_csv(OUT / "r_predictions.csv").assign(source="simulated_dataset.r calls")
    bc = prior_predictions(inventory, metadata_hash, BC, "GG (analytical BC)", "bc_predicted", "bc_error")
    bs = prior_predictions(inventory, metadata_hash, AUDIT, "GG (bootstrap)", "bootstrap_predicted",
                           "bootstrap_error")
    rows = pd.concat([nb, r, bc, bs], ignore_index=True)
    assert len(rows) == len(inventory) * len(METHODS)
    assert set(rows.method) == set(METHODS) and not rows.duplicated(["filename", "method"]).any()
    assert set(rows.predicted.dropna()) <= {True, False}
    assert rows.predicted.isna().equals(rows.error.notna())
    predictions = inventory.merge(rows, on="filename", how="inner", validate="one_to_many")
    assert len(predictions) == len(rows)
    assert predictions.groupby("method").size().eq(len(inventory)).all()
    predictions["method"] = pd.Categorical(predictions.method, METHODS, ordered=True)
    return predictions.sort_values(["filename", "method"])


def make_tables(predictions, inventory):
    available = predictions.pivot(index="filename", columns="method", values="predicted").notna()
    matched = available.all(axis=1)
    eligibility = inventory[KEYS].copy()
    eligibility["table_i"] = eligibility.regime.isin(["multifreq", "random"])
    eligibility["matched_all_methods"] = eligibility.filename.map(matched)
    save(eligibility, "matched_subset_membership.csv")
    counts = []
    for table, benchmark in (("I", eligibility[eligibility.table_i]), ("II", eligibility)):
        for scope, cases in (("available", benchmark), ("matched", benchmark[benchmark.matched_all_methods])):
            subset = predictions[predictions.filename.isin(cases.filename)]
            for method in METHODS:
                rows = subset[subset.method == method]
                for regime in ["pooled", *REGIMES]:
                    block = rows if regime == "pooled" else rows[rows.regime == regime]
                    benchmark_n = len(benchmark) if regime == "pooled" else sum(benchmark.regime == regime)
                    if benchmark_n == 0:
                        continue
                    counts.append(dict(table=table, scope=scope, method=method, regime=regime,
                                       n_benchmark=benchmark_n, n_excluded_by_matching=benchmark_n - len(block),
                                       **score(block)))
    counts = pd.DataFrame(counts)
    save(counts, "confusion_counts.csv")
    for scope, suffix in (("available", ""), ("matched", "_matched")):
        first = counts[(counts.table == "I") & (counts.scope == scope) & (counts.regime == "pooled")]
        save(first[["method", "accuracy", "precision", "recall", "binary_f1", "macro_f1", "coverage"]],
             f"table_i{suffix}.csv")
        second = counts[(counts.table == "II") & (counts.scope == scope)]
        pooled = second[second.regime == "pooled"].set_index("method")
        regimes = second[second.regime != "pooled"].pivot(index="method", columns="regime", values="accuracy")
        table = regimes.reindex(index=METHODS, columns=list(REGIMES)).rename(columns=REGIMES)
        table["overall_accuracy"] = pooled.accuracy
        table["macro_f1"] = pooled.macro_f1
        table["coverage"] = pooled.coverage
        save(table.rename_axis("method").reset_index(), f"table_ii{suffix}.csv")
    return eligibility, counts


def summarize():
    inventory, metadata_hash = freeze()
    pd.testing.assert_frame_equal(inventory, pd.read_csv(OUT / "dataset_hashes.csv"))
    predictions = build_predictions(inventory, metadata_hash)
    save(predictions, "predictions.csv")
    eligibility, counts = make_tables(predictions, inventory)
    missing = predictions[predictions.predicted.isna()]
    save(missing[["filename", "regime", "actual", "method", "error", "source"]], "failures.csv")

    notebook_cfg = json.loads((OUT / "notebook_config.json").read_text())
    config = {
        "benchmark": {"n": len(inventory), "regime_counts": inventory.regime.value_counts().to_dict(),
                      "data_md5_manifest": "dataset_hashes.csv", "metadata_md5": metadata_hash},
        "platform": platform.platform(),
        "source_and_prior_artifact_md5": {str(p): hashlib.md5(p.read_bytes()).hexdigest() for p in CONFIG_SOURCES},
        "methods": METHODS,
        "notebook": notebook_cfg,
        "R": {
            "source": "simulated_dataset.r lines 57–79, excluding Granger–Geweke",
            "session": "r_execution.log",
            "GC": "GrangerFunc(Y=Y, X=X, maxLag=25), XgCsY; installed automatic lag default retained",
            "VLGC": "VLGrangerFunc(Y=Y, X=X, maxLag=25), XgCsY",
            "TE": "transfer_entropy(x=X, y=Y, nboot=0, quiet=TRUE), non-NA forward/reverse ratio > 1",
            "VLTE": "VLTransferEntropy(Y=Y, X=X, maxLag=25), XgCsY_trns",
            "rng": "Mersenne-Twister / Inversion / Rejection",
            "seed": "20261206 + 2 * one-based sorted file index for TE; plus 1 for VLTE",
        },
        "GG_analytical": json.loads((BC / "config.json").read_text()),
        "GG_bootstrap": json.loads((AUDIT / "config.json").read_text()),
        "scoring": {
            "Table I": "multifreq and random pooled, 150 files",
            "Table II": "all 240 files pooled, with regime accuracies",
            "positive": "X causes Y in MAT metadata",
            "available": "per-method metrics conditional on scored predictions",
            "matched": "all listed methods succeeded on the same files; coverage denominator is matched N",
            "zero_denominators": "class precision/recall/F1 uses zero on a scored set; empty scored set is NA",
            "macro_f1": "(positive-class F1 + negative-class F1) / 2",
        },
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    n_matched = int(eligibility.matched_all_methods.sum())
    n_matched_i = int((eligibility.matched_all_methods & eligibility.table_i).sum())
    print(f"Verified 240 dataset hashes and both GG provenance manifests after execution.")
    print(f"Saved {len(predictions)} individual predictions ({len(missing)} missing).")
    print("MB-VLGC prediction source:", predictions.loc[predictions.method == "MB-VLGC", "source"].unique())
    print(f"Common coverage: Table I {n_matched_i}/150; Table II {n_matched}/240.")
    print("\nMissing predictions by regime and method:")
    print(missing.groupby(["method", "regime"], observed=True).size().to_string())
    print("\nTable II conditional metrics and counts:")
    print(counts[(counts.table == "II") & (counts.scope == "available") &
                 (counts.regime == "pooled")].to_string(index=False))
    print("\nDistinct errors are recorded with affected filenames in failures.csv.")
    print("The initial notebook launch failed to pickle a worker input and was retried with ordinary tuples.")
    print("See notebook_initial.log for that resolved execution failure and changelog.txt for the changes.")
    print("Source notebooks and baseline scripts were read only. Both GG audits were reused.")


if __name__ == "__main__":
    summarize()
