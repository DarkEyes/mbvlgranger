"""Regenerate A2 historical metrics from saved rows and aggregate sources."""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
import re

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
REGIMES = {"basic": 30, "variable": 30, "broadband": 30, "multifreq": 30, "random": 120}
FILTERS = ("butter_zerophase", "fir_zerophase", "fir_minphase")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(filename):
    with (EVIDENCE / filename).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def unique_index(rows, key):
    index = {row[key]: row for row in rows}
    check(len(index) == len(rows), f"Duplicate {key}")
    return index


def boolean(value):
    return {"True": True, "False": False}[value]


def score(tp, fn, tn, fp, actual=None, predicted=None):
    if actual is None:
        # Expand aggregate counts only to cross-check the metric definitions.
        actual = [1] * (tp + fn) + [0] * (tn + fp)
        predicted = [1] * tp + [0] * fn + [0] * tn + [1] * fp
    check(confusion_matrix(actual, predicted, labels=[False, True]).tolist() == [[tn, fp], [fn, tp]],
          "scikit-learn confusion counts differ")
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    accuracy = (tp + tn) / (tp + fn + tn + fp)
    binary_f1 = 2 * tp / (2 * tp + fp + fn)
    negative_f1 = 2 * tn / (2 * tn + fp + fn)
    macro_f1 = (binary_f1 + negative_f1) / 2
    comparisons = (
        (sensitivity, recall_score(actual, predicted)),
        (specificity, recall_score(actual, predicted, pos_label=0)),
        (accuracy, accuracy_score(actual, predicted)),
        (binary_f1, f1_score(actual, predicted, average="binary")),
        (macro_f1, f1_score(actual, predicted, average="macro", labels=[0, 1])),
    )
    check(all(isclose(a, b, abs_tol=1e-12) for a, b in comparisons), "scikit-learn metric mismatch")
    return dict(tp=tp, fn=fn, tn=tn, fp=fp, n_scored=tp+fn+tn+fp,
                accuracy=accuracy, sensitivity=sensitivity, specificity=specificity,
                fpr=fp/(fp+tn), binary_f1=binary_f1, negative_f1=negative_f1, macro_f1=macro_f1)


def summary(name, hits, totals, evidence, actual=None, predicted=None):
    tp = sum(hits[k] for k in totals if k != "random")
    fn = sum(totals[k] for k in totals if k != "random") - tp
    tn = hits["random"]
    fp = totals["random"] - tn
    return dict(configuration=name, basis=evidence, n_expected=sum(totals.values()),
                regime_totals=totals, regime_correct=hits, multifreq_accuracy=hits["multifreq"]/totals["multifreq"],
                **score(tp, fn, tn, fp, actual, predicted))


def archived_predictions(filename, name, members):
    rows = unique_index(read_csv(filename), "filename")
    check(rows.keys() == members.keys(), f"Missing or extra cases in {filename}")
    hits = Counter()
    actual = []
    predicted = []
    for case, row in rows.items():
        regime = members[case]["regime"]
        y, p = boolean(row["expected"]), boolean(row["predicted"])
        check(row["dataset_type"] == regime and y == (regime != "random"),
              f"Bad label for {case} in {filename}")
        check(boolean(row["correct"]) == (y == p), f"Bad accuracy flag for {case}")
        if "bands" in row:
            bands = ast.literal_eval(row["bands"])
            check(bands == EXPECTED_DOMAIN_BANDS.get(regime), f"Bad archived band routing for {case}")
        else:
            check(p == (float(row["p_value"]) <= 0.05), f"Bad Fisher decision for {case}")
        hits[regime] += int(y == p)
        actual.append(y)
        predicted.append(p)
    totals = dict(Counter(row["regime"] for row in members.values()))
    return summary(name, dict(hits), totals, filename, actual, predicted)


EXPECTED_DOMAIN_BANDS = {
    "broadband": {"signal": (1, 80), "other": (81, 160)},
    "multifreq": {"band_10hz": (1, 20), "band_40hz": (20, 60), "band_80hz": (60, 100)},
}


def counts_from_rates(rates, digits=None):
    hits = {}
    for regime, rate in rates.items():
        n = REGIMES[regime]
        if digits is None:
            matches = [k for k in range(n + 1) if isclose(k/n, rate, abs_tol=1e-12)]
        else:
            matches = [k for k in range(n + 1) if f"{k/n:.{digits}f}" == rate]
        check(len(matches) == 1, f"No unique count for {regime}: {rate} of {n}")
        hits[regime] = matches[0]
    return hits


def fixed_sweep():
    source = (EVIDENCE / "june03-cell23-output.txt").read_text()
    backup = unique_index(read_csv("band_config_comparison.csv"), "config_name")
    other_export = unique_index(read_csv("best_per_dataset_results.csv"), "")
    rows = []
    other_rows = []
    for name, raw in re.findall(r"(?m)^\[\d+/10\] Testing: (\w+)\n  Results: (\{[^\n]+\})", source):
        rates = ast.literal_eval(raw.replace("np.float64(", "").replace(")", ""))
        check(rates.keys() == REGIMES.keys(), f"Unexpected regime keys for {name}")
        row = summary(name, counts_from_rates(rates), REGIMES, "June 3 cell 23 stdout")
        if re.fullmatch(r"2band_\d+", name):
            csv_key = name.replace("2band_", "2band_split")
        else:
            csv_key = {"EEG_6band": "EEG_6bands", "3band_multifreq": "3band_multifreq_aligned"}.get(name, name)
        aggregate = backup[csv_key]
        for regime, rate in rates.items():
            check(isclose(float(aggregate[regime + "_acc"]), rate), f"Aggregate regime mismatch: {name}/{regime}")
        for metric, original in (("accuracy", "accuracy"), ("binary_f1", "f1"), ("fpr", "fp_rate")):
            check(isclose(row[metric], float(aggregate[original])), f"Aggregate metric mismatch: {name}/{metric}")
        rows.append(row)
        other_rates = {regime: float(other_export[name][regime]) for regime in REGIMES}
        other_rows.append(summary(name, counts_from_rates(other_rates), REGIMES,
                                  "Different best_per_dataset_results.csv export"))
    check(len(rows) == len(backup) == len(other_rows) == 10, "Incomplete fixed sweep evidence")
    return rows, other_rows


def archived_table4():
    tex = (EVIDENCE / "ecml-table4.tex").read_text()
    keys = {"Fixed-lag": "basic", "Variable-lag": "variable", "Spectrally rich": "broadband",
            "Multi-frequency": "multifreq", "Random Noise": "random"}
    rates = {method: {} for method in FILTERS}
    for label, values in re.findall(r"(?m)^(Fixed-lag|Variable-lag|Spectrally rich|Multi-frequency|Random Noise)([^\n]+)", tex):
        for method, value in zip(FILTERS, re.findall(r"\d\.\d{3}", values), strict=True):
            rates[method][keys[label]] = value
    legacy_f1 = re.search(r"(?m)^.*Macro-F1.*$", tex).group()
    results = []
    for method, old_f1 in zip(FILTERS, re.findall(r"\d\.\d{3}", legacy_f1), strict=True):
        check(rates[method].keys() == REGIMES.keys(), f"Missing historical regime cells for {method}")
        row = summary(method, counts_from_rates(rates[method], digits=3), REGIMES,
                      "Reconstructed from archived ECML Table 4 regime rates and stated denominators")
        check(f'{row["binary_f1"]:.3f}' == old_f1, f"Legacy F1 does not match positive-class F1 for {method}")
        results.append(row)
    return results


def validate_archived_summary(row, saved):
    for metric in ("accuracy", "recall", "f1", "fp_rate", "multifreq_acc"):
        field = {"recall": "sensitivity", "f1": "binary_f1", "fp_rate": "fpr",
                 "multifreq_acc": "multifreq_accuracy"}.get(metric, metric)
        check(isclose(row[field], float(saved[metric])), f"Archived {metric} mismatch: {row['configuration']}")
    precision = row["tp"] / (row["tp"] + row["fp"])
    check(isclose(precision, float(saved["precision"])), "Archived precision mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSON output file")
    args = parser.parse_args()

    manifest = json.loads((EVIDENCE / "source-hashes.json").read_text())
    for filename, expected in manifest["evidence_files"].items():
        observed = hashlib.sha256((EVIDENCE / filename).read_bytes()).hexdigest()
        check(observed == expected, f"Evidence hash mismatch: {filename}")
    members = unique_index(read_csv("dataset_hashes.csv"), "filename")
    check(Counter(row["regime"] for row in members.values()) == REGIMES, "Unexpected historical inventory")
    domain = archived_predictions("domain_informed_results.csv", "domain_informed", members)
    validate_archived_summary(domain, read_csv("domain_informed_metrics.csv")[0])
    table4 = archived_table4()
    check(table4[0]["regime_correct"] == domain["regime_correct"], "Butterworth Table 4 disagrees with cell 33")
    table4[0] = dict(domain, configuration=FILTERS[0])

    target = {case: row for case, row in members.items() if row["regime"] in ("multifreq", "random")}
    saved_metrics = unique_index(read_csv("filter_sensitivity_summary.csv"), "filter")
    filtered = []
    for method in FILTERS:
        row = archived_predictions(f"filter_sensitivity_{method}.csv", method, target)
        saved = saved_metrics[method]
        check(row["regime_totals"] == {"multifreq": int(saved["n_multifreq"]), "random": int(saved["n_controls"])},
              f"Archived coverage mismatch for {method}")
        validate_archived_summary(row, saved)
        filtered.append(row)

    fixed, other = fixed_sweep()
    fixed_index = {row["configuration"]: row for row in fixed}
    results = {
        "table3": [fixed_index["2band_60"], fixed_index["EEG_6band"], domain],
        "table4": table4,
        "cell35_filtered_controls": filtered,
        "june03_fixed_sweep": fixed,
        "unmatched_fixed_sweep_export": other,
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(results, output, indent=2, allow_nan=False)
        output.write("\n")
    print("Verified evidence hashes, historical membership, saved metrics and scikit-learn agreement.")


if __name__ == "__main__":
    main()
