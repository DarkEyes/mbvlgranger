"""Regenerate A3 summaries from the archived lag and band predictions."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations, product
import json
from math import exp, inf, isclose, isfinite, log
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
MODES = ("signed", "nonnegative")
PANELS = tuple((mode, method) for method, mode in product(("Fisher", "Bonferroni"), MODES))


def read(folder, name):
    with (HERE / folder / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def configuration(folder):
    return json.loads((HERE / folder / "configuration.json").read_text())


def indexed(rows, *columns):
    result = {tuple(row[k] for k in columns): row for row in rows}
    assert len(result) == len(rows), f"Duplicate evidence for {columns}"
    return result


def verify_hashes():
    digests = json.loads((HERE / "evidence_sha256.json").read_text())
    for relative, digest in digests.items():
        assert hashlib.sha256((HERE / relative).read_bytes()).hexdigest() == digest, relative


def lag_table():
    config = configuration("lag")
    cases = indexed(read("lag", "input_hashes.csv"), "filename")
    saved = indexed(read("lag", "archived_characteristic_lags.csv"), "filename", "search_mode", "frequency_hz")
    assert len(cases) == config["n_realizations"] == 30
    assert len(saved) == len(cases) * len(MODES) * len(config["bands"])
    table = []
    for hz, band in config["bands"].items():
        lo, hi = band["effective_hz"]
        truth = band["true_lag_samples"]
        row = dict(band_low_hz=str(lo), band_high_hz=str(hi), true_lag=str(truth))
        for mode in MODES:
            lags = []
            for (filename,), source in cases.items():
                value = saved[filename, mode, hz]
                assert value["input_sha256"] == source["sha256"]
                assert int(value["n_valid"]) == int(source["n"]) - 50 and int(value["true_lag"]) == truth
                lags.append(float(value["characteristic_lag"]))
            for metric, values in (("lag", lags), ("error", [abs(x - truth) for x in lags])):
                row[f"{mode}_{metric}_mean"] = f"{mean(values):.2f}"
                row[f"{mode}_{metric}_sd"] = f"{stdev(values):.2f}"
        table.append(row)
    assert table == read("lag", "approved_table5.csv")
    return table


def multiband_predictions(cases):
    config = configuration("multiband")
    assert Counter(v["regime"] for v in cases.values()) == config["cohorts"]
    assert config["alpha"] == 0.05 and len(config["requested_bands_hz"]) == 3
    fits = indexed(read("multiband", "band_pvalues.csv"), "filename", "search_mode", "band")
    archived = indexed(read("multiband", "case_decisions.csv"), "filename", "search_mode", "aggregation")
    assert len(fits) == 1260 and len(archived) == 840
    panels = defaultdict(dict)
    decisions = []
    for (filename,), case in cases.items():
        for mode in MODES:
            ps = []
            for band, requested in config["requested_bands_hz"].items():
                fit = fits[filename, mode, band]
                assert fit["input_sha256"] == case["sha256"] and fit["status"] == "ok", fit
                assert (fit["regime"], fit["actual"]) == (case["regime"], case["actual"])
                assert [float(fit[f"requested_{edge}_hz"]) for edge in ("low", "high")] == requested
                assert [float(fit[f"effective_{edge}_hz"]) for edge in ("low", "high")] == config["effective_bands_hz"][band]
                p = float(fit["p_value"])
                assert 0 <= p <= 1, fit
                ps.append(p)
            # Fisher's chi-square survival function for six degrees of freedom.
            half_stat = -sum(log(p) for p in ps) if min(ps) > 0 else inf
            fisher = exp(-half_stat) * (1 + half_stat + half_stat ** 2 / 2) if isfinite(half_stat) else 0.0
            for method, p in (("Fisher", fisher), ("Bonferroni", min(1.0, 3 * min(ps)))):
                expected = archived[filename, mode, method]
                assert expected["status"] == "ok" and expected["n_valid_bands"] == "3"
                assert expected["input_sha256"] == case["sha256"]
                assert isclose(p, float(expected["combined_p_value"]), rel_tol=1e-12, abs_tol=1e-15)
                predicted = p <= config["alpha"]
                assert str(predicted) == expected["predicted"]
                decisions.append(dict(expected, combined_p_value=p, predicted=predicted))
                panels[mode, method][filename] = predicted
    return panels, decisions


def multiband_metrics(cases, panels):
    expected = indexed(read("multiband", "metrics.csv"), "search_mode", "aggregation")
    rows = []
    for key in PANELS:
        panel = panels[key]
        confusion = Counter((case["actual"] == "True", panel[name]) for (name,), case in cases.items())
        tp, tn, fp, fn = (confusion[k] for k in ((True, True), (False, False), (False, True), (True, False)))
        fixed, variable = ([panel[name] for (name,), case in cases.items() if case["regime"] == regime]
                           for regime in ("multifreq", "multifreq_variable"))
        total, error = len(panel), fp + fn
        row = dict(search_mode=key[0], aggregation=key[1], fixed_tp=sum(fixed), fixed_scored=len(fixed),
                   fixed_expected=30, fixed_recall=mean(fixed), variable_tp=sum(variable),
                   variable_scored=len(variable), variable_expected=30, variable_recall=mean(variable),
                   tp=tp, tn=tn, fp=fp, fn=fn, specificity=tn/(tn+fp), false_positive_rate=fp/(tn+fp),
                   controls_scored=tn+fp, controls_expected=150, accuracy=(tp+tn)/total,
                   macro_f1=(2*tp/(2*tp+error)+2*tn/(2*tn+error))/2, decisions=total, expected=210,
                   coverage=total/210, failures=210-total, invalid_band_rows=0)
        for k, value in row.items():
            reference = expected[key][k]
            assert (value == reference if isinstance(value, str) else
                    isclose(value, float(reference), rel_tol=1e-12, abs_tol=1e-15)), (key, k)
        rows.append(row)
    return rows


def paired_disagreements(cases, panels):
    expected = indexed(read("multiband", "paired_disagreements.csv"),
                       "left_search", "left_aggregation", "right_search", "right_aggregation", "regime")
    rows = []
    for left, right in combinations(PANELS, 2):
        a, b = panels[left], panels[right]
        factor = "aggregation" if left[0] == right[0] else "search" if left[1] == right[1] else "both"
        for regime in ("multifreq", "multifreq_variable", "random", "all"):
            names = [name for (name,), case in cases.items() if regime in ("all", case["regime"])]
            cells = Counter((a[name], b[name]) for name in names)
            l, r = cells[True, False], cells[False, True]
            row = dict(factor=factor, left_search=left[0], left_aggregation=left[1], right_search=right[0],
                       right_aggregation=right[1], regime=regime, expected=len(names), paired=len(names),
                       unpaired=0, left_only=l, right_only=r, disagreements=l+r, both_reject=cells[True, True],
                       neither_reject=cells[False, False])
            assert {k: str(v) for k, v in row.items()} == expected[*left, *right, regime]
            rows.append(row)
    return rows


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write regenerated CSVs to a separate directory")
    args = parser.parse_args()
    verify_hashes()
    table = lag_table()
    cases = indexed(read("multiband", "input_hashes.csv"), "filename")
    panels, decisions = multiband_predictions(cases)
    metrics = multiband_metrics(cases, panels)
    pairs = paired_disagreements(cases, panels)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, rows in (("table5.csv", table), ("multiband_decisions.csv", decisions),
                           ("multiband_metrics.csv", metrics), ("paired_disagreements.csv", pairs)):
            write(args.out / name, rows)
    print("Verified all 12 Table 5 estimates and errors (mean and sample SD) from 180 archived lag predictions.")
    print("Verified 840 multi-band decisions, all four metric columns and 24 paired summaries from 1,260 archived p-values.")


if __name__ == "__main__":
    main()
