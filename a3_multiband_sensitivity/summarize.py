"""Apply both aggregation rules to each verified triplet and score the same cases."""
from collections import Counter
from itertools import combinations, product
import math

import numpy as np
import pandas as pd
from scipy.stats import chi2

from run import ALPHA, BANDS, COHORTS, HERE, MODES, SEARCH, read_csv

CELLS = tuple((mode, method) for method, mode in product(("Fisher", "Bonferroni"), MODES))
REGIMES = {"multifreq": "Fixed multi-frequency", "multifreq_variable": "Variable multi-frequency",
           "random": "Independent controls", "all": "All cases"}


def aggregate(inputs, bands):
    assert not bands.duplicated(["filename", "search_mode", "band"]).any()
    assert len(bands) == len(inputs) * len(MODES) * len(BANDS)
    indexed = bands.set_index(["filename", "search_mode", "band"])
    for case in inputs.itertuples(index=False):
        for mode in MODES:
            group = indexed.loc[(case.filename, mode), :].reindex(BANDS)
            assert group.input_sha256.eq(case.sha256).all() and group.actual.eq(case.actual).all()
            usable = group.status.eq("ok") & group.p_value.between(0, 1) & np.isfinite(group.p_value)
            p_values = group.p_value[usable].to_numpy()
            complete = len(p_values) == len(BANDS)
            if complete:
                with np.errstate(divide="ignore"):
                    statistic = -2 * np.log(p_values).sum()
                fisher_p = float(chi2.sf(statistic, 2 * len(BANDS)))
                assert (fisher_p <= ALPHA) == (1 - chi2.cdf(statistic, 2 * len(BANDS)) <= ALPHA)
                bonferroni_p = min(1.0, len(BANDS) * float(p_values.min()))
            else:
                fisher_p = bonferroni_p = None
            for method, p in (("Fisher", fisher_p), ("Bonferroni", bonferroni_p)):
                yield dict(filename=case.filename, regime=case.regime, actual=case.actual,
                           input_sha256=case.sha256, search_mode=mode, aggregation=method,
                           n_valid_bands=len(p_values), unavailable_bands=" | ".join(group.index[~usable]),
                           status="ok" if complete else "failed", combined_p_value=p,
                           predicted=(p <= ALPHA if complete else None))


def fraction(num, den):
    return num / den if den else math.nan


def score(decisions):
    for mode, method in CELLS:
        panel = decisions[(decisions.search_mode == mode) & (decisions.aggregation == method)]
        complete = panel[panel.status == "ok"]
        counts = Counter(zip(complete.actual, complete.predicted))
        tp, tn, fp, fn = (counts[k] for k in ((True, True), (False, False), (False, True), (True, False)))
        fixed = complete[complete.regime == "multifreq"]
        var = complete[complete.regime == "multifreq_variable"]
        assert len(panel) == sum(COHORTS.values()) and len(complete) == tp + tn + fp + fn
        error = fp + fn
        macro_f1 = (fraction(2 * tp, 2 * tp + error) + fraction(2 * tn, 2 * tn + error)) / 2
        yield dict(search_mode=mode, aggregation=method,
                   fixed_tp=int(fixed.predicted.sum()), fixed_scored=len(fixed), fixed_expected=COHORTS["multifreq"],
                   fixed_recall=fraction(int(fixed.predicted.sum()), len(fixed)),
                   variable_tp=int(var.predicted.sum()), variable_scored=len(var), variable_expected=COHORTS["multifreq_variable"],
                   variable_recall=fraction(int(var.predicted.sum()), len(var)), tp=tp, tn=tn, fp=fp, fn=fn,
                   specificity=fraction(tn, tn + fp), false_positive_rate=fraction(fp, tn + fp),
                   controls_scored=tn + fp, controls_expected=COHORTS["random"],
                   accuracy=fraction(tp + tn, len(complete)), macro_f1=macro_f1,
                   decisions=len(complete), expected=len(panel), coverage=fraction(len(complete), len(panel)),
                   failures=len(panel) - len(complete), invalid_band_rows=int((len(BANDS) - panel.n_valid_bands).sum()))


def paired(decisions):
    wide = decisions.pivot(index=["regime", "filename"], columns=["search_mode", "aggregation"], values="predicted")
    counts, changed = [], []
    for left, right in combinations(CELLS, 2):
        factor = "aggregation" if left[0] == right[0] else "search" if left[1] == right[1] else "both"
        a, b = wide[left], wide[right]
        for regime in REGIMES:
            include = np.asarray(wide.index.get_level_values("regime") == regime) if regime != "all" else np.ones(len(wide), dtype=bool)
            common = include & a.notna() & b.notna()
            left_only = common & a.eq(True) & b.eq(False)
            right_only = common & a.eq(False) & b.eq(True)
            tag = dict(factor=factor, left_search=left[0], left_aggregation=left[1],
                       right_search=right[0], right_aggregation=right[1])
            counts.append(dict(**tag, regime=regime, expected=int(include.sum()), paired=int(common.sum()),
                               unpaired=int(include.sum() - common.sum()), left_only=int(left_only.sum()),
                               right_only=int(right_only.sum()), disagreements=int(left_only.sum() + right_only.sum()),
                               both_reject=int((common & a.eq(True) & b.eq(True)).sum()),
                               neither_reject=int((common & a.eq(False) & b.eq(False)).sum())))
            if regime != "all":
                for (_, fname) in wide.index[left_only | right_only]:
                    changed.append(dict(**tag, regime=regime, filename=fname,
                                        rejecting_side="left" if left_only.loc[regime, fname] else "right"))
    return pd.DataFrame(counts), pd.DataFrame(changed)


def verify(inputs, bands, decisions):
    controls = bands[bands.evidence == "new_filtered_control"]
    assert len(controls) == 900 and len(bands) - len(controls) == 360
    complete = controls[controls.status == "ok"]
    sameness = complete.groupby(["filename", "band"])[["filtered_x_sha256", "filtered_y_sha256", "regression_order"]]
    assert sameness.nunique().le(1).all().all()

    archive = read_csv(SEARCH / "results/predictions.csv").set_index("filename")
    positives = decisions[(decisions.actual) & decisions.aggregation.eq("Fisher") & decisions.status.eq("ok")]
    for mode, suffix in (("signed", "signed"), ("nonnegative", "restricted")):
        pred = positives[positives.search_mode == mode].set_index("filename")
        archived = archive.loc[pred.index]
        np.testing.assert_array_equal(pred.predicted, archived[f"predicted_{suffix}"])
        np.testing.assert_allclose(pred.combined_p_value, archived[f"p_value_{suffix}"], atol=2e-15, rtol=1e-12)
    assert len(decisions) == len(inputs) * len(CELLS)
    assert decisions.groupby(["filename", "search_mode"]).n_valid_bands.nunique().eq(1).all()
    return dict(archive_fisher_decisions=len(positives), matching_control_filter_triplets=int(sameness.size().eq(2).sum()))


def main():
    inputs = read_csv(HERE / "input_hashes.csv")
    bands = pd.concat([read_csv(HERE / "archived_positive_bands.csv"), read_csv(HERE / "new_control_bands.csv")], ignore_index=True)
    bands = bands.sort_values(["filename", "search_mode", "band"])
    decisions = pd.DataFrame(aggregate(inputs, bands))
    checks = verify(inputs, bands, decisions)
    metrics = pd.DataFrame(score(decisions))
    disagreements, changed = paired(decisions)

    bands.to_csv(HERE / "band_pvalues.csv", index=False)
    decisions.to_csv(HERE / "case_decisions.csv", index=False)
    metrics.to_csv(HERE / "metrics.csv", index=False)
    disagreements.to_csv(HERE / "paired_disagreements.csv", index=False)
    changed.to_csv(HERE / "disagreeing_cases.csv", index=False)
    bands[bands.status != "ok"].to_csv(HERE / "band_failures.csv", index=False)
    print(f"Checked {checks['archive_fisher_decisions']} archived Fisher decisions and aggregate p-values.")
    print(f"Checked identical signed/nonnegative filtered signals and orders in {checks['matching_control_filter_triplets']}/450 control×band pairs.")
    print(metrics.to_string(index=False))
    print(disagreements.to_string(index=False))


if __name__ == "__main__":
    main()
