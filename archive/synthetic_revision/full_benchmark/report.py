"""Assemble predictions and produce the revised benchmark and paired comparisons."""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "mb_vlgc_benchmark")
from summarize import score

from prepare import OUT, METHODS

KEYS = ["cohort","filename","method"]
VARIANTS = [
    ("MB-VLGC","MB-VLGC (original)","MB-VLGC (inclusive DTW)"),
    ("VLGC","VLGC (original)","VLGC (corrected)"),
]
REGIMES = ["basic","variable","broadband","multifreq","multifreq_variable","random"]
LABELS = dict(zip(REGIMES,["fixed_lag","variable_lag","spectrally_rich",
                          "multi_frequency_fixed","multi_frequency_variable","independent_noise"]))
NEGATIVE = "random"
TABLE_I = {
    "multi_frequency_fixed": ("multifreq",NEGATIVE),
    "multi_frequency_variable": ("multifreq_variable",NEGATIVE),
    "multi_frequency_pooled": ("multifreq","multifreq_variable",NEGATIVE),
}


def read(name):
    return pd.read_csv(OUT/name)


def save(frame,name):
    frame.to_csv(OUT/name,index=False,na_rep="NA")


def assemble():
    inputs = read("inputs.csv")
    jobs = read("jobs.csv")
    prior = read("reused_predictions.csv")
    new = pd.concat([read("python_predictions.csv"),read("r_predictions.csv"),
                     read("bootstrap_predictions.csv")],ignore_index=True)
    assert not new.duplicated(KEYS).any()
    assert len(new) == len(jobs) and set(map(tuple,new[KEYS].values)) == set(map(tuple,jobs[KEYS].values))
    assert not prior.duplicated(KEYS).any()
    rows = pd.concat([prior,new],ignore_index=True)
    assert not rows.duplicated(KEYS).any()
    assert rows.predicted.isna().equals(rows.error.notna())
    assert set(rows.predicted.dropna()) <= {True,False}
    results = inputs.merge(rows,on=KEYS[:2],validate="one_to_many")
    assert len(results) == 330*len(METHODS)
    assert results.groupby(KEYS[:2]).method.nunique().eq(len(METHODS)).all()
    for r in inputs.itertuples():
        assert hashlib.md5(Path(r.path).read_bytes()).hexdigest() == r.md5
    return results


def score_groups(predictions, membership):
    counts = []
    for table, panels in (("I",TABLE_I),("II",{"comprehensive":tuple(REGIMES)})):
        for label, regimes in panels.items():
            panel = predictions[predictions.regime.isin(regimes)]
            for scope in ("available","all_method_matches"):
                subset = panel if scope == "available" else panel[panel.filename.map(membership)]
                for method in METHODS:
                    for regime in ("pooled",*regimes):
                        base = panel[panel.method.eq(method)]
                        case = subset[subset.method.eq(method)]
                        if regime != "pooled":
                            base = base[base.regime.eq(regime)]
                            case = case[case.regime.eq(regime)]
                        counts.append(dict(table=table,panel=label,scope=scope,regime=regime,method=method,
                                           n_benchmark=len(base),excluded_by_matching=len(base)-len(case),
                                           **score(case)))
    return pd.DataFrame(counts)


def paper_tables(counts):
    for scope, suffix in (("available",""),("all_method_matches","_matched")):
        matching = counts[counts.scope.eq(scope)]
        first = matching[matching.table.eq("I") & matching.regime.eq("pooled")]
        save(first[["panel","method","accuracy","precision","recall","binary_f1","macro_f1","coverage",
                    "n_benchmark","n_total","n_scored"]],f"table_i{suffix}.csv")
        second = matching[matching.table.eq("II")]
        accuracy = second[second.regime.ne("pooled")].pivot(index="method",columns="regime",values="accuracy")
        accuracy = accuracy.reindex(index=METHODS,columns=REGIMES).rename(columns=LABELS)
        pooled = second[second.regime.eq("pooled")].set_index("method")
        for metric in ("accuracy","binary_f1","macro_f1","coverage","n_benchmark","n_total","n_scored"):
            accuracy["overall_accuracy" if metric=="accuracy" else metric] = pooled[metric]
        save(accuracy.rename_axis("method").reset_index(),f"table_ii{suffix}.csv")


def pair_change(frame, before, after, truth):
    present = frame[before].notna() & frame[after].notna()
    a = frame.loc[present,before].eq(truth.loc[present])
    b = frame.loc[present,after].eq(truth.loc[present])
    n = len(a)
    return dict(n_total=len(frame),n_paired=n,missing_pairs=len(frame)-n,
                both_correct=int((a&b).sum()), gained=int((~a&b).sum()), lost=int((a&~b).sum()),
                both_wrong=int((~a&~b).sum()), before_accuracy=a.mean(), after_accuracy=b.mean(),
                accuracy_delta=b.mean()-a.mean())


def comparisons(results):
    revised = results[results.cohort.eq("revised")]
    original = results[results.cohort.eq("canonical_variable")]
    variant_rows = []
    for cohort, frame in (("revised",revised),("canonical_variable",original)):
        index = frame[["filename","actual","regime"]].drop_duplicates().set_index("filename")
        wide = frame.pivot(index="filename",columns="method",values="predicted").join(index)
        for label,before,after in VARIANTS:
            for regime in ["pooled",*wide.regime.unique()]:
                rows = wide if regime=="pooled" else wide[wide.regime.eq(regime)]
                variant_rows.append(dict(cohort=cohort,regime=regime,family=label,before=before,after=after,
                                         **pair_change(rows,before,after,rows.actual)))
    save(pd.DataFrame(variant_rows),"implementation_comparison.csv")

    pair = results[results.regime.eq("variable")].pivot(
        index=["filename","method"],columns="cohort",values="predicted").reset_index()
    assert pair.filename.nunique() == 30
    save(pair,"variable_lag_pairs.csv")
    table = []
    for method in METHODS:
        rows = pair[pair.method.eq(method)]
        table.append(dict(method=method,**pair_change(rows,"canonical_variable","revised",
                                                      pd.Series(True,index=rows.index))))
    save(pd.DataFrame(table),"generator_comparison.csv")


def class_balance_bridge(revised):
    old = pd.read_csv("mb_vlgc_benchmark/predictions.csv").replace(
        {"method":{"MB-VLGC":"MB-VLGC (original)","VLGC":"VLGC (original)"}})
    first_120 = {f"random_noise_{i:03d}.mat" for i in range(1,121)}
    stages = {
        "1_canonical":old,
        "2_replace_variable_only":pd.concat([old[old.regime.ne("variable")],revised[revised.regime.eq("variable")]]),
        "3_add_multifrequency_variable":pd.concat([old[~old.regime.eq("variable")],
            revised[revised.regime.isin(["variable","multifreq_variable"])]]),
        "4_replace_120_noise_controls":revised[revised.actual | revised.filename.isin(first_120)],
        "5_add_30_noise_controls":revised,
    }
    summary, balance = [], []
    for method in [m for m in METHODS if m in set(old.method)]:
        point = {}
        for stage, frame in stages.items():
            case = frame[frame.method.eq(method)]
            point[stage] = score(case)
            summary.append(dict(method=method,stage=stage,positives=int(case.actual.sum()),
                                negatives=int((~case.actual).sum()),**point[stage]))
        base = point["4_replace_120_noise_controls"]
        actual = point["5_add_30_noise_controls"]
        # Expected confusion counts if the added controls keep the first 120's rates and coverage.
        tp, fn = base["tp"],base["fn"]
        tn, fp = 1.25*base["tn"],1.25*base["fp"]
        weighted_acc = (tp+tn)/(tp+tn+fp+fn)
        weighted_f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
        weighted_macro = (weighted_f1+2*tn/(2*tn+fp+fn))/2 if 2*tn+fp+fn else weighted_f1/2
        balance.append(dict(method=method,
            observed_accuracy_120_controls=base["accuracy"],prior_weight_only_accuracy_150_controls=weighted_acc,
            observed_accuracy_150_controls=actual["accuracy"],
            accuracy_delta_class_weight=weighted_acc-base["accuracy"],
            accuracy_delta_added_controls=actual["accuracy"]-weighted_acc,
            observed_macro_f1_120_controls=base["macro_f1"],prior_weight_only_macro_f1_150_controls=weighted_macro,
            observed_macro_f1_150_controls=actual["macro_f1"],
            observed_binary_f1_120_controls=base["binary_f1"],prior_weight_only_binary_f1_150_controls=weighted_f1,
            observed_binary_f1_150_controls=actual["binary_f1"]))
    save(pd.DataFrame(summary),"historical_bridge.csv")
    save(pd.DataFrame(balance),"class_balance_effect.csv")


def main():
    results = assemble()
    revised = results[results.cohort.eq("revised")]
    canonical_variable = results[results.cohort.eq("canonical_variable")]
    save(revised,"predictions.csv")
    save(canonical_variable,"canonical_variable_predictions.csv")
    save(revised[revised.predicted.isna()],"failures.csv")
    membership = revised.pivot(index="filename",columns="method",values="predicted").notna().all(axis=1)
    info = revised[["filename","regime","actual"]].drop_duplicates().assign(
        all_method_match=lambda df: df.filename.map(membership))
    save(info,"matched_membership.csv")
    counts = score_groups(revised,membership)
    save(counts,"confusion_counts.csv")
    paper_tables(counts)
    comparisons(results)
    class_balance_bridge(revised)
    print(f"Verified {len(revised)} revised predictions, {len(canonical_variable)} original-variable predictions.")
    print(f"All-method matched files: {membership.sum()}/300. Missing rows: {revised.predicted.isna().sum()}.")
    print(revised[revised.predicted.isna()].groupby(["method","regime"]).size().to_string())
    print(read("table_ii.csv").to_string(index=False))


if __name__ == "__main__":
    main()
