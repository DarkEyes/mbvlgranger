"""Verify the reported metrics against independent scoring of the prediction exports."""
import math

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from prepare import OUT
from report import TABLE_I


def equal(a,b):
    assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14), (a,b)


def main():
    p = pd.read_csv(OUT/"predictions.csv")
    counts = pd.read_csv(OUT/"confusion_counts.csv")
    common = p.groupby("filename").predicted.count().eq(p.method.nunique())
    for row in counts.itertuples():
        subset = p[p.method.eq(row.method)]
        if row.table == "I":
            subset = subset[subset.regime.isin(TABLE_I[row.panel])]
        if row.regime != "pooled":
            subset = subset[subset.regime.eq(row.regime)]
        assert len(subset)==row.n_benchmark
        if row.scope == "all_method_matches":
            subset = subset[subset.filename.map(common)]
        available = subset.dropna(subset="predicted")
        assert len(subset)==row.n_total and len(available)==row.n_scored
        assert row.n_missing==row.n_total-row.n_scored
        if len(subset):
            equal(row.coverage,len(available)/len(subset))
        if not len(available):
            assert pd.isna(row.accuracy) and pd.isna(row.binary_f1) and pd.isna(row.macro_f1)
            continue
        truth = available.actual.astype(bool)
        prediction = available.predicted.astype(bool)
        tn,fp,fn,tp = confusion_matrix(truth,prediction,labels=[False,True]).ravel()
        assert (tp,tn,fp,fn)==(row.tp,row.tn,row.fp,row.fn)
        equal(row.accuracy,accuracy_score(truth,prediction))
        equal(row.precision,precision_score(truth,prediction,zero_division=0))
        equal(row.recall,recall_score(truth,prediction,zero_division=0))
        equal(row.binary_f1,f1_score(truth,prediction,zero_division=0))
        equal(row.macro_f1,f1_score(truth,prediction,labels=[False,True],average="macro",zero_division=0))
    wide = p.pivot(index="filename",columns="method",values="predicted")
    pd.testing.assert_series_equal(wide["PCMCI+ (notebook)"],wide["PCMCI+ (default alpha)"],check_names=False)
    print(f"Verified {len(counts)} confusion/metric rows against scikit-learn.")
    print(f"Verified {int(common.sum())} all-method matches and identical PCMCI+ alpha configurations.")


if __name__ == "__main__":
    main()
