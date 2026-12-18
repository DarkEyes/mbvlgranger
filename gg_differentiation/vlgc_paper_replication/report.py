"""Verify prediction coverage and save paired, regime-specific results."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.metrics import roc_auc_score

OUT=Path("gg_differentiation/vlgc_paper_replication")


def main():
    inputs=pd.read_csv(OUT/"dataset_hashes.csv")
    assert len(inputs)==120 and inputs.groupby(["version","model","actual"]).size().eq(15).all()
    for r in inputs.itertuples():
        assert hashlib.md5(Path(r.path).read_bytes()).hexdigest()==r.md5
        d=loadmat(r.path,simplify_cells=True)
        if r.actual:
            t=np.arange(r.n)
            hold=(t>=r.hold_start_raw-r.lag-1)&(t<r.hold_end_raw-r.lag)
            expected=np.where(hold,r.held_source_raw-r.lag-1,t-r.lag)
            np.testing.assert_array_equal(d["source_indices"],expected)
            np.testing.assert_array_equal(d["variable_lags"],t-expected)
    inputs["version"]=inputs.version.astype(str)
    preds=pd.concat([pd.read_csv(OUT/name) for name in ("r_predictions.csv","mb_predictions.csv")],ignore_index=True)
    keys=["version","filename","fraction","method"]
    assert len(preds)==1440 and not preds.duplicated(keys).any()
    preds=preds.merge(inputs,on=["version","filename"],validate="many_to_one")
    assert len(preds)==1440 and preds.predicted.isna().equals(preds.error.notna())
    preds.to_csv(OUT/"predictions.csv",index=False,na_rep="NA")
    preds[preds.predicted.isna()].to_csv(OUT/"failures.csv",index=False,na_rep="NA")
    truth=preds[preds.actual][["version","filename","fraction","max_lag","path"]].drop_duplicates()
    delays={r.path:loadmat(r.path,simplify_cells=True)["variable_lags"] for r in inputs[inputs.actual].itertuples()}
    truth["max_true_delay"]=truth.path.map(lambda p:delays[p].max())
    truth["fraction_above_cap"]=[np.mean(delays[r.path]>r.max_lag) for r in truth.itertuples()]
    truth.to_csv(OUT/"delay_horizon.csv",index=False)

    rows=[]
    all_groups=pd.concat([preds,preds.assign(model="pooled")])
    for k,d in all_groups.groupby(["version","fraction","method","model"]):
        valid=d[d.predicted.notna()]
        case=valid[valid.actual]
        control=valid[~valid.actual]
        tp=int(case.predicted.eq(True).sum())
        tn=int(control.predicted.eq(False).sum())
        n_pos=len(case)
        n_neg=len(control)
        assert n_pos+n_neg==len(valid)
        def ratio(a,b): return a/b if b else None
        bic=valid.bic_decision.dropna() if "bic_decision" in valid else pd.Series(dtype=float)
        rows.append(dict(zip(("version","fraction","method","model"),k)) | dict(
            n_expected=len(d),n_scored=len(valid),tp=tp,fn=n_pos-tp,tn=tn,fp=n_neg-tn,
            missing=len(d)-len(valid),sensitivity=ratio(tp,n_pos),specificity=ratio(tn,n_neg),
            accuracy=ratio(tp+tn,len(valid)),coverage=len(valid)/len(d),
            auc=roc_auc_score(valid.actual,valid.score) if n_pos and n_neg else None,
            median_bic_ratio=valid.bic_ratio.median() if len(valid) else None,
            median_fit_order=valid.fit_order.median() if len(valid) else None))
    s=pd.DataFrame(rows)
    s.to_csv(OUT/"metrics.csv",index=False,na_rep="NA")
    w=preds.pivot(index=["filename","model","actual","method","fraction"],columns="version",values="predicted")
    w.reset_index().to_csv(OUT/"paired_length_predictions.csv",index=False,na_rep="NA")
    print(s[s.fraction.eq(.2)][["version","model","method","tp","fn","tn","fp","coverage","auc"]].to_string(index=False))
    print("Verified 120 inputs, 1,440 method evaluations, and two length-paired versions.")


if __name__=="__main__":
    main()
