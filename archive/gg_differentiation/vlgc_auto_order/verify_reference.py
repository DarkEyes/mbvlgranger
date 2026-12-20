"""Check R order parity, the archived baseline, and unchanged fixed-order fits."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from variant import make_variants,r_regression_order

OUT=Path("gg_differentiation/vlgc_auto_order")
REF=Path("gg_differentiation/vlgc_paper_replication")

pred=pd.read_csv(OUT/"reference_predictions.csv")
fit=pd.read_csv(OUT/"reference_regressions.csv")
assert len(pred)==len(fit)==960
keys=["version","filename","max_lag"]
r=pd.read_csv(OUT/"r_selected_orders.csv")
after=fit[fit.variant.eq("after")].merge(r,on=keys,validate="one_to_one")
assert len(after)==len(r)==480
assert after.fit_order.eq(after.native_order).all()
assert after.r_ccf_peak.eq(after.native_ccf_peak).all()
original_r=pd.read_csv(REF/"r_predictions.csv").query("method=='VLGC' and fit_order.notna()")
q=after.merge(original_r[keys+["fit_order"]],on=keys,suffixes=("_python","_r"))
assert q.fit_order_python.eq(q.fit_order_r).all()
assert after.query("version=='original_200' and actual").fit_order.eq(5).all()
saved=pd.read_csv(REF/"mb_predictions.csv")
before=fit[fit.variant.eq("before")].merge(saved,on=keys,suffixes=("_new","_saved"),validate="one_to_one")
for x in ("fit_order","n_used","rss0","rss1","bic_ratio","p_value"):
    np.testing.assert_allclose(before[x+"_new"],before[x+"_saved"],rtol=1e-10,atol=1e-12)
mer=pred.query("variant=='before'").merge(saved,on=keys,validate="one_to_one")
assert mer.predicted_x.eq(mer.predicted_y).all()
n=fit[fit.n_used.notna()]
assert n.n_used.eq(n.n-n.fit_order).all()
assert r_regression_order(np.r_[np.ones(25),np.zeros(25)],np.r_[np.zeros(25),np.ones(25)],20)==1
_,current,corrected,readings=make_variants()
row=pd.read_csv(REF/"dataset_hashes.csv").iloc[0]
d=loadmat(row.path,simplify_cells=True)
for horizon in (20,40,60,80):
    args=dict(Y=d["y"],X=d["x"],max_lag=horizon,auto_lag=False)
    a=current().analyze_causality(**args)
    b=corrected().analyze_causality(**args)
    assert a["max_lag"]==b["max_lag"]==min(horizon,50)
    for k in ("n_obs","BIC_H0","BIC_H1","BIC_diff_ratio","ftest","p_val","XgCsY"):
        assert a[k]==b[k]
    for model in ("model_H0","model_H1"):
        np.testing.assert_array_equal(a[model].model.exog,b[model].model.exog)
        np.testing.assert_array_equal(a[model].resid,b[model].resid)
print("Verified 480 R CCF peaks and regression orders, 480 archived inclusive-DTW baselines, and four explicit fixed-order fits.")
print("All 120 original-length causal rows select p=5 and retain 195 observations.")
