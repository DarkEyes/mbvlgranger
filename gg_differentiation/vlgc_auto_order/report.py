"""Verify formulas and summarize the paired order-only experiment."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

OUT=Path("gg_differentiation/vlgc_auto_order")
ARCHIVED=Path("synthetic_revision/full_benchmark/predictions.csv")
NOTEBOOK=Path("bandpass-granger.ipynb")


def summarize(scope):
    p=pd.read_csv(OUT/f"{scope}_predictions.csv")
    r=pd.read_csv(OUT/f"{scope}_regressions.csv",float_precision="round_trip")
    assert p.predicted.isna().equals(p.error.notna())
    for z in (p,r):
        z["horizon_fraction"]=(z.max_lag/z.n).round(1) if scope=="reference" else np.nan
    available=r[r.n_used.notna()]
    assert available.n_used.eq(available.n-available.fit_order).all()
    fit_order=available.fit_order.to_numpy()
    n_obs=available.n_used.to_numpy()
    s0,s1=(available[k].to_numpy() for k in ("rss0","rss1"))
    for rss,k,bic in ((s0,fit_order+1,"bic_h0"),(s1,2*fit_order+1,"bic_h1")):
        np.testing.assert_allclose(rss/n_obs*n_obs**(k/n_obs),available[bic],rtol=1e-11,atol=1e-14)
    ratio=(available.bic_h0-available.bic_h1)/available.bic_h0
    np.testing.assert_allclose(ratio,available.bic_ratio,rtol=1e-11,atol=1e-14)
    assert available.bic_ratio.ge(.5).eq(available.regression_bic_decision).all()
    den=n_obs-2*fit_order-1
    np.testing.assert_array_equal(den,available.effective_f_df)
    okay=(den>0)&(s1>0)&(s0>=s1)
    f=np.zeros(len(available))
    f[okay]=((s0[okay]-s1[okay])/fit_order[okay])/(s1[okay]/den[okay])
    np.testing.assert_allclose(f,available.f_stat,rtol=1e-10,atol=1e-12)
    pval=np.ones(len(available))
    pval[okay]=1-f_dist.cdf(f[okay],fit_order[okay],den[okay])
    np.testing.assert_allclose(pval,available.p_value,atol=1e-12)
    invalid=r[r.effective_f_df.le(0)]
    invalid.to_csv(OUT/f"{scope}_f_test_ineligible.csv",index=False,na_rep="NA")
    group=["version","horizon_fraction","regime","actual","band","variant"]
    summary=r.groupby(group,dropna=False).agg(fits=("fit_order","size"),p_min=("fit_order","min"),
        p_median=("fit_order","median"),p_max=("fit_order","max"),n_median=("n_used","median"),
        rss0_median=("rss0","median"),rss1_median=("rss1","median"),bic_ratio_median=("bic_ratio","median"),
        rank_min=("h1_rank","min")).reset_index()
    summary.to_csv(OUT/f"{scope}_regression_summary.csv",index=False,na_rep="NA")

    group=["version","horizon_fraction","regime"]
    all_rows=pd.concat([p,p.assign(regime="pooled")])
    results=[]
    for key,block in all_rows.groupby(group,dropna=False):
        wide=block.pivot(index=["filename","actual","max_lag"],columns="variant",values="predicted")
        assert set(wide.columns)=={"before","after"}
        common=wide.dropna()
        if len(common):
            truth=common.index.get_level_values("actual")
            b=common.before.to_numpy(dtype=bool)==truth
            a=common.after.to_numpy(dtype=bool)==truth
            gained,lost=int((~b&a).sum()),int((b&~a).sum())
        else:
            gained=lost=0
        row=dict(zip(group,key),paired=len(common),gained=gained,lost=lost)
        for variant,d in block.groupby("variant"):
            scored=d.dropna(subset="predicted")
            pos=scored[scored.actual]
            neg=scored[~scored.actual]
            tp,tn=int(pos.predicted.eq(True).sum()),int(neg.predicted.eq(False).sum())
            fp,fn=len(neg)-tn,len(pos)-tp
            f1pos=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
            f1neg=2*tn/(2*tn+fp+fn) if 2*tn+fp+fn else 0
            results.append(dict(row,variant=variant,total=len(d),scored=len(scored),tp=tp,tn=tn,fp=fp,fn=fn,
                sensitivity=tp/len(pos) if len(pos) else None,specificity=tn/len(neg) if len(neg) else None,
                accuracy=(tp+tn)/len(scored) if len(scored) else None,
                binary_f1=f1pos if len(scored) else None,macro_f1=(f1pos+f1neg)/2 if len(scored) else None,
                coverage=len(scored)/len(d)))
    metrics=pd.DataFrame(results)
    metrics["regime_order"]=metrics.regime.eq("pooled")
    metrics=metrics.sort_values(["version","regime_order","regime","horizon_fraction","variant"],
                                ascending=[True,True,True,True,False]).drop(columns="regime_order")
    metrics.to_csv(OUT/f"{scope}_metrics.csv",index=False,na_rep="NA")
    if scope=="benchmark":
        old=pd.read_csv(ARCHIVED).query("method=='MB-VLGC (inclusive DTW)'")
        matched=p.query("variant=='before'").merge(old[["filename","predicted"]],on="filename",
                                                   suffixes=("_new","_old"),validate="one_to_one")
        assert len(matched)==300 and matched.predicted_new.eq(matched.predicted_old).all()
        print("Verified all 300 before decisions against the archived benchmark.")
    print(f"{scope}: verified BIC, F and df arithmetic in {len(available)} fits; "
          f"{len(invalid)} fits had nonpositive nominal F denominator df.")
    return metrics


if __name__=="__main__":
    for scope in ("reference","benchmark"):
        d=summarize(scope)
        cols=["version","horizon_fraction","regime","variant","tp","tn","fp","fn",
              "coverage","accuracy","gained","lost"]
        print(d[cols].to_string(index=False))
    config=dict(
        change="Regression order only; R CCF peak clipped below at 1 when auto_lag=True",
        regression_ccf="Signed R stats::ccf order scan over original supplied max_lag; constant full-series normalization",
        alignment="Existing Python alignment and notebook T//4 alignment-horizon clamp; inclusive DTW in both comparisons",
        fixed_order="Existing notebook behavior with auto_lag=False, including T//4 cap",
        thresholds={"alpha":.05,"gamma":.5},
        reference_fractions=[.1,.2,.3,.4],benchmark_max_lag=25,
        var_horizon="No R-style upper clamp beyond input sample length; existing Python F/BIC logic retained",
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
           [NOTEBOOK,ARCHIVED,Path("synthetic_revision/full_benchmark/inputs.csv"),
            Path("gg_differentiation/vlgc_paper_replication/dataset_hashes.csv"),*sorted(OUT.glob("*.py")),
            *sorted(OUT.glob("*.R"))]})
    (OUT/"config.json").write_text(json.dumps(config,indent=2)+"\n")
