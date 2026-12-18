"""Pair both inclusive-DTW implementations on the frozen reference or benchmark."""
import hashlib
import multiprocessing as mp
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.io import loadmat

from variant import make_variants,r_ccf_peak

OUT=Path("gg_differentiation/vlgc_auto_order")
REFERENCE=Path("gg_differentiation/vlgc_paper_replication")
BENCHMARK=Path("synthetic_revision/full_benchmark")
METHODS=("before","after")


def setup():
    global ns,before,after,recorded
    ns,before,after,recorded=make_variants()


def single_version(x,y,fs,horizon,bands,variant):
    recorded.clear()
    ns["VLGrangerCausality"]=before if variant=="before" else after
    errors=[]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            overall=ns["vlf_granger"](x,y,fs=fs,bands=bands,max_lag=horizon,alpha=.05,gamma=.5,
                         adaptive_lag=False,noise_aware=False,allow_neg_lag=True)
            if not recorded:
                raise RuntimeError("No recorded regression")
            if not bands and recorded[0].get("error"):
                raise RuntimeError(recorded[0]["error"])
            if bands and not overall["n_valid_bands"]:
                raise RuntimeError("No valid band regressions")
        except Exception as error:
            errors.append(str(error))
            overall={}
    warns=" | ".join(dict.fromkeys(str(w.message) for w in caught))
    details=[]
    for name,fit in zip(list(bands) if bands else ["unfiltered"],recorded):
        h0=fit.get("model_H0")
        h1=fit.get("model_H1")
        ff=fit.get("following_result",{})
        details.append(dict(band=name,fit_order=fit["max_lag"],n_used=fit.get("n_obs"),
            rss0=h0.ssr if h0 else None,rss1=h1.ssr if h1 else None,bic_h0=fit.get("BIC_H0"),bic_h1=fit.get("BIC_H1"),
            bic_ratio=fit.get("BIC_diff_ratio"),f_stat=fit.get("ftest"),p_value=fit.get("p_val"),
            regression_bic_decision=fit.get("XgCsY"),ftest_decision=fit.get("XgCsY_ftest"),
            h0_rank=h0.model.rank if h0 else None,h1_rank=h1.model.rank if h1 else None,
            effective_f_df=fit.get("n_obs",0)-2*fit["max_lag"]-1,
            alignment_mean_delay=ff.get("opt_delay"),fit_error=fit.get("error")))
    traces=[f.get("following_result",{}) for f in recorded]
    return dict(predicted=overall.get("overall_causality"),combined_p_value=overall.get("combined_p_value"),
                error=" | ".join(errors),warnings=warns),details,traces


def evaluate(job):
    d,scope=job
    data=loadmat(d["path"],simplify_cells=True)
    x,y,fs=data["x"],data["y"],float(data["fs"])
    n=len(y)
    assert len(x)==n==d["n"]
    bands=None if scope=="reference" else ns["get_bands_for_dataset"](
        "multifreq" if d["regime"]=="multifreq_variable" else d["regime"])
    horizons=[round(f*n) for f in (.1,.2,.3,.4)] if scope=="reference" else [25]
    outcomes=[]
    regression=[]
    for horizon in horizons:
        key=dict(version=d["version"],filename=d["filename"],actual=d["actual"],
                 regime=d["regime"],n=n,max_lag=horizon,alignment_search_horizon=min(horizon,n//4))
        used=[]
        for variant in METHODS:
            r,details,traces=single_version(x,y,fs,horizon,bands,variant)
            outcomes.append(dict(**key,variant=variant,**r))
            if details:
                regression.extend(dict(**key,variant=variant,**z) for z in details)
            used.append(traces)
        assert len(used[0])==len(used[1])
        for a,b in zip(*used):
            for field in ("nX","opt_index_vec","opt_delay","opt_corr","ccf_out"):
                np.testing.assert_array_equal(a[field],b[field])
        if scope=="reference":
            for row in regression[-2:]:
                row["r_ccf_peak"]=r_ccf_peak(y,x,horizon)
    return outcomes,regression


if __name__=="__main__":
    scope=sys.argv[1]
    if scope=="reference":
        inputs=pd.read_csv(REFERENCE/"dataset_hashes.csv").rename(columns={"model":"regime"})
        assert len(inputs)==120
    elif scope=="benchmark":
        inputs=pd.read_csv(BENCHMARK/"inputs.csv").query("cohort=='revised'").assign(version="revised")
        assert len(inputs)==300
    else:
        raise ValueError(scope)
    for d in inputs.itertuples():
        assert hashlib.md5(Path(d.path).read_bytes()).hexdigest()==d.md5
    setup()
    jobs=[(row,scope) for row in inputs.to_dict("records")]
    p,details=[],[]
    with mp.get_context("fork").Pool(6) as pool:
        for i,(o,r) in enumerate(pool.imap_unordered(evaluate,jobs),1):
            p.extend(o);details.extend(r)
            if i%20==0:print(i,"/",len(jobs),flush=True)
    pd.DataFrame(p).to_csv(OUT/f"{scope}_predictions.csv",index=False,na_rep="NA")
    pd.DataFrame(details).to_csv(OUT/f"{scope}_regressions.csv",index=False,na_rep="NA")
    print(f"Verified {len(p)//2} paired cases/horizons with identical alignment outputs.")
