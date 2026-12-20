"""Run the inclusive-window notebook version in its existing unfiltered regime."""
import hashlib
import multiprocessing as mp
from pathlib import Path
import sys
import time
import warnings

import pandas as pd
from scipy.io import loadmat

sys.path.insert(0,"mb_vlgc_benchmark")
from run_notebook import load_definitions

OUT=Path("gg_differentiation/vlgc_paper_replication")
FRACTIONS=(.1,.2,.3,.4)


def setup():
    global namespace, fitted
    namespace=load_definitions((3,5,7))
    native=namespace["VLGrangerCausality"]
    fitted=[]

    class Inclusive(native):
        def dtw_variable_alignment(self,Y,X,window_size):
            return super().dtw_variable_alignment(Y,X,window_size+1)

        def analyze_causality(self,*args,**kwargs):
            analysis=super().analyze_causality(*args,**kwargs)
            fitted.append(analysis)
            return analysis

    namespace["VLGrangerCausality"]=Inclusive


def evaluate(r):
    values=loadmat(r["path"],simplify_cells=True)
    n=len(values["y"])
    assert n==r["n"]
    rows=[]
    for fraction in FRACTIONS:
        fitted.clear()
        bound=round(n*fraction)
        score=prediction=pval=rss0=rss1=n_obs=fit_order=None
        error=""
        t=time.perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                fit=namespace["vlf_granger"](values["x"],values["y"],fs=r["fs"],max_lag=bound,
                        bands=None,alpha=.05,gamma=.5,adaptive_lag=False,noise_aware=False,allow_neg_lag=True)
                for warning in captured:
                    if "Analysis failed:" in str(warning.message) or "Insufficient data:" in str(warning.message):
                        raise ValueError(str(warning.message))
                score=float(fit["bic_ratio"])
                pval=float(fit["combined_p_value"])
                prediction=bool(fit["overall_causality"])
                (details,)=fitted
                n_obs=details["n_obs"]
                fit_order=details["max_lag"]
                rss0=details["model_H0"].ssr
                rss1=details["model_H1"].ssr
            except Exception as exc:
                error=str(exc)
                prediction=None
        rows.append(dict(version=r["version"],filename=r["filename"],method="MB-VLGC inclusive",
            fraction=fraction,max_lag=bound,fit_order=fit_order,n_used=n_obs,rss0=rss0,rss1=rss1,
            predicted=prediction,score=score,
            p_value=pval,bic_ratio=score,error=error,runtime_sec=time.perf_counter()-t,
            warnings=" | ".join(dict.fromkeys(str(w.message) for w in captured))))
    return rows


if __name__=="__main__":
    manifest=pd.read_csv(OUT/"dataset_hashes.csv")
    assert all(hashlib.md5(Path(r.path).read_bytes()).hexdigest()==r.md5 for r in manifest.itertuples())
    setup()
    rows=[]
    with mp.get_context("fork").Pool(4) as pool:
        for i,batch in enumerate(pool.imap_unordered(evaluate,manifest.to_dict("records")),1):
            rows.extend(batch)
            if i%10==0: print("MB",i,"of",len(manifest),flush=True)
    pd.DataFrame(rows).to_csv(OUT/"mb_predictions.csv",index=False)
