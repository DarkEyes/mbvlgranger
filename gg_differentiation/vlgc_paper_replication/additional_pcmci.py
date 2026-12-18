"""Notebook's PCMCI+ settings, with a fit and decision horizon of 0.2N."""
import multiprocessing as mp
import sys
from pathlib import Path
from types import FunctionType

import pandas as pd
from scipy.io import loadmat

sys.path.insert(0,"mb_vlgc_benchmark")
import run_notebook as prior

OUT=Path("gg_differentiation/vlgc_paper_replication")


def setup():
    prior.setup()
    assert prior.original_alpha==prior.default_alpha==.01
    inherited=prior.pcmci["PCMCI"]

    class CappedPCMCI(inherited):
        def run_pcmciplus(self,**kwargs):
            kwargs["tau_max"]=horizon
            return super().run_pcmciplus(**kwargs)

    global native
    original=prior.pcmci["run_pcmci_analysis"]
    native=FunctionType(original.__code__,dict(prior.pcmci,PCMCI=CappedPCMCI),
                        argdefs=original.__defaults__)


def one(row):
    global horizon
    horizon=round(.2*row["n"])
    values=loadmat(row["path"],simplify_cells=True)
    import io,time,contextlib
    stream=io.StringIO()
    t=time.perf_counter()
    with contextlib.redirect_stdout(stream):
        result=native(values["x"],values["y"],max_lag=horizon)
    err=stream.getvalue().strip()
    r=dict(filename=row["filename"],version=row["version"],fraction=.2,max_lag=horizon,
           predicted=result["overall_causality"] if not err else None,
           value=result["combined_p_value"],error=err,runtime_sec=time.perf_counter()-t,
           detected_lags=str(result["detected_lags"]))
    return [dict(r,method=f"PCMCI+ ({mode})") for mode in ("notebook","default alpha")]


if __name__=="__main__":
    setup()
    rows=[]
    manifest=pd.read_csv(OUT/"dataset_hashes.csv")
    with mp.get_context("fork").Pool(3) as pool:
        for i,result in enumerate(pool.imap_unordered(one,manifest.to_dict("records")),1):
            rows.extend(result)
            if i%10==0: print(i,"/",len(manifest),flush=True)
    pd.DataFrame(rows).to_csv(OUT/"additional_pcmci_predictions.csv",index=False)
