"""Evaluate only uncached Python predictions, using the frozen notebook definitions."""
import contextlib
import io
import multiprocessing as mp
import sys
import warnings
from pathlib import Path

import pandas as pd
from scipy.io import loadmat

sys.path.insert(0, "mb_vlgc_benchmark")
import run_notebook as prior

OUT = Path("synthetic_revision/full_benchmark")
ORIGINAL = "MB-VLGC (original)"
INCLUSIVE = "MB-VLGC (inclusive DTW)"
PCMCI = "PCMCI+ (notebook)"
PCMCI_DEFAULT = "PCMCI+ (default alpha)"


def setup():
    prior.setup()
    assert prior.original_alpha == prior.default_alpha == 0.01
    global ns, native, inclusive
    ns = prior.mb
    native = ns["VLGrangerCausality"]

    class InclusiveDTW(native):
        def dtw_variable_alignment(self, Y, X, window_size):
            return super().dtw_variable_alignment(Y, X, window_size + 1)

    inclusive = InclusiveDTW


def evaluate(job):
    (cohort, filename, path, regime, n), methods = job
    d = loadmat(path,simplify_cells=True)
    x, y = d["x"], d["y"]
    assert len(x) == len(y) == n
    results = []
    pcmci_result = None
    for method in methods:
        if method in (PCMCI,PCMCI_DEFAULT):
            if pcmci_result is None:
                pcmci_result = prior.pcmci_run(PCMCI,prior.pcmci["run_pcmci_analysis"],x,y)
            result = dict(pcmci_result,method=method)
        else:
            ns["VLGrangerCausality"] = inclusive if method == INCLUSIVE else native
            bands = ns["get_bands_for_dataset"]("multifreq" if regime == "multifreq_variable" else regime)
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream), warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter("always")
                try:
                    fit = ns["vlf_granger"](x,y,fs=float(d["fs"]),max_lag=25,bands=bands,
                        alpha=.05,gamma=.5,adaptive_lag=False,noise_aware=False,allow_neg_lag=True)
                    msgs = [str(w.message) for w in messages]
                    if not bands and any("Analysis failed:" in msg or "Insufficient data:" in msg for msg in msgs):
                        raise RuntimeError("; ".join(msgs))
                    if bands and not fit["n_valid_bands"]:
                        raise RuntimeError("No usable band estimates")
                    result = prior.outcome(method,fit["overall_causality"],p_value=fit["combined_p_value"])
                except Exception as exc:
                    result = prior.outcome(method,None,str(exc))
            result["warnings"] = " | ".join(dict.fromkeys(str(w.message) for w in messages))
        results.append(dict(result,cohort=cohort,filename=filename))
    return results


if __name__ == "__main__":
    jobs = pd.read_csv(OUT/"jobs.csv")
    jobs = jobs[jobs.method.isin([ORIGINAL,INCLUSIVE,PCMCI,PCMCI_DEFAULT])]
    setup()
    args = list(jobs.groupby(["cohort","filename","path","regime","n"]).method.agg(list).items())
    rows = []
    with mp.get_context("fork").Pool(4) as pool:
        for i, results in enumerate(pool.imap_unordered(evaluate,args),1):
            rows.extend(results)
            print(i,results[0]["cohort"],results[0]["filename"],
                  [(r["method"],r["predicted"],r["error"]) for r in results],flush=True)
    assert len(rows) == len(jobs)
    pd.DataFrame(rows).to_csv(OUT/"python_predictions.csv",index=False)
