"""Expose R-style automatic-order selection without editing the notebook."""
import ast
import json
from pathlib import Path
import sys
import textwrap

import numpy as np
import pandas as pd

sys.path.insert(0,"mb_vlgc_benchmark")
from run_notebook import load_definitions

NOTEBOOK=Path("bandpass-granger.ipynb")


def r_ccf_peak(y,x,horizon):
    """R stats::ccf(y,x) uses global centering and a lag-independent scale."""
    y=pd.Series(y).ffill().bfill().to_numpy()
    x=pd.Series(x).ffill().bfill().to_numpy()
    yc=y-np.mean(y)
    xc=x-np.mean(x)
    if not np.isfinite(yc).all() or not np.isfinite(xc).all() or not np.any(yc) or not np.any(xc):
        return 0
    bound=max(0,min(int(horizon),len(y)-1))
    center=len(y)-1
    ccf_numerators=np.correlate(yc,xc,mode="full")[center-bound:center+bound+1]
    return int(np.argmax(np.abs(ccf_numerators)))-bound


def r_regression_order(y,x,horizon):
    return max(1,r_ccf_peak(y,x,horizon))


def make_variants():
    namespace=load_definitions((3,5,7,33))
    native=namespace["VLGrangerCausality"]
    recorded=[]

    class Inclusive(native):
        def dtw_variable_alignment(self,Y,X,window_size):
            return super().dtw_variable_alignment(Y,X,window_size+1)

    class Before(Inclusive):
        def analyze_causality(self,*args,**kwargs):
            fit=super().analyze_causality(*args,**kwargs)
            recorded.append(fit)
            return fit

    lines="".join(json.loads(NOTEBOOK.read_text())["cells"][3]["source"])
    tree=ast.parse(lines)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="VLGrangerCausality")
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="analyze_causality")
    source=lines.splitlines()[fn.lineno-1:fn.end_lineno]
    source=textwrap.dedent("\n".join(source))
    cap="    max_lag = max(1, min(max_lag, T // 4))"
    old=("    if auto_lag and following_result['opt_delay'] > 0:\n"
         "        max_lag = max(max_lag, min(abs(following_result['opt_delay']), T // 4))")
    assert source.count(cap)==source.count(old)==1
    source=source.replace(cap,"    regression_search_horizon = max_lag\n"+cap)
    source=source.replace(old,("    if auto_lag:\n"
                               "        max_lag = r_regression_order(Y, X, regression_search_horizon)"))
    globals_for_variant=dict(namespace,r_regression_order=r_regression_order)
    exec(compile(source,f"{NOTEBOOK}:cell[3]:isolated_auto_order","exec"),globals_for_variant)
    automatic_analysis=globals_for_variant["analyze_causality"]

    class After(Inclusive):
        def analyze_causality(self,*args,**kwargs):
            fit=automatic_analysis(self,*args,**kwargs)
            recorded.append(fit)
            return fit

    return namespace,Before,After,recorded
