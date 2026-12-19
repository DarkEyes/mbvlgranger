"""Two more baselines on the same 600 pairs as run_ladder3.py (same seeds), both directions.

VLGC    Variable-Lag Granger causality as implemented in the paper's notebook (Teddy's repository):
        vlf_granger with bands=None and the paper's notebook call settings (alpha 0.05, gamma 0.5,
        negative lags allowed, automatic order), maximum lag 60.
PCMCI+  the paper's notebook function run_pcmci_analysis (partial correlation, analytic significance,
        pc_alpha 0.01), with tau_max = 60 and a link at any lag 1..60 counted as "X causes Y".
        The reverse direction is the same call with the two series swapped.
Both baselines get the same maximum lag as the framework. No setting was tuned on this simulation.
"""
import contextlib, io, warnings
from concurrent.futures import ProcessPoolExecutor
from types import FunctionType
import json
import ast

import numpy as np
import pandas as pd

import bench_common as bc
import benchmark_mb
import run_ladder3 as rl

OUT = bc.HERE / "ladder3"
HMAX = rl.HMAX
_state = {}


def setup():
    if _state:
        return
    call = dict(benchmark_mb.CONFIG["notebook_call"])
    del call["function"]
    _state["vl"] = (bc.namespace("AO")["vlf_granger"], dict(call, fs=1.0, max_lag=HMAX, bands=None))
    cells = json.loads((bc.REPO / "bandpass-granger.ipynb").read_text())["cells"]
    from typing import Dict
    import scipy
    ns = {"__name__": "pcmci_notebook", "np": np, "pd": pd, "Dict": Dict, "scipy": scipy}
    tree = ast.parse("".join(cells[30]["source"]))
    tree.body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))]
    exec(compile(tree, "cell30", "exec"), ns)

    class Capped(ns["PCMCI"]):
        def run_pcmciplus(self, **kwargs):
            kwargs["tau_max"] = HMAX
            return super().run_pcmciplus(**kwargs)
    original = ns["run_pcmci_analysis"]
    _state["pc"] = FunctionType(original.__code__, dict(ns, PCMCI=Capped), argdefs=original.__defaults__)


def vlgc(x, y):
    f, kw = _state["vl"]
    try:
        return bool(f(x, y, **kw)["overall_causality"])
    except Exception:
        return None


def pcmci(x, y):
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        r = _state["pc"](x, y, max_lag=HMAX)
    return None if log.getvalue().strip() else bool(r["overall_causality"])


def run(job):
    warnings.simplefilter("ignore")
    setup()
    idx, family, c, rep = job
    x, y = rl.generate(family, c, rep)
    return dict(family=family, coupling=c, rep=rep, vlgc_flag_fwd=vlgc(x, y), vlgc_flag_rev=vlgc(y, x),
                pcmci_flag_fwd=pcmci(x, y), pcmci_flag_rev=pcmci(y, x))


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(run, rl.jobs(), chunksize=4))
    pd.DataFrame(rows).to_csv(OUT / "ladder3_baselines.csv", index=False)
    print("done", len(rows), pd.DataFrame(rows).isna().sum().to_dict(), flush=True)
