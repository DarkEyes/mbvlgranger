"""Shared loader for the paper's frozen 300-case synthetic benchmark (Teddy's repository)."""
import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
# Folder with the simulated data, the classic data sets, and the CAMELS runner.
# Inside the repository, this is the folder archive next to this folder.
_PREV = HERE.parent / "archive"
REPO = Path(os.environ.get("MBVLGC_REPO", HERE / "mbvlgranger" if (HERE / "mbvlgranger").exists() else (_PREV if _PREV.exists() else HERE.parent)))
SYNTH = Path(os.environ.get("SYNTH_ARCHIVE", HERE / "synthetic_final"))   # unzipped synthetic-benchmark/archive/synthetic_final.zip
sys.path.insert(0, str(REPO / "synthetic-benchmark"))
import benchmark_mb  # noqa: E402

REGIME = {"basic_causation": "basic", "variable_lag": "variable", "broadband": "broadband",
          "multifreq": "multifreq", "multifreq_variable": "multifreq_variable", "random_noise": "random"}
_ns = {}


def namespace(policy="AO"):
    if policy not in _ns:
        _ns[policy] = benchmark_mb.benchmark_namespace(policy)
    return _ns[policy]


def cases():
    rows = []
    for p in sorted((SYNTH / "data").glob("*.mat")):
        rows.append(dict(filename=p.name, regime=REGIME[p.stem.rsplit("_", 1)[0]], path=str(p)))
    return pd.DataFrame(rows)


def load_xy(path):
    d = loadmat(path, simplify_cells=True)
    return np.asarray(d["x"], float).ravel(), np.asarray(d["y"], float).ravel()


def current_decision(source, target, regime):
    """The paper's MB-VLGC-AO decision for source -> target (Teddy's notebook code, unchanged)."""
    ns = namespace("AO")
    settings = benchmark_mb.benchmark_settings(regime, len(target))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            result = ns["vlf_granger"](source, target, **settings)
            return bool(result["overall_causality"])
        except Exception:
            return None
