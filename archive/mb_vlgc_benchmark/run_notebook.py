"""Run the notebook's benchmark functions against the verified inventory."""
import ast
import contextlib
import inspect
import io
import json
import multiprocessing as mp
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from freeze import DATA, OUT, freeze

NB = Path("bandpass-granger.ipynb")
SOURCE = json.loads(NB.read_text())["cells"]
STAGES = {
    "MB-VLGC": (3, 5, 7, 33),
    "PCMCI+": (30,),
}
WORKERS = 4


def load_definitions(indices):
    namespace = {"__name__": "notebook_benchmark", "np": np, "pd": pd}
    if indices == (30,):
        from typing import Dict
        namespace["Dict"] = Dict
    for index in indices:
        location = f"{NB}:cell[{index}]"
        tree = ast.parse("".join(SOURCE[index]["source"]), filename=location)
        tree.body = [node for node in tree.body if isinstance(
            node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)
        )]
        exec(compile(tree, location, "exec"), namespace)
    return namespace


def setup():
    global mb, pcmci, original_alpha, default_alpha, default_runner
    mb = load_definitions(STAGES["MB-VLGC"])
    pcmci = load_definitions(STAGES["PCMCI+"])
    original_alpha = inspect.signature(pcmci["run_pcmci_analysis"]).parameters["alpha"].default
    native = pcmci["PCMCI"]
    default_alpha = inspect.signature(native.run_pcmciplus).parameters["pc_alpha"].default

    class DefaultAlphaPCMCI(native):
        def run_pcmciplus(self, **kwargs):
            kwargs.pop("pc_alpha")
            return super().run_pcmciplus(**kwargs)

    original_runner = pcmci["run_pcmci_analysis"]
    default_namespace = dict(pcmci, PCMCI=DefaultAlphaPCMCI)
    from types import FunctionType
    default_runner = FunctionType(original_runner.__code__, default_namespace,
                                  argdefs=original_runner.__defaults__)


def outcome(method, predicted, error="", **details):
    if not error and not isinstance(predicted, (bool, np.bool_)):
        error = "Invalid binary prediction"
    return {"method": method, "predicted": None if error else predicted, "error": error, **details}


def pcmci_run(method, function, x, y):
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        result = function(x, y, max_lag=20)
    error = log.getvalue().strip()
    return outcome(method, result["overall_causality"], error,
                   detected_lags=str(result["detected_lags"]), p_value=result["combined_p_value"])


def evaluate(row):
    filename, regime, n, actual, _ = row
    path = DATA / filename
    mat = loadmat(path)
    x, y = mat["x"].ravel(), mat["y"].ravel()
    assert len(x) == len(y) == n
    logged = io.StringIO()
    with warnings.catch_warnings(record=True) as captured, contextlib.redirect_stdout(logged):
        warnings.simplefilter("always")
        result = mb["test_single_file"](str(path), max_lag=25)
    messages = logged.getvalue().strip()
    diagnostics = [message for message in [messages, *(str(w.message) for w in captured)] if message]
    if result is None:
        mb_result = outcome("MB-VLGC", None, messages or "Notebook returned no result")
    else:
        if result["expected"] != actual or result["dataset_type"] != regime:
            raise ValueError(f"Notebook label mismatch on {path}")
        mb_result = outcome("MB-VLGC", result["predicted"], bands=result["bands"],
                            p_value=result["p_value"], diagnostics=" | ".join(
                                dict.fromkeys(diagnostics)))
    explicit = pcmci_run("PCMCI+ (notebook)", pcmci["run_pcmci_analysis"], x, y)
    if original_alpha == default_alpha:
        default = dict(explicit, method="PCMCI+ (default alpha)")
    else:
        default = pcmci_run("PCMCI+ (default alpha)", default_runner, x, y)
    rows = [dict(r, filename=filename) for r in (mb_result, explicit, default)]
    return rows


if __name__ == "__main__":
    inventory, _ = freeze()
    setup()
    dependencies = {name: version(name) for name in (
        "numpy", "scipy", "pandas", "tigramite", "dtaidistance", "statsmodels", "scikit-learn", "matplotlib"
    )}
    print(sys.version, dependencies, flush=True)
    print("PCMCI+ installed signature:", inspect.signature(pcmci["PCMCI"].run_pcmciplus), flush=True)
    print(f"Notebook pc_alpha={original_alpha}, installed default pc_alpha={default_alpha}", flush=True)
    probe = loadmat(DATA / "multifreq_001.mat")
    x, y = probe["x"].ravel(), probe["y"].ravel()
    explicit = pcmci_run("probe", pcmci["run_pcmci_analysis"], x, y)
    default = pcmci_run("probe", default_runner, x, y)
    if original_alpha == default_alpha:
        assert explicit == default and not explicit["error"]
        print("Identical explicit-alpha and omitted-alpha probe results. Reusing paired results.", flush=True)

    config = {
        "python": sys.version, "dependencies": dependencies, "workers": WORKERS,
        "notebook_cell_indices_zero_based": STAGES,
        "MB-VLGC": {
            "source": "cell 33 test_single_file, cell 7 vlf_granger, cells 3/5 estimators",
            "max_lag": 25, "alpha": 0.05, "gamma": 0.5, "adaptive_lag": False,
            "noise_aware": False, "allow_neg_lag": True, "filter": "butter_zerophase",
            "combination_method": "fisher",
            "bands_hz": {regime: mb["get_bands_for_dataset"](regime)
                         for regime in inventory.regime.unique()},
        },
        "PCMCI+": {
            "source": "cell 30 run_pcmci_analysis, run_comprehensive_test decision lag",
            "original_pc_alpha": original_alpha, "installed_default_pc_alpha": default_alpha,
            "identical_alpha_reuse": original_alpha == default_alpha, "ci_test": "ParCorr analytic",
            "tau_min": 0, "tau_max": 30, "decision_lags": [1, 20],
            "decision": "any nonempty graph[0, 1, lag] in decision lags",
            "installed_signature": str(inspect.signature(pcmci["PCMCI"].run_pcmciplus)),
        },
    }
    (OUT / "notebook_config.json").write_text(json.dumps(config, indent=2) + "\n")
    all_rows = []
    with mp.get_context("fork").Pool(WORKERS) as pool:
        for index, rows in enumerate(pool.imap_unordered(evaluate, inventory.itertuples(index=False, name=None)), 1):
            all_rows.extend(rows)
            print(index, rows[0]["filename"],
                  [(r["method"], r["predicted"], r["error"]) for r in rows], flush=True)
    pd.DataFrame(all_rows).sort_values(["filename", "method"]).to_csv(
        OUT / "notebook_predictions.csv", index=False
    )
