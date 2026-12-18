"""Evaluate the notebook routes in memory without executing training or report cells."""
import contextlib
import hashlib
import inspect
import io
import json
import multiprocessing as mp
from importlib.metadata import version
from pathlib import Path
import sys
import time
from types import FunctionType

import pandas as pd
from scipy.io import loadmat

sys.path.insert(0, "synthetic_final")
from evaluate_notebook import invoke, loader
from prepare import ORDER, PRIMARY, SNAPSHOT

OUT = Path("variable_lag_proportion")
CFG = json.loads((OUT / "config.json").read_text())
MB_ORIGINAL = "MB-VLGC (original)"
MB_INCLUSIVE = "MB-VLGC (inclusive DTW)"


def setup():
    global estimators, pcmci
    estimators = {}
    live_path, live_cells = loader.NB, loader.SOURCE
    integrated = loader.load_definitions((3, 5, 7, 33))
    try:
        loader.NB = SNAPSHOT
        loader.SOURCE = json.loads(SNAPSHOT.read_text())["cells"]
        old = loader.load_definitions((3, 5, 7, 33))
        sys.path.insert(0, str(ORDER))
        import variant
        variant.NOTEBOOK = SNAPSHOT
        inclusive, before, _, fitted = variant.make_variants()
        inclusive["VLGrangerCausality"] = before
        estimators[MB_INCLUSIVE] = inclusive, fitted
    finally:
        loader.NB, loader.SOURCE = live_path, live_cells

    def trace(namespace):
        fits = []

        class Recording(namespace["VLGrangerCausality"]):
            def analyze_causality(self, *args, **kwargs):
                fit = super().analyze_causality(*args, **kwargs)
                fits.append(fit)
                return fit

        namespace["VLGrangerCausality"] = Recording
        return namespace, fits

    estimators[PRIMARY] = trace(integrated)
    estimators[MB_ORIGINAL] = trace(old)
    loader.setup()
    assert loader.original_alpha == loader.default_alpha == CFG["pcmci"]["pc_alpha"]

    class PaperLengthPCMCI(loader.pcmci["PCMCI"]):
        def run_pcmciplus(self, **kwargs):
            kwargs["tau_max"] = CFG["pcmci"]["tau_max"]
            return super().run_pcmciplus(**kwargs)

    runner = loader.pcmci["run_pcmci_analysis"]
    pcmci = FunctionType(runner.__code__, dict(loader.pcmci, PCMCI=PaperLengthPCMCI),
                         argdefs=runner.__defaults__)
    benchmark = json.loads(Path(CFG["frozen_config"]).read_text())
    expected = benchmark["source_sha256"]
    for path in (live_path, SNAPSHOT):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected[str(path)]
    assert inspect.signature(pcmci).parameters["alpha"].default == CFG["pcmci"]["pc_alpha"]
    assert CFG["alpha"] == benchmark["alpha"] == .05
    assert CFG["gamma"] == benchmark["gamma"] == .5


def evaluate(row):
    values = loadmat(row["path"], simplify_cells=True)
    x, y, fs = values["x"], values["y"], float(values["fs"])
    assert len(x) == len(y) == CFG["n"]
    rows = []
    for method, (namespace, fits) in estimators.items():
        fits.clear()
        started = time.perf_counter()
        prediction, error, model, warnings = invoke(
            namespace, x, y, fs, None, CFG["max_lag"])
        if prediction is not None and len(fits) != 1:
            prediction, error = None, "Expected one unfiltered fit"
        details = fits[0] if len(fits) == 1 else {}
        rows.append(dict(dataset_id=row["dataset_id"], method=method, predicted=prediction,
                         score=details.get("BIC_diff_ratio"), bic_ratio=details.get("BIC_diff_ratio"),
                         p_value=model.get("combined_p_value"), fit_order=details.get("max_lag"),
                         n_used=details.get("n_obs"), error=error, warnings=warnings,
                         runtime_sec=time.perf_counter() - started))

    started = time.perf_counter()
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        fit = pcmci(x, y, max_lag=CFG["pcmci"]["decision_lags"][1])
    result = loader.outcome("PCMCI+ (notebook)", fit["overall_causality"],
                            stream.getvalue().strip())
    result.update(dataset_id=row["dataset_id"], score=fit["combined_p_value"],
                  p_value=fit["combined_p_value"], strength=fit["max_strength"],
                  runtime_sec=time.perf_counter() - started)
    rows.extend([result, dict(result, method="PCMCI+ (default alpha)")])
    return rows


if __name__ == "__main__":
    setup()
    manifest = pd.read_csv(OUT / "datasets.csv")
    assert all(hashlib.md5(Path(row["path"]).read_bytes()).hexdigest() == row["md5"]
               for row in manifest.to_dict("records"))
    print({pkg: version(pkg) for pkg in (
        "numpy", "pandas", "scipy", "statsmodels", "dtaidistance",
        "scikit-learn", "tigramite", "matplotlib")}, flush=True)
    rows = []
    with mp.get_context("fork").Pool(4) as pool:
        for i, result in enumerate(pool.imap(evaluate, manifest.to_dict("records")), 1):
            rows.extend(result)
            if i % 15 == 0:
                print(f"Notebook {i} / {len(manifest)}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "notebook_predictions.csv", index=False, na_rep="NA")
