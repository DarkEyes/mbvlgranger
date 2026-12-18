"""Run one explicitly selected Batch 1 MB-VLGC configuration on a pair.

The frozen table and diagnostic scripts do not call this entry point.
"""
import ast
from hashlib import sha256
import json
from pathlib import Path
import warnings
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "mb_vlgc_configs.json").read_text())
ARCHIVE = ROOT / "archive" / "synthetic_final.zip"


def load_definitions(source, namespace, label):
    tree = ast.parse(source, filename=label)
    definition_types = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)
    tree.body = [node for node in tree.body if isinstance(node, definition_types)]
    exec(compile(tree, label, "exec"), namespace)


def benchmark_namespace(policy):
    """Build an isolated notebook namespace with the requested order rule."""
    order_source = CONFIG["variants"][policy]["analyze_causality_source"]
    with ZipFile(ARCHIVE) as archive:
        snapshot = archive.read(CONFIG["notebook_member"])
    release = json.loads((ROOT / "release_archive.json").read_text())
    if release["original_notebook_member_sha256"] != CONFIG["notebook_sha256"]:
        raise ValueError("Original notebook provenance mismatch")
    if sha256(snapshot).hexdigest() not in {CONFIG["notebook_sha256"], release["review_notebook_member_sha256"]}:
        raise ValueError("The frozen notebook snapshot does not match its recorded SHA-256")
    cells = json.loads(snapshot)["cells"]
    current_cell = ROOT / "provenance" / "notebook_cell3.txt"
    current = current_cell.read_bytes()
    if sha256(current).hexdigest() != CONFIG["authoritative_cell3_sha256"]:
        raise ValueError("The authoritative notebook cell does not match its recorded SHA-256")

    namespace = {"__name__": "batch1_notebook"}
    load_definitions(current.decode(), namespace, str(current_cell))
    if order_source == "frozen notebook cell 3":
        legacy = {"__name__": "batch1_frozen_notebook"}
        load_definitions("".join(cells[3]["source"]), legacy, "notebook_before.ipynb:3")

        class HorizonCoupled(namespace["VLGrangerCausality"]):
            analyze_causality = legacy["VLGrangerCausality"].analyze_causality

        namespace["VLGrangerCausality"] = HorizonCoupled
    for index in (5, 7):
        load_definitions("".join(cells[index]["source"]), namespace, f"notebook_before.ipynb:{index}")
    return namespace


def benchmark_settings(regime, length):
    """Return the exact common notebook arguments for a frozen regime."""
    bands = CONFIG["requested_bands_hz"][regime]
    horizon = CONFIG["nominal_horizon_by_regime"][regime]
    if horizon == "round(0.20*N)":
        horizon = round(0.20 * length)
    call = CONFIG["notebook_call"].copy()
    del call["function"]
    return dict(call, fs=CONFIG["sampling_rate_hz"], max_lag=horizon, bands=bands)


def evaluate_pair(x, y, *, policy, regime):
    """Return the notebook result, including the decision or a missing-result error."""
    namespace = benchmark_namespace(policy)
    settings = benchmark_settings(regime, len(y))
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            result = namespace["vlf_granger"](x, y, **settings)
            if settings["bands"]:
                if not result["n_valid_bands"]:
                    raise ValueError("No usable band estimates")
            elif any(str(item.message).startswith(("Analysis failed:", "Insufficient data:"))
                     for item in captured):
                raise ValueError("Broadband fit failed")
        except Exception as exc:
            return {"predicted": None, "error": str(exc), "warnings": [str(w.message) for w in captured]}
    return {"predicted": bool(result["overall_causality"]), "error": "",
            "warnings": [str(w.message) for w in captured], "result": result}
