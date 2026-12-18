"""Verify archived inputs and stage the frozen broadband representations."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CFG = json.loads((HERE / "config.json").read_text())
ARCHIVE = ROOT / "mb_vlgc_search_sensitivity/source/original_cases"
NOTEBOOK = ROOT / "bandpass-granger.ipynb"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def r_reference(name):
    script = {
        "faithful": 'write.table(datasets::faithful, row.names=FALSE, col.names=FALSE, sep=",")',
        "chickegg": 'data(ChickEgg,package="lmtest"); stopifnot(identical(tsp(ChickEgg),c(1930,1983,1))); write.table(ChickEgg[,c("egg","chicken")], row.names=FALSE, col.names=FALSE, sep=",")',
    }[name]
    result = subprocess.check_output(["Rscript", "--vanilla", "-e", script], text=True)
    return np.loadtxt(io.StringIO(result), delimiter=",")


def prepare(out, gas_reference):
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    assert digest(NOTEBOOK) == CFG["notebook_sha256"]
    rows, audit = [], []
    for name, case in CFG["cases"].items():
        path = ROOT / "data" / case["file"]
        assert digest(path) == digest(ARCHIVE / path.name) == case["sha256"]
        if name == "chickegg":
            data = pd.read_csv(path, index_col=0)
            np.testing.assert_array_equal(data.index, np.arange(1, 55))
            raw = data[["egg", "chicken"]].to_numpy(dtype=float)
        else:
            key = {"faithful": "OldFFGeyser", "furnace": "gasfurnace"}[name]
            raw = loadmat(path)[key].T
        assert raw.shape == (case["raw_n"], 2) and np.isfinite(raw).all()
        reference = (np.loadtxt(gas_reference).reshape(-1, 2) if gas_reference else None
                     ) if name == "furnace" else r_reference(name)
        if reference is not None:
            np.testing.assert_array_equal(raw, reference)
        audit.append(dict(case=name, file=path.name, sha256=digest(path), archive_byte_match=True,
                          reference={"faithful": "R datasets::faithful", "furnace": "SAS Series J datalines",
                                     "chickegg": "R lmtest::ChickEgg, annual 1930–1983"}[name],
                          reference_elements_verified=raw.size if reference is not None else 0,
                          reference_numeric_sha256=hashlib.sha256(reference.astype("<f8").tobytes()).hexdigest()
                          if reference is not None else None))
        for variant in case["variants"]:
            if variant == "completion_index":
                values = np.column_stack((raw[1:, 0], raw[:-1, 1]))
            elif variant == "first_differences":
                values = np.diff(raw, axis=0)
            else:
                values = raw
            scales = values.std(axis=0)
            standardized = (values - values.mean(axis=0)) / scales
            filename = f"{name}_{variant}.csv"
            dest = out / "inputs" / filename
            pd.DataFrame(standardized, columns=["x", "y"]).to_csv(dest, index=False, float_format="%.17g")
            rows.append(dict(case=name, variant=variant, filename=filename, n=len(values),
                             horizon_primary=case["horizons"][0], horizon_alternative=case["horizons"][1],
                             input_sha256=digest(dest), x_mean=values[:, 0].mean(), y_mean=values[:, 1].mean(),
                             x_sd=scales[0], y_sd=scales[1]))
    pd.DataFrame(rows).to_csv(out / "inputs.csv", index=False)
    pd.DataFrame(audit).to_csv(out / "provenance_checks.csv", index=False)
    print(pd.DataFrame(audit)[["case", "archive_byte_match", "reference_elements_verified"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--gas-reference", type=Path)
    args = parser.parse_args()
    prepare(args.out, args.gas_reference)
