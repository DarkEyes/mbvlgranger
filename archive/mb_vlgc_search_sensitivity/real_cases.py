"""Sensitivity of verified original manuscript notebook cases, using their recorded settings."""
import ast
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.io import loadmat

from common import OUT, SRC, invoke, load, recorder, sha, source_cells, timing

ROOT = SRC/"original_cases"
CASES = {"13": ("Old Faithful", "OldFFGeyser"), "18": ("Gas Furnace", "gasfurnace"),
         "20": ("EEG FC5/FC3 CSV", None)}


def settings(cell):
    calls = [n for n in ast.walk(ast.parse(cell["source"])) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "vlf_granger"]
    assert len(calls) == 1
    assert {k.arg: k.value.id for k in calls[0].keywords if k.arg in ("X", "Y")} == {"X": "x", "Y": "y"}
    return {k.arg: ast.literal_eval(k.value) for k in calls[0].keywords if k.arg not in ("X", "Y")}


def main():
    cells = source_cells(ROOT/"cells.json")
    modern = load(source_cells(SRC/"current.json"), (3, 5, 7))
    before = load(source_cells(ROOT/"notebook_before.json"), (3, 5, 7))
    mf, bf = recorder(modern), recorder(before)
    cases, bands, provenance = [], [], []
    for i, (name, field) in CASES.items():
        c = cells[i]
        cfg = settings(c)
        p = ROOT/c["filename"]
        if field:
            x, y = loadmat(p)[field]
        else:
            data = pd.read_csv(p, index_col=0)
            x, y = data["X"].to_numpy(), data["Y"].to_numpy()
        # Stored output from the original notebook is printed to 3 decimals for F/BIC and 6 for p.
        archived = re.findall(r"Overall Causality: (True|False)", c["printed"])[-1] == "True"
        old_p = float(re.findall(r"Combined P-value: ([0-9.]+)", c["printed"])[-1])
        old_bands = re.findall(r"\| F=\s*([-\d.]+) \| p=([-\d.]+) \| BIC=\s*([-\d.]+) \| Lag=\s*(-?\d+) \| Sig=(YES|NO)", c["printed"])
        result, _ = invoke(before, bf, x, y, **cfg)
        assert len(old_bands) == len(result["band_results"]) == len(bf)
        matching = []
        for old, model in zip(old_bands, result["band_results"].itertuples(), strict=True):
            matched = np.all(np.abs(
                np.array([model.f_stat, model.p_value, model.bic_ratio])-np.array(old[:3], dtype=float)
            ) <= [.000501, .000000501, .000501])
            matching.append(bool(matched and model.detected_lag == int(old[3])
                                 and model.significant_individual == (old[4] == "YES")))
        provenance.append(dict(case=name, cell=int(i), filename=p.name, sha256=sha(p), n=len(x),
                               stored_decision=archived, stored_combined_p=old_p,
                               prior_code_replay_decision=bool(result["overall_causality"]),
                               prior_code_replay_combined_p=result["combined_p_value"],
                               stored_bands_matched=sum(matching), stored_bands=len(old_bands),
                               config=json.dumps(cfg), source_order="row 0 -> row 1" if field else "X -> Y"))
        orders = []
        for signed in (True, False):
            result, warnings = invoke(modern, mf, x, y, allow_neg_lag=signed, **cfg)
            cases.append(dict(case=name, n=len(x), signed=signed, overall=bool(result["overall_causality"]),
                              p_value=result["combined_p_value"], n_significant=int(
                                  result["band_results"].significant_individual.sum()), warnings=warnings))
            orders.append([a[0]["max_lag"] for a in mf])
            for key, measured, trace in zip(cfg["bands"], result["band_results"].itertuples(), mf, strict=True):
                fit, anchor, raw, radius, xf, yf, _ = trace
                assert anchor["allow_negative"] == signed
                selected = fit["following_result"]["opt_index_vec"]
                delay = fit["following_result"]["opt_delay"]
                bands.append(dict(case=name, signed=signed, band=key, order=fit["max_lag"],
                                  ccf_anchor=anchor["lag"], dtw_window=radius, hybrid_mean=delay,
                                  hybrid_median=np.median(selected), p_value=measured.p_value,
                                  bic_ratio=measured.bic_ratio, significant=measured.significant_individual,
                                  **timing(selected, delay, fit["max_lag"], fit, anchor, xf)))
        assert orders[0] == orders[1]
    pd.DataFrame(cases).to_csv(OUT/"real_case_predictions.csv", index=False)
    pd.DataFrame(bands).to_csv(OUT/"real_case_band_fits.csv", index=False)
    pd.DataFrame(provenance).to_csv(OUT/"real_case_provenance.csv", index=False)


if __name__ == "__main__":
    main()
