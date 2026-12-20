"""Freeze the cohort using metadata only. Read staged files only to hash them."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent / "review"
SEED = 15529996


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select(table):
    eligible = table.loc[table.primary].sort_values(
        ["baseflow_index", "gauge_id"], ignore_index=True
    )
    assert len(eligible) == 274
    rng = np.random.Generator(np.random.PCG64(SEED))
    selected = []
    for number, positions in enumerate(np.array_split(np.arange(len(eligible)), 3), 1):
        pool = eligible.iloc[positions].reset_index(drop=True)
        shuffled = pool.iloc[rng.permutation(len(pool))]
        first_by_region = shuffled.drop_duplicates("huc_02")
        seats = first_by_region.head(10)
        if len(seats) < 10:
            seats = pd.concat([seats, shuffled.loc[~shuffled.index.isin(seats.index)].head(10 - len(seats))])
        mid_bfi = pool.baseflow_index.median()
        seats = seats.assign(distance=(seats.baseflow_index - mid_bfi).abs())
        representative = seats.sort_values(["distance", "gauge_id"]).iloc[0].gauge_id
        selected.append(seats.assign(bfi_tertile=number, representative=seats.gauge_id.eq(representative)))
    return pd.concat(selected).sort_values(["bfi_tertile", "baseflow_index", "gauge_id"])


def main():
    staged = Path(sys.argv[1])
    eligibility = REVIEW / "evidence/basin_eligibility.csv"
    prior = json.loads((REVIEW / "proposed_config.json").read_text())
    table = pd.read_csv(eligibility, dtype={"gauge_id": str, "huc_02": str})
    cohort = select(table)
    columns = ["gauge_id", "gauge_name", "huc_02", "bfi_tertile", "baseflow_index", "representative",
               "frac_snow", "aridity", "area_gages2", "slope_mean", "fraction_zero_precipitation"]
    cohort[columns].to_csv(HERE / "cohort.csv", index=False)
    config = {
        "state": "frozen before CAMELS model execution",
        "freeze_date_bangkok": "2026-12-15",
        "execution_gate": "Teddy confirms he sent the frozen protocol to the advisor",
        "data": {key: value for key, value in prior["data"].items() if key != "sensitivity"},
        "selection": {"seed": SEED, "rng": "NumPy PCG64", "per_tertile": 10,
                      "tertile_sizes": [92, 91, 91], "eligible_csv_sha256": digest(eligibility),
                      "cohort_csv_sha256": digest(HERE / "cohort.csv"),
                      "cohort": cohort[columns].to_dict("records")},
        "preprocessing": {key: value for key, value in prior["preprocessing"].items()
                          if key not in ("timing_sensitivities", "seasonal_scale_sensitivity")},
        "representations": prior["representations"],
        "shared_horizon_days": 45,
        "support": {"inner_trim_days_each_side": 365, "fit_days": 5845,
                    "regression_rows": 5842, "timing_trim_days_each_side": 45, "timing_days": 5755,
                    "fit_start": "1991-10-01", "fit_end": "2007-10-01",
                    "timing_start": "1991-11-15", "timing_end": "2007-08-17"},
        "estimator": {key: value for key, value in prior["estimator"].items()
                      if key not in ("timing", "valid_timing")},
        "detection": {"band_and_broadband": "native enhanced decision (XgCsY OR XgCsY_ftest)",
                      "MB": "native cell 5 aggregation over successful externally validated bands",
                      "denominator": 30,
                      "failures": "zero detection credit for failed method-direction; MB requires both bands for primary credit"},
        "timing": {"characteristic": "floating arithmetic mean of signed selected hybrid vector",
                   "negative": "retain signed negative-anchor fallback, explicitly flagged",
                   "missing": "no imputation; no ordering credit; exclude from complete-case rho"},
        "ccf": {"method": "signed Pearson on common 5755-day target support",
                "peak": "max absolute r; ties smallest absolute lag, then smaller signed lag",
                "competing_peak_abs_r_tolerance": 0.01, "competing_peak_min_separation_days": 2},
        "gg": {"package": "grangers", "version": "0.1.0", "vars_version": "1.6-1",
               "tseries_version": "0.10-58", "R_version": "4.5.1",
               "representation": "broadband", "ic": "SC", "max_lag": 45, "type": "none", "p": 0,
               "nboots": 1000, "conf": 0.95, "bp": None, "ts_boot": 1,
               "seed_base": 20261215, "seed_rule": "base plus one-based gauge ID sorted index",
               "rng": ["Mersenne-Twister", "Inversion", "Rejection"]},
        "predictions": {"P1_forward_min": .70, "P2_reverse_max": .10,
                        "P3_ordered_min": .60, "P3_difference_min_days": 1,
                        "P4_exploratory_rho_target": .20, "P5a_advantage_min": .05},
        "staged_sha256": {name: digest(staged / (name + ".npz")) for name in cohort.gauge_id},
    }
    dates = pd.date_range(prior["data"]["first_day"], prior["data"]["last_day"])
    for name, trim in (("fit", 730), ("timing", 775)):
        config["support"][f"{name}_start"] = dates[trim].date().isoformat()
        config["support"][f"{name}_end"] = dates[-trim-1].date().isoformat()
    (HERE / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
