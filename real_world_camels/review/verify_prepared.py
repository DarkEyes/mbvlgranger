"""Verify all staged arrays and summarize seasonal variance by variable."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_camels import HERE, representations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--eligibility", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((HERE / "proposed_config.json").read_text())
    table = pd.read_csv(args.eligibility, dtype={"gauge_id": str, "huc_02": str})
    selected = table[table.all_671_rain_cohort | table.snow_020_cohort]
    primary = selected[selected.primary].sort_values(["baseflow_index", "gauge_id"])
    pilot_ids = [primary.iloc[round((len(primary) - 1) * fraction)].gauge_id
                 for fraction in (.10, .25, .40, .60, .75, .90)]
    expected_paths = {f"{gauge}.npz" for gauge in selected.gauge_id}
    if expected_paths != {file.name for file in args.prepared_dir.glob("*.npz")}:
        raise ValueError("Staged gauges do not match the sensitivity-cohort union")
    dates = pd.date_range(cfg["data"]["first_day"], cfg["data"]["last_day"])
    pp = cfg["preprocessing"]
    trim = pp["filter_edge_trim_each_side_days"]
    months = dates[trim:-trim].month.to_numpy()
    seasonality = []
    staged_bytes = 0
    for row in selected.itertuples(index=False):
        path = args.prepared_dir / f"{row.gauge_id}.npz"
        staged_bytes += path.stat().st_size
        with np.load(path, allow_pickle=False) as staged:
            np.testing.assert_array_equal(staged["dates"], dates.to_numpy(dtype="datetime64[D]"))
            raw = staged["raw"]
            assert raw.shape == (cfg["data"]["source_days"], 2)
            assert np.isfinite(raw).all() and (raw >= 0).all()
            for name in cfg["representations"]:
                values = staged[name]
                assert values.shape == (pp["filter_trimmed_days"], 2) and np.isfinite(values).all()
                assert np.all(values.std(axis=0) > 0)
                if row.primary:
                    variance = np.stack([values[months == month].var(axis=0) for month in range(1, 13)])
                    ratios = variance.max(axis=0) / variance.min(axis=0)
                    seasonality.extend(dict(gauge_id=row.gauge_id, representation=name, variable=key,
                                            monthly_variance_ratio=ratio)
                                       for key, ratio in zip(("precipitation", "discharge"), ratios))
            if row.gauge_id in pilot_ids:
                for name, recomputed in representations(raw, dates, cfg).items():
                    np.testing.assert_array_equal(staged[name], recomputed)
                for mode in ("mean_center_only", "single_pass", "seasonal_scale"):
                    for values in representations(raw, dates, cfg, mode).values():
                        assert np.isfinite(values).all() and values.shape == (pp["filter_trimmed_days"], 2)
    grouped = pd.DataFrame(seasonality).groupby(["representation", "variable"]).monthly_variance_ratio
    result = dict(
        staged_gauges=len(selected), staged_bytes=staged_bytes, planned_pilot_ids=pilot_ids,
        six_gauge_preprocessing_reproducibility="bitwise equal for three primary representations",
        monthly_variance_ratios=[
            dict(representation=band, variable=variable, median=float(group.median()),
                 q25=float(group.quantile(.25)), q75=float(group.quantile(.75)))
            for (band, variable), group in grouped
        ],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
