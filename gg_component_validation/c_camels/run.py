"""Reuse the 120 shared-horizon CAMELS diagonals and run 120 off-diagonals."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from component_pairs import CAMELS, ComponentPairs, frozen  # noqa: E402

ARCHIVE = ROOT / "research/frozen/CAMELS_final_results_review.zip"
CONFIG = frozen.CONFIG
FROZEN_RESULTS = CAMELS / "results"
SUPPORT = CONFIG["support"]
HORIZON = CONFIG["shared_horizon_days"]
TRIM = SUPPORT["timing_trim_days_each_side"]
BANDS = ("high", "low")
FROZEN_TABLES = ("fits.csv", "references.csv", "ccf.csv", "timing_summary.csv", "timing_comparisons.csv",
                 "hybrid_ordering.csv", "ccf_ordering.csv", "predictions.csv", "reference_summary.csv",
                 "benchmark_forward_comparison.csv", "benchmark_detection_summary.csv",
                 "paired_forward_detection.csv", "detection_summary.csv")


def archive_csv(z, name):
    file = FROZEN_RESULTS / name
    assert z.read(f"results/{name}") == file.read_bytes()
    return pd.read_csv(file, dtype={"gauge_id": str})


def precheck():
    fixtures = json.loads((HERE.parent / "b_synthetic/fixture_results.json").read_text())
    assert fixtures["status"] == "pass" and fixtures["wrapped_fits"] == 4
    assert CONFIG["estimator"]["allow_neg_lag"] and not CONFIG["estimator"]["auto_lag"]
    assert (HORIZON, frozen.ORDER, TRIM, SUPPORT["fit_days"], SUPPORT["regression_rows"]) == (45, 3, 45, 5845, 5842)
    assert CONFIG["representations"]["high"]["period_days"] == [3, 10]
    assert CONFIG["representations"]["low"]["period_days"] == [30, 240]
    with ZipFile(ARCHIVE) as sealed:
        for name in ("config.json", "runner.py", "cohort.csv"):
            assert sealed.read(name) == (CAMELS / name).read_bytes()
        tables = {name: archive_csv(sealed, name) for name in FROZEN_TABLES}
        fits = tables["fits.csv"]
        diag = fits[fits.setting.eq("shared")].copy()
        assert len(diag) == 120 and diag.band.isin(BANDS).all() and diag.horizon_days.eq(HORIZON).all()
        assert diag.max_lag.eq(frozen.ORDER).all() and diag.n_obs.eq(SUPPORT["regression_rows"]).all()
        assert diag.fit_status.eq("ok").all()
        fingerprints = []
        for gauge, sha in sorted(CONFIG["staged_sha256"].items()):
            staged = sealed.read(f"inputs/{gauge}.npz")
            assert sha256(staged).hexdigest() == sha
            path = FROZEN_RESULTS / "trajectories" / f"{gauge}.npz"
            trajectory = sealed.read(f"results/trajectories/{gauge}.npz")
            assert trajectory == path.read_bytes()
            fingerprints.append(dict(gauge_id=gauge, staged_sha256=sha,
                                     archived_trajectory_sha256=sha256(trajectory).hexdigest()))
    pd.DataFrame(fingerprints).to_csv(HERE / "input_fingerprints.csv", index=False)
    return tables


def basin(item):
    gauge, saved_rows, references, ccf_points = item
    inner = SUPPORT["inner_trim_days_each_side"]
    with ZipFile(ARCHIVE) as archive:
        data = archive.read(f"inputs/{gauge}.npz")
    assert sha256(data).hexdigest() == CONFIG["staged_sha256"][gauge]
    with np.load(BytesIO(data), allow_pickle=False) as stage:
        prep = {name: frozen.standardize(stage[name][inner:-inner]) for name in BANDS}
        dates = stage["dates"][365 + inner:-365 - inner]
    with np.load(FROZEN_RESULTS / "trajectories" / f"{gauge}.npz", allow_pickle=False) as bundle:
        prior = dict(bundle)
    np.testing.assert_array_equal(dates, prior["fit_dates"])
    assert str(dates[0]) == SUPPORT["fit_start"] and str(dates[-1]) == SUPPORT["fit_end"]
    np.testing.assert_array_equal(dates[frozen.ORDER:], prior["regression_dates"])
    timing = prior["timing_mask"]
    expected_timing = (np.arange(len(dates)) >= TRIM) & (np.arange(len(dates)) < len(dates) - TRIM)
    np.testing.assert_array_equal(timing, expected_timing)
    traces = {name: prior[name] for name in ("fit_dates", "regression_dates", "timing_mask")}
    est = ComponentPairs()
    fit_rows = []
    for direction, (sx, ty) in frozen.DIRECTIONS.items():
        source = {name: values[:, sx] for name, values in prep.items()}
        target = {name: values[:, ty] for name, values in prep.items()}
        source_variable, target_variable = ("precipitation", "streamflow") if sx == 0 else ("streamflow", "precipitation")
        for sb in BANDS:
            for tb in BANDS:
                prefix = f"{direction}__{sb}_to_{tb}"
                core = dict(gauge_id=gauge, direction=direction, source_band=sb, target_band=tb,
                            source_variable=source_variable, target_variable=target_variable,
                            setting="shared", source_period_days="-".join(map(str, CONFIG["representations"][sb]["period_days"])),
                            target_period_days="-".join(map(str, CONFIG["representations"][tb]["period_days"])))
                if sb == tb:
                    row, ref = saved_rows[direction, sb], references[direction, sb].copy()
                    ref["reference_status"] = ref.pop("status")
                    df = row["n_obs"] - 2 * frozen.ORDER - 1
                    offset = prior[f"{direction}__shared__{sb}__effective_x_offsets"]
                    summary = dict(lag_unit="days", sampling_rate=1, horizon=HORIZON, timing_trim=TRIM,
                                   regression_order=frozen.ORDER, fit_attempted=False, input_rows=len(dates),
                                   signed_search=True, inclusive_dtw=True, alpha=.05, gamma=.5,
                                   mean_lag_seconds=row["characteristic_days"] * 86400,
                                   first_effective_source_at_target_share=float(np.mean(offset[:, 0] == 0)),
                                   all_effective_source_at_target_share=float(np.mean(offset == 0)),
                                   df_numerator=frozen.ORDER, df_denominator=df)
                    fit_rows.append(row | ref | summary | core | dict(evidence="archived_shared_diagonal"))
                    for key in ("hybrid", "native_ccf", "effective_x_offsets"):
                        traces[f"{prefix}__{key}"] = prior[f"{direction}__shared__{sb}__{key}"]
                    traces[f"{prefix}__reference_ccf"] = ccf_points[direction, sb]
                    assert traces[f"{prefix}__hybrid"][timing].mean() == row["characteristic_days"] or np.isclose(
                        traces[f"{prefix}__hybrid"][timing].mean(), row["characteristic_days"], rtol=1e-13, atol=1e-14)
                    continue
                row, trace, curve = est.evaluate(source, target, sb, tb, HORIZON, TRIM, 1, "days")
                fit_rows.append(core | row | dict(evidence="new_off_diagonal"))
                for key, values in trace.items():
                    traces[f"{prefix}__{key}"] = values
                if curve is not None:
                    traces[f"{prefix}__reference_ccf"] = curve.r.to_numpy()
                    traces[f"{prefix}__competing_ccf"] = curve.competing.to_numpy()
    path = HERE / "trajectories" / f"{gauge}.npz"
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **traces)
    path.with_suffix(".tmp").replace(path)
    return fit_rows


def recover_predictions(tables):
    recovered = HERE / "frozen_predictions"
    recovered.mkdir(exist_ok=True)
    for name in FROZEN_TABLES:
        if name != "fits.csv":
            blob = (FROZEN_RESULTS / name).read_bytes()
            (recovered / name).write_bytes(blob)
    cohort = pd.read_csv(CAMELS / "cohort.csv", dtype={"gauge_id": str})
    timing = tables["timing_comparisons.csv"]
    g = timing[timing.setting.eq("primary")].merge(cohort[["gauge_id", "baseflow_index"]], on="gauge_id", validate="one_to_one")
    rho = spearmanr(g.low_days_hybrid, g.baseflow_index)
    f = tables["fits.csv"]
    reverse = f[f.direction.eq("Q_to_P") & f.band.isin(BANDS)]
    forward_by_direction = []
    for (direction, setting, band), block in f.groupby(["direction", "setting", "band"]):
        forward_by_direction.append(dict(direction=direction, setting=setting, band=band,
            usable=int(block.fit_status.eq("ok").sum()), negative_characteristic=int(block.characteristic_days.lt(0).sum()),
            positive_characteristic=int(block.characteristic_days.gt(0).sum()),
            zero_characteristic=int(block.characteristic_days.eq(0).sum()),
            fallback=int(block.negative_anchor_fallback.sum()),
            median_characteristic=float(block.characteristic_days.median()),
            enhanced_positive=int(block.native_enhanced.sum())))
    assert len(reverse) == 120
    pd.DataFrame(forward_by_direction).to_csv(recovered / "signed_temporal_ordering.csv", index=False)
    p4 = tables["predictions.csv"].set_index("prediction").loc["P4"]
    np.testing.assert_allclose(rho.statistic, p4.estimate, atol=1e-14, rtol=0)
    g[["gauge_id", "baseflow_index", "low_days_hybrid"]].to_csv(recovered / "bfi_pairs.csv", index=False)
    outcome = dict(n=len(g), spearman_rho=float(rho.statistic), asymptotic_two_sided_p=float(rho.pvalue),
                   p_note="New descriptive calculation on original P4 pairs, without spatial correction",
                   ccf_ordered=int(g.ordered_ccf.sum()), hybrid_ordered=int(g.ordered_hybrid.sum()),
                   contrast_abs_diff_at_least_1_day=int(g.difference_of_contrasts_days.abs().ge(1).sum()),
                   hybrid_median_contrast_days=float(g.difference_days_hybrid.median()),
                   ccf_median_contrast_days=float(g.difference_days_ccf.median()))
    (recovered / "p4_and_p5b.json").write_text(json.dumps(outcome, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tables = precheck()
    recover_predictions(tables)
    fits = tables["fits.csv"]
    refs = tables["references.csv"]
    ccf = tables["ccf.csv"]
    ccf = ccf[ccf.setting.eq("shared")]
    tasks = []
    for gauge in sorted(CONFIG["staged_sha256"]):
        rows = fits[fits.gauge_id.eq(gauge) & fits.setting.eq("shared")].set_index(["direction", "band"])
        references = refs[refs.gauge_id.eq(gauge) & refs.setting.eq("shared")].set_index(["direction", "band"])
        by_pair = ccf[ccf.gauge_id.eq(gauge)].groupby(["direction", "band"])
        corr = {key: g.sort_values("lag_days").r.to_numpy() for key, g in by_pair}
        assert all(len(r) == 2*HORIZON+1 for r in corr.values())
        assert len(rows) == len(references) == len(corr) == 4
        tasks.append((gauge, rows.to_dict("index"), references.to_dict("index"), corr))
    assert 4 * len(tasks) == 120
    (HERE / "trajectories").mkdir(exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(basin, tasks):
            rows.extend(result)
            print(result[0]["gauge_id"], sum(row["fit_attempted"] for row in result),
                  sum(row["fit_status"] == "ok" for row in result), flush=True)
    table = pd.DataFrame(rows)
    assert len(table) == 240 and table.fit_attempted.sum() == 120
    assert table[table.fit_status.eq("ok")].n_obs.eq(SUPPORT["regression_rows"]).all()
    table.to_csv(HERE / "fits.csv", index=False)


if __name__ == "__main__":
    main()
