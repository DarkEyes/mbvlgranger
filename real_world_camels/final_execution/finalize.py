"""Verify finished native outputs, reconcile order metadata, and create the review ZIP."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from freeze import digest
from runner import CONFIG, HERE
import report
from package_review import main as package_main


def gg_band_points(points, band):
    periods = CONFIG["representations"][band]["period_days"]
    if periods is None:
        return points
    frequency = points.cycles_per_day.to_numpy()
    fft_days = round(1 / frequency[0])
    bins = np.rint(frequency * fft_days).astype(np.int64)
    np.testing.assert_allclose(frequency, bins / fft_days, rtol=0, atol=1e-14)
    shortest, longest = periods
    return points.loc[(bins * longest >= fft_days) & (bins * shortest <= fft_days)]


def reconcile_gg_band_edges(results):
    """Use exact membership of integer Fourier bins in the frozen closed bands."""
    directory = results / "gg"
    path = directory / "gg_bands.csv"
    bands = report.load(path)
    previous_counts = bands.frequency_count.copy()
    for (gauge, direction), grouped in bands.groupby(["gauge_id", "direction"]):
        if grouped.spectrum_status.iloc[0] != "ok":
            continue
        points = report.load(directory / f"{gauge}_{direction}_spectrum.csv")
        for row in grouped.itertuples():
            selected = gg_band_points(points, row.band)
            bands.at[row.Index, "frequency_count"] = len(selected)
            if len(selected):
                peak = selected.loc[selected.gg.idxmax()]
                bands.loc[row.Index, ["mean_gg", "peak_gg", "peak_cycles_per_day"]] = [
                    selected.gg.mean(), peak.gg, peak.cycles_per_day]
            if row.inference_status == "ok":
                for method in ("pointwise", "bonferroni"):
                    flags = selected[f"native_{method}"].eq(True)
                    bands.at[row.Index, f"{method}_bins"] = int(flags.sum())
                    bands.at[row.Index, f"native_{method}_any"] = bool(flags.any())
    if "frequency_count_binary_float_audit" not in bands:
        bands["frequency_count_binary_float_audit"] = previous_counts
    for gauge, grouped in bands.groupby("gauge_id"):
        grouped.to_csv(directory / f"{gauge}_bands.csv", index=False)
    bands.to_csv(path, index=False)
    return int(bands.frequency_count.ne(bands.frequency_count_binary_float_audit).sum())


def verify(results):
    manifest = json.loads((results / "run_manifest.json").read_text())
    for filename, field in (("protocol.md", "protocol_sha256"), ("config.json", "config_sha256"),
                            ("protocol_addendum.md", "protocol_addendum_sha256")):
        assert digest(HERE / filename) == manifest[field]
    for script, expected in manifest["scripts_sha256"].items():
        assert digest(HERE / script) == expected
    bands = report.load(results / "gg/gg_bands.csv")
    assert len(bands) == 180
    numbers = {}
    for (gauge, direction), grouped in bands.groupby(["gauge_id", "direction"]):
        status = grouped.spectrum_status.unique()
        assert len(status) == 1
        if status[0] != "ok":
            continue
        points = report.load(results / "gg" / f"{gauge}_{direction}_spectrum.csv")
        assert len(points) > 0 and points.cycles_per_day.is_monotonic_increasing
        assert np.isfinite(points[["cycles_per_day", "gg"]].to_numpy()).all()
        assert points.gauge_id.eq(gauge).all() and points.direction.eq(direction).all()
        for row in grouped.itertuples():
            keep = gg_band_points(points, row.band)
            assert len(keep) == row.frequency_count
            if row.inference_status == "ok":
                assert keep.native_pointwise.eq(True).sum() == row.pointwise_bins
                assert keep.native_bonferroni.eq(True).sum() == row.bonferroni_bins
        numbers[(gauge, direction)] = len(points)
    ccf = report.load(results / "ccf.csv")
    refs = report.load(results / "references.csv").query("status == 'ok'")
    fits = report.load(results / "fits.csv")
    for record in refs.itertuples():
        q = ccf.loc[(ccf.gauge_id == record.gauge_id) & (ccf.direction == record.direction)
                    & (ccf.setting == record.setting) & (ccf.band == record.band)]
        rep = CONFIG["representations"][record.band]
        horizon = rep["search_limit_days"] if record.setting == "primary" else CONFIG["shared_horizon_days"]
        np.testing.assert_array_equal(q.lag_days, np.arange(-horizon, horizon + 1))
        assert len(q.loc[q.lag_days.eq(record.ccf_delay)]) == 1
        np.testing.assert_allclose(q.loc[q.lag_days.eq(record.ccf_delay), "r"], record.ccf_r, atol=1e-12)
    figures = sorted(p.stem for p in (results / "figures").glob("*.png"))
    expected_figures = sorted(x["gauge_id"] for x in CONFIG["selection"]["cohort"] if x["representative"])
    assert figures == expected_figures
    return dict(verified_utc=datetime.now(timezone.utc).isoformat(), gauges=len(manifest["gauges"]),
                fits=len(fits), fits_failed=int(fits.fit_status.ne("ok").sum()), ccf_curves=len(refs),
                ccf_values=len(ccf), gg_band_rows=len(bands), gg_spectra=len(numbers),
                gg_inference_directions=int(bands.query("band == 'broadband'").inference_status.eq("ok").sum()),
                figures=figures, archive_validation="all requested output files and ZIP integrity checked by package_review.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    out = args.results
    with (out / "gg_order_verification.log").open("w") as log:
        subprocess.run(["Rscript", "--vanilla", str(HERE / "verify_gg_orders.R"), str(HERE / "config.json"),
                        str(out), str(args.workers)], env=os.environ | {"LC_ALL": "C"},
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    reconciled_bands = reconcile_gg_band_edges(out)
    data = report.summarize(out)
    report.representative_figures(out, *data[:4])
    report.findings(out, data)
    with (out / "findings.md").open("a") as output:
        output.write("\n" + (HERE / "interpretation.md").read_text())
    verified = verify(out)
    verified["gg_band_rows_with_integer_edge_reconciliation"] = reconciled_bands
    (out / "final_verification.json").write_text(json.dumps(verified, indent=2) + "\n")
    sys.argv = [sys.argv[0], "--notebook", str(args.notebook), "--prepared", str(args.prepared),
                "--results", str(out), "--zip", str(args.zip)]
    package_main()


if __name__ == "__main__":
    main()
