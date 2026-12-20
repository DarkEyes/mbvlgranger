"""Verify retained source files and prepare daily CAMELS inputs without bivariate fitting."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from sources.prepare_original import DATES, rain_and_flow, longest_run

HERE = Path(__file__).resolve().parent


def digest(path, algorithm):
    checksum = hashlib.new(algorithm)
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def verify(path, expected_size, expected_md5):
    md5 = digest(path, "md5")
    if path.stat().st_size != expected_size or md5 != expected_md5:
        raise ValueError(f"Source mismatch: {path.name}")
    return {"file": path.name, "bytes": expected_size, "md5": md5, "sha256": digest(path, "sha256")}


def load_attributes(data):
    columns = {
        "name": ["gauge_name", "huc_02"],
        "clim": ["frac_snow", "p_mean", "aridity"],
        "hydro": ["baseflow_index", "q_mean"],
        "topo": ["area_gages2", "area_geospa_fabric", "elev_mean", "slope_mean"],
    }
    frames = []
    for name, names in columns.items():
        frame = pd.read_csv(data / f"camels_{name}.txt", sep=";", dtype={"gauge_id": str, "huc_02": str})
        frames.append(frame.set_index("gauge_id", verify_integrity=True)[names])
    if len(frames[0]) != 671 or any(set(frame.index) != set(frames[0].index) for frame in frames):
        raise ValueError("Attribute gauge IDs differ from the 671-gauge release")
    return pd.concat(frames, axis=1).sort_index()


def representations(values, dates, config, mode="primary"):
    """Return pre-standardization, edge-trimmed arrays. Columns preserve P and Q units."""
    pp = config["preprocessing"]
    anomaly = values - values.mean(axis=0)
    if mode != "mean_center_only":
        day = (dates - pd.Timestamp(pp["annual_origin"])).days.to_numpy()
        phase = 2 * np.pi * day / pp["annual_period_days"]
        terms = [fn(h * phase) for h in range(1, pp["annual_harmonics"] + 1) for fn in (np.sin, np.cos)]
        design = np.column_stack([np.ones(len(dates)), *terms])
        anomaly = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
        if mode == "seasonal_scale":
            spec = pp["seasonal_scale_sensitivity"]
            n_bins = spec["bins"]
            fraction = np.mod(phase / (2 * np.pi), 1)
            day_bin = np.floor(n_bins * fraction).astype(int)
            centers = (np.arange(n_bins) + 0.5) / n_bins
            rms = np.sqrt(np.stack([np.mean(anomaly[day_bin == i] ** 2, axis=0) for i in range(n_bins)]))
            floor = spec["rms_floor_as_fraction_of_global_rms"] * np.sqrt(np.mean(anomaly ** 2, axis=0))
            rms = np.maximum(rms, floor)
            scale = np.column_stack([np.interp(fraction, centers, column, period=1) for column in rms.T])
            anomaly = anomaly / scale
    trim = pp["filter_edge_trim_each_side_days"]
    output = {}
    for name, band in config["representations"].items():
        edges = band["cycles_per_day"]
        filtered = anomaly
        if edges is not None:
            sos = signal.butter(pp["filter_order"], edges, fs=config["data"]["samples_per_day"],
                                btype="bandpass", output="sos")
            if mode == "single_pass":
                filtered = signal.sosfilt(sos, anomaly, axis=0)
            else:
                filtered = signal.sosfiltfilt(sos, anomaly, axis=0, padtype="odd")
        output[name] = filtered[trim:-trim]
    return output


def audit_gauge(source, forcing, flow, gauge, dates, settings, qc):
    rain, discharge, area = rain_and_flow(source, forcing.filename, flow.filename, gauge)
    p = rain.rain.reindex(DATES)
    q = discharge.flow.reindex(DATES)
    flags = discharge.qc.reindex(DATES)
    qc.update(discharge.qc.fillna("<blank>"))
    valid_p = p.ge(0) & np.isfinite(p)
    valid_q = q.ge(0) & np.isfinite(q) & flags.isin(settings["acceptable_discharge_qc"])
    valid_pair = valid_p & valid_q
    p_window = p.loc[dates].where(valid_p.loc[dates])
    q_window = q.loc[dates].where(valid_q.loc[dates])
    d = int((~valid_q.loc[dates]).sum())
    r = int((~valid_p.loc[dates]).sum())
    complete = (d == r == 0) and min(p_window.nunique(), q_window.nunique()) > 1
    wet = p_window.dropna()
    return dict(
        gauge_id=gauge, forcing_area_km2=area, precipitation_days=len(rain), discharge_days=len(discharge),
        precipitation_start=str(rain.index[0].date()), precipitation_end=str(rain.index[-1].date()),
        discharge_start=str(discharge.index[0].date()), discharge_end=str(discharge.index[-1].date()),
        precipitation_hour_labels=",".join(map(str, sorted(rain.hour.unique()))),
        date_vectors_identical=rain.index.equals(discharge.index), discharge_dates_absent=len(DATES)-len(discharge),
        precipitation_unavailable=int((~valid_p).sum()), discharge_unavailable=int((~valid_q).sum()),
        precipitation_unavailable_primary=r, discharge_unavailable_primary=d,
        discharge_estimated_primary=int(flags.loc[dates].eq("A:e").sum()),
        longest_complete_days=longest_run(valid_pair.to_numpy()), complete_nonconstant=complete,
        fraction_zero_precipitation=float(wet.eq(0).mean()),
        fraction_precipitation_below_1mm=float(wet.lt(1).mean()),
        longest_dry_spell_days=longest_run(p_window.eq(0).to_numpy()),
        zero_discharge_days=int(q_window.eq(0).sum()),
    ), np.column_stack([p_window, q_window])


def plot_cohort(audit, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for label, selected, color in [
        ("Primary cohort", audit.primary, "#25695b"),
        ("Other release gauges", ~audit.primary, "#757595"),
    ]:
        axes[0].hist(audit.loc[selected, "fraction_zero_precipitation"] * 100,
                     bins=np.arange(0, 101, 5), histtype="step", linewidth=2, label=label, color=color)
        axes[1].scatter(audit.loc[selected, "frac_snow"], audit.loc[selected, "baseflow_index"],
                        s=9, alpha=.5, color=color)
    axes[0].set(xlabel="Days with exactly zero precipitation (%)", ylabel="Gauge count")
    axes[0].legend(frameon=False)
    axes[1].set(xlabel="Fraction of precipitation on subfreezing days", ylabel="Baseflow index")
    axes[1].axvline(.10, linestyle=":", color=".4")
    fig.savefig(output / "sparsity_and_attributes.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Optional official full forcing and flow ZIP")
    parser.add_argument("--prepared-dir", type=Path, help="Optional per-gauge arrays for later fitting")
    args = parser.parse_args()
    config = json.loads((HERE / "proposed_config.json").read_text())
    provenance = json.loads((HERE / "sources/provenance.json").read_text())
    settings = config["data"]
    dates = pd.date_range(settings["first_day"], settings["last_day"])
    assert len(dates) == settings["source_days"]
    inputs = []
    for name, info in provenance["local_files"].items():
        if name != "daymet_and_usgs_selected.zip" or not args.archive:
            inputs.append(verify(args.data_dir / name, info["bytes"], info["md5"]))
    archive = args.archive or args.data_dir / "daymet_and_usgs_selected.zip"
    if args.archive:
        upstream = provenance["upstream_source_archive"]
        inputs.append(verify(archive, upstream["bytes"], upstream["checksum"].split(":")[1]))
    manifest = {"record": settings["record"], "inputs": inputs,
                "upstream_source_archive": provenance["upstream_source_archive"], "series_members": []}
    attr = load_attributes(args.data_dir)
    subset = set((args.data_dir / "531_basin_list.txt").read_text().split())
    if len(subset) != 531 or not subset <= set(attr.index):
        raise ValueError("Unexpected benchmark gauge list")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.prepared_dir:
        args.prepared_dir.mkdir(parents=True, exist_ok=True)
    audit = []
    qc = Counter()
    with ZipFile(archive) as source:
        p_files, q_files = {}, {}
        for entry in source.infolist():
            name = entry.filename
            for target, valid in [
                (p_files, "/basin_mean_forcing/daymet/" in name and name.endswith("_lump_cida_forcing_leap.txt")),
                (q_files, name.endswith("_streamflow_qc.txt")),
            ]:
                if valid:
                    key = Path(name).name.split("_")[0]
                    if key in target:
                        raise ValueError(f"Duplicate member for {key}")
                    target[key] = entry
        if set(p_files) != set(attr.index) or set(q_files) != set(attr.index):
            raise ValueError("Unexpected Daymet or USGS gauge coverage")
        area_members = [name for name in source.namelist() if Path(name).name == "basin_size_errors_10_percent.txt"]
        area_member, = area_members
        flagged = {line.split()[1] for line in source.read(area_member).decode().splitlines()[1:] if line.strip()}
        for gauge, attributes in attr.iterrows():
            p_file, q_file = p_files[gauge], q_files[gauge]
            row, raw = audit_gauge(source, p_file, q_file, gauge, dates, settings, qc)
            for kind, member in [("Daymet", p_file), ("USGS", q_file)]:
                manifest["series_members"].append(dict(gauge_id=gauge, kind=kind, path=member.filename,
                                                       bytes=member.file_size, crc32=f"{member.CRC:08x}"))
            in_subset = gauge in subset
            snow = attributes.frac_snow
            usable_attrs = (0 <= snow <= 1 and 0 <= attributes.baseflow_index <= 1
                            and np.isfinite(attributes.area_gages2) and attributes.area_gages2 > 0
                            and len(str(attributes.huc_02)) == 2)
            usable = row["complete_nonconstant"] and usable_attrs
            rain_dominated = snow <= settings["primary"]["max_snow_fraction"]
            exclusions = [reason for applies, reason in [
                (not in_subset, "outside_published_531"), (not rain_dominated, "snow_fraction_above_0.10"),
                (not usable_attrs, "missing_or_invalid_required_attribute"),
                (row["precipitation_unavailable_primary"] > 0, "unavailable_precipitation"),
                (row["discharge_unavailable_primary"] > 0, "unavailable_discharge"),
                (not row["complete_nonconstant"] and
                 row["precipitation_unavailable_primary"] == row["discharge_unavailable_primary"] == 0,
                 "constant_series"),
            ] if applies]
            primary = not exclusions
            sens = settings["sensitivity"]
            low_snow, high_snow = sens["published_531_snow_limits"]
            row.update(attributes.to_dict(), published_531=in_subset, archive_area_error=gauge in flagged,
                       primary=primary, primary_exclusions="|".join(exclusions),
                       all_671_rain_cohort=usable and snow <= sens["all_candidates_snow_fraction"],
                       snow_005_cohort=usable and in_subset and snow <= low_snow,
                       snow_020_cohort=usable and in_subset and snow <= high_snow,
                       primary_estimated_cap=primary and row["discharge_estimated_primary"] / len(dates)
                       <= sens["max_estimated_discharge_fraction"])
            audit.append(row)
            if args.prepared_dir and (row["all_671_rain_cohort"] or row["snow_020_cohort"]):
                prepared = representations(raw, dates, config)
                expected = config["preprocessing"]["filter_trimmed_days"]
                if any(values.shape != (expected, 2) or not np.isfinite(values).all()
                       for values in prepared.values()):
                    raise ValueError(f"Invalid prepared arrays for {gauge}")
                temporary = args.prepared_dir / f"{gauge}.tmp.npz"
                np.savez_compressed(temporary, raw=raw, dates=dates.to_numpy(dtype="datetime64[D]"), **prepared)
                temporary.replace(args.prepared_dir / f"{gauge}.npz")
    frame = pd.DataFrame(audit)
    primary = frame[frame.primary]
    if len(primary) != settings["primary"]["expected_basins"]:
        raise ValueError("Primary cohort count differs from the protocol")
    counts = {col: int(frame[col].sum()) for col in (
        "primary", "all_671_rain_cohort", "snow_005_cohort", "snow_020_cohort", "primary_estimated_cap",
        "complete_nonconstant", "date_vectors_identical", "precipitation_unavailable", "discharge_unavailable",
        "discharge_unavailable_primary", "discharge_dates_absent")}
    counts.update(full_coverage=int(frame.longest_complete_days.eq(len(DATES)).sum()),
                  complete_7305_days_anywhere=int(frame.longest_complete_days.ge(len(dates)).sum()),
                  release_gauges=len(frame), union_prepared_gauges=int((frame.all_671_rain_cohort | frame.snow_020_cohort).sum()),
                  primary_huc_counts=primary.huc_02.value_counts().sort_index().to_dict(),
                  primary_estimated_days=int(primary.discharge_estimated_primary.sum()),
                  primary_exclusion_patterns=frame.loc[~frame.primary, "primary_exclusions"].value_counts().to_dict(),
                  primary_zero_precip_day_fraction=primary.fraction_zero_precipitation.quantile([0,.25,.5,.75,1]).to_dict(),
                  primary_below_1mm_day_fraction=primary.fraction_precipitation_below_1mm.quantile([0,.5,1]).to_dict(),
                  primary_max_dry_spell_days=int(primary.longest_dry_spell_days.max()),
                  qc_counts=dict(qc))
    for filename, payload in [("data_manifest.json", manifest), ("eligibility_summary.json", counts)]:
        (args.out / filename).write_text(json.dumps(payload, indent=2) + "\n")
    frame.to_csv(args.out / "basin_eligibility.csv", index=False)
    plot_cohort(frame, args.out)


if __name__ == "__main__":
    main()
