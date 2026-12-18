"""Reproduce the diagnostic lag experiment from the repository root."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
from unittest.mock import patch

from dtaidistance import dtw
import numpy as np
import pandas as pd
from scipy.io import loadmat

from extraction import check_closed_path, latest_source_lags, witness_path
from summarize import summarize, plot

HERE = Path(__file__).resolve().parent
sys.path[:0] = ["lag_recovery_final", "synthetic_revision"]
import evaluate as previous
from generate import schedule, signal

CFG = json.loads((HERE / "config.json").read_text())
BANDS = previous.FROZEN["frequency_bands_hz"]["multifreq_variable"]


def frozen_signals(d, case_id, horizon):
    """Reconstruct and verify the frozen clean components and both noise draws."""
    seed = CFG["multifreq_signal_seed_base"] + case_id
    rng = np.random.RandomState(seed)
    n = rng.randint(500, 2001)
    assert n == len(d["x"]) and d["fs"] == 250
    assert list(d["frequencies"]) == [10, 40, 80] and list(d["true_lags"]) == [15, 8, 4]
    time = np.arange(n) / d["fs"]
    components = np.array([rng.uniform(0.8, 1.2) * np.sin(
        2 * np.pi * frequency * time + rng.uniform(0, 2 * np.pi))
        for frequency in d["frequencies"]])
    x_noise = 0.3 * rng.randn(n)
    coeff = rng.normal(0, 1, len(components))
    y_noise = 0.3 * rng.randn(n)
    np.testing.assert_array_equal(coeff, d["coupling_coeffs"])
    np.testing.assert_allclose(d["x"], components.sum(axis=0) + x_noise, atol=1e-14, rtol=0)
    source, holds = schedule(n, d["true_lags"], CFG["multifreq_original_hold_seed_sequence"][1], case_id)
    np.testing.assert_array_equal(source, d["source_indices"])
    np.testing.assert_array_equal(np.arange(n) - source, d["delay_trajectories"])
    np.testing.assert_array_equal([h["hold_start"] for h in holds], d["hold_starts"])
    np.testing.assert_array_equal([h["hold_duration"] for h in holds], d["hold_durations"])
    np.testing.assert_allclose(d["y"], signal(components, coeff, source) + y_noise, atol=1e-14, rtol=0)
    assert (d["delay_trajectories"] <= horizon).all()
    return seed, components, x_noise, y_noise


def new_maps(d, gradual, horizon):
    """Use the same plateaus and transition intervals in both new schedules."""
    n = len(d["x"])
    t = np.arange(n)
    source, plateaus, transitions, witnesses = [], [], [], []
    for base, start, duration in zip(d["true_lags"], d["hold_starts"], d["hold_durations"]):
        rise = int(duration - 1)
        top = base + rise
        plateau_start = start + rise
        release = plateau_start + CFG["plateau_samples"]
        plateau = (t >= plateau_start) & (t < release)
        up = (t > start) & (t < plateau_start)
        down = (t >= release) & (t < release + rise)
        transition = up | down
        # Taper both ends to zero identically so closed endpoints can match truth.
        lag = np.minimum(np.minimum(t, n - 1 - t), base)
        assert start > base and release + rise < n - base
        lag[plateau] = top
        lag[up] = base + (t[up] - start) if gradual else top
        lag[down] = top - 1 - (t[down] - release) if gradual else base
        mapped = t - lag
        assert (mapped >= 0).all() and (mapped < n).all()
        assert lag.min() == 0 and lag.max() == top and top <= horizon
        assert plateau.sum() == CFG["plateau_samples"] and (lag[plateau] == top).all()
        if gradual:
            assert (np.abs(np.diff(lag)) <= 1).all() and (np.diff(mapped) >= 0).all()
            path = witness_path(mapped)
            check_closed_path(path, n, horizon)
            np.testing.assert_array_equal(latest_source_lags(path, n, n), lag)
            witnesses.append(path)
        else:
            assert (np.diff(mapped) < 0).any() == (rise > 1)
        source.append(mapped)
        plateaus.append(plateau)
        transitions.append(transition)
    return np.array(source), np.array(plateaus), np.array(transitions), witnesses


def original_maps(row, d):
    truths = previous.ground_truth(row, d, {})
    sources = np.stack([v[0] for v in truths.values()])
    holds = np.stack([v[1] for v in truths.values()])
    transitions = np.zeros_like(holds)
    for j, (source, held) in enumerate(zip(sources, holds)):
        lo, hi = np.flatnonzero(held)[[0, -1]]
        if row.regime == "multifreq_variable":
            assert (np.diff(source[lo:hi+1]) == 0).all()
            assert (np.diff(source) >= 0).all() and source[hi+1] - source[hi] == hi - lo + 1
            transitions[j, lo+1:hi+2] = True
        else:
            assert source[lo] < source[lo-1]
            transitions[j, [lo, hi+1]] = True
    return sources, holds, transitions


def alignment(ns, capture_type, x, y, horizon):
    """Capture the actual notebook path and verify the lag reduction and design."""
    raw_path = []

    def capture_path(*args, **kwargs):
        coordinates = best_path(*args, **kwargs)
        raw_path.extend(coordinates)
        return coordinates

    best_path = dtw.best_path
    with patch.object(dtw, "best_path", side_effect=capture_path):
        old, info, _ = previous.capture(capture_type, x, y, horizon, check_design=True)
    n = len(x)
    path = np.asarray(raw_path, dtype=int).reshape(-1, 2)[:, ::-1]
    if len(path):
        check_closed_path(path, n, info["bound"])
    latest = latest_source_lags(path, n, n)
    np.testing.assert_array_equal(latest, old["raw"])
    peak, corr, _ = ns["VLGrangerCausality"]().cross_correlation_analysis(y, x, horizon)
    assert peak == info["peak"]
    order = info["order"]
    return (
        {"anchor": path},
        {"anchor": latest, "selected": old["selected"], "effective": old["effective"]},
        dict(info, signed_correlation=corr, effective_zero=int((old["effective"] == 0).sum()),
             effective_negative=int((old["effective"] < 0).sum()),
             fitted_targets=n - order),
    )


def nominal_path(x, y, horizon, corr):
    distance, costs = dtw.warping_paths(y, -x if corr < 0 else x, window=horizon + 1, use_pruning=True)
    assert np.isfinite(distance)
    path = np.asarray(dtw.best_path(costs), dtype=int)[:, ::-1]
    check_closed_path(path, len(x), horizon)
    return path


def bandpass(bp, values, name, fs):
    data, info = bp.apply_bandpass_filter(values, *BANDS[name], fs)
    assert info["success"]
    return data


def filter_diagnostics(bp, components, coeff, sources, band_scopes, fs):
    """Measure filtering-versus-warping mismatch and cross-component leakage."""
    for j, (name, masks) in enumerate(zip(BANDS, band_scopes)):
        component, idx = components[j], sources[j]
        valid = idx >= 0
        target = np.stack([signal([c], [1.0], s[None, :])
                           for c, s in zip(components, sources)])
        filter_band = lambda value: bandpass(bp, value, name, fs)
        own = filter_band(target[j])
        filtered_source = filter_band(component)
        filtered_then_warped = filtered_source[idx.clip(0)]
        other = filter_band(sum(c * v for k, (c, v) in enumerate(zip(coeff, target)) if k != j))
        for scope, mask in masks.items():
            keep = mask & valid
            denom = np.linalg.norm(own[keep])
            own_energy = abs(coeff[j]) * denom
            yield dict(band=name, scope=scope, n=int(keep.sum()),
                       relative_warp_mismatch=np.linalg.norm(
                           (own - filtered_then_warped)[keep]) / denom if denom else np.nan,
                       relative_other_component=np.linalg.norm(other[keep]) / own_energy if own_energy else np.nan)


def run(out, pilot):
    out.mkdir(parents=True, exist_ok=True)
    (out / "trajectories").mkdir(exist_ok=True)
    for basename in ("bandpass-granger.ipynb", "synthetic_final/dataset_hashes.csv",
                     "synthetic_final/mb_band_regressions_and_lags.csv", "synthetic_revision/generate.py"):
        expected = json.loads((previous.ROOT / "verification.json").read_text())["source_sha256"][basename]
        assert previous.hash_file(basename) == expected, basename
    inventory = pd.read_csv(previous.FINAL / "dataset_hashes.csv")
    selected = (inventory[inventory.regime.isin(["multifreq_variable", "variable"])]
                .assign(cohort="frozen", case_number=lambda frame: frame.filename.str.extract(r"_(\d+)\.mat$")[0].astype(int))
                .sort_values(["regime", "case_number"]))
    if pilot:
        selected = selected[selected.case_number.isin(CFG["pilot_case_ids"])]
    else:
        assert all(sorted(g.case_number.tolist()) == list(range(CFG["full_case_ids"][0], CFG["full_case_ids"][1]+1))
                   for _, g in selected.groupby("regime"))
    assert len(selected) == (6 if pilot else 60)
    archive_regs = pd.read_csv(previous.FINAL / "mb_band_regressions_and_lags.csv")
    archive_regs = archive_regs.set_index(["filename", "band"])
    ns = previous.loader.load_definitions(tuple(previous.CFG["notebook_cells"]))
    capture_type = previous.capture_class(ns)
    bp = ns["FrequencyBandVLGranger"]()
    diag, filters, records = [], [], []
    for row in selected.itertuples(index=False):
        assert previous.hash_file(row.path, "md5") == row.md5
        case = Path(row.filename).stem
        d = loadmat(row.path, simplify_cells=True)
        x, frozen_y, fs = d["x"], d["y"], float(d["fs"])
        t = np.arange(len(x))
        bands = tuple(BANDS) if row.regime == "multifreq_variable" else ("unfiltered",)
        frozen_source, frozen_hold, frozen_transition = original_maps(row, d)
        conditions = [("frozen", frozen_y, frozen_source, frozen_hold, frozen_transition, [])]
        if row.regime == "multifreq_variable":
            assert row.max_lag == CFG["horizon_samples"]
            seed, components, x_noise, y_noise = frozen_signals(d, row.case_number, row.max_lag)
            for condition, gradual in [("matched_abrupt", False), ("gradual", True)]:
                source, held, transition, witness = new_maps(d, gradual, row.max_lag)
                clean_y = signal(components, d["coupling_coeffs"], source)
                conditions.append((condition, clean_y + y_noise, source, held, transition, witness))
            _, _, s0, h0, tr0, _ = conditions[1]
            _, _, s1, h1, tr1, _ = conditions[2]
            np.testing.assert_array_equal(h0, h1)
            np.testing.assert_array_equal(tr0, tr1)
            np.testing.assert_array_equal(s0[~tr0], s1[~tr0])
        else:
            seed = int(row.seed)

        frozen_record = np.load(previous.ROOT / "trajectories" / f"{case}.npz")
        for condition, y, source, held, transition, witnesses in conditions:
            bundle = dict(t=t, x=x, y=y, source=source, truth=t-source, held=held,
                          transition=transition, eligible=(source >= 0) & (source < len(x)),
                          frequencies_hz=d["frequencies"] if len(bands) > 1 else np.array([]))
            entries = {"bb": (x, y)}
            if len(bands) > 1:
                bundle.update(components=components, x_noise=x_noise, y_noise=y_noise,
                              coupling=d["coupling_coeffs"])
                entries.update({band: (bandpass(bp, x, band, fs), bandpass(bp, y, band, fs))
                                for band in bands})
            scopes = [dict(full=eligible, hold=eligible & h, transition=eligible & tr)
                      for eligible, h, tr in zip(bundle["eligible"], held, transition)]
            if len(bands) > 1:
                filters.extend(dict(case=case, condition=condition, **entry) for entry in
                               filter_diagnostics(bp, components, d["coupling_coeffs"], source, scopes, fs))
            for i, path in enumerate(witnesses):
                bundle[f"{bands[i]}__truth_witness_path"] = path
            traces = {}
            for name, (xb, yb) in entries.items():
                paths, estimates, info = alignment(ns, capture_type, xb, yb, row.max_lag)
                bounds = {"nominal_all": row.max_lag}
                if row.regime == "variable":
                    # Fixed design envelope for the scaled generator (hold ends near 0.83N,
                    # and the held source is near 0.475N in the saved coordinates).
                    bounds["envelope_all"] = int(np.ceil(CFG["scaled_envelope_fraction"] * len(x)))
                    assert np.max(t - source) <= bounds["envelope_all"]
                for stage, bound in bounds.items():
                    paths[stage] = nominal_path(xb, yb, bound, info["signed_correlation"])
                    estimates[stage] = latest_source_lags(paths[stage], len(x), len(y))
                estimates["nominal_gated"] = (estimates["nominal_all"] if info["peak"] >= 0
                                                else np.full(len(x), np.nan))
                for key, path in paths.items():
                    bundle[f"{name}__{key}_path"] = path
                for key, arr in estimates.items():
                    bundle[f"{name}__{key}"] = arr
                traces[name] = estimates, info
            for i, band in enumerate(bands):
                mb_key = band if band in entries else "bb"
                if condition == "frozen":
                    for method, name in [("mb", mb_key), ("bb", "bb")]:
                        for old_key, key in [("raw", "anchor"), ("selected", "selected"), ("effective", "effective")]:
                            np.testing.assert_array_equal(frozen_record[f"{band}__{method}_{old_key}"],
                                                          traces[name][0][key])
                    archive = archive_regs.loc[(row.filename, band)]
                    info = traces[mb_key][1]
                    assert archive.fit_order == info["order"] and archive.ccf_peak == info["peak"]
                for method, name in [("mb", mb_key), ("bb", "bb")]:
                    estimates, info = traces[name]
                    for scope, mask in scopes[i].items():
                        diag.append(dict(case=case, condition=condition, band=band, method=method, scope=scope,
                                         **info, nominal_horizon=row.max_lag, eligible=int(mask.sum()),
                                         truth_above_anchor=int((mask & (t-source[i] > info["bound"])).sum()),
                                         truth_above_nominal=int((mask & (t-source[i] > row.max_lag)).sum()),
                                         backward_source_steps=int((np.diff(source[i]) < 0).sum()),
                                         max_source_step=int(np.diff(source[i]).max())))
            np.savez_compressed(out / "trajectories" / f"{case}__{condition}.npz", **bundle)
            records.append(dict(case=case, regime=row.regime, condition=condition, dataset_seed=seed,
                                n=len(x), fs=fs, source_file=row.path, source_md5=row.md5,
                                max_lag=row.max_lag))
        frozen_record.close()
        print(f"Verified {case} ({len(conditions)} conditions)", flush=True)

    manifest = pd.DataFrame(records)
    manifest.to_csv(out / "inputs.csv", index=False)
    pd.DataFrame(diag).to_csv(out / "diagnostics.csv", index=False)
    pd.DataFrame(filters).to_csv(out / "filter_diagnostics.csv", index=False)
    summarize(out, manifest, CFG)
    plot(out, manifest)
    (out / "verification.json").write_text(json.dumps(dict(
        cases=len(selected), conditions=len(records), pilot=pilot,
        assertions="Frozen hashes, reconstructed inputs and truth, original and proposed path reduction parity, frozen first-regressor parity and live design, path moves/window/boundaries, matched schedules, exact truth witnesses",
        package_versions={package: version(package) for package in (
            "numpy", "pandas", "scipy", "dtaidistance", "statsmodels", "matplotlib")},
        python=sys.version,
        sha256={p.name: previous.hash_file(p) for p in sorted(HERE.glob("*.py"))}
        | {"config.json": hashlib.sha256((HERE / "config.json").read_bytes()).hexdigest()},
    ), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run(args.out or HERE / ("pilot" if args.pilot else "results"), args.pilot)
