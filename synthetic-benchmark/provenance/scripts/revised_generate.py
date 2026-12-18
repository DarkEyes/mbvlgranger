"""Adapt the notebook generators and write the pilot or a separate full dataset."""
import argparse
import ast
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

ROOT = Path("synthetic_revision")
CANONICAL = Path("vlgranger_test_data")
NOTEBOOK = Path("bandpass-granger.ipynb")
SEED = 2020
MAX_LAG = 25
FREQUENCIES = (10, 40, 80)
REGIMES = ("variable", "multifreq_variable")
ORIGINAL_NAMES = ("variable_lag", "multifreq")


def schedule(length, base_delays, regime, dataset_num):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, regime, dataset_num]))
    n = len(base_delays)
    bounds = np.linspace(length // 4, 3 * length // 4, n + 1, dtype=int)
    slots = rng.permutation(n)
    sources, holds = [], []
    t = np.arange(length)
    for slot, delay in zip(slots, base_delays):
        duration = int(rng.integers(2, MAX_LAG - delay + 2))
        start = int(rng.integers(bounds[slot], bounds[slot + 1] - duration + 1))
        source = t - delay
        source[start:start + duration] = start - delay
        assert duration >= 2 and delay + duration - 1 <= MAX_LAG
        assert length // 4 <= start and start + duration <= 3 * length // 4
        assert source[start] == source[start - 1] + 1
        assert (np.diff(source) >= 0).all() and ((t - source >= 1) & (t - source <= MAX_LAG)).all()
        sources.append(source)
        holds.append(dict(base_delay=int(delay), hold_start=start, hold_duration=duration,
                          hold_end_exclusive=start + duration, max_delay=int(delay + duration - 1)))
    intervals = sorted((h["hold_start"], h["hold_end_exclusive"]) for h in holds)
    assert all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:]))
    return np.asarray(sources), holds


def legacy_source(name):
    text = "".join(json.loads(NOTEBOOK.read_text())["cells"][9]["source"])
    node = next(node for node in ast.parse(text).body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    return ast.get_source_segment(text, node)


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError(f"Expected one notebook generator occurrence of {before!r}")
    return source.replace(before, after)


def make_generators(save):
    variable = legacy_source("generate_variable_lag_causation")
    variable = replace_once(variable, "    # Generate y with variable lags",
        "    # Keep the legacy RNG draw sequence and take the first realized lag as the base.\n"
        "    hold_sources, holds = schedule(length, [actual_lags[0]], 0, dataset_num)\n"
        "    variable_lags = np.arange(length) - hold_sources[0]\n"
        "    actual_lags = variable_lags.tolist()\n"
        "    # Generate y with variable lags")
    variable = replace_once(variable, "c1 * x[t - lag]", "c1 * x[hold_sources[0, t]]")
    variable = replace_once(variable, "scipy.io.savemat(filepath, {", "revised_metadata = save(filepath, {")
    variable = replace_once(variable, "'fs': np.array([250], dtype=np.float64)\n    })",
        "'fs': np.array([250], dtype=np.float64)\n    }, hold_sources, holds, [x], [c1], 0)")
    variable = replace_once(variable, "return filepath, json_metadata", "return filepath, revised_metadata")

    multi = legacy_source("generate_multifreq_causation")
    multi = replace_once(multi, "    # Generate y with frequency-specific lagged causality",
        "    hold_sources, holds = schedule(length, lags, 1, dataset_num)\n"
        "    # Generate y with frequency-specific lagged causality")
    multi = replace_once(multi, "freq_components[i][t_idx - lag]",
                         "freq_components[i][hold_sources[i, t_idx]]")
    multi = replace_once(multi, 'f"multifreq_{dataset_num:03d}.mat"',
                         'f"multifreq_variable_{dataset_num:03d}.mat"')
    multi = replace_once(multi, "scipy.io.savemat(filepath, save_data)",
                         "revised_metadata = save(filepath, save_data, hold_sources, holds, freq_components, coupling_coeffs, 1)")
    multi = replace_once(multi, "return filepath, json_metadata", "return filepath, revised_metadata")
    import os
    import scipy.io
    namespace = {"np": np, "os": os, "scipy": scipy, "schedule": schedule, "save": save}
    for source in (variable, multi):
        exec(compile(source, f"{NOTEBOOK}:cell[9] adapted", "exec"), namespace)
    return namespace["generate_variable_lag_causation"], namespace["generate_multifreq_causation"]


def signal(components, coeffs, sources):
    values = np.zeros(sources.shape[1])
    for component, coeff, source in zip(components, coeffs, sources):
        valid = source >= 0
        values[valid] += coeff * component[source[valid]]
    return values


def generate_noise():
    import csv
    import os
    import scipy.io

    directory = ROOT / "noise_data"
    directory.mkdir(exist_ok=True)

    def noise_seed(dataset_num):
        return int(np.random.SeedSequence([SEED, 2, dataset_num]).generate_state(1)[0])

    def save_noise(path, payload):
        savemat(path, payload)
        # Stabilize the descriptive header; SciPy otherwise embeds the write time.
        with Path(path).open("r+b") as stream:
            stream.write(b"MATLAB 5.0 MAT-file, independent-noise benchmark, seed 2020".ljust(116, b" "))

    source = legacy_source("generate_random_noise")
    source = replace_once(source, "1000 + dataset_num", "noise_seed(dataset_num)")
    source = replace_once(source, "scipy.io.savemat(filepath, {", "save_noise(filepath, {")
    namespace = {"np": np, "os": os, "scipy": scipy, "noise_seed": noise_seed, "save_noise": save_noise}
    exec(compile(source, f"{NOTEBOOK}:cell[9] adapted noise generator", "exec"), namespace)
    generator = namespace["generate_random_noise"]
    rows = []
    for number in range(1, 151):
        path, info = generator(number, str(directory))
        path = Path(path)
        rows.append(dict(info, filename=path.name, seed=noise_seed(number), holds=[],
                         md5=hashlib.md5(path.read_bytes()).hexdigest()))
    with (directory / "dataset_hashes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["filename", "seed", "length", "md5"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (directory / "dataset_metadata.json").write_text(json.dumps(rows, indent=2) + "\n")
    return directory, rows


def generate(full):
    out = ROOT / ("full_data" if full else "pilot_data")
    out.mkdir(exist_ok=True)
    canonical_metadata = json.loads((CANONICAL / "dataset_metadata.json").read_text())
    import csv
    with Path("mb_vlgc_benchmark/dataset_hashes.csv").open(newline="") as f:
        hashes = {r["filename"]: r["md5"] for r in csv.DictReader(f)}
    metadata = []

    def canonical(path):
        assert hashlib.md5(path.read_bytes()).hexdigest() == hashes[path.name]
        return loadmat(path, simplify_cells=True)

    def save(path, payload, source, holds, components, coeffs, regime):
        path = Path(path)
        number = int(payload["metadata"]["dataset_num"])
        ref_path = CANONICAL / f"{ORIGINAL_NAMES[regime]}_{number:03d}.mat"
        ref = canonical(ref_path)
        t = np.arange(len(payload["x"]))
        if regime == 0:
            original_source = (t - ref["variable_lags"])[None, :]
            original_coeff = [ref["metadata"]["coupling_coeff"]]
            assert holds[0]["base_delay"] == ref["variable_lags"][0]
        else:
            original_source = t[None, :] - ref["true_lags"][:, None]
            original_coeff = ref["coupling_coeffs"]
            assert [h["base_delay"] for h in holds] == ref["true_lags"].tolist()
            assert tuple(payload["frequencies"]) == FREQUENCIES
        np.testing.assert_array_equal(payload["x"], ref["x"])
        np.testing.assert_array_equal(coeffs, original_coeff)
        np.testing.assert_array_equal(np.asarray(payload["fs"]).ravel(), np.asarray(ref["fs"]).ravel())
        noise = payload["y"] - signal(components, coeffs, source)
        old_noise = ref["y"] - signal(components, coeffs, original_source)
        np.testing.assert_allclose(noise, old_noise, atol=5e-14, rtol=0)
        delays = t - source
        info = dict(type=REGIMES[regime], dataset_num=number, length=len(t), true_causality=True,
                    true_lag=int(holds[0]["base_delay"]), base_delays=[h["base_delay"] for h in holds],
                    coupling_coeffs=[float(c) for c in coeffs], description="Hold-and-resume causation")
        if regime == 1:
            info["frequencies"] = list(FREQUENCIES)
            info["true_lags"] = info["base_delays"]
        else:
            info["coupling_coeff"] = float(coeffs[0])
            info.update(true_lag=int(delays[0].mean()), true_lag_mean=float(delays[0].mean()),
                        true_lag_std=float(delays[0].std()),
                        true_lag_range=[int(delays[0].min()), int(delays[0].max())])
            payload["variable_lags"] = delays[0]
            payload["switch_points"] = np.asarray([0, holds[0]["hold_start"],
                                                   holds[0]["hold_end_exclusive"], len(t)])
        payload.update(metadata=info, delay_trajectories=delays, source_indices=source,
                       hold_starts=[h["hold_start"] for h in holds],
                       hold_durations=[h["hold_duration"] for h in holds],
                       base_delays=info["base_delays"])
        savemat(path, payload)
        record = dict(info, filename=path.name, reference=ref_path.name, holds=holds,
                      md5=hashlib.md5(path.read_bytes()).hexdigest())
        metadata.append(record)
        return record

    generators = make_generators(save)
    for regime, generator in enumerate(generators):
        for number in range(1, 31 if full else 4):
            before = len(metadata)
            generator(number, str(out))
            assert len(metadata) == before + 1, f"Generator failed for regime {regime} index {number}"
    if full:
        for row in canonical_metadata:
            if row["type"] in ("variable", "random"):
                continue
            prefix = {"basic": "basic_causation", "broadband": "broadband", "multifreq": "multifreq"}[row["type"]]
            filename = f"{prefix}_{row['dataset_num']:03d}.mat"
            src = CANONICAL / filename
            assert hashlib.md5(src.read_bytes()).hexdigest() == hashes[filename]
            shutil.copyfile(src, out / filename)
            metadata.append(dict(row, filename=filename, md5=hashes[filename]))
    noise_dir, noise = generate_noise()
    for row in (noise if full else noise[:3]):
        shutil.copyfile(noise_dir / row["filename"], out / row["filename"])
        metadata.append(row)
    from collections import Counter
    assert Counter(row["type"] for row in metadata) == (
        {"basic":30, "variable":30, "broadband":30, "multifreq":30, "multifreq_variable":30, "random":150}
        if full else {"variable":3, "multifreq_variable":3, "random":3})
    (out / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Generated {60 if full else 6} revised/new causal files and 150 independent-noise files.")
    print(f"Saved {len(metadata)} files in {out}.")
    print("Verified hold intervals, maximum delay and nondecreasing source indices.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Generate separate full dataset (300 files).")
    generate(parser.parse_args().full)
