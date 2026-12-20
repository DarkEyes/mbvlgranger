"""Package verified existing evidence from the original workspace. Run from its root."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
FINAL = Path("synthetic_final")
RECOVERY = Path("lag_recovery_final")
NB = Path("bandpass-granger.ipynb")
FREQS = [10, 40, 80]
TRUTH = [15, 8, 4]
CELLS = (3, 5, 7, 33)
JUNE = {"june03": ("c6eb9d85", 25), "june04": ("b3f5797f", 24)}


def checksum(path, algorithm="sha256"):
    return hashlib.new(algorithm, path.read_bytes()).hexdigest()


def print_rows(outputs):
    pattern = r"Analyzing \d+/30: (multifreq_\d+\.mat)"
    parts = re.split(pattern, outputs)
    for filename, part in zip(parts[1::2], parts[2::2]):
        for frequency, (band, lag, significant) in zip(FREQS, re.findall(
            r"^  [\d-]+Hz \((\w+)\): lag=([\d.-]+), significant=(True|False)", part, re.M
        ), strict=True):
            yield dict(filename=filename, frequency_hz=frequency, band=band,
                       lag_integer=float(lag), significant=significant == "True")


def main():
    for name in ("data", "frozen", "prior"):
        (SOURCE / name).mkdir(parents=True, exist_ok=True)
    frozen = json.loads((FINAL / "config.json").read_text())
    manifest = FINAL / "dataset_hashes.csv"
    source_paths = [NB, manifest, FINAL / "data/dataset_metadata.json",
                    FINAL / "mb_band_regressions_and_lags.csv"]
    hashes = {}
    prior_hashes = json.loads((RECOVERY / "verification.json").read_text())["source_sha256"]
    expected = prior_hashes | frozen["source_sha256"]
    for path in source_paths:
        hashes[str(path)] = checksum(path)
        assert hashes[str(path)] == expected[str(path)], path
    cells = json.loads(NB.read_text())["cells"]
    snapshot = {str(i): "".join(cells[i]["source"]) for i in CELLS}
    (SOURCE / "notebook_definitions.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    cases = pd.read_csv(manifest).query("regime == 'multifreq'").sort_values("filename")
    assert cases.filename.tolist() == [f"multifreq_{i:03d}.mat" for i in range(1, 31)]
    recovered = pd.read_csv(RECOVERY / "inputs.csv").set_index("dataset_id")
    metadata = {r["filename"]: r for r in json.loads((FINAL / "data/dataset_metadata.json").read_text())}
    regs = pd.read_csv(FINAL / "mb_band_regressions_and_lags.csv")
    regs = regs[regs.filename.isin(cases.filename)].copy()
    assert len(regs) == 90
    records = []
    for row in cases.itertuples():
        path = Path(row.path)
        stem = path.stem
        historical = Path("freq_variable_lag") / path.name
        original = Path(row.source_path)
        assert row.md5 == checksum(path, "md5") == checksum(original, "md5")
        assert row.md5 == recovered.loc[stem, "md5"] == metadata[path.name]["md5"]
        assert row.max_lag == recovered.loc[stem, "max_lag"] == metadata[path.name]["max_lag"] == 25
        d, old = (loadmat(p, simplify_cells=True) for p in (path, historical))
        assert row.n == len(d["x"]) == len(d["y"]) == recovered.loc[stem, "n"]
        for field in ("x", "y", "fs", "frequencies", "true_lags", "coupling_coeffs"):
            np.testing.assert_array_equal(d[field], old[field], err_msg=f"{path.name}: {field}")
        assert d["fs"] == 250 and list(d["frequencies"]) == FREQS and list(d["true_lags"]) == TRUTH
        evidence = {}
        with np.load(FINAL / "lag_trajectories" / f"{stem}.npz") as traces, np.load(
            RECOVERY / "trajectories" / f"{stem}.npz"
        ) as prior:
            for i, (f, lag) in enumerate(zip(FREQS, TRUTH)):
                key = f"band_{f}hz"
                assert regs.set_index(["filename", "band"]).loc[(path.name, key), "trajectory_prefix"] == f"band_{i}"
                np.testing.assert_array_equal(prior[f"{key}__source"], np.arange(row.n) - lag)
                for field, suffix in (("hybrid", "selected"), ("raw_dtw", "raw")):
                    a = traces[f"band_{i}_{field}"]
                    np.testing.assert_array_equal(a, prior[f"{key}__mb_{suffix}"])
                    evidence[f"{f}_{field}"] = a
        np.savez_compressed(SOURCE / "frozen" / f"{stem}.npz", **evidence)
        shutil.copyfile(path, SOURCE / "data" / path.name)
        records.append(dict(filename=path.name, n=row.n, fs=250, md5=row.md5,
                            sha256=checksum(path), june_mat_md5=checksum(historical, "md5"),
                            x_sha256=hashlib.sha256(d["x"].astype("<f8").tobytes()).hexdigest(),
                            y_sha256=hashlib.sha256(d["y"].astype("<f8").tobytes()).hexdigest()))
    pd.DataFrame(records).to_csv(SOURCE / "inputs.csv", index=False)
    regs.to_csv(SOURCE / "frozen_regressions.csv", index=False)
    prior = RECOVERY / "table4"
    for name in ("provenance_audit.md", "correctness_notes.md", "variable_delay_table.md",
                 "variable_delay_source_metrics.csv", "legacy_recomputed.csv", "fixed_per_realization.csv"):
        shutil.copyfile(prior / name, SOURCE / "prior" / name)
    for label, (commit, index) in JUNE.items():
        blob = subprocess.check_output(["git", "show", f"{commit}:{NB}"])
        archived = json.loads(blob)["cells"]
        cell = archived[index]
        printed = "".join("".join(o.get("text", [])) for o in cell["outputs"])
        rows = pd.DataFrame(print_rows(printed))
        assert len(rows) == 90 and rows.filename.nunique() == 30
        rows.to_csv(SOURCE / f"{label}_saved.csv", index=False)
        june_cells = {str(i): "".join(archived[i]["source"]) for i in (3, 5, 7, index)}
        (SOURCE / f"{label}_definitions.json").write_text(json.dumps(june_cells, indent=2) + "\n")
        hashes[f"{commit}:{NB}"] = hashlib.sha256(blob).hexdigest()
    for name in ("lag_detection_summary.csv", "lag_detection_detailed_results.json"):
        shutil.copyfile(name, SOURCE / name)
    verification = dict(source_sha256=hashes, notebook_cells=CELLS,
                        cohort_size=30, june_array_comparisons=30, frozen_trace_pairs_checked=180)
    (SOURCE / "provenance.json").write_text(json.dumps(verification, indent=2) + "\n")
    checksums = {str(p.relative_to(SOURCE)): checksum(p) for p in sorted(SOURCE.rglob("*"))
                 if p.is_file() and p.name != "sha256.json"}
    (SOURCE / "sha256.json").write_text(json.dumps(checksums, indent=2) + "\n")


if __name__ == "__main__":
    main()
