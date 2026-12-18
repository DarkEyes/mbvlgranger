"""Check the frozen EDF cohort, preserve native samples, and stage read-only inputs."""
import hashlib
import json
from pathlib import Path
import sys

import mne
import numpy as np
import pandas as pd
from scipy import signal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CFG = json.loads((HERE / "config.json").read_text())
FS = CFG["sampling_rate_hz"]
ELECTRODES = list(dict.fromkeys(ch for pair in CFG["pairs"].values() for ch in pair))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    staged = out / "staged"
    staged.mkdir(exist_ok=True)
    manifest = {record: digest for digest, record in
                (line.split() for line in (HERE / "inputs/SHA256SUMS.txt").read_text().splitlines())}
    audit = []
    for subject in CFG["subjects"]:
        for run, condition in CFG["runs"].items():
            label = subject + run
            name = label + ".edf"
            path = HERE / "inputs" / name
            digest = sha(path)
            assert digest == manifest[subject + "/" + name], name
            raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
            assert raw.info["sfreq"] == FS and len(raw.ch_names) == 64
            raw.rename_channels(lambda ch: ch.rstrip(".").upper())
            samples = raw.get_data()
            channels = [raw.ch_names.index(ch) for ch in ELECTRODES]
            assert np.isfinite(samples).all()
            reference = raw.get_data(picks=ELECTRODES).T
            audit.append(dict(subject=subject, run=run, condition=condition, sha256=digest,
                              official_checksum_match=True, channels=len(raw.ch_names),
                              fs=raw.info["sfreq"], n=raw.n_times, seconds=raw.n_times / FS,
                              annotations=" / ".join(raw.annotations.description),
                              eeg_channel_names=" ".join(raw.ch_names), source_file=name))
            arrays = {"recorded_reference": reference}
            if subject == "S001":
                arrays["common_average"] = (samples[channels] - samples.mean(axis=0)).T
                b, a = signal.iirnotch(60, 30, FS)
                arrays["notch_60hz"] = signal.filtfilt(b, a, reference, axis=0)
            np.savez_compressed(staged / (label + ".npz"), channels=np.array(ELECTRODES), **arrays)
            print(label, condition, raw.n_times, digest, flush=True)

    old = ROOT / "data/eegdata.edf"
    assert sha(old) == manifest["S001/S001R01.edf"]
    csv = ROOT / "data/eegdata_Fc5._Fc3.csv"
    old_table = pd.read_csv(csv)
    old_fs = 1 / np.median(np.diff(old_table.time.to_numpy()))
    native = mne.io.read_raw_edf(old, preload=True, verbose="ERROR")
    native.rename_channels(lambda ch: ch.rstrip(".").upper())
    resampled = native.pick(CFG["pairs"]["legacy"]).resample(250, verbose="ERROR").get_data().T
    archived = old_table[["X", "Y"]].to_numpy()
    matched = resampled.shape == archived.shape
    legacy = dict(edf_identical_to_physionet_s001r01=True, edf_sha256=sha(old),
                  csv_sha256=sha(csv), csv_n=len(archived), csv_fs=old_fs,
                  mne_resampled_n=len(resampled),
                  max_abs_difference_v=float(np.max(np.abs(resampled - archived))) if matched else None,
                  column_correlations=[float(np.corrcoef(a, b)[0, 1]) for a, b in
                                       zip(resampled.T, archived.T, strict=True)] if matched else None)
    (out / "legacy_provenance.json").write_text(json.dumps(legacy, indent=2) + "\n")
    pd.DataFrame(audit).to_csv(out / "edf_manifest.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
