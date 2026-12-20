"""Showcase: bands from the user and the test per band on resting EEG (PhysioNet EEG Motor Movement/Imagery, 160 Hz).

Settings fixed before the run (taken from the EEG protocol of 18 December 2026, eeg_physionet/config.json):
  recordings     subjects S001 to S010, run R01 (eyes open) and run R02 (eyes closed), recorded reference
  pair           F1 and FC1. Direction "fwd" is F1 -> FC1 (anterior to posterior), "rev" is FC1 -> F1.
  preparation    one second removed at each end (9440 samples remain); no other filter
  maximum delay  19 samples (118.75 ms), the primary horizon of the protocol
  bands (Hz)     delta 1-4, theta 4-8, alpha 8-13, beta 13-30, low gamma 30-45, given to the method as user bands
Expectation written before the run (Hillebrand et al., PNAS 2016; eyes-closed resting state):
  theta: F1 -> FC1.   alpha and beta: FC1 -> F1.   delta and low gamma: no expectation.
Method: mbvlgc_ms7.mbvlgc_pair(..., bands=user bands, band_test=True).

Two analyses exist, and both are kept.
  First run (eeg_showcase/eeg_showcase_first_run.csv, eeg_showcase_first_run_summary.txt): the test per band was
    reported only if the multi-band model H3 was the selected model. The framework selected H2 in 38 of 40 cases,
    so a band result existed for 2 cases only.
  Second analysis (this script): with bands from the user, the test covers every band of the user and is reported
    for every positive decision, whether or not H3 is selected. We chose this design after we saw the first run.
    The pair, the bands, the maximum delay, the seeds, and the expectation are unchanged. The decisions are the same
    as in the first run. The band results of this analysis are exploratory.
Input: eeg_showcase/F1_FC1.npz, the two channels F1 and FC1 of the 20 recordings, in microvolts.
Raw data: the EDF files SxxxRyy.edf of https://physionet.org/content/eegmmidb/1.0.0/. If the EDF files are in
eeg_showcase/inputs, then the script reads them instead. "python run_eeg_showcase.py prepare" builds F1_FC1.npz
from the EDF files.
Outputs: eeg_showcase/eeg_showcase.csv and eeg_showcase_summary.txt. Results are saved after every recording.
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import bench_common as bc

D = bc.HERE / "eeg_showcase"
FS, H, TRIM = 160.0, 19, 160
BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "low_gamma": (30.0, 45.0)}
SUBJECTS = [f"S{i:03d}" for i in range(1, 11)]
RUNS = {"R01": "eyes open", "R02": "eyes closed"}


def read_edf(path, labels):
    """Minimal reader for the EDF files of this data set. Returns {label: signal in microvolts} and the sampling rate."""
    with open(path, "rb") as f:
        head = f.read(256)
        ns, nrec, dur = int(head[252:256]), int(head[236:244]), float(head[244:252])
        fld = lambda width: [f.read(width).decode("ascii", "replace").strip() for _ in range(ns)]
        lab = fld(16); fld(80); fld(8)
        pmin, pmax, dmin, dmax = (np.array(fld(8), float) for _ in range(4))
        fld(80)
        spr = np.array(fld(8), int)
        fld(32)
        raw = np.frombuffer(f.read(), dtype="<i2")
    rec = raw[: nrec * spr.sum()].reshape(nrec, spr.sum())
    off = np.r_[0, np.cumsum(spr)]
    out = {}
    for name in labels:
        i = [l.rstrip(".").upper() for l in lab].index(name.upper())
        dig = rec[:, off[i]:off[i + 1]].ravel().astype(float)
        out[name] = (dig - dmin[i]) * (pmax[i] - pmin[i]) / (dmax[i] - dmin[i]) + pmin[i]
    return out, spr[0] / dur


def load(subject, runid):
    """The channels F1 and FC1 of one recording: from the EDF file if it is in eeg_showcase/inputs, otherwise from
    the prepared file F1_FC1.npz."""
    edf = D / "inputs" / f"{subject}{runid}.edf"
    if edf.exists():
        return read_edf(edf, ["F1", "FC1"])
    a = np.load(D / "F1_FC1.npz")[f"{subject}{runid}"]
    return {"F1": a[0], "FC1": a[1]}, FS


def prepare():
    """Write F1_FC1.npz from the 20 EDF files in eeg_showcase/inputs."""
    out = {}
    for runid in RUNS:
        for subject in SUBJECTS:
            sig, fs = read_edf(D / "inputs" / f"{subject}{runid}.edf", ["F1", "FC1"])
            assert fs == FS
            out[f"{subject}{runid}"] = np.vstack([sig["F1"], sig["FC1"]])
    np.savez_compressed(D / "F1_FC1.npz", **out)
    print("written:", len(out), "recordings")


def run(job):
    warnings.simplefilter("ignore")
    from mbvlgc_ms7 import mbvlgc_pair
    k, subject, runid = job
    sig, fs = load(subject, runid)
    assert fs == FS
    x, y = sig["F1"][TRIM:-TRIM], sig["FC1"][TRIM:-TRIM]
    r = mbvlgc_pair(x, y, FS, H, seed=80000 + 2 * k, band_test=True, bands=list(BANDS.values()))
    row = dict(subject=subject, run=runid, condition=RUNS[runid], n=len(x), h1_both=r["h1_both"])
    for t in ("fwd", "rev"):
        row[f"flag_{t}"], row[f"selected_{t}"], row[f"reported_{t}"] = bool(r[f"flag_{t}"]), r[f"selected_{t}"], r[f"reported_{t}"]
        tb = r[f"tested_bands_{t}"]
        m = len(tb)
        for name, b in BANDS.items():
            inset = b in tb
            p = r[f"band_p_{t}"][tb.index(b)] if inset and r[f"band_p_{t}"] else np.nan
            row[f"in_{name}_{t}"], row[f"p_{name}_{t}"] = bool(inset and r[f"flag_{t}"]), p
            row[f"pass_{name}_{t}"] = bool(inset and r[f"flag_{t}"] and p == p and p <= 0.05 / m + 1e-12)
    return row


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["prepare"]:
        prepare()
        sys.exit()
    f = D / "eeg_showcase.csv"
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    done = {(r["subject"], r["run"]) for r in rows}
    jobs = [(k, s, r) for k, (s, r) in enumerate((s, r) for r in RUNS for s in SUBJECTS) if (s, r) not in done]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for row in pool.map(run, jobs, chunksize=1):
            rows.append(row)
            pd.DataFrame(rows).to_csv(f, index=False)
            print(len(rows), "of 20", row["subject"], row["run"], row["reported_fwd"], row["reported_rev"], flush=True)
    d = pd.DataFrame(rows)
    out = [__doc__.strip(), ""]
    for cond in ("eyes closed", "eyes open"):
        g = d[d.condition == cond]
        out.append(f"{cond}: {len(g)} recordings | standard Granger test yes in both directions: {int(g.h1_both.sum())}")
        for t, lab in (("fwd", "F1 -> FC1"), ("rev", "FC1 -> F1")):
            out.append(f"  {lab}: decision yes in {int(g[f'flag_{t}'].sum())} | reported form {g[f'reported_{t}'].value_counts().to_dict()}")
        out.append(f"  {'band':10s}{'expected':>12s} | F1 -> FC1: tested, passes | FC1 -> F1: tested, passes   (number of subjects, of 10)")
        exp = {"delta": "none", "theta": "F1 -> FC1", "alpha": "FC1 -> F1", "beta": "FC1 -> F1", "low_gamma": "none"}
        for name in BANDS:
            out.append(f"  {name:10s}{exp[name]:>12s} | {int(g[f'in_{name}_fwd'].sum()):9d}{int(g[f'pass_{name}_fwd'].sum()):8d}        | {int(g[f'in_{name}_rev'].sum()):9d}{int(g[f'pass_{name}_rev'].sum()):8d}")
        out.append("")
    text = "\n".join(out)
    print(text)
    (bc.HERE / "eeg_showcase_summary.txt").write_text(text + "\n")
