"""Third simulation run, new seeds, for mbvlgc_ms4 (one H1, one H2, one H3).

Families, source, noise, couplings, and pass criteria C1 to C3 are those of run_ladder.py (see its header).
Differences here: seeds start at 34000000 and the method is mbvlgc_ms4.
Baselines, all with maximum lag 60 and the order chosen by the Schwarz criterion:
  normal Granger causality (granger_standard: in-sample F test, level 0.05);
  the Granger-Geweke test with the Breitung-Candelon rule (gg_bc).
Criterion C3 now reads: forward detection is at least equal to normal Granger causality in every cell.
The fixed 60-lag regression is not part of the framework and not a baseline (decision by Chai).
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import signal

import bench_common as bc
from mbvlgc_ms import gg_bc
from mbvlgc_ms4 import mbvlgc, granger_standard

OUT = bc.HERE / "ladder3"
N, HMAX, BURN = 4000, 60, 300
VALUES = {2: [12, 44], 4: [8, 24, 40, 56], 6: [8, 18, 27, 37, 46, 56]}
FAMILIES = ["P1", "P2-1", "P2-2", "P2-4", "P2-6", "P3-2", "P3-4", "P3-6", "B"]
COUPLINGS = [0.25, 0.5, 1.0]
KEYS = ("flag", "flag_best", "selected", "best", "reported", "reported_best", "gain", "gain_best",
        "H1_gain", "H2_gain", "H3_gain", "H1_t", "H2_t", "H3_t", "h1_flag", "val_gain_H1", "val_gain_H2", "val_gain_H3",
        "order", "kept_bands", "n_bands", "bb_alignment", "band_alignments", "surrogates_run")


def regimes(rng, k):
    seq = np.concatenate([rng.permutation(VALUES[k]), rng.permutation(VALUES[k])])
    return np.repeat(seq, N // (2 * k) + 1)[:N].astype(int)


def generate(family, c, rep):
    code = (["S0"] + FAMILIES).index(family)
    rng = np.random.default_rng(34000000 + code * 1000000 + int(round(c * 100)) * 1000 + rep)
    w = rng.standard_normal(N + BURN)
    slow = signal.sosfilt(signal.butter(2, 1 / 16, fs=1.0, btype="lowpass", output="sos"), w)
    fast = w - slow
    slow = slow / slow[BURN:].std() / np.sqrt(2)
    fast = fast / fast[BURN:].std() / np.sqrt(2)
    x = slow + fast
    t = np.arange(N) + BURN
    if family == "S0":
        s = np.zeros(N)
    elif family == "P1":
        s = signal.lfilter(np.r_[0.0, 0.7 ** np.arange(12)], [1.0], x)[t]
        s = s / s.std()
    else:
        if family == "P2-1":
            d_slow = d_fast = np.full(N, 20)
        elif family == "B":
            d_slow, d_fast = np.full(N, 44), np.full(N, 20)
        else:
            k = int(family[3:])
            d_fast = regimes(rng, k)
            d_slow = d_fast if family.startswith("P2") else regimes(rng, k)
        s = slow[t - d_slow] + fast[t - d_fast]
    e = signal.lfilter([1.0], [1.0, -0.5], rng.standard_normal(N + BURN))[BURN:]
    return x[BURN:], c * s + e


def one(x, y, tag, seed):
    r = mbvlgc(x, y, 1.0, HMAX, seed=seed)
    out = {f"{k}_{tag}": r[k] for k in KEYS}
    out[f"gg_flag_{tag}"] = gg_bc(x, y, HMAX)["flag"]
    g = granger_standard(x, y, HMAX)
    out[f"granger_flag_{tag}"], out[f"granger_order_{tag}"] = g["flag"], g["order"]
    return out


def run(job):
    warnings.simplefilter("ignore")
    idx, family, c, rep = job
    x, y = generate(family, c, rep)
    row = dict(family=family, coupling=c, rep=rep)
    row.update(one(x, y, "fwd", 500000 + idx))
    row.update(one(y, x, "rev", 600000 + idx))
    return row


def jobs():
    j = [("S0", 0.0, r) for r in range(60)]
    j += [(f, c, r) for f in FAMILIES for c in COUPLINGS for r in range(20)]
    return [(i,) + t for i, t in enumerate(j)]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    todo = jobs()
    name = "ladder3.csv"
    if len(sys.argv) > 1:                       # smoke test, seeds outside the run: python run_ladder.py smoke
        todo = [(9000 + i, f, 0.5, 900) for i, f in enumerate(["S0", "P1", "P2-4", "P3-4"])]
        name = "smoke.csv"
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, row in enumerate(pool.map(run, todo, chunksize=2)):
            rows.append(row)
            if (i + 1) % 50 == 0:
                pd.DataFrame(rows).to_csv(OUT / "partial.csv", index=False)
                print(i + 1, "of", len(todo), flush=True)
    pd.DataFrame(rows).to_csv(OUT / name, index=False)
    print("done", len(rows), flush=True)
