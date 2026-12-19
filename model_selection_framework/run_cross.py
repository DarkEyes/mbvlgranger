"""Simulation and CAMELS with mbvlgc_ms6 (both halves used for the test). Design and criteria fixed before the run.

Simulation: the cells of run_pc.py with new seeds (39000000+). 4000 samples at coupling 0.25, 0.5, 1.0;
1000 and 2000 samples at coupling 0.5 and 1.0; 20 pairs per cell and 60 independent pairs per length;
both directions; hmax = 60. CAMELS: the 30 basins (observed, rainfall shifted by 5 and 9 years), hmax = 45.
Methods: mbvlgc_ms6 ("flag": both halves; "flag_single": mbvlgc_ms4 on the same pairs) and PCMCI+
(notebook settings). Normal Granger causality, the Granger-Geweke test, and Variable-Lag Granger causality
are not rerun here. Their results on the same design are in run_pc.py.

Criteria (fixed on 19 December 2026 before the run):
  U1  4000 samples, coupling 0.25: "flag" detects more causal pairs than "flag_single".
  U2  "flag" marks at most 10% of independent pairs at every record length.
  U3  the F score of "flag" is at least the F score of "flag_single" in every simulation setting.
  U4  CAMELS: "flag" detects more forward basins than "flag_single", and the F score on CAMELS rises.
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import bench_common as bc
import mbvlgc_direction as m
import run_ladder3 as rl
import run_pc
from mbvlgc_ms5 import pcmci_links
from mbvlgc_ms6 import mbvlgc

OUT = bc.HERE / "cross"
KEYS = ("flag", "reported", "flag_single", "reported_single", "selected_a", "selected_b", "flag_a", "flag_b",
        "gain_a", "gain_b", "order_a", "order_b")


def generate(family, n, c, rep):
    """run_pc.generate with a different seed base."""
    code = (["S0"] + rl.FAMILIES).index(family)
    seed = 39000000 + code * 1000000 + (n // 1000) * 100000 + int(round(c * 100)) * 100 + rep
    return _gen(family, n, c, np.random.default_rng(seed))


def _gen(family, n, c, rng):
    from scipy import signal
    BURN = run_pc.BURN
    w = rng.standard_normal(n + BURN)
    slow = signal.sosfilt(signal.butter(2, 1 / 16, fs=1.0, btype="lowpass", output="sos"), w)
    fast = w - slow
    slow = slow / slow[BURN:].std() / np.sqrt(2)
    fast = fast / fast[BURN:].std() / np.sqrt(2)
    x = slow + fast
    t = np.arange(n) + BURN
    if family == "S0":
        s = np.zeros(n)
    elif family == "P1":
        s = signal.lfilter(np.r_[0.0, 0.7 ** np.arange(12)], [1.0], x)[t]
        s = s / s.std()
    else:
        if family == "P2-1":
            d_slow = d_fast = np.full(n, 20)
        elif family == "B":
            d_slow, d_fast = np.full(n, 44), np.full(n, 20)
        else:
            k = int(family[3:])
            d_fast = run_pc.regimes(rng, k, n)
            d_slow = d_fast if family.startswith("P2") else run_pc.regimes(rng, k, n)
        s = slow[t - d_slow] + fast[t - d_fast]
    e = signal.lfilter([1.0], [1.0, -0.5], rng.standard_normal(n + BURN))[BURN:]
    return x[BURN:], c * s + e


def one(x, y, hmax, tag, seed):
    r = mbvlgc(x, y, 1.0, hmax, seed=seed)
    out = {f"{k}_{tag}": r[k] for k in KEYS}
    out[f"pcmci_flag_{tag}"] = bool(pcmci_links(x, y, hmax)[0])
    return out


def run(job):
    warnings.simplefilter("ignore")
    idx, group, a, b, c, rep = job
    if group == "sim":
        x, y = generate(a, b, c, rep)
        row, hmax = dict(group=group, family=a, n=b, coupling=c, rep=rep), 60
    else:
        z = np.load(m.ARCH / "inputs" / f"{b}.npz")
        d = m.deseason(z["raw"], z["dates"])[365:-365]
        x, y, hmax = d[:, 0], d[:, 1], 45
        if a.startswith("shift"):
            x = np.roll(x, int(a[5:]) * 365)
        row = dict(group=group, family=a, n=len(x), coupling=np.nan, rep=str(b))
    row.update(one(x, y, hmax, "fwd", 100000 + 10 * idx))
    row.update(one(y, x, hmax, "rev", 200000 + 10 * idx))
    return row


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    group = sys.argv[1]
    todo = run_pc.jobs(group)
    name = f"{group}.csv"
    if len(sys.argv) > 2:                       # smoke test with seeds outside the run
        todo = [(9000 + i, "sim", f, n, c, 900) for i, (f, n, c) in enumerate(
            [("S0", 4000, 0.0), ("P2-4", 4000, 0.25), ("P3-4", 1000, 0.5), ("P1", 2000, 0.5)])]
        name = "smoke.csv"
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, row in enumerate(pool.map(run, todo, chunksize=2)):
            rows.append(row)
            if (i + 1) % 100 == 0:
                print(i + 1, "of", len(todo), flush=True)
    pd.DataFrame(rows).to_csv(OUT / name, index=False)
    print(group, "done", len(rows), flush=True)
