"""Simulation and CAMELS with mbvlgc_ms5 (PCMCI+ as H1). Design and criteria fixed before the run.

Simulation. Families, source, and noise as in run_ladder.py (see its header). New seeds (37000000+).
  4000 samples: coupling 0.25, 0.5, 1.0.   1000 and 2000 samples: coupling 0.5, 1.0.
  20 pairs per cell and 60 independent pairs per length, both directions. hmax = 60.
CAMELS (group "camels"): the 30 basins as in run_ms4.py (observed, rainfall shifted by 5 and 9 years),
hmax = 45. The CAMELS data are not new to us.
Methods: mbvlgc_ms5 (decisions flag_pc and flag_bonf), PCMCI+ as in the paper's notebook, PCMCI+ with
the Bonferroni correction over lags, normal Granger causality, the Granger-Geweke test, and the paper's
Variable-Lag Granger causality. All methods get the same maximum lag.

Criteria (stated to Chai before the run), evaluated for each of the two decisions:
  Q1  the F score of the framework is at least the F score of PCMCI+ (notebook settings) at every
      coupling (4000 samples) and at every record length (coupling 0.5 and 1.0).
  Q2  the framework flags at most 10% of independent pairs at every record length.
  Q3  the accuracy of the reported form over H0 to H3 (4000 samples, all couplings, family B left out)
      is at least 0.82.
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import signal

import bench_common as bc
import mbvlgc_direction as m
import run_ladder3 as rl
import run_ladder3_baselines as bl
from mbvlgc_ms import gg_bc
from mbvlgc_ms4 import granger_standard, max_order
from mbvlgc_ms5 import mbvlgc

OUT = bc.HERE / "pc"
BURN, HMAX = 300, 60
KEYS = ("flag_pc", "flag_bonf", "selected", "best", "reported_pc", "reported_bonf", "pcmci_flag", "pcmci_bonf_flag",
        "pcmci_lags", "h1_lags", "gain", "H1_gain", "H2_gain", "H3_gain", "val_gain_H1", "val_gain_H2", "val_gain_H3",
        "order", "kept_bands", "n_bands", "surrogates_run")


def regimes(rng, k, n):
    seq = np.concatenate([rng.permutation(rl.VALUES[k]), rng.permutation(rl.VALUES[k])])
    return np.repeat(seq, n // (2 * k) + 1)[:n].astype(int)


def generate(family, n, c, rep):
    code = (["S0"] + rl.FAMILIES).index(family)
    rng = np.random.default_rng(37000000 + code * 1000000 + (n // 1000) * 100000 + int(round(c * 100)) * 100 + rep)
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
            d_fast = regimes(rng, k, n)
            d_slow = d_fast if family.startswith("P2") else regimes(rng, k, n)
        s = slow[t - d_slow] + fast[t - d_fast]
    e = signal.lfilter([1.0], [1.0, -0.5], rng.standard_normal(n + BURN))[BURN:]
    return x[BURN:], c * s + e


def one(x, y, hmax, tag, seed, vl):
    r = mbvlgc(x, y, 1.0, hmax, seed=seed)
    out = {f"{k}_{tag}": r[k] for k in KEYS}
    pm = max_order(len(y), hmax)
    out[f"gg_flag_{tag}"] = gg_bc(x, y, pm)["flag"]
    out[f"granger_flag_{tag}"] = granger_standard(x, y, pm)["flag"]
    f, kw = vl
    try:
        out[f"vlgc_flag_{tag}"] = bool(f(x, y, **dict(kw, max_lag=hmax))["overall_causality"])
    except Exception:
        out[f"vlgc_flag_{tag}"] = None
    return out


def run(job):
    warnings.simplefilter("ignore")
    bl.setup()
    vl = bl._state["vl"]
    idx, group, a, b, c, rep = job
    if group == "sim":
        x, y = generate(a, b, c, rep)
        row, hmax = dict(group=group, family=a, n=b, coupling=c, rep=rep), HMAX
    else:
        z = np.load(m.ARCH / "inputs" / f"{b}.npz")
        d = m.deseason(z["raw"], z["dates"])[365:-365]
        x, y, hmax = d[:, 0], d[:, 1], 45
        if a.startswith("shift"):
            x = np.roll(x, int(a[5:]) * 365)
        row = dict(group=group, family=a, n=len(x), coupling=np.nan, rep=str(b))
    row.update(one(x, y, hmax, "fwd", 300000 + idx, vl))
    row.update(one(y, x, hmax, "rev", 400000 + idx, vl))
    return row


def jobs(group):
    if group == "camels":
        g = sorted(m.CONFIG["staged_sha256"])
        j = [(group, kind, basin, 0.0, 0) for kind in ("observed", "shift5", "shift9") for basin in g]
    else:
        cells = [(4000, c) for c in (0.25, 0.5, 1.0)] + [(n, c) for n in (1000, 2000) for c in (0.5, 1.0)]
        j = [(group, "S0", n, 0.0, r) for n in (1000, 2000, 4000) for r in range(60)]
        j += [(group, f, n, c, r) for n, c in cells for f in rl.FAMILIES for r in range(20)]
    return [(i,) + t for i, t in enumerate(j)]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    group = sys.argv[1]
    todo = jobs(group)
    name = f"{group}.csv"
    if len(sys.argv) > 2:                       # smoke test with seeds outside the run
        todo = [(9000 + i, "sim", f, n, c, 900) for i, (f, n, c) in enumerate(
            [("S0", 4000, 0.0), ("P1", 4000, 0.5), ("P2-1", 4000, 0.5), ("P2-4", 4000, 0.25), ("P3-4", 1000, 0.5), ("P3-4", 4000, 1.0)])]
        name = "smoke.csv"
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, row in enumerate(pool.map(run, todo, chunksize=2)):
            rows.append(row)
            if (i + 1) % 100 == 0:
                print(i + 1, "of", len(todo), flush=True)
    pd.DataFrame(rows).to_csv(OUT / name, index=False)
    print(group, "done", len(rows), flush=True)
