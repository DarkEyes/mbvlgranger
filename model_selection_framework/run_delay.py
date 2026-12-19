"""Accuracy of the delay path that the framework reports. Design and predictions fixed before the run.

Pairs: the P2 and P3 families of run_ladder3.py at coupling 0.5 and 1.0 (same seeds, 20 pairs per cell,
forward direction). The true delay d(t) is known for every sample.
Estimates (all past-only, as produced inside mbvlgc_ms4):
  path_bb     the single delay path of H2 (broadband);
  path_band   the delay paths of H3. For P3 families the octave bands below 1/16 cycles per sample are
              compared with the true slow delay and the bands above 1/16 with the true fast delay.
              The error of a pair is the mean over the kept bands.
Reference:
  constant    the lag of the largest absolute cross-correlation of X and Y on the first half (1..60),
              used as one constant delay.
Error: mean absolute error in samples over the second half of the record.
Also recorded, outside the predictions: the error of each kept band and the smallest band error.

Predictions:
  D1  P2 families with K >= 2: median error of path_bb is below the median error of the constant delay.
  D2  P3 families: median error of path_band is below the median error of path_bb.
  D3  P2-1 (constant delay 20): median error of path_bb is at most 1 sample.
"""
import ast
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import signal

import bench_common as bc
import run_ladder3 as rl
from mbvlgc_ms4 import mbvlgc

OUT = bc.HERE / "delay"
N, BURN, HMAX = rl.N, rl.BURN, rl.HMAX
FAMILIES = [f for f in rl.FAMILIES if f.startswith(("P2", "P3"))]


def generate(family, c, rep):
    """Copy of run_ladder3.generate that also returns the true delays."""
    code = (["S0"] + rl.FAMILIES).index(family)
    rng = np.random.default_rng(34000000 + code * 1000000 + int(round(c * 100)) * 1000 + rep)
    w = rng.standard_normal(N + BURN)
    slow = signal.sosfilt(signal.butter(2, 1 / 16, fs=1.0, btype="lowpass", output="sos"), w)
    fast = w - slow
    slow = slow / slow[BURN:].std() / np.sqrt(2)
    fast = fast / fast[BURN:].std() / np.sqrt(2)
    x = slow + fast
    t = np.arange(N) + BURN
    if family == "P2-1":
        d_slow = d_fast = np.full(N, 20)
    else:
        k = int(family[3:])
        d_fast = rl.regimes(rng, k)
        d_slow = d_fast if family.startswith("P2") else rl.regimes(rng, k)
    e = signal.lfilter([1.0], [1.0, -0.5], rng.standard_normal(N + BURN))[BURN:]
    return x[BURN:], c * (slow[t - d_slow] + fast[t - d_fast]) + e, d_slow, d_fast


def run(job):
    warnings.simplefilter("ignore")
    family, c, rep = job
    x, y, d_slow, d_fast = generate(family, c, rep)
    xr, yr = rl.generate(family, c, rep)
    assert np.allclose(x, xr) and np.allclose(y, yr)
    r = mbvlgc(x, y, 1.0, HMAX, n_surr=1, seed=rep)
    half = N // 2
    xs, ys = x[:half] - x[:half].mean(), y[:half] - y[:half].mean()
    cc = [abs(float(ys[k:] @ xs[:-k])) for k in range(1, HMAX + 1)]
    const = 1 + int(np.argmax(cc))
    sl = slice(half, N)
    mae = lambda est, true: float(np.mean(np.abs(np.asarray(est)[sl] - true[sl])))
    paths = r["delay_paths"]
    band_err, detail = [], []
    for key, path in paths.items():
        if key == "broadband":
            continue
        lo, hi = ast.literal_eval(key)
        is_slow = hi is not None and hi <= 1 / 16 + 1e-12
        band_err.append(mae(path, d_slow if is_slow else d_fast))
        detail.append(f"{key}:{band_err[-1]:.1f}")
    both = lambda est: 0.5 * (mae(est, d_slow) + mae(est, d_fast))
    return dict(family=family, coupling=c, rep=rep, selected=r["selected"],
                err_constant=both(np.full(N, const)), err_bb=both(paths["broadband"]),
                err_band=float(np.mean(band_err)), n_bands=len(band_err),
                err_band_min=float(np.min(band_err)), per_band=" ".join(detail))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    jobs = [(f, c, r) for f in FAMILIES for c in (0.5, 1.0) for r in range(20)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(run, jobs, chunksize=2))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "delay.csv", index=False)
    t = d.groupby(["family", "coupling"], sort=False)[["err_constant", "err_bb", "err_band"]].median().round(2)
    text = ("Median absolute error of the delay, in samples, over the second half (20 pairs per cell)\n"
            + t.rename(columns={"err_constant": "constant delay", "err_bb": "H2 path", "err_band": "H3 paths"}).to_string() + "\n")
    print(text)
    (bc.HERE / "delay_summary.txt").write_text(text)
