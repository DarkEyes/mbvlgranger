"""Small case for the test per band of the multi-band model H3 (pilot size).

Question: if only one part of the cause carries the relation, does the test per band name the bands of this part?
Source and noise as in run_final_sim.py (4000 samples, maximum delay 60, coupling 1.0). Cases, 10 pairs each:
  FAST   S(t) = X_fast(t - d_t), one delay that moves between the 4 values 8, 24, 40, 56. True bands: above 1/16.
  SLOW   S(t) = X_slow(t - d_t), the same kind of delay. True bands: below 1/16 cycles per sample.
  BOTH   S(t) = X_slow(t - 44) + X_fast(t - 20), the family B. True bands: all.
The split of X into the slow and the fast part uses a second-order filter. Hence the octave bands next to
1/16 (1/32 to 1/16 and 1/16 to 1/8) contain a share of both parts.
New seeds (50000000+). Output: bandcase/bandcase.csv and bandcase_summary.txt. Results are saved after every pair.
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import signal

import bench_common as bc
import run_pc

OUT = bc.HERE / "bandcase"
N, H, C, REPS = 4000, 60, 1.0, 10
OCT = [(0.25, None), (0.125, 0.25), (0.0625, 0.125), (0.03125, 0.0625), (0.015625, 0.03125), (None, 0.015625)]
LABEL = ["above 1/4", "1/8 to 1/4", "1/16 to 1/8", "1/32 to 1/16", "1/64 to 1/32", "below 1/64"]
TRUE = {"FAST": [1, 1, 1, 0, 0, 0], "SLOW": [0, 0, 0, 1, 1, 1], "BOTH": [1, 1, 1, 1, 1, 1]}


def generate(case, rep):
    rng = np.random.default_rng(50000000 + ["FAST", "SLOW", "BOTH"].index(case) * 1000 + rep)
    burn = run_pc.BURN
    w = rng.standard_normal(N + burn)
    slow = signal.sosfilt(signal.butter(2, 1 / 16, fs=1.0, btype="lowpass", output="sos"), w)
    fast = w - slow
    slow = slow / slow[burn:].std() / np.sqrt(2)
    fast = fast / fast[burn:].std() / np.sqrt(2)
    x = slow + fast
    t = np.arange(N) + burn
    if case == "BOTH":
        s = slow[t - 44] + fast[t - 20]
    else:
        d = run_pc.regimes(rng, 4, N)
        s = (fast if case == "FAST" else slow)[t - d]
    e = signal.lfilter([1.0], [1.0, -0.5], rng.standard_normal(N + burn))[burn:]
    return x[burn:], C * s + e


def run(job):
    warnings.simplefilter("ignore")
    from mbvlgc_ms7 import mbvlgc_pair
    case, rep = job
    x, y = generate(case, rep)
    r = mbvlgc_pair(x, y, 1.0, H, seed=60000 + 100 * ["FAST", "SLOW", "BOTH"].index(case) + 2 * rep, band_test=True)
    row = dict(case=case, rep=rep, fwd=bool(r["flag_fwd"]), rev=bool(r["flag_rev"]), form=r["reported_fwd"], selected=r["selected_fwd"])
    for i, b in enumerate(OCT):
        inset = b in r["bands_fwd"]
        row[f"in_{i}"] = inset
        row[f"p_{i}"] = r["band_p_fwd"][r["bands_fwd"].index(b)] if inset and r["band_p_fwd"] else np.nan
        row[f"pass_{i}"] = bool(inset and r["band_p_fwd"] and row[f"p_{i}"] <= 0.05 / len(r["bands_fwd"]) + 1e-12)
    return row


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    f = OUT / "bandcase.csv"
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    done = {(r["case"], r["rep"]) for r in rows}
    jobs = [(c, r) for c in ("FAST", "SLOW", "BOTH") for r in range(REPS) if (c, r) not in done]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for row in pool.map(run, jobs, chunksize=1):
            rows.append(row)
            pd.DataFrame(rows).to_csv(f, index=False)
            print(len(rows), "of", 3 * REPS, row["case"], row["form"], flush=True)
    d = pd.DataFrame(rows)
    out = [__doc__.strip(), ""]
    for case, g in d.groupby("case", sort=False):
        h3 = g[g.form == "H3"]
        out.append(f"{case}: {len(g)} pairs | correct direction {int((g.fwd & ~g.rev).sum())} | reported form {g.form.value_counts().to_dict()}")
        out.append(f"  {'band (cycles per sample)':26s}{'true':>6s}{'in the set':>12s}{'passes test':>13s}   (of {len(h3)} pairs with a reported H3)")
        for i, lab in enumerate(LABEL):
            out.append(f"  {lab:26s}{'yes' if TRUE[case][i] else 'no':>6s}{int(h3[f'in_{i}'].sum()):12d}{int(h3[f'pass_{i}'].sum()):13d}")
        out.append("")
    text = "\n".join(out)
    print(text)
    (bc.HERE / "bandcase_summary.txt").write_text(text + "\n")
