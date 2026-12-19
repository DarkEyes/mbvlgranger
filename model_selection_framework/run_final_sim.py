"""Full-size simulation in our scope with the single method mbvlgc_ms7 (both-directions rule inside the framework).

Scope: 4000 samples, coupling 0.5 and 1.0, the nine families of run_ladder.py (see its header), 20 pairs per cell
(360 causal pairs) and 60 independent pairs, both directions. New seeds (40000000+).
Maximum delay 60 for every method: ours, normal Granger causality (whole record, order by the Schwarz criterion),
PCMCI+ (notebook settings), the Granger-Geweke test, and the Python port of Variable-Lag Granger causality.
Results are saved every 10 pairs. A restarted run continues where it stopped.
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import bench_common as bc
import run_cross
import run_ladder3 as rl
import run_ladder3_baselines as bl
from mbvlgc_ms import gg_bc
from mbvlgc_ms4 import max_order
from mbvlgc_ms5 import pcmci_links
from mbvlgc_ms7 import mbvlgc_pair

OUT = bc.HERE / "final_sim"
N, H = 4000, 60


def generate(family, c, rep):
    code = (["S0"] + rl.FAMILIES).index(family)
    return run_cross._gen(family, N, c, np.random.default_rng(40000000 + code * 1000000 + int(round(c * 100)) * 100 + rep))


def run(job):
    warnings.simplefilter("ignore")
    bl.setup()
    idx, family, c, rep = job
    x, y = generate(family, c, rep)
    row = dict(idx=idx, family=family, coupling=c, rep=rep)
    r = mbvlgc_pair(x, y, 1.0, H, seed=7000 + 2 * idx)
    row.update(ours_fwd=r["flag_fwd"], ours_rev=r["flag_rev"], form_fwd=r["reported_fwd"], form_rev=r["reported_rev"],
               h1_both=r["h1_both"], granger_fwd=bool(r["granger_p_fwd"] <= 0.05), granger_rev=bool(r["granger_p_rev"] <= 0.05),
               gain_fwd=r["gain_fwd"])
    fn, kw = bl._state["vl"]
    for tag, (s, t) in (("fwd", (x, y)), ("rev", (y, x))):
        row[f"pcmci_{tag}"] = bool(pcmci_links(s, t, H)[0])
        row[f"gg_{tag}"] = gg_bc(s, t, max_order(N, H))["flag"]
        try:
            row[f"vlg_{tag}"] = bool(fn(s, t, **dict(kw, max_lag=H))["overall_causality"])
        except Exception:
            row[f"vlg_{tag}"] = None
    return row


def jobs():
    j = [("S0", 0.0, r) for r in range(60)] + [(f, c, r) for c in (0.5, 1.0) for f in rl.FAMILIES for r in range(20)]
    return [(i,) + t for i, t in enumerate(j)]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    f = OUT / "final_sim.csv"
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    done = {r["idx"] for r in rows}
    todo = [j for j in jobs() if j[0] not in done]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, row in enumerate(pool.map(run, todo, chunksize=1)):
            rows.append(row)
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                pd.DataFrame(rows).to_csv(f, index=False)
                print(len(rows), "of", len(jobs()), flush=True)
    print("done", len(rows), flush=True)
