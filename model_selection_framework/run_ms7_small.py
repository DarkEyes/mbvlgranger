"""Small run of mbvlgc_ms7 on our scope: CAMELS (30 basins: observed, rainfall shifted by 5 and 9 years,
maximum delay 45) and the simulation pairs of run_pc_small.py at 4000 samples with coupling 0.5 and 1.0
(18 causal pairs and 6 independent pairs, maximum delay 60). Saves every 6 pairs and continues after a restart."""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import bench_common as bc
import mbvlgc_direction as m
import run_pc
from run_pc_small import keep
from mbvlgc_ms7 import mbvlgc_pair

OUT = bc.HERE / "ms7"


def run(job):
    warnings.simplefilter("ignore")
    idx, group, a, b, c, rep = job
    if group == "sim":
        x, y = run_pc.generate(a, b, c, rep)
        row, h = dict(group=group, family=a, n=b, coupling=c, rep=str(rep), idx=idx), 60
    else:
        z = np.load(m.ARCH / "inputs" / f"{b}.npz")
        d = m.deseason(z["raw"], z["dates"])[365:-365]
        x, y, h = d[:, 0], d[:, 1], 45
        if a.startswith("shift"):
            x = np.roll(x, int(a[5:]) * 365)
        row = dict(group=group, family=a, n=len(x), coupling=np.nan, rep=str(b), idx=idx)
    row.update(mbvlgc_pair(x, y, 1.0, h, seed=5000 + 2 * idx))
    return row


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for group in sys.argv[1:]:
        f = OUT / f"{group}.csv"
        rows = pd.read_csv(f).to_dict("records") if f.exists() else []
        done = {r["idx"] for r in rows}
        jobs = run_pc.jobs(group)
        if group == "sim":
            jobs = [j for j in jobs if keep(j) and j[3] == 4000 and (j[2] == "S0" or j[4] >= 0.5)]
        todo = [j for j in jobs if j[0] not in done]
        with ProcessPoolExecutor(max_workers=2) as pool:
            for i, row in enumerate(pool.map(run, todo, chunksize=1)):
                rows.append(row)
                if (i + 1) % 6 == 0 or i + 1 == len(todo):
                    pd.DataFrame(rows).to_csv(f, index=False)
        print(group, "done", len(rows), flush=True)
