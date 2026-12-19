"""Reduced version of run_pc.py (group sim): 99 pairs instead of 1440, to approximate the result quickly.

Pairs (same generator and seeds as run_pc.py): repetition 0 of every cell (9 families x 7 settings = 63),
repetition 1 of the cells at 4000 samples with coupling 0.25 and at 1000 samples with coupling 0.5 (18),
and independent pairs 0 to 5 at each record length (18). Both directions. Results are saved every 10 pairs,
and a restarted run continues where it stopped. With one or two pairs per cell, the numbers are rough.
"""
import warnings
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import run_pc

OUT = run_pc.OUT


def keep(j):
    _, _, fam, n, c, rep = j
    if fam == "S0":
        return rep < 6
    return rep == 0 or (rep == 1 and (n, c) in ((4000, 0.25), (1000, 0.5)))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    part = OUT / "sim_small.csv"
    rows = pd.read_csv(part).to_dict("records") if part.exists() else []
    done = {(r["family"], r["n"], r["coupling"], r["rep"]) for r in rows}
    todo = [j for j in run_pc.jobs("sim") if keep(j) and (j[2], j[3], j[4], j[5]) not in done]
    print("to do", len(todo), "done", len(rows), flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, row in enumerate(pool.map(run_pc.run, todo, chunksize=1)):
            rows.append(row)
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                pd.DataFrame(rows).to_csv(part, index=False)
    print("done", len(rows), flush=True)
