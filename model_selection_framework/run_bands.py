"""Bands that the multi-band model H3 uses, for the pairs with a reported H3 in the true direction.

The saved results of run_final_sim.py, run_ms7_small.py, and run_camels_new.py do not hold the bands. This script
runs the final method again on the pairs with a reported H3 only (same data, same seeds) and records the bands.
It checks that every decision equals the saved decision. Output: bands/bands.csv and bands_summary.txt.
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import bench_common as bc

OUT = bc.HERE / "bands"


def run(job):
    warnings.simplefilter("ignore")
    import mbvlgc_direction as m
    import run_camels_new as cn
    import run_final_sim as fs
    from mbvlgc_ms7 import mbvlgc_pair
    kind, ident, a, coupling, fwd, rev, rep, idx = job
    if kind == "sim":
        x, y = fs.generate(a, coupling, rep)
        r = mbvlgc_pair(x, y, 1.0, fs.H, seed=7000 + 2 * idx)
    elif kind == "camels30":
        z = np.load(m.ARCH / "inputs" / f"{a}.npz")
        d = m.deseason(z["raw"], z["dates"])[365:-365]
        r = mbvlgc_pair(d[:, 0], d[:, 1], 1.0, 45, seed=5000 + 2 * idx)
    else:
        raw, _ = cn.read(a)
        d = m.deseason(raw, cn.DATES.to_numpy())[365:-365]
        r = mbvlgc_pair(d[:, 0], d[:, 1], 1.0, cn.H, seed=9000 + 2 * idx)
    same = bool(r["flag_fwd"]) == fwd and bool(r["flag_rev"]) == rev and r["reported_fwd"] == "H3"
    # a band is written as low:high in cycles per sample; 0 and 0.5 mark the open ends
    bands = ";".join(f"{0 if lo is None else lo:.6g}:{0.5 if hi is None else hi:.6g}" for lo, hi in r["bands_fwd"])
    return dict(kind=kind, id=ident, family=a if kind == "sim" else "observed", coupling=coupling, same_decision=same, bands=bands)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    tf = lambda v: str(v) == "True"
    jobs = []
    d = pd.read_csv(bc.HERE / "final_sim" / "final_sim.csv", keep_default_na=False)
    for _, r in d[d.form_fwd == "H3"].iterrows():
        jobs.append(("sim", f"sim_{int(r.idx):03d}", r.family, float(r.coupling), tf(r.ours_fwd), tf(r.ours_rev), int(r.rep), int(r.idx)))
    a = pd.read_csv(bc.HERE / "ms7" / "camels.csv", keep_default_na=False)
    for _, r in a[(a.family == "observed") & (a.reported_fwd == "H3")].iterrows():
        jobs.append(("camels30", str(r.rep).zfill(8), str(r.rep).zfill(8), 0.0, tf(r.flag_fwd), tf(r.flag_rev), 0, int(r.idx)))
    n = pd.read_csv(bc.HERE / "camels_new" / "camels_new.csv", keep_default_na=False, dtype={"basin": str})
    for _, r in n[(n.family == "observed") & (n.form_fwd == "H3")].iterrows():
        jobs.append(("camels60", r.basin.zfill(8), r.basin.zfill(8), 0.0, tf(r.ours_fwd), tf(r.ours_rev), 0, int(r.idx)))
    print("pairs:", len(jobs), flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, row in enumerate(pool.map(run, jobs, chunksize=1)):
            rows.append(row)
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                pd.DataFrame(rows).to_csv(OUT / "bands.csv", index=False)
                print(i + 1, "of", len(jobs), flush=True)
    r = pd.DataFrame(rows)
    print("decisions equal to the saved decisions:", int(r.same_decision.sum()), "of", len(r))
