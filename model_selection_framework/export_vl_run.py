"""Export the input series for the baselines of the R package VLTimeCausality (CRAN).

Usage: python export_vl_run.py pilot     7 pairs, to measure the running time in R
       python export_vl_run.py full      all pairs of the paper tables (420 simulation pairs, 270 CAMELS pairs, 3 single pairs)

Every exported series is the same array that our method and the other baselines received:
  simulation     run_final_sim.generate (4000 samples, maximum delay 60)
  CAMELS         30 basins (preparation of run_ms7_small.py) and 60 basins (run_camels_new.py), observed rainfall
                 and rainfall shifted by 5 and by 9 years (6575 samples, maximum delay 45)
  single pairs   Old Faithful (maximum delay 4), Gas Furnace (6), Potomac River (48)
Output: vl_run/manifest.csv and vl_run/data/<id>.csv.gz with the columns x (cause) and y (effect).
The pilot pairs keep their identifiers in the full export, so a finished pilot is not run again.
"""
import sys

import numpy as np
import pandas as pd

import bench_common as bc

MODE = sys.argv[1] if len(sys.argv) > 1 else "pilot"
sys.argv = ["run_river_pilot.py", "potomac_2018.txt", "01638500", "01646500", "48"]
import mbvlgc_direction as m  # noqa: E402
import run_camels_new as cn  # noqa: E402
import run_final_sim as fs  # noqa: E402
import run_river_pilot as rp  # noqa: E402

OUT = bc.HERE / "vl_run"
(OUT / "data").mkdir(parents=True, exist_ok=True)
rows = []


def put(ident, group, family, x, y, h):
    f = f"{ident}.csv.gz"
    pd.DataFrame(dict(x=x, y=y)).to_csv(OUT / "data" / f, index=False, float_format="%.17g")
    rows.append(dict(id=ident, group=group, family=family, n=len(x), max_delay=h, file=f))


def shifted(x, kind):
    return np.roll(x, int(kind[5:]) * 365) if kind.startswith("shift") else x


# single pairs
for ident, (file, h) in dict(faithful=("faithful_completion_index.csv", 4), furnace=("furnace_levels.csv", 6)).items():
    d = pd.read_csv(bc.REPO / "real_world_classics" / "results" / "inputs" / file).to_numpy()
    put(ident, "single", ident, d[:, 0], d[:, 1], h)

# simulation
PILOT_SIM = {("P2-4", 1.0, 0), ("P3-4", 0.5, 0), ("S0", 0.0, 0)}
for idx, family, c, rep in fs.jobs():
    if MODE == "full" or (family, c, rep) in PILOT_SIM:
        x, y = fs.generate(family, c, rep)
        put(f"sim_{idx:03d}", "sim", family, x, y, fs.H)

# CAMELS, 30 basins
basins30 = sorted(m.CONFIG["staged_sha256"])
for kind in ("observed", "shift5", "shift9"):
    for b in basins30:
        if MODE == "full" or (kind, b) == ("observed", "01664000"):
            z = np.load(m.ARCH / "inputs" / f"{b}.npz")
            d = m.deseason(z["raw"], z["dates"])[365:-365]
            put(f"camels30_{kind}_{b}", "camels", kind, shifted(d[:, 0], kind), d[:, 1], 45)

# CAMELS, 60 basins
if MODE == "full":
    for kind in ("observed", "shift5", "shift9"):
        for b in pd.read_csv(bc.HERE / "camels_new60.csv", dtype=str).gauge_id:
            raw, _ = cn.read(b)
            d = m.deseason(raw, cn.DATES.to_numpy())[365:-365]
            put(f"camels60_{kind}_{b}", "camels", kind, shifted(d[:, 0], kind), d[:, 1], cn.H)

# Potomac River (the longest record, so it runs last)
q = rp.load()
put("potomac", "single", "potomac", np.diff(np.log(q["01638500"].to_numpy())), np.diff(np.log(q["01646500"].to_numpy())), 48)

pd.DataFrame(rows).to_csv(OUT / "manifest.csv", index=False)
print(MODE, "pairs:", len(rows))
print(pd.DataFrame(rows).groupby("group").agg(pairs=("id", "size"), n_min=("n", "min"), n_max=("n", "max")).to_string())
