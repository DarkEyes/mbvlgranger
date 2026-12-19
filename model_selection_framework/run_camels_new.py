"""The single method (mbvlgc_ms7) on 60 CAMELS basins that were not used before.

Basins: camels_new60.csv, drawn with a fixed seed from the 244 basins that pass Teddy's eligibility rules and are
not among his 30 basins. The draw was made before any of these data were read.
Source files: CAMELS-US v1.2 (Zenodo record 15529996), Daymet basin-mean precipitation and USGS daily discharge,
copied unchanged into camels_new/source. Window 1989-10-01 to 2009-09-30, as in Teddy's preparation. The reader
reproduces Teddy's prepared inputs exactly for two of his basins (checked on 08066200 and 05508805).
Preparation and tests as in run_ms7_small.py: annual harmonics removed, one year trimmed at each end, both
directions, controls with rainfall shifted by 5 and by 9 years. Maximum delay 45 days for every method.
Results are saved every 6 pairs. A restarted run continues where it stopped.
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import bench_common as bc
import mbvlgc_direction as m
import run_ladder3_baselines as bl
from mbvlgc_ms import gg_bc
from mbvlgc_ms4 import max_order
from mbvlgc_ms5 import pcmci_links
from mbvlgc_ms7 import mbvlgc_pair

OUT = bc.HERE / "camels_new"
DATES = pd.date_range("1989-10-01", "2009-09-30", freq="D")
H = 45


def read(g):
    f = pd.read_csv(OUT / "source" / f"{g}_lump_cida_forcing_leap.txt", sep=r"\s+", skiprows=4, header=None)
    q = pd.read_csv(OUT / "source" / f"{g}_streamflow_qc.txt", sep=r"\s+", header=None, dtype={0: str})
    p = pd.Series(f[5].to_numpy(), pd.to_datetime(dict(year=f[0], month=f[1], day=f[2]))).reindex(DATES)
    d = pd.to_datetime(dict(year=q[1], month=q[2], day=q[3]))
    flow, code = pd.Series(q[4].to_numpy(), d).reindex(DATES), pd.Series(q[5].to_numpy(), d).reindex(DATES)
    return np.column_stack([p.to_numpy(), flow.to_numpy()]), code


def run(job):
    warnings.simplefilter("ignore")
    bl.setup()
    idx, kind, g = job
    raw, _ = read(g)
    a = m.deseason(raw, DATES.to_numpy())[365:-365]
    x, y = a[:, 0], a[:, 1]
    if kind.startswith("shift"):
        x = np.roll(x, int(kind[5:]) * 365)
    row = dict(idx=idx, family=kind, basin=g)
    r = mbvlgc_pair(x, y, 1.0, H, seed=9000 + 2 * idx)
    row.update(ours_fwd=r["flag_fwd"], ours_rev=r["flag_rev"], form_fwd=r["reported_fwd"], form_rev=r["reported_rev"],
               h1_both=r["h1_both"], granger_fwd=bool(r["granger_p_fwd"] <= 0.05), granger_rev=bool(r["granger_p_rev"] <= 0.05))
    fn, kw = bl._state["vl"]
    for tag, (s, t) in (("fwd", (x, y)), ("rev", (y, x))):
        row[f"pcmci_{tag}"] = bool(pcmci_links(s, t, H)[0])
        row[f"gg_{tag}"] = gg_bc(s, t, max_order(len(t), H))["flag"]
        try:
            row[f"vlg_{tag}"] = bool(fn(s, t, **dict(kw, max_lag=H))["overall_causality"])
        except Exception:
            row[f"vlg_{tag}"] = None
    return row


if __name__ == "__main__":
    basins = pd.read_csv(bc.HERE / "camels_new60.csv", dtype=str).gauge_id.tolist()
    bad = []
    for g in basins:
        raw, code = read(g)
        if not np.isfinite(raw).all() or (raw[:, 1] < 0).any() or not set(code.dropna().unique()) <= {"A", "A:e"} or code.isna().any():
            bad.append(g)
    print("basins:", len(basins), "with missing or unapproved values in the window:", bad, flush=True)
    basins = [g for g in basins if g not in bad]
    jobs = [(i, k, g) for i, (k, g) in enumerate((k, g) for k in ("observed", "shift5", "shift9") for g in basins)]
    f = OUT / "camels_new.csv"
    rows = pd.read_csv(f, dtype={"basin": str}).to_dict("records") if f.exists() else []
    done = {r["idx"] for r in rows}
    todo = [j for j in jobs if j[0] not in done]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, row in enumerate(pool.map(run, todo, chunksize=1)):
            rows.append(row)
            if (i + 1) % 6 == 0 or i + 1 == len(todo):
                pd.DataFrame(rows).to_csv(f, index=False)
    print("done", len(rows), flush=True)
