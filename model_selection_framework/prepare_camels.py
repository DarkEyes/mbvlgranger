"""Build the prepared CAMELS files of the 90 basins from the raw CAMELS download.

Raw data: CAMELS-US, version 1.2 (https://zenodo.org/records/15529996). For each basin, this script needs two
text files of the download:
    <gauge>_lump_cida_forcing_leap.txt   Daymet basin-mean forcing (the folder basin_mean_forcing/daymet)
    <gauge>_streamflow_qc.txt            USGS daily discharge (the folder usgs_streamflow)
Prepared file: one file <gauge>.npz per basin with two arrays.
    raw    7305 rows and 2 columns: daily precipitation and daily discharge, with the values of the source files
    dates  the 7305 days from 1989-10-01 to 2009-09-30
The experiment scripts read the prepared files from archive/real_world_camels/final_execution/inputs. The
repository already holds the prepared files of all 90 basins, so this script is needed only to rebuild them.

Use:
    python prepare_camels.py <folder of the raw download>             all 90 basins
    python prepare_camels.py <folder of the raw download> 01580000    chosen basins
The script searches the folder and its subfolders for the two files of each basin.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "archive" / "real_world_camels" / "final_execution" / "inputs"
DATES = pd.date_range("1989-10-01", "2009-09-30", freq="D")


def basins():
    """The 90 basins of the paper: 30 of the first cohort and 60 of the second cohort."""
    first = pd.read_csv(INPUTS.parent / "cohort.csv", dtype=str).gauge_id.tolist()
    second = pd.read_csv(HERE / "camels_new60.csv", dtype=str).gauge_id.tolist()
    return first + second


def find(folder, name):
    hits = sorted(Path(folder).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} is not in {folder} or its subfolders")
    return hits[0]


def read_raw(folder, g):
    """Daily precipitation and discharge of basin g in the window, and the approval code of each discharge value."""
    f = pd.read_csv(find(folder, f"{g}_lump_cida_forcing_leap.txt"), sep=r"\s+", skiprows=4, header=None)
    q = pd.read_csv(find(folder, f"{g}_streamflow_qc.txt"), sep=r"\s+", header=None, dtype={0: str})
    p = pd.Series(f[5].to_numpy(), pd.to_datetime(dict(year=f[0], month=f[1], day=f[2]))).reindex(DATES)
    d = pd.to_datetime(dict(year=q[1], month=q[2], day=q[3]))
    flow, code = pd.Series(q[4].to_numpy(), d).reindex(DATES), pd.Series(q[5].to_numpy(), d).reindex(DATES)
    return np.column_stack([p.to_numpy(), flow.to_numpy()]), code


def usable(raw, code):
    """True if the window has no missing value, no negative discharge, and only approved discharge values."""
    return bool(np.isfinite(raw).all() and not (raw[:, 1] < 0).any() and not code.isna().any()
                and set(code.unique()) <= {"A", "A:e"})


def load(g):
    """Prepared arrays (raw, dates) of basin g."""
    z = np.load(INPUTS / f"{g}.npz")
    return z["raw"], z["dates"]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    folder, chosen = sys.argv[1], sys.argv[2:] or basins()
    INPUTS.mkdir(parents=True, exist_ok=True)
    bad = []
    for g in chosen:
        raw, code = read_raw(folder, g)
        if not usable(raw, code):
            bad.append(g)
            continue
        np.savez_compressed(INPUTS / f"{g}.npz", raw=raw, dates=DATES.to_numpy().astype("datetime64[D]"))
    print("written:", len(chosen) - len(bad), "| skipped (missing or unapproved values in the window):", bad)
