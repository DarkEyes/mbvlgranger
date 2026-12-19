"""Pilot on one river pair. Usage: python run_river_pilot.py FILE UPSTREAM_SITE DOWNSTREAM_SITE MAX_DELAY_HOURS
Default: Yellowstone River at Corwin Springs (upstream, USGS 06191500) and near Livingston (downstream,
USGS 06192500), discharge every 15 minutes, April to October 2019, maximum delay 24 hours.
Second pair: Potomac River at Point of Rocks (01638500) and near Washington, Little Falls (01646500),
year 2018, maximum delay 48 hours (fixed before the run).
Preparation, the same for every method: missing 15-minute values are filled by linear interpolation,
the series are averaged to hourly values, and we take the hourly change of the logarithm of discharge.
Maximum delay for every method: 24 hours. True direction: upstream -> downstream.
Controls without a relation: the upstream series shifted in a circle by 30, 60, and 90 days."""
import contextlib, io, sys, warnings
import numpy as np
import pandas as pd
import bench_common as bc
import run_ladder3_baselines as bl
from mbvlgc_ms import gg_bc
from mbvlgc_ms4 import mbvlgc as ms4, max_order
from mbvlgc_ms5 import pcmci_links
from mbvlgc_ms7 import mbvlgc_pair

warnings.simplefilter("ignore")
MISSING = {}
ARGS = sys.argv[1:] or ["yellowstone_2019.txt", "06191500", "06192500", "24"]
FILE, UP, DOWN, H = ARGS[0], ARGS[1], ARGS[2], int(ARGS[3])


def load():
    rows = [l.rstrip("\n").split("\t") for l in open(bc.HERE / "river" / FILE) if l.startswith("USGS\t")]
    d = pd.DataFrame(rows).rename(columns={1: "site", 2: "time", 3: "tz", 4: "q"})
    # local clock time to universal time, so that the hour repeated at the end of daylight saving time stays distinct
    offset = d.tz.map({"EST": 5, "EDT": 4, "CST": 6, "CDT": 5, "MST": 7, "MDT": 6, "PST": 8, "PDT": 7})
    assert offset.notna().all()
    d["time"] = pd.to_datetime(d.time) + pd.to_timedelta(offset, unit="h")
    d["q"] = pd.to_numeric(d.q, errors="coerce")
    w = d.pivot(index="time", columns="site", values="q")
    w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="15min"))
    global MISSING
    MISSING = w.isna().sum().to_dict()
    w = w.interpolate(limit_direction="both")
    return w.resample("1h").mean()


def methods(x, y, seed):
    bl.setup()
    r = mbvlgc_pair(x, y, 1.0, H, seed=seed)
    out = dict(ours_fwd=r["flag_fwd"], ours_rev=r["flag_rev"], form_fwd=r["reported_fwd"], form_rev=r["reported_rev"], h1_both=r["h1_both"],
               granger_fwd=r["granger_p_fwd"] <= 0.05, granger_rev=r["granger_p_rev"] <= 0.05)
    fn, kw = bl._state["vl"]
    for tag, (s, t) in (("fwd", (x, y)), ("rev", (y, x))):
        out[f"pcmci_{tag}"] = bool(pcmci_links(s, t, H)[0])
        out[f"vlg_{tag}"] = bool(fn(s, t, **dict(kw, max_lag=H))["overall_causality"])
        out[f"gg_{tag}"] = gg_bc(s, t, max_order(len(t), H))["flag"]
    return out


if __name__ == "__main__":
    q = load()
    up, down = q[UP].to_numpy(), q[DOWN].to_numpy()
    print("missing 15-minute values filled:", MISSING)
    x, y = np.diff(np.log(up)), np.diff(np.log(down))
    print("hourly samples:", len(x))
    rows = [dict(case="observed", **methods(x, y, 1))]
    for days in (30, 60, 90):
        rows.append(dict(case=f"upstream shifted {days} days", **methods(np.roll(x, days * 24), y, 10 + days)))
    d = pd.DataFrame(rows)
    (bc.HERE / "river").mkdir(exist_ok=True)
    d.to_csv(bc.HERE / "river" / f"pilot_{FILE.split('.')[0]}.csv", index=False)
    pd.set_option("display.width", 250)
    print(d.T.to_string())
    # delay path of H2 (forward) against the upstream discharge
    r = ms4(x, y, 1.0, H, n_surr=1)
    path = np.asarray(r["delay_paths"]["broadband"], float)
    lev = up[1:]
    half = len(x) // 2
    from scipy.stats import spearmanr
    rho, p = spearmanr(path[half:], lev[half:])
    lo, hi = np.quantile(lev[half:], [1 / 3, 2 / 3])
    print(f"H2 delay path, second half: median {np.median(path[half:]):.1f} h; at low flow {np.median(path[half:][lev[half:] < lo]):.1f} h; "
          f"at high flow {np.median(path[half:][lev[half:] > hi]):.1f} h; rank correlation with discharge {rho:.2f} (p = {p:.3g})")
    rho, p = spearmanr(path, lev)
    lo, hi = np.quantile(lev, [1 / 3, 2 / 3])
    print(f"H2 delay path, whole record: median {np.median(path):.1f} h; low flow {np.median(path[lev < lo]):.1f} h; high flow {np.median(path[lev > hi]):.1f} h; rank correlation {rho:.2f}")
    # plain cross-correlation of the hourly changes, for reference
    cc = [np.corrcoef(x[:-k], y[k:])[0, 1] for k in range(1, H + 1)]
    print("cross-correlation peak lag (upstream leads):", 1 + int(np.argmax(cc)), "h, value", round(max(cc), 3))
    cr = [np.corrcoef(y[:-k], x[k:])[0, 1] for k in range(1, H + 1)]
    print("cross-correlation peak lag (downstream leads):", 1 + int(np.argmax(cr)), "h, value", round(max(cr), 3))
