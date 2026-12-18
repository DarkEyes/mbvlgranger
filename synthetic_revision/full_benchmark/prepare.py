"""Freeze full-benchmark inputs and identify reusable predictions."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path("synthetic_revision")
OUT = ROOT / "full_benchmark"
CANON = Path("mb_vlgc_benchmark")
METHODS = ["MB-VLGC (original)", "MB-VLGC (inclusive DTW)", "PCMCI+ (notebook)",
           "PCMCI+ (default alpha)", "GC", "VLGC (original)", "VLGC (corrected)", "TE", "VLTE",
           "GG (analytical BC)", "GG (bootstrap)"]


def digest(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    canonical = pd.read_csv(CANON / "dataset_hashes.csv")
    old = pd.read_csv(CANON / "predictions.csv")
    old = old.replace({"method":{"MB-VLGC":"MB-VLGC (original)", "VLGC":"VLGC (original)"}})
    pilot = pd.read_csv(ROOT / "pilot_results.csv")
    inventory = pd.DataFrame(json.loads((ROOT/"full_data/dataset_metadata.json").read_text()))
    inventory = inventory.rename(columns={"type":"regime","true_causality":"actual","length":"n"})
    inventory = inventory[["filename","regime","actual","n","md5"]].sort_values("filename").reset_index(drop=True)
    inventory["path"] = inventory.filename.map(lambda f: str(ROOT/"full_data"/f))
    inventory["cohort"] = "revised"
    assert inventory.regime.value_counts().to_dict() == {
        "basic":30,"broadband":30,"multifreq":30,"multifreq_variable":30,"variable":30,"random":150}
    assert inventory.actual.sum() == 150
    assert all(digest(r.path)==r.md5 for r in inventory.itertuples())
    assert all(digest(Path("vlgranger_test_data")/r.filename)==r.md5 for r in canonical.itertuples())
    same = inventory.merge(canonical, on=["filename","md5","regime","actual","n"])
    assert len(same) == 90
    for r in inventory[inventory.regime.eq("random")].itertuples():
        assert digest(ROOT/"noise_data"/r.filename)==r.md5
    recovered = old[old.filename.isin(same.filename)].assign(cohort="revised", reused_from="canonical prediction, identical MD5")
    for filename, p in pilot.groupby("filename"):
        target = inventory[inventory.filename.eq(filename)].iloc[0]
        pilot_path = ROOT/"pilot_data"/filename
        assert set(p.md5) == {digest(pilot_path)}
        assert all(p.true_causality.eq(target.actual)) and all(p.length.eq(target.n))
        if target.md5 != p.md5.iloc[0]:
            a, b = (loadmat(p0, simplify_cells=True) for p0 in (pilot_path, target.path))
            for k in ("x","y","fs","source_indices","delay_trajectories"):
                np.testing.assert_array_equal(a[k], b[k])
    prior_pilot = pilot.assign(cohort="revised", reused_from="pilot, identical x/y/fs")
    canonical_variable = canonical[canonical.regime.eq("variable")].assign(
        cohort="canonical_variable", path=lambda df: df.filename.map(lambda f: str(Path("vlgranger_test_data")/f)))
    reused_old = old[old.filename.isin(canonical_variable.filename)].assign(
        cohort="canonical_variable", reused_from="canonical prediction, identical MD5")
    rows = pd.concat([inventory, canonical_variable], ignore_index=True)
    old_index = {name: i for i, name in enumerate(canonical.filename, 1)}
    rows["rng_index"] = [old_index.get(f, 241+i) for i, f in enumerate(rows.filename)]
    reused = pd.concat([recovered, prior_pilot, reused_old], ignore_index=True)
    keys = ["cohort","filename","method"]
    reused = reused[keys + ["predicted","error","reused_from"]]
    assert not reused.duplicated(keys).any()
    jobs = rows.merge(pd.DataFrame({"method":METHODS}), how="cross")
    jobs = jobs.merge(reused[keys].assign(ready=True), on=keys, how="left")
    jobs = jobs[jobs.ready.isna()].drop(columns="ready")
    rows.to_csv(OUT/"inputs.csv",index=False)
    reused.to_csv(OUT/"reused_predictions.csv",index=False)
    jobs.to_csv(OUT/"jobs.csv",index=False)
    print("Verified 300 revised files, 240 original files and 90 exact unchanged cases.")
    print("Reuse rows:", len(reused))
    print(jobs.groupby("method").size().to_string())


if __name__ == "__main__":
    main()
