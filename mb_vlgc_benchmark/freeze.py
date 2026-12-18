"""Verify the audit's canonical data and freeze the filename/label/hash inventory."""
import hashlib
from pathlib import Path

import pandas as pd

OUT = Path("mb_vlgc_benchmark")
AUDIT = Path("granger_geweke_audit")
DATA = Path("vlgranger_test_data")
COUNTS = {"basic": 30, "variable": 30, "broadband": 30, "multifreq": 30, "random": 120}


def freeze():
    prior = pd.read_csv(AUDIT / "original_predictions.csv")
    manifest = pd.read_csv(AUDIT / "input_md5.csv").set_index("path")["md5"]
    files = sorted(DATA.glob("*.mat"))
    metadata = DATA / "dataset_metadata.json"
    assert len(files) == len(prior) == 240
    assert [p.name for p in files] == prior.filename.tolist()
    assert prior.regime.value_counts().to_dict() == COUNTS
    assert (prior.actual == prior.regime.ne("random")).all()
    paths = files + [metadata]
    actual = {str(p): hashlib.md5(p.read_bytes()).hexdigest() for p in paths}
    assert all(manifest[path] == digest for path, digest in actual.items())
    inventory = prior[["filename", "regime", "n", "actual"]].copy()
    inventory["md5"] = [actual[str(path)] for path in files]
    return inventory, actual[str(metadata)]


if __name__ == "__main__":
    inventory, metadata_hash = freeze()
    inventory.to_csv(OUT / "dataset_hashes.csv", index=False)
    print(f"Verified {len(inventory)} unchanged MAT files and metadata MD5 {metadata_hash}.")
