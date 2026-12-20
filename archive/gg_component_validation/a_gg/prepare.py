"""Select and fingerprint the frozen pairs for the GG spectral comparison."""
from hashlib import md5, sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json

import numpy as np
import pandas as pd
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CAMELS = ROOT / "real_world_camels/final_execution"
SYNTH = ROOT / "synthetic_final"
REGIMES = {"multifreq": 30, "multifreq_variable": 30, "random": 150}
CAMELS_ZIP = ROOT / "research/frozen/CAMELS_final_results_review.zip"


def prepare():
    rows = []
    manifest = pd.read_csv(SYNTH / "dataset_hashes.csv")
    manifest = manifest[manifest.regime.isin(REGIMES)]
    assert manifest.groupby("regime").size().to_dict() == REGIMES
    a3 = pd.read_csv(ROOT / "a3_multiband_sensitivity/input_hashes.csv").set_index("filename")
    with ZipFile(ROOT / "synthetic_final.zip") as archive:
        for case in manifest.itertuples(index=False):
            path = ROOT / case.path
            blob = path.read_bytes()
            assert archive.read(case.path) == blob
            assert md5(blob).hexdigest() == case.md5 and sha256(blob).hexdigest() == a3.loc[case.filename, "sha256"]
            mat = loadmat(path)
            assert float(mat["fs"].item()) == 250 and mat["x"].size == mat["y"].size == case.n
            assert case.max_lag == 25
            rows.append(dict(dataset="synthetic", case_id=case.filename, regime=case.regime,
                             path=case.path, n=case.n, fs=250, max_lag=case.max_lag,
                             sha256=sha256(blob).hexdigest()))
    config = json.loads((CAMELS / "config.json").read_text())
    with ZipFile(CAMELS_ZIP) as archive:
        assert archive.read("config.json") == (CAMELS / "config.json").read_bytes()
        for gauge, digest in sorted(config["staged_sha256"].items()):
            raw = archive.read(f"inputs/{gauge}.npz")
            assert sha256(raw).hexdigest() == digest
            path = CAMELS / f"results/gg_inputs/{gauge}.csv"
            assert path.read_bytes() == archive.read(f"results/gg_inputs/{gauge}.csv")
            csv = pd.read_csv(path, float_precision="round_trip").to_numpy()
            with np.load(BytesIO(raw), allow_pickle=False) as staged:
                inner = config["support"]["inner_trim_days_each_side"]
                x = staged["broadband"][inner:-inner]
                np.testing.assert_array_equal(csv, (x - x.mean(axis=0)) / x.std(axis=0))
            assert len(csv) == config["support"]["fit_days"]
            rows.append(dict(dataset="camels", case_id=gauge, regime="camels", path=str(path.relative_to(ROOT)),
                             n=len(csv), fs=1, max_lag=config["gg"]["max_lag"], sha256=sha256(path.read_bytes()).hexdigest(),
                             staged_sha256=digest))
    assert len(rows) == 240
    pd.DataFrame(rows).to_csv(HERE / "inputs.csv", index=False)


if __name__ == "__main__":
    prepare()
