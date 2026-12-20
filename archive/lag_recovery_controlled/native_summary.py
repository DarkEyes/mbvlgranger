"""Compare native R's positional reduction with latest-source on the same paths."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from extraction import check_closed_path, latest_source_lags
from summarize import aggregate, measures

HERE = Path(__file__).resolve().parent


def run(out):
    cfg = json.loads((HERE / "config.json").read_text())
    rows = []
    for case, group in pd.read_csv(out / "native_paths.csv.gz").groupby("case"):
        with np.load(out / "trajectories" / f"{case}__frozen.npz") as data:
            t = data["t"]
            bands = [f"band_{f}hz" for f in data["frequencies_hz"]] or ["unfiltered"]
            native_path = group[["source_one_based", "target_one_based"]].dropna().to_numpy(dtype=int) - 1
            if len(native_path):
                check_closed_path(native_path, len(t), group.peak.iloc[0])
                original = t - native_path[:len(t), 0]
            else:
                assert group.peak.iloc[0] < 0
                original = np.full(len(t), np.nan)
            latest = latest_source_lags(native_path, len(t), len(t))
            np.savez_compressed(out / "trajectories" / f"{case}__native_R.npz",
                                path=native_path, latest=latest, positional=original)
            for band, truth, eligible, held, transition in zip(
                    bands, data["truth"], data["eligible"], data["held"], data["transition"]):
                for scope, mask in dict(full=eligible, hold=eligible & held, transition=eligible & transition).items():
                    rows.append(dict(case=case, condition="frozen", comparison="native_reduction",
                                     band=band, scope=scope, series_a="latest", series_b="positional",
                                     **measures(truth, mask, latest, original)))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "native_dataset_metrics.csv", index=False)
    aggregate(frame, cfg["bootstrap_draws"], cfg["bootstrap_seed"]).to_csv(
        out / "native_metrics.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
