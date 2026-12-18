"""Verify the frozen adapter with existing synthetic data and a controlled shift."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat

from runner import CONFIG, HERE, correlation_reference, fit, load_notebook, standardize

sys.path.insert(0, str(HERE.parent / "review"))
from prepare_camels import representations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--gg-input", type=Path)
    args = parser.parse_args()
    ns = load_notebook(args.root / "bandpass-granger.ipynb")
    log = {"existing_fixtures": []}
    names = ["variable_lag_001", "multifreq_variable_001", "random_noise_001"]
    for name in names:
        data = loadmat(args.root / f"synthetic_revision/pilot_data/{name}.mat")
        x, y = standardize(np.column_stack([data[key].ravel() for key in ("x", "y")])).T
        for direction, xs, ys in (("forward", x, y), ("reverse", y, x)):
            for h in (5, 45):
                row, trace = fit(ns, ys, xs, h)
                assert row["fit_status"] == "ok", row
                assert trace["effective_x_offsets"].shape == (len(x) - 3, 3)
                assert len(trace["hybrid"]) == len(x)
                assert row["native_enhanced"] == bool(row["XgCsY"] or row["XgCsY_ftest"])
                ref, curve = correlation_reference(ys, xs, h)
                assert ref["ccf_target_days"] == len(x) - 90 and len(curve) == 2 * h + 1
                log["existing_fixtures"].append(dict(fixture=name, direction=direction,
                    horizon=h, anchor=row["anchor_days"], dtw_window=row["dtw_library_window"],
                    fit_status=row["fit_status"], elapsed_s=row["elapsed_s"]))
    x = standardize(loadmat(args.root / "synthetic_revision/pilot_data/random_noise_001.mat")["x"].ravel())
    y = np.roll(x, 5)
    forward, trace = fit(ns, y, x, 5)
    reverse, trace_reverse = fit(ns, x, y, 5)
    assert forward["fit_status"] == reverse["fit_status"] == "ok", (forward, reverse)
    assert forward["anchor_days"] == 5 and forward["dtw_library_window"] == 6
    assert forward["characteristic_days"] == 5 and np.all(trace["hybrid"][45:-45] == 5)
    assert reverse["anchor_days"] == -5 and reverse["dtw_library_window"] is None
    assert reverse["characteristic_days"] == -5 and np.all(trace_reverse["hybrid"] == -5)
    np.testing.assert_array_equal(trace_reverse["effective_x_offsets"][0], [0, 1, 2])
    log["controlled_shift"] = "±5 days recovered; +5 endpoint included exactly once; negative fallback offsets verified"
    dates = pd.date_range(CONFIG["data"]["first_day"], CONFIG["data"]["last_day"])
    raw = np.random.default_rng(663).normal(size=(len(dates), 2))
    arrays = representations(raw, dates, CONFIG)
    assert all(value.shape == (6575, 2) and np.isfinite(value).all() for value in arrays.values())
    log["filter"] = {}
    for band in ("high", "low"):
        edges = CONFIG["representations"][band]["cycles_per_day"]
        sos = signal.butter(4, edges, btype="bandpass", output="sos", fs=1)
        _, response = signal.sosfreqz(sos, worN=edges, fs=1)
        gains = 40 * np.log10(np.abs(response))
        np.testing.assert_allclose(gains, -6.020599913, atol=1e-8, rtol=0)
        impulse = np.zeros(7305)
        center = len(impulse) // 2
        impulse[center] = 1
        filtered = signal.sosfiltfilt(sos, impulse, padtype="odd")
        far = np.abs(np.arange(len(impulse)) - center) > 365
        tail_fraction = np.sum(filtered[far] ** 2) / np.sum(filtered ** 2)
        assert tail_fraction < 1e-4
        log["filter"][band] = dict(cycles_per_day=edges, two_pass_edge_db=gains.tolist(),
                                  impulse_energy_fraction_outside_365_days=tail_fraction)
    for band, horizon in (("high", 5), ("low", 45)):
        x, y = standardize(arrays[band][365:-365]).T
        row, trace = fit(ns, y, x, horizon)
        assert row["fit_status"] == "ok" and row["n_obs"] == 5842 and row["timing_days"] == 5755, row
        log.setdefault("full_length_synthetic", []).append(dict(band=band, elapsed_s=row["elapsed_s"]))
    if args.gg_input:
        args.gg_input.mkdir(parents=True, exist_ok=True)
        data = loadmat(args.root / "synthetic_revision/pilot_data/variable_lag_001.mat")
        d = standardize(np.column_stack([data[key].ravel()[:300] for key in ("x", "y")]))
        pd.DataFrame(d, columns=["x", "y"]).to_csv(args.gg_input / "fixture.csv", index=False)
    log["CAMELS_fits"] = 0
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
