"""Independently verify the June 4 run whose quartiles match one November column."""
import numpy as np
import pandas as pd
from scipy.io import loadmat

from common import OUT, SRC, invoke, load, recorder, source_cells

FREQS = (10, 40, 80)
BANDS = {"low": (8, 12), "medium": (38, 42), "high": (74, 83)}
EXPECTED = {10: [13., 13., 14.], 40: [4., 7., 7.], 80: [3., 3., 3.]}


def main():
    ns = load(source_cells(SRC/"june04_definitions.json"), (3, 5, 7))
    fits = recorder(ns)
    saved = pd.read_csv(SRC/"june04_saved.csv").set_index(["filename", "frequency_hz"])
    prior_current = pd.read_csv(SRC/"june04_prior_current.csv").set_index(["filename", "frequency_hz"])
    rows = []
    for name in sorted(saved.index.get_level_values(0).unique()):
        d = loadmat(SRC/"data"/name, simplify_cells=True)
        result, _ = invoke(ns, fits, d["x"], d["y"], d["fs"], bands=BANDS, max_lag=20,
                           alpha=.05, gamma=.5, adaptive_lag=False, noise_aware=False, allow_neg_lag=False)
        for f, band in zip(FREQS, result["band_results"].itertuples(), strict=True):
            old = saved.loc[name, f]
            latest = prior_current.loc[name, f]
            assert band.detected_lag == old.lag_integer == latest.legacy_integer_current
            assert band.significant_individual == old.significant == latest.significant_old
            rows.append(dict(filename=name, frequency_hz=f, legacy_integer=band.detected_lag,
                             significance_june04=band.significant_individual,
                             significance_current=latest.significant_current))
    data = pd.DataFrame(rows)
    values = []
    for f, g in data.groupby("frequency_hz"):
        for mode in ("june04", "current"):
            significant = g.loc[g[f"significance_{mode}"], "legacy_integer"]
            positive = significant[significant.gt(0)]
            q = significant.quantile([.25, .50, .75]).to_numpy()
            if mode == "june04":
                np.testing.assert_array_equal(q, EXPECTED[f])
            values.append(dict(frequency_hz=f, mode=mode, n_significant=len(significant),
                               n_significant_positive=len(positive), q1=q[0], median=q[1], q3=q[2],
                               matches_printed_unrestricted=np.array_equal(q, EXPECTED[f])))
    data.to_csv(OUT/"june04_fingerprint_per_band.csv", index=False)
    pd.DataFrame(values).to_csv(OUT/"june04_fingerprint_verified.csv", index=False)


if __name__ == "__main__":
    main()
