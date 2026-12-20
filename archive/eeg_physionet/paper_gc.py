"""Published order-19 directional log-RSS ratio and shifted-window comparison."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from prepare import CFG, FS
from stats import fit_var


def main(out):
    rows = []
    with np.load(out / "staged/S001R01.npz") as data:
        for prep in CFG["comparison_preprocess"]:
            xy = data[prep][:, :2]
            xc = np.column_stack((xy[round(28.8*FS):round(43.2*FS), 0], xy[:round(14.4*FS), 1]))
            for label, record in (("full_61s", xy), ("published_offset_windows", xc)):
                d = (record - record.mean(axis=0)) / record.std(axis=0)
                for p in (CFG["paper_ar_order"],):
                    model = fit_var(d, p, diagnostics=True)
                    adf = [adfuller(v, maxlag=p, autolag=None)[1] for v in d.T]
                    for x, y, name, published in ((0, 1, "F1_to_FC1", .92 if label == "full_61s" else .008),
                                                 (1, 0, "FC1_to_F1", None)):
                        strength = model[x, y]["gc_strength"]
                        rows.append(dict(preprocess=prep, window=label, direction=name, n=len(d),
                                         rows=model["n_rows"], p=p, published_log_gc=published,
                                         gc_log_ratio=strength, gc_log10_ratio=strength / np.log(10),
                                         gc_F=model[x, y]["gc_F"], gc_p=model[x, y]["gc_p"],
                                         adf_p_F1=adf[0], adf_p_FC1=adf[1], max_root=model["max_root"],
                                         portmanteau_p=model["portmanteau_p"]))
    results = pd.DataFrame(rows)
    results.to_csv(out / "paper_gc.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
