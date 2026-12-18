"""Verify both directional GG, BC and GC estimates independently in R."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from prepare import FS, HERE
from stats import bc_test, fit_var, spectral

out = Path(sys.argv[1])
grid = np.linspace(0, FS/2, 321)
with np.load(out / "staged/S001R01.npz") as stage:
    values = stage["recorded_reference"][160:-160, :2]
    d = (values-values.mean(axis=0))/values.std(axis=0)
with tempfile.TemporaryDirectory(prefix="eeg-reference-") as folder:
    root = Path(folder)
    pd.DataFrame(d, columns=["x","y"]).to_csv(root / "input.csv", index=False)
    pd.DataFrame({"cycles_per_sample":grid/FS}).to_csv(root / "frequency.csv", index=False)
    subprocess.run(["Rscript", "--vanilla", str(HERE / "parity.R"), folder], check=True)
    for p in (8,19,32):
        m = fit_var(d,p)
        g = spectral(m,grid)
        for ix, (name,x,y) in enumerate((("forward",0,1),("reverse",1,0))):
            s = pd.read_csv(root / f"R_spectrum_{p}_{name}.csv")
            b = pd.read_csv(root / f"R_BC_{p}_{name}.csv")
            np.testing.assert_allclose(g[ix],s.gg,atol=1e-8,rtol=1e-8)
            np.testing.assert_allclose(m[x,y]["gc_strength"],s.gc,atol=1e-9)
            np.testing.assert_allclose(bc_test(m,x,y),b.p_adjusted,rtol=1e-6,atol=1e-10)
    print("Six GC ratios, 1926 spectral strengths and 294 adjusted BC p-values agree with the R reference.")
