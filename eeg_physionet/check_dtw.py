"""Compare the compact path to the exact notebook dependency before analysis."""
from pathlib import Path
import sys

from dtaidistance import dtw
import numpy as np

from variable import BandedDTW, NativeVL, build

out = Path(sys.argv[1])
library = build(out)
compact = BandedDTW(library)
rng = np.random.default_rng(190)
traces = [(rng.normal(size=250), rng.normal(size=250)),
          (rng.integers(-2, 3, 250).astype(float), rng.integers(-2, 3, 250).astype(float)),
          (np.zeros(250), np.zeros(250))]
with np.load(out / "staged/S001R01.npz") as staged:
    x, y = staged["recorded_reference"][500:2100, :2].T
    x, y = [np.ascontiguousarray((a-a.mean())/a.std()) for a in (x, y)]
    traces.extend([(x, y), (y, x), (np.roll(x, 271), y)])
tests = 0
for x, y in traces:
    for window in (1, 2, 5, 9, 20, 33):
        _, matrix = dtw.warping_paths(y, x, window=window, use_pruning=True)
        a = dtw.best_path(matrix)
        _, b = compact.warping_paths(y, x, window, True)
        assert a == b, (len(x), window, tests)
        tests += 1
print(f"{tests} exact path matches on continuous, quantized, tied and EEG cases.")
native, fast = NativeVL(), NativeVL(library)
comparisons = 0
for x, y in traces[3:]:
    for name, values in (("broadband", [x, y]), ("alpha", [native.filter(a, [8, 13]) for a in (x, y)])):
        for h in (8, 19, 32):
            a, ta = native.fit(*values, h, 3, True)
            b, tb = fast.fit(*values, h, 3, True)
            assert a == b, name
            for u, v in zip(ta, tb, strict=True):
                np.testing.assert_array_equal(u, v)
            comparisons += 1
print(f"{comparisons} exact complete-fit matches with the unmodified notebook DTW backend.")
