"""Extract signed target-indexed lags without modifying the DTW path."""
import numpy as np


def latest_source_lags(path, n_source, n_target):
    """Reduce zero-based (source, target) pairs using target minus latest source.

    Rebase cropped or one-based paths to original observation coordinates first.
    Uncovered target indices are NaN. The rule is asymmetric: swapping axes
    changes the group being reduced and need not negate the original estimates.
    """
    lags = np.full(n_target, np.nan)
    pairs = np.asarray(path)
    if pairs.shape in ((0,), (0, 2)):
        return lags
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu":
        raise ValueError("Expected an integer array of (source, target) pairs")
    source, target = pairs.T
    if ((source < 0) | (source >= n_source)).any() or ((target < 0) | (target >= n_target)).any():
        raise ValueError("Path index outside the original record")
    latest = np.full(n_target, -1, dtype=np.int64)
    np.maximum.at(latest, target, source.astype(np.int64))
    covered = latest >= 0
    lags[covered] = np.flatnonzero(covered) - latest[covered]
    return lags


def check_closed_path(path, n, bound):
    """Check notebook DTW's equal-length, unrelaxed path and inclusive window."""
    assert path.ndim == 2 and path.shape[1] == 2
    assert (path[0] == 0).all() and (path[-1] == n - 1).all()
    steps = np.diff(path, axis=0)
    assert ((steps >= 0) & (steps <= 1)).all() and (steps.sum(axis=1) > 0).all()
    assert (np.abs(path[:, 0] - path[:, 1]) <= bound).all()


def witness_path(source):
    """Construct a path whose latest match at each target is the source map."""
    path = [(int(source[0]), 0)]
    for target, (previous, current) in enumerate(zip(source[:-1], source[1:]), start=1):
        if current == previous:
            path.append((int(current), target))
        else:
            path.extend((i, target) for i in range(int(previous) + 1, int(current) + 1))
    return np.asarray(path, dtype=int)
