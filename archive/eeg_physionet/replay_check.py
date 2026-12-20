"""Replay the two frozen representative jobs and compare all their output bytes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import sys
import tempfile

from prepare import sha
from run import execute, init
from variable import build


def replay(job):
    index, subject, run, pair, saved = job
    with tempfile.TemporaryDirectory(prefix="eeg-fit-replay-") as folder:
        out = Path(folder)
        (out / "staged").mkdir()
        file = subject + run + ".npz"
        shutil.copyfile(saved / "staged" / file, out / "staged" / file)
        init(build(out))
        counts = []
        for stage in ("observed", "surrogates"):
            shard = out / "shards" / stage
            shard.mkdir(parents=True)
            label, *_ = execute((index, subject, run, pair, out, stage))
            originals = sorted((saved / "shards" / stage).glob(f"{label}_*"))
            files = sorted(shard.glob(f"{label}_*"))
            assert [p.name for p in files] == [p.name for p in originals]
            for a,b in zip(files,originals,strict=True):
                assert sha(a) == sha(b), a.name
            counts.append(len(files))
        return label, counts


if __name__ == "__main__":
    saved = Path(sys.argv[1])
    checks = [(0, "S001", "R01", "published", saved), (39, "S010", "R02", "legacy", saved)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for label, counts in pool.map(replay, checks):
            print(label, f"{counts[0]} observed and {counts[1]} surrogate files byte-identical.", flush=True)
