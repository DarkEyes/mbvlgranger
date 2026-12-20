"""Build and check the compact review ZIP from the completed result tree."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
REVIEW = HERE / "MB-VLGC-GG-component-review.zip"
A = HERE / "a_gg"
B = HERE / "b_synthetic"
C = HERE / "c_camels"
SELECT_B = ("same_low_low_01", "cross_low_high_01", "cross_high_low_01")
SELECT_CAMELS = ("02065500", "09510200", "11476600")
SUFFIXES = {".py", ".R", ".csv", ".gz", ".json", ".log", ".txt", ".md", ".png"}


def package():
    paths = [path for folder in (HERE, A, B, C, HERE / "provenance", HERE / "figures",
                                 C / "frozen_predictions")
             for path in folder.iterdir() if path.is_file() and path.suffix in SUFFIXES]
    paths += [A / "curves" / f"{name}.csv.gz" for name in (*SELECT_CAMELS, "multifreq_001.mat",
                                                         "multifreq_variable_001.mat", "random_noise_001.mat")]
    paths += [B / folder / f"{name}.npz" for folder in ("inputs", "trajectories") for name in SELECT_B]
    paths += [C / "trajectories" / f"{name}.npz" for name in SELECT_CAMELS]
    paths.sort()
    temporary = REVIEW.with_suffix(".tmp")
    lines = []
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=7) as zipfile:
        for path in paths:
            name = str(path.relative_to(HERE))
            contents = path.read_bytes()
            zipfile.writestr(name, contents)
            lines.append(f"{sha256(contents).hexdigest()}  {name}")
        zipfile.writestr("SHA256SUMS", "\n".join(lines) + "\n")
    with ZipFile(temporary) as zipfile:
        assert zipfile.testzip() is None and len(zipfile.namelist()) == len(paths) + 1
        for line in lines:
            digest, name = line.split("  ", 1)
            assert sha256(zipfile.read(name)).hexdigest() == digest
    temporary.replace(REVIEW)
    print(f"{REVIEW}\n{len(paths)} evidence files and checksum manifest, {REVIEW.stat().st_size:,} bytes")


if __name__ == "__main__":
    package()
