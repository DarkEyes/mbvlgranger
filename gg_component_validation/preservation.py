"""Fingerprint accepted evidence and both local worktrees."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHECKOUT = ROOT.parent / "GitHub/mbvlgranger"
SCOPE = ("bandpass-granger.ipynb", "manuscript", "research/frozen",
         "a3_multiband_sensitivity", "synthetic_final", "synthetic_revision",
         "mb_vlgc_benchmark", "mb_vlgc_fixed_lag", "mb_vlgc_search_sensitivity",
         "sustained_multifreq_extension", "lag_recovery_controlled",
         "lag_recovery_final", "fixed_multifrequency_order_diagnostics",
         "granger_geweke_audit", "granger_geweke_bc_audit", "real_world_camels")
SKIP = {".git", "__pycache__"}
FOLDER = HERE / "provenance"


def digest(path):
    if path.is_symlink():
        return "symlink:" + os.readlink(path)
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


def files(root, entries):
    manifest = {}
    for entry in entries:
        path = root / entry
        for candidate in (path.rglob("*") if path.is_dir() and not path.is_symlink() else (path,)):
            relative = candidate.relative_to(root)
            if SKIP.intersection(relative.parts):
                continue
            if candidate.is_symlink() or candidate.is_file():
                manifest[str(relative)] = digest(candidate)
    return manifest


def status(root):
    result = subprocess.check_output(
        ["git", "--no-optional-locks", "status", "--porcelain=v1", "-z", "--untracked-files=normal"],
        cwd=root,
    ).decode().split("\0")
    return [row for row in result if row and not row.endswith(" " + HERE.name + "/")]


def head(root):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["before", "after"])
    args = parser.parse_args()
    state = dict(accepted=files(ROOT, SCOPE), github=files(CHECKOUT, CHECKOUT.iterdir()),
                 status_workspace=status(ROOT), status_github=status(CHECKOUT),
                 head_workspace=head(ROOT), head_github=head(CHECKOUT))
    (FOLDER / f"{args.stage}.json").write_text(json.dumps(state, sort_keys=True, indent=2) + "\n")
    print(f"{args.stage}: accepted files {len(state['accepted'])}, checkout files {len(state['github'])}")
    if args.stage == "after":
        before = json.loads((FOLDER / "before.json").read_text())
        assert state == before, "Existing worktree evidence or status changed"
        print("Before and after SHA-256 fingerprints, paths, Git statuses and HEADs match.")


if __name__ == "__main__":
    main()
