#!/bin/sh
set -eu
# Run from the repository root, passing a new output directory.
out=${1:?Pass a new output directory}
if test -e "$out"; then
  printf '%s\n' "Output already exists: $out" >&2
  exit 1
fi
shift
mkdir -p "$out/logs"
export LC_ALL=C TZ=Asia/Bangkok PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/private/tmp}/mb-vlgc-classics-mpl"
export XDG_CACHE_HOME="${TMPDIR:-/private/tmp}/mb-vlgc-classics-cache"
shasum -a 256 -c real_world_classics/pre_fit_sha256.txt
venv/bin/python real_world_classics/prepare.py "$out" "$@" > "$out/logs/preparation.log" 2>&1
Rscript --vanilla real_world_classics/broadband.R "$out" > "$out/logs/broadband.log" 2>&1
for stage in broadband bands cross; do
  venv/bin/python real_world_classics/variable.py "$out" "$stage" > "$out/logs/vl_$stage.log" 2>&1
done
venv/bin/python real_world_classics/summarize.py "$out"
