#!/bin/sh
set -eu
out=${1:?Pass a new output directory}
if test -e "$out"; then
    printf '%s\n' "Output already exists: $out" >&2
    exit 1
fi
mkdir -p "$out/logs"
export LC_ALL=C TZ=Asia/Bangkok PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/private/tmp}/mb-vlgc-eeg-mpl"
export XDG_CACHE_HOME="${TMPDIR:-/private/tmp}/mb-vlgc-eeg-font"
shasum -a 256 -c eeg_physionet/pre_fit_sha256.txt
venv/bin/python eeg_physionet/prepare.py "$out" > "$out/logs/preparation.log" 2>&1
venv/bin/python eeg_physionet/paper_gc.py "$out" > "$out/logs/paper_gc.log" 2>&1
venv/bin/python eeg_physionet/check_dtw.py "$out" > "$out/logs/dtw_verification.log" 2>&1
venv/bin/python eeg_physionet/verify_var.py "$out" > "$out/logs/var_verification.log" 2>&1
for stage in observed surrogates; do
    venv/bin/python eeg_physionet/run.py "$out" "$stage" "${EEG_WORKERS:-5}" > "$out/logs/$stage.log" 2>&1
done
for stage in summarize figures verify; do
    venv/bin/python "eeg_physionet/$stage.py" "$out" > "$out/logs/$stage.log" 2>&1
done
