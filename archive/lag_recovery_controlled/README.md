# MB-VLGC lag recovery with representable transitions

[Findings](findings.md) contains the audit, comparisons, and manuscript assessment. This investigation uses the frozen notebook as a dependency and writes its outputs to this directory.

## Reproduce

Run from the repository root with the existing Python environment, R, and the R packages `R.matlab`, `VLTimeCausality` 0.1.5 and `dtw` 1.23.1. The same 30 multifrequency cases appear in each of the three schedules. The 30 scaled unfiltered cases are a separate robustness cohort.

```sh
mkdir -p /tmp/nstda-lag-cache /tmp/nstda-lag-mpl
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=/tmp/nstda-lag-cache
export MPLCONFIGDIR=/tmp/nstda-lag-mpl OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 LC_ALL=en_US.UTF-8
venv/bin/python -m unittest discover -s lag_recovery_controlled -v
venv/bin/python lag_recovery_controlled/run.py --pilot
Rscript --vanilla lag_recovery_controlled/native_paths.R lag_recovery_controlled/pilot
venv/bin/python lag_recovery_controlled/native_summary.py lag_recovery_controlled/pilot
venv/bin/python lag_recovery_controlled/run.py
Rscript --vanilla lag_recovery_controlled/native_paths.R lag_recovery_controlled/results
venv/bin/python lag_recovery_controlled/native_summary.py lag_recovery_controlled/results
```

`config.json` records the original and bootstrap seeds, horizons, and plateau length. `results/inputs.csv` lists per-case seeds, input hashes, and sample counts. Cases 001–003 in each cohort were the pilot. The full run includes 001–030 in each cohort. Commands and checks are recorded in `tests.log`, `pilot.log`, `full.log`, `native_pilot.log`, `native_full.log`, and `results/verification.json`.

## Read the outputs

| File | Contents |
| --- | --- |
| [metrics.csv](results/metrics.csv) | Mean of per-realization MAEs, bootstrap intervals, counts and coverage. Includes within-schedule method pairs, within-method window and gate pairs, within-method schedule pairs, and each series on its own support. |
| [dataset_metrics.csv](results/dataset_metrics.csv) | Per-realization MAEs and score denominators for every row in the aggregate file. |
| [diagnostics.csv](results/diagnostics.csv) | Alignment CCF, realized and nominal caps, truth outside caps, source jumps, and effective design lags. Regression counts are whole-design counts repeated across scopes. |
| [filter_diagnostics.csv](results/filter_diagnostics.csv) | Per-realization noiseless filter and warp discrepancy, and leakage from other carriers, relative to own filtered-component energy in each interval. |
| [period_diagnostics.csv](results/period_diagnostics.csv) | Counts near signed full-cycle offsets and half-cycle offsets. Whole-cycle matches exclude the central peak. |
| [native_metrics.csv](results/native_metrics.csv) | Latest-source and positional reductions compared on the same installed native R paths. `native_dataset_metrics.csv` carries the underlying rows. |
| [native_paths.csv.gz](results/native_paths.csv.gz) | Complete frozen native R paths in one-based coordinates. Negative anchors produce an explicit empty-path row. |
| [trajectories](results/trajectories) | Per-case NPZ archives with complete signals, generator source maps, masks, estimated lags and paths. |
| [plots](results/plots) | SVG and 300-dpi PNG full-record and transition-detail panels for each carrier. The lower median record by length, then filename, is used in all panels. |

In NPZ archives, `source`, `truth`, `eligible`, `held`, and `transition` have one row per carrier, or one row for the unfiltered cohort. All paths are stored as zero-based **(source, target)** pairs in traversal order. Series keys take the form `band_40hz__anchor` or `bb__nominal_all` for the broadband input. `anchor_path` is the captured notebook path. `nominal_all_path` is also the path for `nominal_gated` wherever the gate passes. The unfiltered cohort also has `envelope_all_path`. `*__truth_witness_path` certifies exact geometric representability under the nominal bound. `selected` and `effective` are the notebook hybrid and the lag of the first X regressor on fitted rows. NaNs mark unavailable path estimates or unfitted effective rows. Signed hybrid candidates can point outside observed X, and the metrics count those exclusions. Native R NPZ archives preserve the pathology in the original positional trace along with the full path and the latest-source trace.

## Files added

- `extraction.py` implements the reusable latest-source reduction, the closed-path validator and the constructive witness.
- `test_extraction.py` checks signed lags, repetition on both axes, input preservation, one-based offsets, missing targets, indexing validity and the actual backend step pattern.
- `run.py` reconstructs the frozen data, generates paired conditions, captures the alignment, checks the original regression design, and saves signals and paths.
- `summarize.py` performs common-support scoring, realization-level inference, period diagnostics and plotting.
- `native_paths.R` and `native_summary.py` audit the installed native R comparator on frozen cases.
- `config.json`, this README, the report, logs, and the pilot and full-run directories record the experiment. The existing benchmark and previous lag recovery directories were left as found.
