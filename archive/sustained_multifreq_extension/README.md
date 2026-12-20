# Reproducing the sustained multi-frequency extension

Start with [report.md](report.md) and [protocol.md](protocol.md). This directory is an isolated extension of the 300-case frozen benchmark.

- `data/` contains the 30 scored synthetic MAT files, latent carriers, realized noises, ground-truth source correspondences and validity masks. `sources/` contains the byte-for-byte inputs from the frozen workspace, the prior and authoritative notebook snapshots, and the original scripts used to identify each estimator and generator. `inputs.csv` links each scored case to both a SHA-256 and the MAT's original MD5 where applicable.
- Ground-truth and estimated lag arrays use zero-based target coordinates. A negative ground-truth source coordinate marks a prefix where that carrier has zero contribution. `mb_paths/` stores raw signed DTW, hybrid follow-path lags and effective first-regressor lags, named by order rule and band index (0, 1, 2 correspond to 10, 40, 80 Hz). Missing DTW values represent a skipped fit or unavailable path. `r_paths/` stores original VLGC and VLTE package paths. The R code retains the package's native alignment index interpretation.
- `predictions.csv` contains the matched experiment, `frozen_reference_predictions.csv` contains the historical comparison, and `metrics.csv` and `paired_comparisons.csv` are the result tables. For R, the score is BIC improvement (GC and VLGC), TE ratio (TE and VLTE), or minimum adjusted p-value (GG-BC). The full analytical frequency tests are in `bc_frequencies/`.
- `source_hashes.sha256` verifies the frozen material staged before fitting, and `pre_evaluation.sha256` verifies the experiment inputs, settings and runner code. `execution_attempts/` records a Python worker dispatch failure before any Python fit completed. The repair changed the multiprocessing argument to a picklable object and left the generator and estimator settings intact.

Use the package versions in `environment_python.txt` and `r_execution.log`. From this directory, set `PYTHON` to the interpreter for that environment.

```sh
export LC_ALL=C LC_CTYPE=C OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/mb_sustained_mpl
"$PYTHON" verify.py
"$PYTHON" evaluate.py
Rscript --vanilla evaluate.R
"$PYTHON" summarize.py
"$PYTHON" plot.py
"$PYTHON" report.py
"$PYTHON" verify.py
```

Use a fresh extract to run R from scratch. The R worker checkpoint folder appears during execution and allows per-file resumption. For a regeneration check, run `generate.py` from the original workspace layout. To reproduce in a fresh directory using the archive alone, place the extracted experiment in a directory whose parent contains a mirror of its `sources/` tree. Run `generate.py` in that copy. The script validates the frozen MAT MD5s and reconstructs both original Y series exactly before generating the new inputs. Python fitting and reporting require only the extracted experiment directory, and `verify.py` checks the archived sources even when the original workspace is absent.
