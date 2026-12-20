# Reproduce the classic real-world comparison

Run from the original repository root with the existing `venv` and R 4.5.1. The code reads the frozen data, authoritative notebook cells 3, 5 and 7, the validated notebook observer and the BC test functions from the existing audit. It writes to a new directory. No other experiment is invoked.

```sh
replay=$(mktemp -d /private/tmp/mb-vlgc-classics.XXXXXX)
sh real_world_classics/reproduce.sh "$replay/results"
LC_ALL=C PYTHONDONTWRITEBYTECODE=1 venv/bin/python real_world_classics/verify.py \
  real_world_classics/results
```

The original provenance check transcribed the numeric `datalines` block from the [SAS Series J program](https://support.sas.com/documentation/onlinedoc/ets/ex_code/132/ariex03.html). To rerun this source comparison, pass `--gas-reference /absolute/path/to/datalines.txt` after the new output directory. The file contains the whitespace-separated numbers from the first `-0.109 53.8` through the last `-0.262 57.0`, excluding the semicolon. With the reference supplied, add `--replay "$replay/results"` to the verifier to compare the complete output inventory against the saved run. Without it, preparation still checks the archived furnace input hash and omits only the repeated SAS value comparison in the new provenance CSV.

## Files for inspection

| File | Contents |
| --- | --- |
| [config.json](config.json), [protocol.md](protocol.md), [pre_fit_sha256.txt](pre_fit_sha256.txt) | Frozen decisions, bands, horizons and data fingerprints |
| [results/proposed_real_world_table.md](results/proposed_real_world_table.md), [results/sensitivity.csv](results/sensitivity.csv) | Review table and all 40 signed paired method comparisons across the five representations |
| [results/band_comparison.csv](results/band_comparison.csv) | Per-band GG and VLGC with Holm, CCF, fallback and regression-offset counts |
| [results/gc_gg.csv](results/gc_gg.csv), [results/diag.csv](results/diag.csv), [results/coefficients.csv](results/coefficients.csv) | Per-band spectral integrals and flags, bootstrap thresholds, VAR checks and coefficients |
| [results/gg_curves/](results/gg_curves/) | Observed spectra and BC tests at all saved frequencies in both directions |
| [results/alignment/](results/alignment/) | Compressed arrays with filtered source/target values, lag selection, indexed predictors, coefficients and residuals |
| [results/cross_screening.csv](results/cross_screening.csv), [results/cross_fits.csv](results/cross_fits.csv) | Eligibility and signed 2 × 2 matrices with trim sensitivity |
| [execution.md](execution.md), [verification.log](verification.log), [checksums.sha256](checksums.sha256) | Run chronology, environment, preservation evidence, replay and artifact hashes |

The trajectory CSV fields distinguish selected lags from effective offsets. Source and target indices in the NPZ are zero based relative to the input of that fit. Cross-band trimmed traces begin at original index 18. Furnace sample offsets convert to seconds by multiplying by nine. The Old Faithful fits use event indices. `p_value` preserves the notebook’s native arithmetic, which can round small tails to zero or machine precision. The per-fit `p_survival` field records a stable F survival-function evaluation for inspection.
