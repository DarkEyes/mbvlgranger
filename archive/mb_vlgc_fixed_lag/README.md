# MB-VLGC fixed-delay evaluation

Start with [Findings](findings.md) and the [proposed ICDM §5.3 Table 4](manuscript_table4.md). The [configuration and implementation audit](implementation_audit.md) documents the verified inputs, realized settings, alignment branches and historical provenance.

## Reproduction

From this directory, with Python 3.12 and the packages in `requirements.txt` installed, run these commands. The bundle contains the original 30 frozen MAT files, the specified notebook definitions, the frozen reference exports and the historical reporting evidence. `prepare.py` records how the inputs were checked and packaged from the original repository and is unnecessary for standalone reproduction.

```sh
python run.py --output reproduced
python summarize.py --output reproduced
```

`run.py` checks every bundled source SHA-256, checks the frozen reference before running the factorial, and runs the non-frozen configurations against the supplied files. The frozen reference is recomputed on five probe records and uses the verified archived fits for the full 30. `summarize.py` can also run against the included `results` directory to reproduce the summaries and figures from archived trajectories. The notebook definitions contain the original cell sources, with executable top-level statements excluded during loading. The NPZ bundles use NumPy arrays and can be read with `allow_pickle=False`.

## Metric definitions

- Each trajectory lives on zero-based target indices. An estimated source index is `t − estimated lag`. An estimate is valid where it exists and that source index is observed. The native evaluation also requires the true source to be observed, which begins at target index 15, 8 or 4. Native coverage is the number of valid targets divided by that band's number of eligible targets.
- Paired comparisons use the fixed interior interval `25 ≤ t < N−25` for every band and configuration of each realization. Under the observed bounds, both the true and estimated source indices exist throughout that interval for every available trace. This gives the same target interval for every compared estimate, including strict across-band ordering. The interval is kept even on records where the native support is wider. Raw-path comparisons are paired on realizations where the path exists. A bypass has no score and zero native raw coverage.
- Representative lag is the median within one realization. Representative MAE averages its absolute error over independent realizations. Pointwise MAE first averages the absolute errors within each trajectory, then weights each realization equally. Within-trajectory SD uses population scaling and IQR is Q3 minus Q1. The signed bias relative to truth is supplied for both the mean and median. Error ratios use the fixed truth and the carrier period of 250 divided by frequency.
- Band significance uses p ≤ .05 or BIC improvement ratio ≥ .5. Significant-only summaries use each configuration's own band decisions. Full-order conditioning requires significance in all three bands. Conditional summaries describe the selected subsets. Configuration effects are paired across all 30 independent records.
- Ties in ordering count as failures. Hit and ordering rates have both a whole-subset denominator, counting missing paths as no success, and an available-path denominator. Continuous metrics and paired differences use 10,000 percentile bootstrap draws at the realization level with seed 20261214. Proportions use Wilson 95% intervals. The intervals are pointwise and exploratory. The analysis sets CI bounds to missing for continuous metrics with one or zero scored realizations.
- Factorial main effects average the four matched high-minus-low contrasts. Interactions are differences of the lower-order contrasts, averaged over unlisted factors. The separately labeled contributions to the historical-settings-to-frozen gap average the incremental change over all six orders of switching the three factors, so they sum to the endpoint difference per realization. Larger positive values indicate greater error.

## Files

| Contents | Files |
|---|---|
| Configuration table and metrics for all three trajectories | `results/eight_configurations.csv`, `results/summary.csv`, `results/per_realization.csv` |
| Realized settings, CCF checks and branch diagnostics | `results/diagnostics.csv`, `results/ccf_sign_checks.csv`, `results/anchor_diagnostics.csv`, `results/branch_contrasts.csv`, `results/branch_pairs.csv` |
| Paired intervals and order results | `results/factorial_contrasts.csv`, `results/paired_vs_frozen.csv`, `results/paired_methods.csv`, `results/ordering.csv`, `results/ordering_per_realization.csv`, `results/ordering_paired_vs_frozen.csv` |
| Historical reporting sensitivity | `results/reporting_audit.csv`, `results/june04_parity.csv`, `source/june0*_saved.csv`, `source/lag_detection_*` |
| Lag trajectories, valid targets and CCF curves | `results/trajectories/*.npz` |
| Ground-truth comparisons | `results/plots/hybrid_estimates.*`, `results/plots/lag_trajectories.*` |
| Source and regression evidence | `source/inputs.csv`, `source/provenance.json`, `source/sha256.json`, `source/frozen_regressions.csv`, `results/reference_check.json` |

Each trajectory bundle is keyed by configuration, carrier and quantity, separated by double underscores. It includes `target_index`, `truth`, each lag trajectory, per-method source-validity masks, common and truth-eligible target masks, and the CCF grid and scores. Path coordinates are `(target, source)` for additional live configurations. The exact frozen exports supply frozen raw trajectories. Live bypasses have empty coordinate arrays. The diagnostic column `dtw_call_window` is the DTAIDistance API parameter for signed DTW and the radius for forward DTW. The `dtw_min` and `dtw_max` columns always describe the realized allowable offsets.

The previous variable-delay analysis is retained as separate evidence. Its [archived table](source/prior/variable_delay_table.md) and source metrics are included unchanged for review. Relative links inside copied legacy Markdown refer to locations in the original workspace. Neither the variable-delay experiment nor the 300-record causal detection benchmark is part of the reproduction commands.
