# ECML Batch 1 synthetic benchmark

The [frozen AO filter ablation](frozen-filter-ablation/README.md) regenerates the revised ECML Table 4. The [historical sensitivity guide](historical-sensitivity/README.md) regenerates Table 3 and documents the archived 240-case filter table and the separate filtered-control experiment.

The frozen benchmark has five causal regimes of 30 cases each and 150
independent controls. Table 1 uses the 60 multi-frequency cases and the 150
controls. Table 2 uses all 300 cases. See the [configuration crosswalk](CROSSWALK.md)
for the order policies, preprocessing, decisions and baseline settings.

## Reproduce the tables from saved decisions

Use Python 3.12.3 from this directory. The output path must be new.

```sh
python -m pip install -r requirements.txt
python regenerate_tables.py /path/to/new-table-output
```

The command verifies the review ZIP SHA-256 against the distribution record, all 300 MAT MD5 hashes and the
prediction provenance for both MB-VLGC policies. It regenerates the approved
results byte for byte, including the 270-case membership, Table 1, Table 2,
and the paired statistics. The approval export keeps its archived column labels. The generated
`final_tables_1_and_2.tex` uses MB-VLGC-HC and MB-VLGC-AO, the manuscript's grid
and row-maximum bolding, including ties. Coverage is reported as counts.

```sh
python -m pip install -r requirements-estimators.txt
python verify_batch1.py /path/to/new-acceptance-output
```

The acceptance command adds isolated order-selection and alignment-routing
tests, and recomputes the diagnostic quantities from saved regressions.
It exercises order selection on deterministic arrays and mocks the DTW and
OLS call boundaries. An additional toy matrix check confirms the included
endpoint in the pinned DTAIDistance library. With the research workspace available, supply
`--authoritative-notebook /path/to/bandpass-granger.ipynb` to check the
authoritative source. Supply `--manuscript /path/to/revised/source` and
`--original-zip /path/to/original-ecml.zip` to check manuscript cells and
source scope. These commands do not fit any estimator to the benchmark.

## Explicit MB-VLGC estimator configuration

`benchmark_mb.evaluate_pair(x, y, policy="HC", regime="multifreq")`
and the same call with `policy="AO"` run a fit when deliberately invoked.
Inputs are one-dimensional numeric arrays in candidate cause, target order.
The regime keys are `basic`, `variable`, `broadband`, `multifreq`,
`multifreq_variable` and `random`. Use the frozen inventory and load
`x` and `y` from its matched MAT file. The function returns the binary or
missing decision, warnings, errors, and full notebook output when scored.
It selects the analyzer explicitly, and preserves the existing package and
notebook defaults. No estimator smoke replay or full benchmark rerun
was executed for Batch 1.

Cell 3 of the authoritative notebook supplies AO and the common inclusive
DTW implementation. Its exact source is in `provenance/notebook_cell3.txt`.
HC binds the pre-correction `analyze_causality` implementation from frozen
cell 3 to the same inclusive alignment class. Cells 5 and 7 in the frozen
notebook define the filter and broadband/band/Fisher routing. They are
byte-identical at the source-line level to the authoritative cells. Cell
33 defines the reference routing for the retained cases. The frozen
benchmark adds the second multi-frequency regime and uses case-specific
horizons for the scaled regime. The earlier comparison factory is retained
in `provenance/variant.py` as historical source.

## Inclusive alignment in the notebook runtime

For an equal-length pair with nonnegative anchor `a`, the common
symmetric alignment path admits `|i - j| <= a`. DTAIDistance 2.3.13
uses a strict window parameter for equal lengths, so the notebook passes
`window=a+1`. The acceptance test observes the call for both
policies, verifies the boundary on a toy cost matrix, and checks that a
negative anchor skips DTW.

## Input generation and provenance

- `archive/synthetic_final.zip` is the review distribution of the sealed archive, whose original SHA-256 is
  `48199754333c4a45f3ede03a1d7f5e90b4ea0f458d5cfd114ee28bbf89e5c770`.
  [Release archive record](release_archive.json) pins both versions and their notebook hashes. Two unused demonstration paths in `notebook_before.ipynb` were made relative. Every other member is byte-identical.
  Its `synthetic_final/dataset_hashes.csv` identifies every final MAT file,
  original path, label, length, nominal horizon and MD5. The 270 retained
  files match the earlier revised cohort. The 30 scaled paper cases match
  the earlier reference MAT files and are mapped to the final filenames.
  The earlier manifests and decisions are in `provenance/`.
- The frozen notebook's cell 9 contains the retained base generators.
  `provenance/scripts/revised_generate.py` records the adaptations for
  the independent controls and the variable multi-frequency hold map.
  The case number is one-based. The basic, rich and fixed multi-frequency
  Python seeds are respectively 2000, 4000 and 5000 plus case number.
  The controls use the integer produced by `SeedSequence([2020, 2, j])`
  and the three staggered carrier holds use `SeedSequence([2020, 1, j])`.
  The two multi-frequency regimes share source, carriers, coupling and
  noise per matched case.
- `provenance/scripts/generate.R` records the scaled single-component
  generator. It uses the 15 seeds drawn with R seed 2020, once for
  Gaussian and once for AR(1) at coefficient 0.2. It scales the base lag,
  raw hold interval and held source from the length-200 generator,
  including the original initialization, trimming and padding. Its
  source log is in `provenance/scripts/generation.log`.
- The historical runners in `provenance/scripts/` are source evidence and
  retain their original research-workspace paths. The frozen ZIP provides
  the exact inputs for estimator replay without regenerating MAT files.
  Full historical data generation or baseline execution requires the
  matching research checkout and data dependencies. In particular,
  MAT-file serialization headers may include write timestamps. Use the
  released archive for byte-identical inputs. The manifest keys and the
  archive `config.json` trace earlier decision reuse. The archive
  `prepare.py` records the remapping.

## Historical inter-band correlation evidence

`provenance/scripts/band_orthogonaliy.r` records the procedure using
R signal's fourth-order Butterworth filters and forward–backward
filtering at 250 Hz. The two requested passbands were 1–25 and 26–50 Hz.
`provenance/diagnostics/orthogonality_results_fixed.csv` contains one
Pearson correlation between the two components of X and one for Y per
dataset. It covers the earlier 240-pair cohort, with 30 cases in each of
four causal regimes and 120 independent controls. The saved absolute
correlations have mean 0.099047 and sample SD 0.031347 over 480 series.
The historical export identifies datasets by filename. It does not
record hashes of the MAT files as read during that run. The sealed
300-case benchmark has a separate input manifest and band configuration.

These measurements describe linear correlation between filtered signals.
The review manuscript qualifies the nominal bandwise and Fisher p-values after filtering and estimated alignment.

## Dependencies, failures and statistics

- The table-only dependencies are NumPy 2.2.6, pandas 2.2.3 and SciPy
  1.15.3. The estimator/fixture requirements also record dtaidistance
  2.3.13, matplotlib 3.10.3, statsmodels 0.14.4, scikit-learn 1.7.0 and
  Tigramite 5.2.8.1. The baseline runs used R 4.5.1, VLTimeCausality 0.1.5,
  RTransferEntropy 0.2.21, R.matlab 3.7.0, grangers 0.1.0, vars 1.6-1,
  jsonlite 2.0.0 and tseries 0.10-58. The archived source logs list
  additional transitive versions.
- TE and VLTE retained seed rules are `20261206 + 2*rng_index` and
  that value plus one, with the archived inventory's index. The scaled
  runner uses `20201207 + 2*i` and that value plus one, with the
  one-based index in the full paper-replication manifest. R uses
  Mersenne-Twister, Inversion and Rejection. Both workflows disable
  entropy bootstrapping.
- Blank or NA prediction cells remain missing, and individual metrics
  condition on a scored result. The historical scorer uses zero for
  a zero confusion-metric denominator. The primary GG-BC failures are
  30 singular basic fixed-lag fits. The common set excludes them and
  retains all 150 controls, for 270 total. HC's 30 scaled variable-lag
  cases are scored negatives. Numerical diagnostics and bootstrap
  failures or timeouts retain their archive status. The MB entry
  point follows the archived no-usable-band and failed-broadband checks.
- `approved/paired_comparisons.csv` gives differences and pointwise 95%
  intervals from 50,000 joint dataset resamples stratified by regime,
  using NumPy seed 761216. Each comparison resamples joint
  truth/prediction categories within regime, preserving case pairing.
  Correctness uses an exact two-sided McNemar test, with Holm adjustment
  across 50 distinct method-pair and case-set combinations, including
  the historical 240-case subset. A repeated comparison on the same
  subset shares its test ID. Accuracy, precision, recall and F1
  intervals are separate from the adjusted correctness tests.
- `verify_batch1.py` recomputes
  `R = 1 - (RSS1/RSS0)*m**(p/m)` and
  `r_min = 1 - (1-gamma)*m**(-p/m)`, with saved row count m and order p.
  It checks nominal F decisions from saved F-test p-values,
  band flags by OR, and Fisher's statistic and probability separately.
  It compares the restricted RSS per available row and applies the
  other policy's cutoff while holding achieved reduction fixed for each
  control reversal. The full unfiltered control results come from
  `provenance/diagnostics/benchmark_regressions.csv`, with AO checked
  against the integrated export. Historic diagnostic derivations are in
  `provenance/scripts/`.
- The sealed archive retains bootstrap GG, prior order/window variants,
  and reference-control diagnostics. The research checkout also retains
  the separate restricted-search and fixed-lag archives. The primary tables
  use the eight configurations described in the crosswalk.
