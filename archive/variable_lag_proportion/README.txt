Variable-lag proportion sensitivity experiment

Results

All 2,310 dataset-method attempts produced a decision. Sensitivity below
pools both source models and reports detections out of 30 causal pairs.

  Actual non-base delay share       0%    19%   38%   57%   76%   95%
  Integrated MB-VLGC                30    30    30    23     0     0
  Original R VLGC                   30    30    30    17     0     0
  Conventional GC                   30    30     6     0     0     0
  Analytical GG                     30    30    30    18     5     0

On the 30 unique independent pairs, specificity was 29/30 for integrated
MB-VLGC and analytical GG and 30/30 for original R VLGC and conventional GC.
At 95%, TE and VLTE still detected 20/30 and 13/30 causal pairs and had
specificity of 16/30 and 20/30. Corrected R VLGC detected 4/30 at 95% and
also had specificity of 20/30. The decline in GC and GG sensitivity
supports the fixed-lag-share explanation for this repeated-hold design.

Design

For each of the 15 Gaussian and 15 AR(1) trial sources, six causal targets
share their source realization and the same 200 Gaussian target-noise draws
scaled by 0.1. A fixed seed selects a permutation of the ten 20-sample
blocks for each trial. Gaussian and AR(1) trials with the same trial number
use the same permutation. The six conditions take progressively longer
prefixes of that permutation. Coupling is 1 and the base delay is 5.

The nominal shares 0%, 20%, 40%, 60%, 80%, and 100% produce actual
non-base shares of 0%, 19%, 38%, 57%, 76%, and 95%, respectively. Each
held block starts at the base delay and spans delays 5 through 24.
At 0% the realized delay is always 5. Each independent control reuses the
archived same-model pair for its trial and is fitted once. Specificity at
each condition uses that same set of controls.

Exact array comparisons verify the paper X and original causal Y reconstructed
from the reference generator, and both arrays of each independent control.
The original long hold is adapted to short holds with additive noise at
every sample. Paper and archived reproduction details are recorded below.

Outputs

  sensitivity.png       Detection sensitivity, faceted by source model
  metrics.csv           Per-condition counts, rates, coverage and regression
                        order summaries for Gaussian, AR(1) and pooled data
  predictions.csv       One row per unique dataset and method with decisions,
                        selected orders, scores and estimation diagnostics
  datasets.csv          Pairing, held blocks, actual proportions, delay
                        ranges and source and output file hashes
  delay_maps.csv        One row per causal target time point with the true
                        source index, delay and block assignment
  data/                 Generated MAT inputs with causal prehistory and noise
  config.json           Generator and estimator settings
  *_predictions.csv     Raw language-specific evaluation tables
  *.log                 Execution progress and dependency versions

Sensitivity and specificity use successful evaluations as their
denominators. Coverage divides successful evaluations by attempts.
BIC scores are improvement ratios, analytical GG scores are the minimum
adjusted Breitung-Candelon p-values, PCMCI+ scores are the notebook's
linked-lag p-value summaries, and TE/VLTE scores are directional ratios.
The analytical GG rows also include the mean and maximum spectral scores.
PCMCI+ uses a lag horizon in place of a single regression order. The TE
methods report embedding histories. Blank orders for these methods are
intentional. The two PCMCI+ settings share the same alpha and plot line.

Run from the repository root

  LC_ALL=en_US.UTF-8 Rscript --vanilla variable_lag_proportion/generate.R
  LC_ALL=en_US.UTF-8 Rscript --vanilla variable_lag_proportion/evaluate.R
  PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/vlgc-proportion-mpl XDG_CACHE_HOME=/tmp/vlgc-proportion-cache OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 venv/bin/python variable_lag_proportion/evaluate.py
  PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/vlgc-proportion-mpl venv/bin/python variable_lag_proportion/report.py

References

  Amornbunchornvej, Zheleva and Berger-Wolf, Variable-lag Granger Causality
  and Transfer Entropy for Time Series Analysis, Appendix C
  https://doi.org/10.1145/3441452
  https://arxiv.org/pdf/2002.00208

  Local reference inputs in gg_differentiation/vlgc_paper_replication/original_200
  and frozen benchmark settings in synthetic_final/config.json.
