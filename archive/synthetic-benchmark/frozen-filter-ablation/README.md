# Frozen MB-VLGC-AO filter ablation

ECML Table 4 uses the same 300 inputs and automatic regression order (AO) as Table 2. The filter is the only notebook argument varied. The experiment reused the 300 frozen AO Butterworth decisions and performed 90 new evaluations for each FIR implementation. Both FIR columns reuse the 210 unfiltered AO decisions after verifying the broadband route for every case under all three filter settings.

## Regenerate Table 4 from saved decisions

Use Python 3.12.3 and the versions in the public checkout's `synthetic-benchmark/requirements-estimators.txt`. From the public checkout's `synthetic-benchmark` directory:

```sh
python -m pip install -r requirements-estimators.txt
python frozen-filter-ablation/frozen_filter_ablation.py score \
  frozen-filter-ablation/run /path/to/new-score-output
cmp frozen-filter-ablation/results/metrics.json /path/to/new-score-output/metrics.json
cmp frozen-filter-ablation/results/predictions.csv /path/to/new-score-output/predictions.csv
```

From a standalone copy, supply `--benchmark-dir /path/to/mbvlgranger/synthetic-benchmark` before `score`. The score command checks all 300 archived MAT hashes and verifies the unfiltered dispatcher using a stub at the regression call. It compares Butterworth with the archived AO Table 2 row at full precision, rebuilds all 900 prediction rows and calculates confusion counts, regime accuracy, pooled accuracy and macro-F1. This command does not fit any dataset.

For a deliberately authorized replay of the FIR block, `run-fir /path/to/new-run-directory` uses the same script and configuration. Set `OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1` to match this run. The output directory must be new. The script records every attempted dataset/filter key before fitting, with exactly 90 unique datasets per alternative filter in its plan. It never evaluates the Butterworth column or the unfiltered cohort.

## Configuration and evidence

- [configuration.json](configuration.json) pins the Batch 1 helper, settings and frozen ZIP. It lists the requested and effective bands, the two FIR designs, application and padding. The setting override is `filter_method`; AO's regression order remains data-dependent and can therefore differ after filtering. Signed CCF, the inclusive DTW limit, horizon policy, `alpha=0.05`, `gamma=0.50`, Fisher and the unfiltered BIC decision are shared.
- [predictions.csv](results/predictions.csv) has three rows per case including the input MD5 and SHA-256, actual label, decision and source. [metrics.json](results/metrics.json) includes exact counts and coverage. The raw FIR [run log](run/fir_evaluation.jsonl) records actual filter arguments, channel results, regression order, band success and warnings. [Run metadata](run/run_metadata.json) records runtime versions and the executed script hash. The [attempt ledger](run/attempts.jsonl) has exactly 180 unique filter/case pairs.
- Each FIR produced 240 usable band results: 60 in the spectrally rich regime and 90 in each multi-frequency regime. All 480 signal-filter operations per FIR returned the filtered signal. There were zero failed band fits, case failures, or warning-reported DTW fallbacks. The historical AO archive provides Butterworth decisions and captured warnings. Per-channel instrumentation is available for the new FIR runs. It records zero filter fallback and DTW exception warnings.
- Both FIR filters missed `broadband_024.mat`. The minimum-phase filter also missed `multifreq_002.mat`. All three scored 300/300. The 10 shared false positives are on the unfiltered control route and do not measure specificity with filtered controls.
- [Superseded 240-case Table 4](archive/superseded-table4.tex) is archived with the [historical configuration](archive/historical-configurations.json). The [historical guide](../historical-sensitivity/README.md) retains the approved Table 3 evidence, the historical Table 4 reconstruction, and the distinct cell 35 filtered-control analysis still reported in Appendix E.
