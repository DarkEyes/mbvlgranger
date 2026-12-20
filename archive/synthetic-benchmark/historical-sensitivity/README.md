# ECML historical band and filter sensitivity

The current ECML Table 4 uses the [frozen AO filter ablation](../frozen-filter-ablation/README.md). Table 4 references below describe the superseded 240-case comparison. The historical Table 3 results and cell 35 filtered-control study remain part of the revision.

The historical analyses use the original synthetic generator inventory at 250 Hz. The frozen domain-informed benchmark uses 300 cases, its own hash-verified inputs and the inclusive DTW implementation. The public checkout’s `synthetic-benchmark/CROSSWALK.md` and `mb_vlgc_configs.json` remain the reference for the frozen benchmark.

[Configuration records](configurations.json) give the requested and effective band edges, horizon and regression order, thresholds, filter calls, and edge handling for each historical analysis. [Source hashes](evidence/source-hashes.json) identify the notebooks and cell contents. Cell indices are zero-based.

## Regenerate the reported metrics

Use Python 3.12 with the pinned scikit-learn version. Run from this directory with a new output filename.

```sh
python -m pip install -r requirements.txt
python regenerate_metrics.py /path/to/new-metrics.json
cmp metrics.json /path/to/new-metrics.json
```

The command verifies the bundled evidence digests and the filename-keyed 240- and 150-case membership where raw predictions exist. It scores existing decisions and reconstructs aggregate counts. It cross-checks accuracy, sensitivity, specificity, binary F1 and macro-F1 against scikit-learn. Binary F1 is the F1 of the causal class. Macro-F1 is the unweighted mean of the causal and independent class F1 scores. The synthetic label vectors built from the aggregate counts serve only as a metric cross-check. All outputs come from saved evidence.

## Evidence-to-table mapping

| Output | Source | Cohort and control routing |
| --- | --- | --- |
| Table 3 fixed 60 Hz and EEG-inspired | [June 3 cell 23 stdout](evidence/june03-cell23-output.txt) from `c6eb9d85:bandpass-granger.ipynb`, corroborated by the matching regime rates in [band_config_comparison.csv](evidence/band_config_comparison.csv). Confusion counts come from the saved regime fractions and historical denominators. | 30 each basic, variable, spectrally rich and multi-frequency, plus 120 independent random controls. Every pair receives the fixed partition. The aggregate output implies 240 scored cases per retained partition. The files and per-band failure flags for that run were not logged in the saved output. |
| Table 3 domain-informed reference and Table 4 Butterworth | [Cell 33 stdout](evidence/cell33-output.txt) and [240 saved case decisions](evidence/domain_informed_results.csv). Git `b3f5797f` cell 33 also records these aggregate results. The existing December archive reproduced the saved decisions on its hash-verified historical inventory. | Same regime sizes and original input directory as the June sweep. Only the rich and multi-frequency regimes are decomposed. The historic 240-name inventory is available, but June 3 lacks a run-linked input manifest for a paired comparison. |
| Table 4 zero- and minimum-phase FIR | [Archived ECML Table 4](evidence/ecml-table4.tex), sourced from the accepted Batch 1 baseline. The original regime rates resolve uniquely to integer correct counts, and the printed F1 matches binary F1 at three decimals. | Given the historical 30/30/30/30/120 denominators, both columns imply 240 scored cases. The contemporaneous appendix says that the basic, variable and independent regimes bypass filtering. Exact FIR case decisions, lower-level failure logs and the 240-case FIR runner remain unavailable. |
| Appendix E fixed three-band results | [Cell 35 stdout](evidence/cell35-output.txt), [saved summary](evidence/filter_sensitivity_summary.csv) and per-filter decision CSVs in `evidence/`. | 30 multi-frequency cases and 120 independent controls. All pairs receive all three bands under each filter and all 150 case decisions per filter are archived. The cases match the domain-informed outputs by filename. |

The [historical input inventory](evidence/dataset_hashes.csv) is from `mb_vlgc_benchmark/`. It records the historical filenames, regime assignments and MAT MD5s. All 240 local MATs matched it and recorded sampling at 250 Hz. This later snapshot provides a recoverable copy of the named cohort. The June output files do not carry execution-time hashes. The cell 33 and 35 outputs report case-level coverage. Warnings were suppressed and the CSVs lack internal per-band diagnostics, so scored cases do not establish full lower-level success. The source can return the raw signal after a filter failure and can omit or default failed per-band results.

## Configuration differences and gaps

- The archived 60 Hz observation is the dispatch with requested bands 1–60 and 60–200 Hz, effective 1.25–60 and 60–118.75 Hz. It is included because the archived source specifies the dispatch and matches the reported historical 28/30 multi-frequency count. The archived F1 for this row is causal-class F1 0.830 and the binary-class macro average is 0.848. The alternative export [best_per_dataset_results.csv](evidence/best_per_dataset_results.csv) uses similar names with different regime scores, including 0.842 macro-F1 for its 60 Hz row. No run manifest ties that alternative export to the saved stdout. The documented June sweep was exploratory sensitivity evidence and does not establish a default.
- The [living tracker, B01](https://docs.google.com/document/d/1LaoiAdYOb0gk7dxvh1LkFOFMszYRtj8p5EZcUUAKTWg/edit) mentions fixed macro-F1 about 0.829 and an exploratory calibrated result about 0.844. Both lack run-linked cutoffs, settings, cohort fingerprints and predictions or counts in the located archive. The calibrated selection rule and any held-out evaluation remain unverified. The 0.848 observation has its own evidence trail and is kept distinct from both tracker values.
- The ECML single-band row reports 0.167 multi-frequency accuracy and 0.742 labeled macro-F1. The historical R VLGC baseline has a numerical match at 5/30 multi-frequency detections and 0.741667 pooled **accuracy**, with macro-F1 0.723194, in `mb_vlgc_benchmark/confusion_counts.csv`. The ECML row lacks a run linkage, so the fingerprint is insufficient to identify the method. The June sweep's `broadband` row actually applies a 1–100 Hz bandpass, and its scores differ. The revised table omits the unverified single-band row.
- The EEG-inspired row is retained from the June source and corroborating aggregate. Its old 0.618 F1 is the causal-class score. The class-macro score is 0.580.
- The copied cell 35 output predates the current cell 3 corrections. The pre-integration notebook and A02 notebook retain legacy horizon-coupled order and the legacy DTW window. Running the same dispatch against the authoritative notebook today would use automatic order and inclusive DTW. The reproduction command does not run either version.
- Table 4 gives equal specificity on the broadband control route (115/120). Cell 35 holds the three-band partition and Fisher decision route fixed for every case. Its false-positive rates are 20.83%, 51.67% and 74.17% across Butterworth, zero-phase FIR and minimum-phase FIR. These historical values describe the tested protocols. Minimum-phase FIR makes filtering causal, while alignment still uses the observed pair retrospectively.
- Figure and lag results belong to the separate lag study. The historical two-band correlation calculation from Batch 1 uses a different partition and is documented in the public checkout’s `synthetic-benchmark/README.md`.
