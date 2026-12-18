# Historical lag reproducibility

## June 3 run

Commit `c6eb9d85`, notebook cells 3, 5, 7 and lag-summary cell 25, gives the original estimator and the printed per-file results. We reproduced every band lag and significance flag on the 30 verified multifrequency arrays previously traced to the archived June inputs. The actual analysis used 250 Hz sampling, signed search through ±20, bands requested at 1–30, 31–70 and 61–100 Hz, zero-phase fourth-order Butterworth filtering, Fisher combination, F-test p ≤ .01 or BIC improvement ratio ≥ .6 for a significant band, with adaptive and noise-aware routes disabled. The 1 Hz lower edge becomes 1.25 Hz through the notebook's normalized-frequency clamp. June's regression order was always 20 on these records. [Saved June 3 rows](source/june03_saved.csv) · [June 3 code](source/june03_definitions.json) · [Per-band reproduction](results/june03_per_band.csv)

### Identical aggregation and support

The representative value is the hybrid median within each realization on zero-based targets `25 ≤ t < N−25`. Mean and population SD are across the 30 independent realization medians or their absolute errors. Pointwise MAE first averages absolute errors on the same interval in each realization and then averages the 30 results.

| Carrier | Truth | June 3 lag, mean ± SD | Current lag, mean ± SD | June 3 absolute error, mean ± SD | Current absolute error, mean ± SD |
|---|---:|---:|---:|---:|---:|
| 10 Hz | 15 | 3.17 ± 8.60 | 3.30 ± 8.66 | 11.83 ± 8.60 | 11.70 ± 8.66 |
| 40 Hz | 8 | −0.32 ± 10.97 | 0.30 ± 11.25 | 8.72 ± 10.66 | 8.10 ± 10.96 |
| 80 Hz | 4 | 4.83 ± 8.09 | 4.83 ± 8.09 | 5.30 ± 6.17 | 5.30 ± 6.17 |

Both implementations had seven, nine and five negative anchors, respectively. In both, these anchors bypass DTW and give a constant hybrid trace. On the same input and filter design all 90 CCF lag vectors matched point for point. The legacy DTAIDistance call with a positive parameter `a` admits offsets through ±(a−1) at equal lengths. The corrected parameter `a+1` admits ±a. The window change accounted for the full difference in pointwise error under the June configuration. Its paired changes were **−0.037 [−0.052, −0.022]**, **−1.289 [−1.760, −0.822]** and **−0.481 [−0.761, −0.170]** samples.

The regression change replaced the June order of 20 with realized orders 1–15, 1–11 and 1–18 at 10, 40 and 80 Hz, respectively. It acts after alignment. At either DTW window setting, introducing the order change left the raw and hybrid traces exactly unchanged. With both corrections enabled, significance differed on 8, 14 and 4 of the 30 realizations, respectively. With both reverted in memory, the current code matched the June raw and hybrid traces, fit statistics and significance decisions. This checks that the remaining code changes did not affect the studied signed configuration. [Paired effects](results/june03_paired_effects.csv) · [Per-realization trajectories and masks](results/june03_trajectories)

### Effect of the legacy reporting rule

The integer is the full-record hybrid mean truncated toward zero. The June summary computes the mean over all returned integers and a second mean over significant integers. Its reported absolute errors use only significant and strictly positive integers. Removing truncation on the same 30 June records changes MAE by **−0.30 / −0.32 / −0.29** samples. Gating the integer errors on significance and positivity changes the sample as follows.

| Carrier | June 3 all, n | June 3 MAE, all | June 3 MAE, significant | June 3 MAE, significant-positive | Current MAE, all | Current MAE, significant-positive |
|---|---:|---:|---:|---:|---:|---:|
| 10 Hz | 30 | 13.20 | 15.35 (20) | 10.69 (13) | 13.20 | 10.70 (20) |
| 40 Hz | 30 | 9.70 | 15.06 (16) | 3.14 (7) | 8.63 | 1.95 (20) |
| 80 Hz | 30 | 5.00 | 4.96 (24) | 2.74 (19) | 4.73 | 2.70 (23) |

Parentheses give the admitted number of realizations. The corresponding full-record integer lag means and SDs, absolute-error SDs, floating-point means, shared-significance subsets and medians are in the numerical summary. For example, at 40 Hz the June legacy lag is −1.70 ± 9.87 over all 30 and 4.86 ± 0.64 on the seven records admitted to the historical error column. The small reported error is a property of that selected subset. [Complete historical summary](results/june03_lag_summary.csv)

## November Table 5

The November 3 journal PDF, p. 15 (§5.4), and the corresponding source archive's `05-result.tex` agree on the printed values. The caption says median [Q1, Q3] across significant detections. It specifies neither the realization-level lag statistic nor a positivity gate, exact thresholds, exact band edges, search horizon, dataset IDs or code revision. The word “narrow” appears in the discussion, while the table itself does not specify numeric cutoffs.

| Carrier | Printed restricted | Printed unrestricted | Replayed June 4 nonnegative, significant (n) |
|---|---|---|---|
| 10 Hz | 13 [10.5, 14] | 13 [13, 14] | 13 [13, 14] (13) |
| 40 Hz | 5 [4, 6] | 7 [4, 7] | 7 [4, 7] (21) |
| 80 Hz | 2 [2, 2] | 3 [3, 3] | 3 [3, 3] (19) |

**An exact numerical fingerprint identifies a plausible source for the column labeled “Unrestricted.”** Commit `b3f5797f` (saved June 4, committed June 5) generated those values in the **nonnegative** mode. The June 4 settings used the same verified 30 records, 8–12, 38–42 and 74–83 Hz, horizon 20, the original zero-phase Butterworth route, band criterion p ≤ .05 or BIC improvement ratio ≥ .5, with adaptive and noise-aware routes off. Using its archived code independently reproduced all 90 integer lags and significance flags. Its lag statistic was the truncated full-record hybrid mean. The quartiles in the table above use its significant set. All significant integers in this run are positive, so a further positivity gate yields identical quartiles and cannot be inferred from the fingerprint. Under the current corrected code at the same restricted settings, the earlier separately verified replay gave identical integers with 17, 28 and 30 significant cases. Its significant quartiles also give the same printed column. [Replayed fingerprint](results/june04_fingerprint_verified.csv) · [Exact rows](results/june04_fingerprint_per_band.csv)

The June 3 signed archive matches only the high-gamma “Restricted” entry on significant and significant-positive cases. Its other rows fail the printed values under the all, positive, significant and significant-positive masks. A three-row match to the archived restricted run with the opposite heading is strong evidence of a labeling or attribution discrepancy. The generating code for the full November table and independently verified run inputs for the other column remain unavailable. An exact November reproduction or a definitive reconstruction of both headings is therefore unresolved. [Candidate fingerprints](results/november_archive_fingerprints.csv)

The local search covered all Git refs and reflogs, notebook source and saved output in the active workspace, archived June notebook cells and exports, the pre-integration notebook, the A02 notebook in Downloads, the overlapping VLFreqTimeGCausality checkout and related package/reference directories, experiment scripts and result files, the November PDF and source ZIP, standalone `05-result.tex`, and local revision reports and diffs. No post-June lag-estimation run manifest or paired raw output tied to the November values was located. [Source identities](november_sources.txt)
