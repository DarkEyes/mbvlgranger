# Execution record

Times below are Bangkok time on 18 December 2026. Freeze time was recorded before preparation. Stage bounds use the creation and final write times of the original logs.

| Stage | Start | End | Recorded output |
| --- | --- | --- | --- |
| Configuration and protocol freeze | 02:00:55 | 02:00:55 | [Freeze time and Git HEAD](frozen_at.txt) · [Plan fingerprints](pre_fit_sha256.txt) |
| Input verification and staging | 02:01:22 | 02:01:23 | [Preparation log](preparation.log) · [Source verification](results/provenance_checks.csv) |
| Broadband GC and GG | 02:02:38 | 02:03:20 | [R log and package session](broadband.log) |
| Broadband VLGC | 02:04:00 | 02:04:13 | [Broadband VLGC log](vl_broadband.log) |
| Signed MB-VLGC and timing fits | 02:04:17 | 02:04:29 | [Within-band log](vl_bands.log) |
| Cross-band eligibility and fits | 02:04:29 | 02:04:40 | [Cross-frequency log](vl_cross.log) |

The R stage used three workers, fixed per-job bootstrap seeds and a separate native package-bootstrap call for each SC and fixed-order fit. The maximum native spectral parity error was 2.7 × 10⁻¹⁵. All 15 observed VARs had roots inside the unit circle. The bootstrap instability share reached 0.5% in one annual-levels job. Trend KPSS issued expected interpolation-bound warnings in the stationarity diagnostic. The original Python logs show cache initialization warnings. The isolated replay used a writable cache directory. No model fit failed. [Environment](python_environment.txt) · [Fit diagnostics](results/diag.csv)

The verification recomputed GC/GG and VLGC decisions from the saved test outputs, audited the actual aligned predictor indices and residuals, and checked exactly 152 trajectory files. A clean replay reproduced 229 of 232 output files byte-for-byte. The three remaining files agreed exactly after excluding elapsed time. [Verification log](verification.log)

The only new Git status entry was this review directory. The earlier status entries, tracked diff, index diff and Git HEAD matched. Prior notebook, data, manuscript and experiment outputs were used read-only. EEG and CAMELS were outside the execution scope. [Preservation log](preservation.log)
