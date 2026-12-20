# Release preparation verification — 18 December 2026

All checks were archive-only, deterministic acceptance fixtures, file/source verification, or packaging tests. No research experiment was rerun.

| Check | Result |
| --- | --- |
| Consolidated manuscript | PASS archived Tables 1–18, 104 primary synthetic cells, unchanged accepted table environments, rendered values, 40 citation keys and 20 main pages |
| Batch 1 and estimator acceptance (original and review copy) | PASS 300 exact MAT digests, 900 archived regression rows, 600 detection decisions, exact approved tables and isolated order/DTW/cutoff fixtures |
| Historical Table 3 | PASS byte-identical metric JSON and evidence hashes |
| AO filter ablation | PASS 300 input digests, 900 decisions, exact output CSV/JSON; stubbed broadband route checks |
| A3 | PASS 840 multiband decisions, 1,260 p-values, 24 paired summaries, 12 Table 5 statistics |
| CAMELS A5 | PASS 162 evidence files, 300 fit/trace records, 180 GG band rows, 240 component cells; six manuscript table fragments byte-identical |
| CAMELS PCMCI+ | PASS all 90 native graph fits and 5,700 positive-lag statistics; all 11 output files byte-identical |
| Classics | PASS 152 alignment traces, 15 broadband fits, 30 directional spectra and 150 GG rows; all 253 original archive hashes match |
| EEG | PASS original EDF byte checks and release manifest-only mode, 2,808 VL rows, 1,536 VAR rows, 1,716 surrogate jobs, 2,288 empirical rows, 800 trace comparisons. Original 424/425 file hashes match. Historical report-only mismatch recorded below. |
| Historical lag and component checks | PASS six extraction fixtures, sustained-extension archive checks, 720 component validation estimates, and cross-band archived verification of 90 inputs and 1,410 pair estimates |
| Release package | PASS offline wheel build and installed import, exact runtime definition files; screened archive member parity and public runtime source parity |

## Report checksum follow-up

The EEG archive's `checksums.sha256` predates the final edit of `report.md`. That report is the only mismatched entry; all archived numerical and source evidence hashes match. Its current bytes are pinned in the new release manifest. The original checksum record and original report have been preserved for author review. The archived report mismatch needs acknowledgement before release. Expected `6fdc31342bfa1cdbca1866774c9f2c46f251400cae823d12ef036406dffc7c1f`; current `cd1f865e480cd1c69667fea3eb5faa89b82ad6e7719a20726bd14aa01ade657c`.

## Review decisions

The author authorized repository publication after verification. The original paper review checks and current source hashes identify this as the 18 December draft. Manuscript submission declarations and reviewer-access arrangements remain separate. The public working tree was based on upstream v0.1.3 commit `5f3d9ecc356be764a986395f4d3249c10af1c723`, retaining its Git history. The publication commit adds the exact evaluated notebook runtime and backward-compatible analysis entry points, replacing obsolete generated and demo files in the tip. The historical raw EEG derivative was removed from the tip; existing upstream history was preserved.

Distribution preparation used a path-normalized synthetic archive and a review notebook with corrected pointers replacing obsolete demonstration cells. These changes affect source packaging and documentation only. The original sealed ZIPs and notebook remain available locally. All evaluated runtime cells, inputs retained in the synthetic archive, scored decisions, archived configuration records and failure flags are preserved. Full-fit commands need the original authorized data and workspace. The release manifest checks the screened files. The candidate contains derived standardized values from the openly cited classical time series; approve their redistribution and data attributions with the release. Credentials and private machine paths were screened in file contents and archive members. This snapshot is author-identifiable; the anonymous review deposit and its access remain to be confirmed.

## Upstream package integration

The current public v0.1.3 branch was ahead of the earlier local package checkout. Its unmodified core suite had four passes and one failure: seed-123 independent data yielded a negative BIC decision and nominal F p ≈ 1.1e-16, contradicting the previous assertion `p_val > 0.01`. The frozen review estimator also gives a negative BIC decision and nominal p ≈ 6.7e-16 on that exact fixture. This is the calibration limitation already documented by the review manuscript. The original assertion is retained as a strict expected failure, and the primary broadband decision has its own assertion. No estimator code or scientific thresholds were tuned.

The original public names `mbvl_granger` and `quick_mbvlgranger` now call the exact notebook implementation with explicit evaluated detection defaults. Historical v0.1.3 implementation remains accessible at the preserved parent commit. Version 0.1.4 is a GitHub source review snapshot; no PyPI publication is included.

Final integrated release tests passed all nine archive-only replays, including byte-identical approved Batch 1, historical JSON, FIR, PCMCI+ and six A5 manuscript table fragments. The core suite reports **5 passed, 1 expected failure**. The original package-integrity script returned 5/5 passes. The offline build check passed source distribution, wheel, installed import, metadata, exact runtime cells and signed API routing. The three already published classical input files match the frozen configuration hashes. The publication inventory and archive members were screened for private local paths and credential patterns.
