# Execution record

18 December 2026 · Bangkok time

| Stage | Time | Evidence |
| --- | --- | --- |
| Configuration and protocol frozen | 02:51:56 | [Timestamp and Git HEAD](frozen_at.txt) · [Freeze hashes](pre_fit_sha256.txt) |
| EDF verification and staging | 02:54:07–02:54:19 | [Preparation log](preparation.log) |
| Published GC comparison | 02:54:26–02:54:27 | [Paper replay log](paper_gc.log) |
| DTW parity tests | 02:55:27–02:55:30 | [Path and full-fit verification](dtw_verification.log) |
| Initial cohort worker launch | 02:56:28–02:56:30 | [Import failure log](initial_worker_import.log) · [Affected jobs](initial_worker_import_failures.json) |
| Observed cohort fits | 02:56:57–02:57:17 | [Observed log](observed.log) |
| Null fits | 02:57:02–02:59:25 | [Surrogate log](surrogates.log) |
| Representative independent reruns | 03:03:00–03:03:25 | [Replay log](replay.log) |

The initial worker launch stopped before cohort fitting because the spawned process resolved the wrong preparation module. A local import-path change resolved it. The completed run retained the frozen settings. All 128 observed VAR fits and all 40 primary recording/pair jobs completed, with 1,560 circular shifts and 156 phase draws. The observed VL export contains 2,808 rows including Fisher aggregates. The empirical export contains 2,288 comparisons. [Observed job status](results/observed_failures.json) · [Surrogate job status](results/surrogates_failures.json)

The within-band engine reused the authoritative notebook’s filtering, signed CCF, inclusive DTW alignment, selected trajectories and nested regressions. The experiment uses compact DTW storage, keeping the original recurrence, pruning and tie order. It matched 36 reference paths and 18 complete fits exactly. The broadband adapter matched six R GC ratios, 1,926 strengths and 294 adjusted BC p-values. The verifier checked all 800 primary saved lag and offset traces. Replays of S001R01 F1/FC1 and S010R02 FC5/FC3 reproduced 16 shard files byte-for-byte. [Numerical validation](var_verification.log) · [Output coverage and alignment checks](verification.log) · [Environment](environment.txt)

The only new Git status entry was the EEG review directory. The prior status entries, tracked and staged diffs, and Git HEAD matched. The prior experiment outputs, manuscript, production code and defaults were preserved. [Preservation log](preservation.log) · [Artifact checksums](checksums.sha256)
