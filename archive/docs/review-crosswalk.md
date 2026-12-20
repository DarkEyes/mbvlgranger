# Manuscript-to-repository crosswalk

Review manuscript, 18 December 2026. PDF SHA-256 `206190de60045fa29987ae5272ab4375a60a14025d751f51c069dd626627564e` (33 pages, 20 through bibliography). Original authoritative notebook SHA-256 `52ab60d5713cbc6a72ffd9551da50331c748bb74b5c055177a05a352c84a740e`.

| Manuscript | Evidence in this snapshot |
| --- | --- |
| §3, App. A–B | [Evaluated definitions](method.md), exact [cells 3/5/7](../mbvlgranger/source/), [release source fingerprints](../synthetic-benchmark/release_archive.json). The two-model regression, inclusive DTW, signed negative-anchor fallback, independent AO, nominal scoring and conditional interpretation are preserved. |
| Tables 1–2, 12–13 | [Synthetic benchmark](../synthetic-benchmark/README.md), [approved exports](../synthetic-benchmark/approved/), 300 cases. The 270 common case counts HC/AO/GG-BC are 233/260/261, with 30 singular GG-BC basic cases missing. |
| Tables 3–4 | [Historical sensitivity](../synthetic-benchmark/historical-sensitivity/README.md), [900 frozen filter decisions](../synthetic-benchmark/frozen-filter-ablation/README.md). Historical fixed-partition input fingerprint limitation retained. |
| Table 5 | [A3 scoring](../synthetic-benchmark/a3-diagnostics/README.md), [fixed lag](../mb_vlgc_fixed_lag/README.md) and [signed search sensitivity](../mb_vlgc_search_sensitivity/README.md). |
| Tables 6, 11 | [Corrected classic results](../real_world_classics/results/proposed_real_world_table.md), [all sensitivities](../real_world_classics/results/sensitivity.csv); 271 completion-indexed geyser rows, 296 nine-second furnace samples, 54 annual Chicken–Egg levels, with reverse flags and failed scientific configurations retained. |
| Tables 7–8, 14–18 and Figs. 2–3 | [A5](../camels-a5/README.md), [90 PCMCI+ fits](../camels_pcmciplus/results/basin_decisions.csv). Main Table 7 includes broadband native PCMCI+ only (GG 26/30, VLGC 28/30, PCMCI+ 25/30, 23 shared). Filtered and Holm sensitivities, reverse graph/decision evidence and off-diagonal results are archived. |
| Tables 9–10 | [EEG comparison](../eeg_physionet/results/comparison_table.md), [band](../eeg_physionet/results/band_comparison.csv), [null/surrogate](../eeg_physionet/results/empirical.csv), [raw GC replay](../eeg_physionet/results/paper_gc.csv). Native 160 Hz S001–S010 resting open/closed; published values 0.918423 and 0.007838; 3,114/3,120 nominal circular null flags. |

The manuscript theory claims are conditional on their stated mathematical assumptions. Actual Butterworth filtering, integer hybrid, retrospective regression and off-diagonal scores do not establish physical causal delay or nonlinear coupling. The code/evidence snapshot is authorized for repository publication. The review manuscript remains subject to submission review.
