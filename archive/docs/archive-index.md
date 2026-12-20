# Archived investigation index

The manuscript tables use the frozen primary packages identified in the [crosswalk](review-crosswalk.md). Earlier experiments retain their original settings, scored/failed rows and interpretations. These records remain useful for tracing decisions and reproducing the historical protocols in their original execution environment.

| Archive | Main records and scripts |
| --- | --- |
| [synthetic_final](../synthetic-benchmark/archive/) | Sealed 300-case decisions, exact input files, generator provenance, checkpoints and missing/failure evidence. Original and review ZIP hashes separately recorded. |
| [synthetic_revision/full_benchmark](../synthetic_revision/full_benchmark/) and [mb_vlgc_benchmark](../mb_vlgc_benchmark/) | Retained benchmark predecessors and loader/runner sources. |
| [GG BC audit](../granger_geweke_bc_audit/) and [bootstrap audit](../granger_geweke_audit/) | Configurations, R scripts, native spectra/flags and failures. |
| [Paper replication](../gg_differentiation/vlgc_paper_replication/) and [AO](../gg_differentiation/vlgc_auto_order/) | Reference generators, regression orders, input digests, retained case decisions and verification logs. |
| [Variable-lag fraction](../variable_lag_proportion/) and [sustained multi-frequency](../sustained_multifreq_extension/) | Stress-test configurations, generators, metrics and failures; closed, no further investigation. |
| [Fixed lag](../mb_vlgc_fixed_lag/), [search sensitivity](../mb_vlgc_search_sensitivity/), [controlled extraction](../lag_recovery_controlled/), [final lag](../lag_recovery_final/) and [lag diagnostics](../lag_failure_diagnostics/) | Timing pipelines with signed/restricted settings, order/window variants, failure and provenance exports. |
| [A3 multiband sensitivity](../a3_multiband_sensitivity/) and [fixed multi-frequency order](../fixed_multifrequency_order_diagnostics/) | Band p-values, case decisions, sensitivity tables and order audits. |
| [GG component validation](../gg_component_validation/) and [cross-band failure diagnostics](../cross_band_failure_diagnostics/) | Component-pair conventions, configuration and failed/negative diagnostic records; A5 derived replay contains the required frozen fit evidence. |
| [CAMELS](../real_world_camels/final_execution/) and [PCMCI+](../camels_pcmciplus/) | Protocols, cohort, native graph and model output records, directional decisions, timing, spectra and scripts; the A5 packet contains the complete manuscript timing replay. |
| [Classics](../real_world_classics/) and [EEG](../eeg_physionet/) | Corrected final result evidence, all recorded alternatives including Chicken–Egg, reverse flags and surrogate controls. |

Full original research directories include binary inputs, raw/staged data, complete traces and earlier private records. They are preserved locally; the review repository includes screened code, configs and numerical evidence. Archived historical hash manifests refer to the original full directories. `verify_release.py` checks the released inventory separately. For actual reported results use the archive-only instructions in [reproduction](reproduction.md).
