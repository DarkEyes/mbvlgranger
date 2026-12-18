# Reproduction and evidence

Run from the repository root. Use the existing Python environment and R 4.5.1, and a C compiler. The notebook and the earlier BC audit functions are loaded read-only. Only modules in this experiment directory write results. The 20 official EDF inputs and checksum manifest are staged in [inputs/](inputs/). They come from the PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0 under the Open Data Commons Attribution License. [Dataset and attribution](https://physionet.org/content/eegmmidb/1.0.0/)

```sh
replay=$(mktemp -d /private/tmp/mb-vlgc-eeg.XXXXXX)
sh eeg_physionet/reproduce.sh "$replay/results"
```

The main pipeline verifies the 20 checksums, replays the article’s benchmark and offset-window comparison, checks the compact DTW and independent R parity, fits the observed and surrogate jobs, then generates the tables and plots. `EEG_WORKERS` sets parallelism and leaves seeds unchanged. Raw EEG staging can regenerate the artifacts from the official files.

| Evidence | Files |
| --- | --- |
| Prespecification and scope | [Protocol](protocol.md) · [Configuration](config.json) · [Freeze hashes](pre_fit_sha256.txt) |
| EDF intake and archived FC5/FC3 | [Official file hashes and header audit](results/edf_manifest.csv) · [250 Hz derivative check](results/legacy_provenance.json) |
| Published numeric replay | [GC by window and preprocessing](results/paper_gc.csv) |
| Observed GC/GG and MB-VLGC | [VAR evidence](results/observed_var.csv) · [VL evidence](results/observed_vl.csv) · [Broadband comparisons](results/broadband_comparison.csv) · [Band comparisons](results/band_comparison.csv) |
| Subject pairing and decisions | [Subject-level strengths](results/paired_directional_strength.csv) · [Reproducibility](results/cohort_reproducibility.csv) |
| Configuration and interpretation | [Configuration sensitivity](results/configuration_sensitivity.csv) · [Lag horizon sensitivity](results/lag_horizon_sensitivity.csv) · [Welch powers](results/observed_power.csv) · [Cross-frequency screening](results/observed_cross_screen.csv) |
| Nulls and predictability | [Per-job seeds and shifts](results/surrogates_surrogate_index.csv) · [Surrogate VAR scores](results/surrogates_var.csv) · [Surrogate VLGC and CCF scores](results/surrogates_vl.csv) · [Nominal surrogate flags](results/nominal_surrogate_flags.csv) · [Max-statistic tests](results/empirical.csv) |
| Selected paths and visualizations | [All 40 recorded-reference primary trace files](results/shards/observed/) · [Figures in PDF and PNG](results/figures/) |
| Execution and checks | [Execution record](execution.md) · [R verification](var_verification.log) · [DTW path verification](dtw_verification.log) · [Data and result verification](verification.log) · [Representative replay](replay.log) |

Each trace NPZ stores signed selected lags, first effective source offsets, fixed-lag CCF ordinates and GG spectrum at the primary horizon. Offsets precede the corresponding target row by the stored number of samples. The first target regression row starts at sample 163 of the untrimmed file, using zero-based indexing. Positive CCF lag means the listed source leads. The signed notebook fallback uses the same-row first source term when its anchor is negative. Retained fit tables record the nonnegative effective offsets separately from the signed alignment. The empirical MB statistic uses the F survival function and a floating-point floor for underflow, while the nominal decision comes from the notebook’s Fisher function.

The surrogate families each use 39 draws, with a minimum empirical p of 0.025 and a max over the stated cells within each recording and electrode pair. These are record-level diagnostics. The cohort results use participants as the unit and retain S001 separately as the reference subject.
