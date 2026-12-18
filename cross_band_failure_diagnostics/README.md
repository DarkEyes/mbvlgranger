# Reproduce the controlled cross-band failure investigation

The [report](report.md) summarizes the matched results. The review ZIP includes the source, configurations, all 90 reconstructed component bundles, per-case estimates and alignment traces, figures, logs and member checksums. The accepted notebook, archived validation and A1/A2 benchmark files are dependency inputs in the original worktrees. Reproduction uses the original project root and the sibling GitHub checkout. Review of the included outputs is standalone.

## Commands

From the project root, use the existing Python 3.12 environment. [Runtime versions](provenance/environment.json)

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/mb-vlgc-matplotlib

venv/bin/python cross_band_failure_diagnostics/reconstruct.py
venv/bin/python cross_band_failure_diagnostics/components_stage.py
venv/bin/python cross_band_failure_diagnostics/filter_order_stage.py
venv/bin/python cross_band_failure_diagnostics/alignment_stage.py
venv/bin/python cross_band_failure_diagnostics/summarize.py
venv/bin/python cross_band_failure_diagnostics/verify_package.py check
venv/bin/python cross_band_failure_diagnostics/verify_package.py after
venv/bin/python cross_band_failure_diagnostics/verify_package.py package
```

The first four commands regenerate diagnostic files and perform new evaluations. To regenerate summaries or validate the existing evidence without estimating models, begin at `summarize.py`. The historical `before.json` already holds the snapshot for this run. Preserve it before using `verify_package.py before` for a fresh run. Stage 2 can run with `--resume-confirmation` if its primary grid and common-row fits already exist. That path was used after the initial confirmation subset assertion counted ten strata instead of eight. The fixed 25-case subset was specified from the case numbering before inspecting matrix outcomes, and the saved grid was reused without refitting. The original log retains the assertion and warnings for undefined residual correlations on degenerate inputs. [Initial log](provenance/02_primary_attempt.log) · [Completed stage](provenance/02_filter_order.log) · [Protocol](protocol.json)

## Files and conventions

| Path | Contents |
|---|---|
| [components/](components/) | All 90 main packets, independent donors, nuisance packets, additive noise, mixtures and maps. Intervals have exclusive upper bounds. |
| [01_components/pairs.csv](01_components/pairs.csv) | 270 original, isolated-filtered and mixture-filtered profile rows, including 90 reused baseline results. |
| [02_filter_order/profile_pairs.csv](02_filter_order/profile_pairs.csv) | 810 natural-support rows. `source_band` and `target_band` name the actual signals. The profile labels identify the generator’s intended bands. |
| [02_filter_order/same_row_refits.csv](02_filter_order/same_row_refits.csv) | 30 re-estimates on identical interior regression rows for fixed, HC and AO. |
| [02_filter_order/matrix_confirmation.csv](02_filter_order/matrix_confirmation.csv) | Three four-cell matrices per confirmation case. The fixed Butterworth matrix and the profile fits for the selected settings were reused. |
| [03_alignment_regression/pairs.csv](03_alignment_regression/pairs.csv) | 390 cross-band and control alignment estimates, including 60 reused native fits. |
| [03_alignment_regression/traces/](03_alignment_regression/traces/) | Per-case trajectory and residual arrays keyed by representation and alignment. Columns in `effective_indices` store all three regression source dates. Fractional dates are oracle interpolants. |
| [summary/](summary/) | Paired differences, detection summaries, distortion quantiles, fit counts and actual regression ranks and degrees of freedom. |
| [figures/](figures/) | Frequency responses and the three prespecified waveform, CCF, alignment and regression examples. |
| [provenance/](provenance/) | Input fingerprints, pinned implementation crosswalk, environment, stage logs, and before/after evidence and Git records. |

A signed lag is target date minus source date. Native fallback reports a negative CCF lag although the aligned source values use equal-date indices, and the notebook may advance the aligned sequence by one before regression. The first effective predictor and the reported trajectory are both retained. Default evaluation fits full available regression rows, then scores residuals on the named interior and active subsets. The identical-row refits estimate directly on the interior. The residual ACF compares pairs at the stated exact sample lags and keeps packet gaps. Condition numbers describe the actual unscaled designs with the intercept. `XgCsY` is the strict BIC ratio decision, `XgCsY_BIC` is ordinary BIC preference, and `XgCsY_ftest` is the original nominal F decision. The native enhanced flag is the union of the strict ratio and nominal F flags. The fitted regression coefficient counts and degrees of freedom used in the native F formula are retained even when actual ranks are lower.
