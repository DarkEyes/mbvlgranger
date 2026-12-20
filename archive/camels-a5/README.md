# CAMELS A5 reproduction from frozen results

This package recreates the CAMELS manuscript figures and tables from frozen
records. It checks SHA-256 fingerprints first. The replay uses NumPy, pandas,
SciPy and Matplotlib and performs zero estimator fits.

~~~sh
python3 -m pip install -r requirements.txt
python3 replay.py --output a5-replayed
~~~

| Path | Evidence and outputs |
|---|---|
| [evidence/ORIGINS.tsv](evidence/ORIGINS.tsv) | Exact source path or sealed archive member and SHA-256 for each input |
| [evidence/camels/](evidence/camels/) | Frozen protocol, addendum, configuration, cohort and eligibility ledger, both-direction decisions, every CCF curve and archived trajectory, and the native GG spectra |
| [evidence/gg/](evidence/gg/) | Standard CAMELS curves, native parity, matched band results, and the frozen synthetic spectral comparison |
| [evidence/component_pairs/](evidence/component_pairs/) | Shared-horizon forward and reverse CAMELS fits, controlled synthetic pair fits, acceptance checks and fingerprints |
| [evidence/failure/](evidence/failure/) | Matched original, filtered, sensitivity and alignment results, as well as the filter settings and inspection audit |
| [evidence/sources/](evidence/sources/) | The pre-experiment CAMELS review and findings |
| [derived/](derived/) | Independently checked basin timing, the complete plotted time segment, GG strengths and decisions, component matrices and diagnostic summaries |

The inputs include the 30 archived original CAMELS trajectory files. The per-fit
rows preserve the original signs and actual predictor-offset shares. The full
component-pair trajectories and the full controlled signal and alignment archives
remain in the frozen workspaces identified by the origin ledger.

The example is the frozen middle-tertile representative (Bull Creek, USGS
11476600), selected by BFI distance to the full eligible tertile median, with
gauge ID as the original tie-breaker. The displayed window is the first complete
water year in the common timing interior. The paired-lag and BFI plots use all 30
selected gauges. The replay also regenerates six LaTeX table files in the
generated directory. To stage the frozen files anew, copy the scripts into an
empty reproduction directory and pass the original workspace path to
stage_evidence.py.
