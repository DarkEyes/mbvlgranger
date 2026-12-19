# Multi-band variable-lag Granger causality (MB-VLGC)

**ECML-PKDD review snapshot · 18 December 2026 · v0.1.4**

This repository accompanies the consolidated review manuscript. It contains the evaluated Python estimator, archived decisions and configurations, and archive-only reproduction scripts. The study compares detection scores and component-specific retrospective timing, with exploratory component-pair analysis.

## Getting started

Use Python 3.12.3 and the pinned numerical dependencies. From the repository root:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

To analyze a supplied equal-length, regularly sampled source `x` and target `y` with the evaluated AO synthetic multi-frequency settings:

```python
from mbvlgranger import vlf_granger

result = vlf_granger(
    x, y, fs=250, max_lag=25,
    bands={"low": (1, 20), "middle": (20, 60), "high": (60, 100)},
    alpha=0.05, gamma=0.5, allow_neg_lag=True,
    adaptive_lag=False, noise_aware=False,
    combination_method="fisher", filter_method="butter_zerophase",
)
```

An invocation fits the supplied pair. The archive verification commands below only score saved decisions and use deterministic acceptance fixtures. `vlf_granger` takes source first; `VLGrangerCausality.analyze_causality` takes target first. The existing notebook callable defaults are retained. The evaluated settings above explicitly select the signed, AO, nonadaptive, noise-aware-off route. The original `mbvl_granger` and `quick_mbvlgranger` public names now delegate to the evaluated dispatcher with these detection defaults. Legacy v0.1.3 files, settings and demos are preserved in Git history at commit `5f3d9ec`. The earlier data-generation and evaluation utilities remain historical; the archive replay scripts reproduce the manuscript tables.

## Evaluated configurations

| Study | Sampling and horizon | Regression and decision |
| --- | --- | --- |
| Synthetic (Tables 1–5) | 250 Hz; 25 samples or `round(0.20*N)` scaled single-component | Historical HC and AO; broadband BIC ratio, banded Fisher |
| Old Faithful | 1 sample per eruption step, completion-indexed 271 rows; 4/8 steps | AO; signed enhanced broadband and Fisher MB |
| Gas Furnace | 1/9 Hz (one sample every **9 seconds**), 296 rows; 6/12 samples | AO; signed enhanced broadband and Fisher MB |
| Chicken–Egg (appendix) | 1 sample/year, 54 levels or 53 differences; 3/6 years | AO; signed enhanced broadband and Fisher MB; retrospectively excluded from main table |
| CAMELS-US | 1 sample/day; 5 days high, 45 days low/broadband and shared sensitivity | fixed `p=3`; primary enhanced OR across both bands; Fisher and strict broadband sensitivity |
| PhysioNet resting EEG | **160 Hz native**; 19 samples primary, 8/32 sensitivity | fixed `p=3`; S001 `p=8` sensitivity; enhanced broadband and Fisher MB |

All lags are in samples, or steps/days as appropriate. Classic frequency partitions are specified in cycles/sample and converted using each sampling rate. CAMELS uses cycles/day; EEG and synthetic bands use Hz. See [method and configuration](docs/method.md) for edge clipping, regression, decision and optional nonnegative characterization. The [examples](examples/configured_pair.py) use the actual furnace and synthetic clocks. The full notebook includes historical demonstrations, including superseded EEG preprocessing; its evaluated cells are pinned in the release record.

## Archive-only reproduction

Start with [reproduction and data access](docs/reproduction.md) and the [manuscript crosswalk](docs/review-crosswalk.md). See the [review checks](docs/review-checks.md) for acceptance results, the documented historical nominal-F calibration failure and release provenance. The principal archived packages are:

- [Synthetic benchmark, GG/PCMCI+ baselines and sensitivity](synthetic-benchmark/README.md)
- [CAMELS A5 timing, component and GG evidence](camels-a5/README.md) and [PCMCI+ supplement](camels_pcmciplus/README.md)
- [Corrected classics](real_world_classics/README.md) and [resting EEG](eeg_physionet/README.md)
- [Historical and unsuccessful configurations](docs/archive-index.md)

Source cells 3, 5 and 7 are the exact evaluated definitions, loaded without running notebook experiments. The signed search is the detection route. Nonnegative search is an optional characterization setting for an independently established direction. Results describe retrospective fitted associations and selected alignments. The nominal F/Fisher flags, reverse controls and estimated offsets require the qualifications in the manuscript.

Raw CAMELS and EEG inputs are acquired from their cited datasets under their respective data terms. The released evidence is derived output, ledgers and checksums. The original sealed research artifacts are retained for authorized full-run reproduction. The review snapshot has been authorized for repository publication. Manuscript submission/reviewer access arrangements are separate.

## Model selection framework (19 December 2026)

The folder [`model_selection_framework`](model_selection_framework/README.md) holds the version of MB-VLGC that selects among the standard Granger model, one time-varying delay, and one time-varying delay per frequency band, together with its experiments and saved results. It adds to this repository and changes none of the files above. Its README is the manual of this version.

```python
from mbvlgc import mbvlgc_pair                  # one stand-alone file: model_selection_framework/mbvlgc.py
r = mbvlgc_pair(x, y, fs=1.0, hmax=60)          # hmax: the maximum delay in samples, the only required choice
r["flag_fwd"], r["reported_fwd"]                # decision and model for "x causes y"
r["flag_rev"], r["reported_rev"]                # decision and model for "y causes x"
```
