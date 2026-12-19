# MB-VLGC as a model selection framework

This folder holds the method, the experiments, and the saved results of the paper version of 19 December 2026,
"Multi-Band Variable-Lag Granger Causality: A Model Selection Framework over Fixed, Time-Varying, and Band-Specific
Delays". The folder adds to the repository. It changes no other file.

## The method in short

For the question "does X cause Y?", the framework compares four prediction models of Y.

| Model | Predictors |
|---|---|
| H0 | the past of Y |
| H1 | H0 and fixed lags of X (the standard Granger test) |
| H2 | H0 and X shifted by one time-varying delay |
| H3 | H0 and each frequency band of X shifted by its own time-varying delay |

- **Choice.** The framework chooses the simplest model among H1, H2, and H3 whose prediction error on the first half
  of the record is within one standard error of the best model.
- **Test.** The framework tests the chosen model against H0 on the second half of the record.
- **Both-directions rule.** If the standard Granger test says yes in both directions, then H1 is removed for this
  pair, and the decision uses H2 and H3 only.
- **Input.** The user gives the maximum delay only. Bands from the user are an option.

```python
from mbvlgc_ms7 import mbvlgc_pair
r = mbvlgc_pair(x, y, fs=1.0, hmax=60)          # x, y: one-dimensional arrays; hmax: maximum delay in samples
r["flag_fwd"], r["reported_fwd"]                # decision and reported model for "x causes y"
r["flag_rev"], r["reported_rev"]                # decision and reported model for "y causes x"
```

`mbvlgc_ms7.py` is the final method. It imports helper functions from `mbvlgc_ms.py`, `mbvlgc_ms3.py`,
`mbvlgc_ms4.py`, `mbvlgc_v2.py`, `mbvlgc_v3.py`, and `mbvlgc_direction.py`. These files are unchanged copies of the
development files, so that every saved decision can be reproduced exactly.

## Measures

`pair_scores_summary.txt` starts with the definition of every measure. In short, a causal pair has a correct answer
if the method says yes for the true direction and no for the reverse direction. A false claim is a yes in at least
one direction of an unrelated pair. Precision, recall, and the F1 score use these counts.

## Reproduce the tables from the saved results (seconds, no long run)

| Output | Command | Time |
|---|---|---|
| All scores of the simulation, CAMELS, and the single pairs | `python rescore_pairs.py` | 5 s |
| The table rows of the paper | `python make_paper_tables.py` | 5 s |

Both commands run from this folder with no path to edit. They read the saved results listed below.

## Run the experiments again

| Experiment | Command | Time | Result file |
|---|---|---|---|
| Simulation, 420 pairs, all Python methods | `python run_final_sim.py`, then `python summarize_final_sim.py` | about 1 hour on 2 cores | `final_sim/final_sim.csv` |
| CAMELS, 60 basins of the second cohort | `python run_camels_new.py` | about 1 hour on 2 cores | `camels_new/camels_new.csv` |
| CAMELS, 30 basins of the first cohort | `python run_ms7_small.py`, `python run_pc.py camels` | about 1 hour on 2 cores | `ms7/camels.csv`, `pc/camels.csv` |
| River pairs | `python run_river_pilot.py potomac_2018.txt 01638500 01646500 48` | minutes | `river/` |
| R baselines (VLGC, TE, VLTE) | `python export_vl_run.py full`, then `Rscript vl_run/run_vl.R` | about 1.5 hours with four parts | `vl_run/vl_results_all.csv` |
| Bands of H3 | `python run_bands.py` | 5 min | `bands/bands.csv` |
| Small case for the test per band | `python run_bandcase.py` | 5 min | `bandcase/bandcase.csv` |
| EEG showcase | `python run_eeg_showcase.py` | 5 min | `eeg_showcase/eeg_showcase.csv` |

The running times are measurements or estimates from one machine. The long runs save partial results and continue
after a stop.

## Data that are not in this folder

- **CAMELS.** The 30 basin inputs of the first cohort come from `real_world_camels` in this repository. The 60 basins
  of the second cohort (`camels_new60.csv`) need the CAMELS source files in `camels_new/source/`.
- **Rivers.** The discharge files of the United States Geological Survey go to `river/`.
- **EEG.** The EDF files of the PhysioNet EEG Motor Movement/Imagery data set go to `eeg_showcase/inputs/`.
- **R baselines.** `export_vl_run.py` writes the input series to `vl_run/data/`.

## Requirements

- Python with NumPy, SciPy, and pandas. PCMCI+ needs `tigramite` (version 5.2.8.1 was used).
- A C compiler (`gcc`). The online alignment compiles a small C function at the first call.
- R with `VLTimeCausality` (0.1.5) and `RTransferEntropy` (0.2.21) for the three R baselines.

## Honest limits

- The claims hold for records of 4000 samples or more and a coupling of at least 0.5 in the simulation.
- On CAMELS, the framework makes no claim in 22 of 90 basins.
- The band results of the EEG showcase are exploratory. The design of the test per band for bands from the user was
  chosen after a first run. Both analyses are kept in `eeg_showcase/`.
- `run_final_sim.py` also records a Python port of Variable-Lag Granger (column `vlg`). The paper does not use this
  column. The paper uses the R package.
