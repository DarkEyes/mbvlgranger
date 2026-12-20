# MB-VLGC as a model selection framework

This folder holds the method, the experiment scripts, and the saved results of the paper "Multi-Band Variable-Lag
Granger Causality: A Model Selection Framework over Fixed, Time-Varying, and Band-Specific Delays". This file is the
manual.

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

## Manual

### 1. Setup

- The method is one file, `mbvlgc.py`. It needs NumPy and SciPy only, and it reads no other file. Hence, you can copy
  this file into any project.
- Install the packages: `python3 -m pip install numpy scipy`, or `python3 -m pip install -r requirements.txt` for the experiment scripts too.
- A C compiler (`gcc`) is optional. With a compiler, the method compiles one small C function at the first call.
  Without a compiler, the method uses a Python version of the same function, which gives the same result and runs slower.
- In Google Colab, one cell is enough:

```python
!git clone https://github.com/Teddy50060/mbvlgranger
%cd mbvlgranger/model_selection_framework
from mbvlgc import mbvlgc_pair
```

- On Windows, write `python` in place of `python3` in every command of this manual.

### 2. Quick start

```python
import numpy as np
from mbvlgc import mbvlgc_pair

rng = np.random.default_rng(0)
x = rng.standard_normal(4000)
y = np.r_[np.zeros(20), x[:-20]] + rng.standard_normal(4000)   # x causes y with a delay of 20 samples

r = mbvlgc_pair(x, y, fs=1.0, hmax=60)
print(r["flag_fwd"], r["reported_fwd"])            # True H2    "x causes y", with one time-varying delay
print(r["flag_rev"], r["reported_rev"])            # False H0   no claim for "y causes x"
print(np.median(r["delay_path_fwd"][2000:]))       # 20.0       the estimated delay in samples
```

This call takes about three seconds on one processor core. The command `python3 mbvlgc.py` runs the same example.

### 3. Inputs

| Argument | Meaning | Default |
|---|---|---|
| `x`, `y` | Two series of equal length, sampled at the same times. With fewer than 128 samples, H3 is not available, and the framework chooses between H1 and H2 (Section 8). | required |
| `hmax` | The maximum delay in samples. This is the only choice that the user must make. | 25 |
| `fs` | The sampling rate. It only sets the unit of the bands. With `fs=160`, a band `(4, 8)` means 4 to 8 Hz. | 1.0 |
| `seed` | The random seed of the shifted copies in the test. | 0 |
| `bands` | Optional bands from the user as a list of `(low, high)` in the unit of `fs`. `None` marks an open end. | octave bands |
| `band_test` | If `True`, the framework also runs the test per band (Section 6). | `False` |
| `p_value` | If `True`, the framework also returns a p value per direction (Section 7). The decisions do not change. | `False` |
| `n_shifts` | The number of shifted copies of X for the p value of H2 and H3. The smallest p value is 1 / (`n_shifts` + 1). | 99 |

**How to choose `hmax`.** Set `hmax` to the longest delay that is plausible for the system, in samples. If you
compare with other methods, then give every method the same maximum delay.

### 4. Outputs

`mbvlgc_pair` returns a dictionary. Keys that end in `_fwd` answer "does x cause y?". Keys that end in `_rev` answer
"does y cause x?".

| Key | Meaning |
|---|---|
| `flag` | The decision: `True` means yes at level 0.05. |
| `selected` | The model that the framework chose on the first half of the record: `H1`, `H2`, or `H3`. |
| `reported` | The chosen model if the decision is yes, and `H0` if the decision is no. |
| `gain` | The share of the squared prediction error of H0 that the chosen model removes on the second half. |
| `delay_path` | The delay of H2 at every sample, in samples, estimated from past data only. |
| `bands` | The bands of H3, if H3 is the chosen model. |
| `tested_bands`, `band_p` | With `band_test=True`: the tested bands and one p value per band (Section 6). |
| `p_value` | With `p_value=True`: the p value of the chosen model against H0 (Section 7). |
| `granger_p` | The p value of the standard Granger test on the whole record. |
| `h1_both` (no suffix) | `True` if the standard Granger test says yes in both directions. Then H1 was removed for this pair. |

### 5. How to read the answer

| `flag_fwd` | `flag_rev` | Reading |
|---|---|---|
| `True` | `False` | x causes y. |
| `False` | `True` | y causes x. |
| `True` | `True` | A relation in both directions. This is correct for a system with feedback. Otherwise, the direction is unknown. |
| `False` | `False` | No claim. |

- **The model.** `H1` means that fixed lags describe the relation. `H2` means one delay that can change over time.
  `H3` means a separate delay per frequency band.
- **The delay.** Use `delay_path` to see how the delay changes over time. We checked this output for `H2` only.

### 6. Bands from the user and the test per band

```python
eeg_bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]        # delta, theta, alpha, beta, low gamma in Hz
r = mbvlgc_pair(x, y, fs=160.0, hmax=19, bands=eeg_bands, band_test=True)
m = len(r["tested_bands_fwd"])
for band, p in zip(r["tested_bands_fwd"], r["band_p_fwd"]):
    print(band, "passes" if p <= 0.05 / m else "does not pass")
```

- **Question of the test.** "Does this band improve the prediction beyond the other bands?"
- **Rule.** A band passes if its p value is at most 0.05 divided by the number of tested bands.
- **With bands from the user.** The test covers every band of the user for every positive decision.
- **With the default octave bands.** The test covers the bands of H3 and runs only if H3 is the chosen model.
- **Time.** The test adds between a few seconds and one minute per pair.
- **Caution.** The set in `bands` can contain a band without a relation. Use the test per band before you name a
  band. A band next to a band with a relation can pass, because the filters are not sharp.

### 7. P value

Many users of Granger causality need a p value. The option `p_value=True` adds the outputs `p_value_fwd` and
`p_value_rev`.

```python
r = mbvlgc_pair(x, y, fs=1.0, hmax=60, p_value=True)
print(r["p_value_fwd"], r["p_value_rev"])          # 0.01 0.15   for the example of Section 2
```

- **What it tests.** The p value compares the chosen model (`selected`) with H0. A small p value means that X improves
  the prediction of Y.
- **H1.** The p value is the p value of the standard Granger F test (the same number as `granger_p`).
- **H2 and H3.** The statistic is the out-of-sample statistic of the decision. The framework computes it for
  `n_shifts` shifted copies of X. A shifted copy is X moved in a circle by a random number of samples. The p value is
  (1 + the number of copies that reach the statistic of the real X) / (`n_shifts` + 1).
- **Resolution.** With the default of 99 copies, the smallest p value is 0.01. With `n_shifts=999`, it is 0.001.
  The running time grows with `n_shifts`.
- **The decision does not change.** The option runs after the decision, with its own random numbers. It changes no
  other output. `flag` keeps the test of the paper with 19 copies. Hence, `flag` and `p_value` can disagree when the
  p value is close to 0.05. The results of the paper use `flag` and do not use this option.
- **Without the option,** the function returns exactly the outputs of the paper version.

### 8. Limits

- The framework uses the first half of the record for the choice and the second half for the test. Hence, it needs a
  longer record than a method with one test on the whole record.
- **Short records.** The bands of H3 need at least 128 samples. For a shorter record, the framework chooses between H1
  and H2 (H2 only under the both-directions rule). The results of the paper use records of 272 samples or more, so this
  rule does not touch them.
- **Shortest record.** At least 30 rows must remain for the fits after the start of the record is set aside. The
  shortest record that runs has 42, 44, 50, 60, and 106 samples for `hmax` = 3, 5, 10, 20, and 60. A shorter record
  stops with a message that says so.
- **What to expect from a short record.** In a small test on unrelated pairs, the rate of pairs with a false claim
  stayed near 10% from 50 to 200 samples, which is the rate of two tests at level 0.05. The chance to find a true
  relation falls with the length. H1 uses at most one lag per 20 samples, so a fixed delay of d samples needs a
  record of about 20 d samples. For a delay that changes over time, use a record of thousands of samples.
- A cause with a dominant periodic component does not allow a decision on the direction.
- The framework analyzes one pair of series. It does not handle hidden common drivers.

## Files of the method

- **`mbvlgc.py`** is the method in one stand-alone file. It reads no other file.
- **The other `mbvlgc_*.py` files** are helper files of the experiment scripts. Some of them read the CAMELS runner in
  `archive/real_world_camels/final_execution`. Hence, the experiment scripts run inside this repository only.

## Measures

`pair_scores_summary.txt` starts with the definition of every measure. In short, a causal pair has a correct answer
if the method says yes for the true direction and no for the reverse direction. A false claim is a yes in at least
one direction of an unrelated pair. Precision, recall, and the F1 score use these counts.

## Reproduce the tables from the saved results (seconds, no long run)

| Output | Command | Time |
|---|---|---|
| All scores of the simulation, CAMELS, and the single pairs | `python3 rescore_pairs.py` | 5 s |
| The table rows of the paper | `python3 make_paper_tables.py` | 5 s |

Both commands run from this folder with no path to edit. They read the saved results listed below.

## Run the experiments again

| Experiment | Command | Time | Result file |
|---|---|---|---|
| Simulation, 420 pairs, all Python methods | `python3 run_final_sim.py`, then `python3 summarize_final_sim.py` | about 1 hour on 2 cores | `final_sim/final_sim.csv` |
| CAMELS, 60 basins of the second cohort | `python3 run_camels_new.py` | about 1 hour on 2 cores | `camels_new/camels_new.csv` |
| CAMELS, 30 basins of the first cohort | `python3 run_ms7_small.py`, `python3 run_pc.py camels` | about 1 hour on 2 cores | `ms7/camels.csv`, `pc/camels.csv` |
| River pairs | `python3 run_river_pilot.py potomac_2018.txt 01638500 01646500 48` | minutes | `river/` |
| R baselines (VLGC, TE, VLTE) | `python3 export_vl_run.py full`, then `Rscript vl_run/run_vl.R` | about 1.5 hours with four parts | `vl_run/vl_results_all.csv` |
| Bands of H3 | `python3 run_bands.py` | 5 min | `bands/bands.csv` |
| Small case for the test per band | `python3 run_bandcase.py` | 5 min | `bandcase/bandcase.csv` |
| EEG showcase | `python3 run_eeg_showcase.py` | 5 min | `eeg_showcase/eeg_showcase.csv` |

The running times are measurements or estimates from one machine. The long runs save partial results and continue
after a stop.

## Data

Every experiment runs from a clone of the repository. No download is needed.

- **CAMELS.** Nothing to download. The prepared files of all 90 basins are in
  `archive/real_world_camels/final_execution/inputs/`. Each file holds the daily precipitation and the daily discharge
  of one basin from 1989-10-01 to 2009-09-30.
- **CAMELS from the raw data.** To rebuild the prepared files, download CAMELS-US, version 1.2
  ([Zenodo record 15529996](https://zenodo.org/records/15529996)), and run
  `python3 prepare_camels.py <folder of the raw download>`. The script reads two text files per basin, checks the
  values, and writes the prepared files. For two basins, we checked that the script gives exactly the files that the
  experiments of the first cohort used.
- **Rivers.** Nothing to download. The two discharge files of the United States Geological Survey (USGS) are in
  `river/`, as downloaded on 18 December 2026 from the USGS National Water Information System
  (https://waterdata.usgs.gov/nwis). The script reads these raw files directly.
    - `potomac_2018.txt`: discharge every 15 minutes in 2018 at the sites 01638500 (Point of Rocks) and 01646500
      (Little Falls).
    - `yellowstone_2019.txt`: discharge every 15 minutes from April to October 2019 at the sites 06191500 (Corwin
      Springs) and 06192500 (near Livingston).
- **EEG.** Nothing to download. `eeg_showcase/F1_FC1.npz` holds the two channels that the showcase uses, F1 and FC1,
  for the 20 recordings (subjects S001 to S010, runs R01 and R02), in microvolts.
- **EEG from the raw data.** Download the 20 EDF files of the
  [PhysioNet EEG Motor Movement/Imagery data set](https://physionet.org/content/eegmmidb/1.0.0/) into
  `eeg_showcase/inputs/`, and run `python3 run_eeg_showcase.py prepare`. With the EDF files in place, the script reads
  them directly.
- **R baselines.** `export_vl_run.py` writes the input series of all pairs to `vl_run/data/`.

## Requirements

- **The method.** Python with NumPy and SciPy. A C compiler (`gcc`) is optional and makes the method faster.
- **The experiment scripts.** Also pandas. PCMCI+ needs `tigramite` (version 5.2.8.1 was used).
- R with `VLTimeCausality` (0.1.5) and `RTransferEntropy` (0.2.21) for the three R baselines.

## Limits of the reported results

- The claims hold for records of 4000 samples or more and a coupling of at least 0.5 in the simulation.
- On CAMELS, the framework makes no claim in 22 of 90 basins.
- The band results of the EEG showcase are exploratory. The design of the test per band for bands from the user was
  chosen after a first run. Both analyses are kept in `eeg_showcase/`.
- `run_final_sim.py` also records a Python port of Variable-Lag Granger (column `vlg`). The paper does not use this
  column. The paper uses the R package.
