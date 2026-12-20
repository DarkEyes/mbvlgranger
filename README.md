# MB-VLGC: Multi-Band Variable-Lag Granger Causality

MB-VLGC answers one question for two time series X and Y: does X cause Y, in the sense that the past of X improves
the prediction of Y? The method chooses the form of the delay between the cause and the effect from the data: a fixed
delay, one delay that varies over time, or one such delay per frequency band.

This repository holds the code, the experiments, and the saved results of the paper "Multi-Band Variable-Lag Granger
Causality: A Model Selection Framework over Fixed, Time-Varying, and Band-Specific Delays" by Chakattrai
Sookkongwaree, Tattep Lakmuang, and Chainarong Amornbunchornvej.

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
- **Short records.** H3 needs at least 128 samples. For a shorter record, the framework chooses between H1 and H2.
  The shortest record that runs has about 45 samples for a maximum delay of 5, and about 60 for a maximum delay of 20.

## Install

The method is one file, [`model_selection_framework/mbvlgc.py`](model_selection_framework/mbvlgc.py). It needs NumPy
and SciPy only, and it reads no other file. Hence, you can copy this file into any project.

```sh
git clone https://github.com/Teddy50060/mbvlgranger
cd mbvlgranger/model_selection_framework
python3 -m pip install numpy scipy
```

On Windows, write `python` in place of `python3`.

## Quick start

```python
import numpy as np
from mbvlgc import mbvlgc_pair

rng = np.random.default_rng(0)
x = rng.standard_normal(4000)
y = np.r_[np.zeros(20), x[:-20]] + rng.standard_normal(4000)   # x causes y with a delay of 20 samples

r = mbvlgc_pair(x, y, fs=1.0, hmax=60)             # hmax: the maximum delay in samples, the only required choice
print(r["flag_fwd"], r["reported_fwd"])            # True H2    "x causes y", with one time-varying delay
print(r["flag_rev"], r["reported_rev"])            # False H0   no claim for "y causes x"
print(np.median(r["delay_path_fwd"][2000:]))       # 20.0       the estimated delay in samples
```

This call takes about three seconds on one processor core. The command `python3 mbvlgc.py` runs the same example.

## How to read the answer

| `flag_fwd` | `flag_rev` | Reading |
|---|---|---|
| `True` | `False` | x causes y. |
| `False` | `True` | y causes x. |
| `True` | `True` | A relation in both directions. This is correct for a system with feedback. Otherwise, the direction is unknown. |
| `False` | `False` | No claim. |

- **The model.** `reported_fwd` and `reported_rev` give the model of each claim. `H1` means that fixed lags describe
  the relation. `H2` means one delay that can change over time. `H3` means a separate delay per frequency band.
- **The delay.** `delay_path_fwd` gives the delay of H2 at every sample.

## P value

Many users of Granger causality need a p value. The option `p_value=True` adds one p value per direction.

```python
r = mbvlgc_pair(x, y, fs=1.0, hmax=60, p_value=True)
print(r["p_value_fwd"], r["p_value_rev"])          # 0.01 0.15   for the example above
```

- **What it tests.** The p value compares the chosen model (`selected_fwd`, `selected_rev`) with H0, the model that
  uses the past of Y only. A small p value means that X improves the prediction of Y.
- **H1.** The p value is the p value of the standard Granger F test.
- **H2 and H3.** The framework computes the statistic of the chosen model for 99 shifted copies of X. A shifted copy
  is X moved in a circle by a random number of samples, which breaks its relation to Y in time. The p value is
  (1 + the number of copies that reach the statistic of the real X) / 100. Hence, the smallest p value is 0.01.
- **Finer p values.** `n_shifts=999` gives a smallest p value of 0.001. The running time grows with `n_shifts`.
- **The decision does not change.** The option changes no other output. `flag_fwd` and `flag_rev` keep the test of
  the paper, which uses 19 shifted copies. Hence, a flag and a p value can disagree when the p value is close to 0.05.
  The results of the paper use the flags.
- **Time.** The example takes about 6 seconds with the option, instead of about 3 seconds.

## Manual and experiments

The [manual](model_selection_framework/README.md) covers the rest:

- [Inputs](model_selection_framework/README.md#3-inputs) and [outputs](model_selection_framework/README.md#4-outputs)
  of `mbvlgc_pair`.
- [Bands from the user and the test per band](model_selection_framework/README.md#6-bands-from-the-user-and-the-test-per-band).
- [Limits](model_selection_framework/README.md#8-limits) of the method.
- [How to rebuild the tables of the paper](model_selection_framework/README.md#reproduce-the-tables-from-the-saved-results-seconds-no-long-run)
  from the saved results in seconds.
- [How to run the experiments again](model_selection_framework/README.md#run-the-experiments-again), and where the
  [data](model_selection_framework/README.md#data) come from. The repository holds all data that the experiments need.

## Layout of the repository

| Folder | Content |
|---|---|
| [`model_selection_framework`](model_selection_framework) | The method, the experiment scripts, the saved results of all methods, and the manual. |
| [`archive`](archive) | Input files of the experiment scripts: the simulated data, the classic data sets, and the CAMELS runner. The method does not need this folder. |

## License

See [LICENSE](LICENSE).
