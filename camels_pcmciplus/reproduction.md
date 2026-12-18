# Reproduce the CAMELS PCMCI+ comparison

Run from the workspace root with the existing Python environment and frozen CAMELS review ZIP. The configuration ledger records the input archive SHA-256, each staged member and standardized matrix SHA-256, the 90-job schedule, the dependency versions and the runner checksum. The runner checks these before estimating. Each basin is fitted once per representation, with both directions returned in the same graph.

## Regenerate the tables from saved results

This command reads the 90 saved native PCMCI+ outputs and the archived GG and VLGC decisions.

```sh
PYTHONDONTWRITEBYTECODE=1 venv/bin/python camels_pcmciplus/summarize.py \
  camels_pcmciplus/configuration_ledger.json camels_pcmciplus/native \
  /tmp/camels-pcmciplus-tables
```

## Reproduce the fits in a fresh destination

Use a fresh directory name for native outputs. The execution ledger links the output directory to the frozen schedule by checksum. The numerical environment was Python 3.12 with Tigramite 5.2.8.1, NumPy 2.2.6, SciPy 1.15.3 and pandas 2.2.3.

```sh
PYTHONDONTWRITEBYTECODE=1 venv/bin/python camels_pcmciplus/run.py run \
  camels_pcmciplus/configuration_ledger.json /tmp/camels-pcmciplus-native

PYTHONDONTWRITEBYTECODE=1 venv/bin/python camels_pcmciplus/summarize.py \
  camels_pcmciplus/configuration_ledger.json /tmp/camels-pcmciplus-native \
  /tmp/camels-pcmciplus-reproduced-tables
```

## Output conventions

- Each native NPZ contains the graph, p-value and signed partial-correlation matrices, a PC1 parent mask and JSON run metadata. Axes are source, target and lag in days, with variables ordered precipitation, streamflow.
- The cross-lag statistics CSV includes every positive lag for both cross-variable directions. Rows labeled “PC1 screening” retain the phase-1 values of lags excluded before the MCI skeleton. Rows labeled “MCI skeleton” report the values returned for candidate adjacencies in the second phase.
- The contemporaneous CSV includes one record per fit and preserves both matrix positions. A blank graph mark means no adjacency. The p-values describe adjacencies and the graph marks encode orientation.
- The basin decisions CSV uses a blank decision for an unavailable output. A recorded false decision comes from an available method output.
- The coverage CSV records fit status, timings, warnings, target support under the native test cutoff and the counts of lagged parents carried beyond PC1.
