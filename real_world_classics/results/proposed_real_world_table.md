# Proposed replacement · Classic real-world results

| Dataset (input N) | Direction | GC | GG–BC | GG native | VLGC | MB-VLGC | MB bands flagged |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old Faithful (271) | Duration → following interval | 1 | 1 | 1 | 1 | 1 | 2/2 |
|  | Following interval → duration | 0 | 0 | 0 | 1 | 1 | 2/2 |
| Gas Furnace (296) | Methane feed → outlet CO₂ | 1 | 1 | 1 | 1 | 1 | 1/2 |
|  | Outlet CO₂ → methane feed | 0 | 0 | 0 | 1 | 1 | 2/2 |
| Chicken–Egg (54) | Egg production → chicken population | 1 | 1 | 1 | 0 | 0 | 0/2 |
|  | Chicken population → egg production | 0 | 0 | 0 | 1 | 0 | 0/2 |

A 1 denotes a flag under the method’s own decision rule and 0 denotes no flag. Each direction is evaluated separately. GC is the directional F test on the Schwarz-selected broadband VAR. GG–BC is any interior grid point surviving Bonferroni in the Breitung–Candelon test on that same VAR. GG native uses the archived package’s adjusted any-bin rule. Broadband VLGC uses signed search and the enhanced nominal F-or-BIC-ratio flag. Signed MB-VLGC uses the native Fisher aggregate. Its final column counts the individual bands flagged by nominal F or BIC ratio.

The primary horizons are 4 eruption steps, 6 furnace samples (54 seconds) and 3 years. Old Faithful uses completion indexing of the documented following interval, leaving 271 of the 272 published pairs. The Old Faithful and furnace reverse MB-VLGC flags used the same-row source in the first source regressor throughout. The decision rules describe fitted predictability under different estimators. The underlying data provide a physical input–output direction only for the furnace and a temporal ordering for the indexed geyser intervals.

[Configuration sensitivity](sensitivity.csv) · [Band results](band_comparison.csv) · [Scientific interpretation](../report.md)
