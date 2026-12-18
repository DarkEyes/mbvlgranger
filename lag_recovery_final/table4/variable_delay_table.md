# Variable-delay trajectory recovery

| Archived condition and lag output | Carrier | Full-record MAE, MB / broadband | Holding-interval MAE, MB / broadband |
|---|---:|---:|---:|
| Frozen variable · hybrid | 10 Hz | 21.44 / 14.29 | 24.45 / 16.84 |
| Frozen variable · hybrid | 40 Hz | 10.21 / 12.26 | 15.04 / 14.09 |
| Frozen variable · hybrid | 80 Hz | 11.38 / 11.44 | 15.38 / 11.77 |
| Frozen variable · first predictor | 10 Hz | 11.88 / 9.81 | 14.88 / 12.34 |
| Frozen variable · first predictor | 40 Hz | 4.08 / 7.76 | 8.90 / 9.59 |
| Frozen variable · first predictor | 80 Hz | 3.25 / 6.96 | 7.25 / 7.27 |
| Frozen variable · raw ±25 diagnostic | 10 Hz | 15.44 / 13.78 | 17.29 / 15.94 |
| Frozen variable · raw ±25 diagnostic | 40 Hz | 5.60 / 9.62 | 10.29 / 10.96 |
| Frozen variable · raw ±25 diagnostic | 80 Hz | 6.52 / 7.92 | 12.70 / 9.43 |
| Matched abrupt · raw ±25 diagnostic | 10 Hz | 13.16 / 14.39 | 16.31 / 17.78 |
| Matched abrupt · raw ±25 diagnostic | 40 Hz | 7.86 / 10.29 | 14.53 / 17.69 |
| Matched abrupt · raw ±25 diagnostic | 80 Hz | 8.15 / 8.58 | 15.50 / 16.20 |
| Gradual · raw ±25 diagnostic | 10 Hz | 12.94 / 12.05 | 14.91 / 15.23 |
| Gradual · raw ±25 diagnostic | 40 Hz | 7.74 / 8.91 | 13.46 / 15.44 |
| Gradual · raw ±25 diagnostic | 80 Hz | 7.52 / 7.81 | 12.99 / 12.48 |

All entries are in samples, averaged equally across contributing realizations on shared valid targets. Frozen holds keep the source index constant, so their true delay ramps. Matched abrupt and gradual holds have the same flat, 50-sample non-base plateau. The common ±25 raw-path diagnostic runs DTW for both signs of the anchor and has full eligible coverage. This diagnostic configuration differs from the deployed notebook. The accompanying CSV gives contributing counts, coverage and bootstrap intervals for both estimates and their paired difference.
