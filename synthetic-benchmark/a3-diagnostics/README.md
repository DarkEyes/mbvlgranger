# A3 synthetic diagnostics

Run the scoring replay with Python 3.12 or later. The replay uses the standard library and reads the archived predictions and band p-values.

```sh
python3 synthetic-benchmark/a3-diagnostics/regenerate_metrics.py --out /tmp/mbvlgc-a3-replay
```

The script checks the evidence SHA-256 manifest, regenerates Table 5, recomputes the two aggregation rules, and reproduces decision metrics and paired disagreements. Replaying the archived evidence performs zero model fits.

## Matched narrow-band lag characterization

[Configuration](lag/configuration.json) records the matched signed and nonnegative $H=20$ searches, requested and effective bands, common valid interval, estimator settings, and sealed source hashes. [Archived characteristic lags](lag/archived_characteristic_lags.csv) contains the 180 realization-level means used in [approved Table 5](lag/approved_table5.csv). The absolute error for a realization is the absolute difference between its characteristic lag and the inserted lag. Both quantities are summarized as mean and sample SD across all 30 realizations. [Frozen input hashes](lag/input_hashes.csv)

The characteristic means were checked directly against the sealed trajectory exports in `research/frozen/mb_vlgc_fixed_lag_review.zip` in the development checkout. That archive preserves the exact trajectories, fit diagnostics, notebook definitions and original analysis scripts.

## Controlled multi-band sensitivity

The [configuration](multiband/configuration.json) records signed and nonnegative MB-VLGC-AO on 60 multi-frequency positives and 150 independent controls with a common three-band decomposition and $H=25$. [Input hashes](multiband/input_hashes.csv) · [1,260 nominal band p-values](multiband/band_pvalues.csv) · [840 archived case decisions](multiband/case_decisions.csv) · [Metrics](multiband/metrics.csv) · [Paired disagreements](multiband/paired_disagreements.csv)

The two aggregation rules use the same three nominal F-test p-values per case and search mode. With signed search, Fisher and Bonferroni yield specificities of 64/150 and 65/150. Both detect all 60 positives. The headline benchmark routes controls through broadband BIC, so its comparison with this diagnostic changes both routing and the control decision rule. The nominal threshold does not establish calibration after data-dependent alignment.

The development checkout preserves the original execution and scoring scripts at `a3_multiband_sensitivity/run.py` and `a3_multiband_sensitivity/summarize.py` alongside the run logs and failure ledger. Signed search and Fisher aggregation remain the defaults for the banded detection protocol.
