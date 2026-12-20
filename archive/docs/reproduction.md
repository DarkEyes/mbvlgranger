# Reproduction instructions

The review snapshot represents the 18 December 2026 manuscript. Use Python 3.12.3 and `requirements.txt`; full baseline reproduction also uses R 4.5.1 and the package versions recorded in each configuration. All commands below run from the repository root and write only to fresh temporary destinations. They replay saved evidence with isolated acceptance fixtures where indicated.

```sh
out=$(mktemp -d)
python synthetic-benchmark/verify_batch1.py "$out/batch1"
python synthetic-benchmark/historical-sensitivity/regenerate_metrics.py "$out/historical.json"
python synthetic-benchmark/frozen-filter-ablation/frozen_filter_ablation.py score synthetic-benchmark/frozen-filter-ablation/run "$out/filter"
python synthetic-benchmark/a3-diagnostics/regenerate_metrics.py --out "$out/a3"
python camels-a5/replay.py --output "$out/a5"
python camels_pcmciplus/summarize.py camels_pcmciplus/configuration_ledger.json camels_pcmciplus/native "$out/pcmci"
python real_world_classics/verify.py real_world_classics/results
python eeg_physionet/verify.py eeg_physionet/results --archive-only
python lag_recovery_controlled/test_extraction.py
python -m pytest -q -rxX tests
python test_package_integrity.py
python test_pre_pypi.py
python verify_release.py
```

For distribution checks, install setuptools and wheel locally or supply `--build-python` with a Python that has both available. The core tests preserve one documented expected failure for nominal F calibration on independent data.

The synthetic distribution ZIP contains 300 exact synthetic MAT inputs and archived historical decisions. Two private path literals in unused notebook demonstration cells were normalized. Its original and distribution digests are separately recorded in `synthetic-benchmark/release_archive.json`. The original sealed ZIP and notebook remain in the research workspace. Release-specific checksum adaptations distinguish the distribution artifact from the original freeze. `docs/archive-origins.json` records original file checksums and `docs/redactions.json` records changed or omitted path-bearing records. The PCMCI+ comparator ZIP contains only exact original decision, fit and band-summary members; CSV values and native 90-fit graph arrays are preserved. The EEG archive-only verifier checks official input fingerprints from the published checksum manifest and all available saved timing/decision evidence. Its full verification mode checks actual EDF bytes.

## Data acquisition and authorized full-fit reproduction

The original fit, preparation and reproduction scripts are retained as historical execution records. To reproduce all fits, use the corresponding closed research workspace, staged input manifests, and exact original notebook (SHA-256 in each configuration). Full re-execution may require the original research layout, R libraries and source snapshots. All input hashes must match before fitting. Review acceptance uses the archive-only commands above.

| Dataset | Input acquisition and full execution record |
| --- | --- |
| Synthetic / GG / PCMCI+ | [Frozen benchmark input manifest, seeds and baseline scripts](../synthetic-benchmark/README.md). Complete fitted and failed decisions in the ZIP; [archive index](archive-index.md) lists earlier protocols. |
| Classics | R `datasets::faithful`, R `lmtest::ChickEgg`, [SAS Series J numeric data](https://support.sas.com/documentation/onlinedoc/ets/ex_code/132/ariex03.html). The three previously published classical inputs in `data/` match their frozen SHA-256 hashes. Original archived MAT/CSV inputs are checked by the frozen [preparation script](../real_world_classics/prepare.py). The reviewed result inputs and alignment evidence contain standardized values from the published classical series. [Original run guide](../real_world_classics/reproduction.md). |
| CAMELS | [CAMELS-US data record](https://zenodo.org/records/15529996), verify the frozen cohort, standardized prepared members and original archive hash in the [PCMCI+ ledger](../camels_pcmciplus/configuration_ledger.json). Stage the authorized original `research/frozen/CAMELS_final_results_review.zip` for estimator replay. [CAMELS frozen protocol](../real_world_camels/final_execution/protocol.md), [PCMCI+ guide](../camels_pcmciplus/reproduction.md). |
| EEG | [PhysioNet EEG Motor Movement/Imagery v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/), ODC Attribution License; S001–S010 R01/R02. Verify the [official checksums](../eeg_physionet/inputs/SHA256SUMS.txt). Obtain the legacy source derivative separately for the historical provenance check. [Original run guide](../eeg_physionet/reproduction.md). |

The public distribution excludes CAMELS staged arrays, GG input matrices and original data archive; EEG EDF files, staged time series, and compiled platform binaries; private transmission receipts, personal paths, local caches and credentials. The original archives, diagnostics, failures and skipped-configuration records remain available in the private research workspace. The original fit commands document historical execution and require its frozen dependencies. Reviewers can verify the manuscript from the released result records.
