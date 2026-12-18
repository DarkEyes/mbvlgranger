# MB-VLGC CAMELS-US review archive

Start with [camels_protocol.md](camels_protocol.md) for the proposal and the P1–P5 decision criteria. [Findings](findings.md) covers recovered progress, verified data and items open at approval. [Execution](execution.md) gives the runnable preparation steps and the proposed post-approval analysis command and output schema.

| File | Contents |
| --- | --- |
| [proposed_config.json](proposed_config.json) | Machine-readable settings proposed for review |
| [literature.md](literature.md) | Original literature and its connection to the design |
| [Data manifest](evidence/data_manifest.json) | File hashes, source identity and 1,342 validated member entries |
| [Basin eligibility](evidence/basin_eligibility.csv) and [summary](evidence/eligibility_summary.json) | All 671 gauges, inclusion flags, exclusion reasons, sparsity, coverage and cohort sizes |
| [Implementation probe](evidence/implementation_probe.json), [prepared-data checks](evidence/prepared_verification.json) and [audit parity](evidence/source_and_audit_parity.json) | Filter cutoffs, DTW resources, array verification, seasonal variance and source snapshots |
| [Filter response](evidence/filter_response.png), [cohort](evidence/sparsity_and_attributes.png), [raw](evidence/raw_signals.png) and [filtered examples](evidence/filtered_signals.png) | Descriptive figures |
| [Preparation script](prepare_camels.py), [array verifier](verify_prepared.py) and [implementation inspection](inspect_implementation.py) | Runnable data preparation and descriptive checks |
| [Advisor proposal](sources/advisor_proposal.pdf) and [prior protocol](sources/protocol_original.md.txt) | Original materials and design history |

The archive includes small public attribute and membership tables, source notes, and snapshots of the relevant notebook cells. The forcing and discharge ZIP and staged daily arrays are external. Use the existing verified local dataset or the official download listed in [execution.md](execution.md).

Author review and advisor approval are pending. No CAMELS model or comparative temporal alignment was fitted.
