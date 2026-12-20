# PhysioNet resting EEG

[Report](report.md) · [Configuration](config.json) · [Protocol](protocol.md) · [Derived results](results/) · [Original reproduction](reproduction.md).

Native 160-Hz R01/R02 recordings from S001–S010. Primary horizon 19 samples and regression order 3, signed detection; historical 250-Hz derivative only establishes source provenance. All reverse, nominal null, surrogate and sensitivity rows are preserved. The review package contains the official EDF checksum manifest, derived scores, CCF and offset traces, and figures. Raw/staged EEG is obtained from PhysioNet. Use `verify.py results --archive-only` from this directory for the saved-record verification, or the root command in [review reproduction](../docs/reproduction.md). Full verification with EDF files checks their bytes; full fits use the original research workspace.
