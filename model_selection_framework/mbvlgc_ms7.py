"""Name of the final method during the development (both-directions rule, 19 December 2026).

The method now lives in one stand-alone file, mbvlgc.py. This file only forwards to it, so that the
experiment scripts that import mbvlgc_ms7 keep working. Before the change, the outputs of mbvlgc.py were
compared with the outputs of the development version of this file (commit 6b3e03e) on six pairs, and every
output was identical. The development files (mbvlgc_ms.py, mbvlgc_ms3.py, mbvlgc_ms4.py, mbvlgc_v2.py, and
mbvlgc_direction.py) stay in this folder for the older experiment scripts.
"""
from mbvlgc import N_SURR, Q, WINDOWS, _direction, granger_standard, max_order, mbvlgc_pair  # noqa: F401
