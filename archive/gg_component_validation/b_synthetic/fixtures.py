"""Check diagonal parity and signed directional component indexing before batches."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from component_pairs import ComponentPairs  # noqa: E402
from generator import BANDS, FS  # noqa: E402


def check():
    adapter = ComponentPairs()
    notebook = adapter.namespace["FrequencyBandVLGranger"]()
    rng = np.random.default_rng(914128)
    x = rng.normal(size=512)
    y = np.r_[0., 0., x[:-2]] + .05 * rng.normal(size=len(x))
    xf, yf = adapter.filter(x, FS, BANDS), adapter.filter(y, FS, BANDS)
    checked = []
    for band, edges in BANDS.items():
        expected = notebook.single_band_vl_granger(x, y, FS, tuple(edges), alpha=.05,
                                                   gamma=.5, max_lag=3, auto_lag=False, allow_neg_lag=True)
        row, trace, _ = adapter.evaluate(xf, yf, band, band, 3, 45, FS, "samples")
        assert row["fit_status"] == "ok" and expected["analysis_success"]
        assert row["native_enhanced"] == expected["causality"]
        for key, ref in (("ftest", "f_statistic"), ("p_val", "p_value"), ("BIC_diff_ratio", "bic_ratio")):
            np.testing.assert_allclose(row[key], expected[ref], rtol=0, atol=0)
        np.testing.assert_array_equal(trace["hybrid"], expected["full_vl_result"]["following_result"]["opt_index_vec"])
        assert row["n_obs"] == len(x) - 3
        assert row["anchor_samples"] == 2 and row["ccf_delay"] == 2
        assert row["dtw_library_window"] == 3 and not row["negative_anchor_fallback"]
        checked.append(f"{band} notebook diagonal: identical F, p, BIC ratio, decision and lag trajectory")
    # The matching stream is deliberately in different dictionary slots. Wrong
    # component indexing would use distinct white-noise distractors.
    u = rng.normal(size=len(x))
    v = rng.normal(size=len(x))
    source = {"low": x, "high": u}
    target = {"low": v, "high": y}
    forward, traces, _ = adapter.evaluate(source, target, "low", "high", 3, 45, FS, "samples")
    reverse, reversed_trace, _ = adapter.evaluate(target, source, "high", "low", 3, 45, FS, "samples")
    assert forward["fit_status"] == reverse["fit_status"] == "ok"
    assert forward["anchor_samples"] == forward["ccf_delay"] == 2
    assert reverse["anchor_samples"] == reverse["ccf_delay"] == -2 and reverse["negative_anchor_fallback"]
    assert forward["characteristic_samples"] > 0 and reverse["characteristic_samples"] == -2
    assert reverse["mean_lag_seconds"] == -.008
    assert np.min(traces["effective_x_offsets"]) >= 0 and np.min(reversed_trace["effective_x_offsets"]) == 0
    assert np.all(reversed_trace["hybrid"] == -2) and np.all(reversed_trace["effective_x_offsets"][:, 0] == 0)
    checked.append("Distinct-slot cross-pair and swapped inputs recover +2/-2 samples, 2/250 s magnitude")
    row, trace, _ = adapter.evaluate({"low": np.zeros(len(x))}, target, "low", "high", 3, 45, FS, "samples")
    assert row["fit_status"] == "failed" and not row["fit_attempted"] and not trace
    checked.append("Constant source gives explicit failure before fitting")
    result = dict(status="pass", notebook_fits=2, wrapped_fits=4, rejected_before_fit=1, assertions=checked)
    (HERE / "fixture_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    check()
