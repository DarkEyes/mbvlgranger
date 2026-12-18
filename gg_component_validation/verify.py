"""Check final evidence without model fits or modifications to frozen evidence."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A = HERE / "a_gg"
B = HERE / "b_synthetic"
C = HERE / "c_camels"


def read(path):
    return pd.read_csv(path, dtype={"gauge_id": str, "case_id": str}, float_precision="round_trip")


def verify():
    frozen = json.loads((B / "pre_fit_freeze.json").read_text())
    assert all(sha256((B / k).read_bytes()).hexdigest() == v for k, v in frozen.items())
    var = read(A / "model_fits.csv")
    assert len(var) == 240 and var.fit_attempted.all() and var.status.eq("ok").all()
    assert var.max_root.ge(1).sum() == 1
    grid = read(A / "native_spectrum_parity.csv")
    assert grid.check.eq("all_native_grid_samples").sum() == 60
    assert grid.loc[grid.check.eq("all_native_grid_samples"), "count"].sum() == 180000
    assert grid.max_abs_difference.max() < 1e-10
    a_s = read(A / "synthetic_band_results.csv")
    a_c = read(A / "camels_band_results.csv")
    assert len(a_s) == 1260 and len(a_c) == 180
    assert len(read(A / "synthetic_bc_points.csv.gz")) == 210 * 49
    assert a_s.query("direction == 'X_to_Y'").mb_p_value.notna().all()
    assert a_c.mb_primary_p_val.notna().all()
    # Independent trapezoidal check for the representative full model, no fitted work.
    f = read(A / "curves/01644000.csv.gz")
    for a in a_c.query("case_id == '01644000'").itertuples():
        x = f.f_cycles_per_sample.to_numpy()
        suffix = 'x_to_y' if a.direction == 'P_to_Q' else 'y_to_x'
        y = f[f"gg_{suffix}"].to_numpy()
        grid_interior = (x > a.lower + 1e-12) & (x < a.upper - 1e-12)
        x2 = np.r_[a.lower, x[grid_interior], a.upper]
        y2 = np.r_[np.interp(a.lower, x, y), y[grid_interior], np.interp(a.upper, x, y)]
        total = np.diff(x2) @ (y2[1:] + y2[:-1]) / (2 * (a.upper - a.lower))
        np.testing.assert_allclose(a.standard_gg_mean, total, atol=1e-12, rtol=0)
    synthetic = read(B / "fits.csv")
    assert len(synthetic) == 360 and synthetic.fit_attempted.sum() == 360
    assert not synthetic.duplicated(["case_id", "source_band", "target_band"]).any()
    assert synthetic.fit_status.eq("ok").all() and synthetic.n_obs.eq(2045).all()
    expected = {("cross", "intended"): 11, ("cross", "unintended"): 62,
                ("independent", "independent"): 74, ("same", "intended"): 30, ("same", "unintended"): 51}
    assert synthetic.groupby(["cohort", "truth"]).native_enhanced.sum().to_dict() == expected
    np.testing.assert_array_equal(synthetic.bonferroni_p, np.minimum(1, 4 * synthetic.p_val))
    for name, g in synthetic.groupby("case_id"):
        with np.load(B / "trajectories" / f"{name}.npz", allow_pickle=False) as z:
            for row in g.itertuples():
                prefix = f"{row.source_band}_to_{row.target_band}"
                offsets = z[f"{prefix}__effective_x_offsets"]
                lag = z[f"{prefix}__hybrid"]
                assert len(offsets) == row.n_obs and offsets.min() >= 0 and offsets.shape[1] == 3
                np.testing.assert_allclose(lag[z["timing_mask"]].mean(), row.characteristic_samples, atol=1e-12, rtol=0)
    camels = read(C / "fits.csv")
    assert len(camels) == 240 and camels.fit_attempted.sum() == 120
    assert camels.fit_status.eq("ok").all() and camels.n_obs.eq(5842).all()
    expected_camels = {("P_to_Q", "high", "high"): 30, ("P_to_Q", "high", "low"): 8,
                       ("P_to_Q", "low", "high"): 19, ("P_to_Q", "low", "low"): 30,
                       ("Q_to_P", "high", "high"): 30, ("Q_to_P", "high", "low"): 5,
                       ("Q_to_P", "low", "high"): 14, ("Q_to_P", "low", "low"): 30}
    assert camels.groupby(["direction", "source_band", "target_band"]).native_enhanced.sum().to_dict() == expected_camels
    with ZipFile(ROOT / "research/frozen/CAMELS_final_results_review.zip") as archive:
        for gauge, g in camels.groupby("gauge_id"):
            with np.load(C / "trajectories" / f"{gauge}.npz", allow_pickle=False) as z:
                for row in g.itertuples():
                    prefix = f"{row.direction}__{row.source_band}_to_{row.target_band}"
                    offsets = z[f"{prefix}__effective_x_offsets"]
                    lag = z[f"{prefix}__hybrid"]
                    assert offsets.shape == (5842, 3) and offsets.min() >= 0
                    np.testing.assert_allclose(lag[z["timing_mask"]].mean(), row.characteristic_days, atol=1e-12, rtol=0)
                    if row.negative_anchor_fallback:
                        assert np.all(offsets[:, 0] == 0) and np.all(lag == row.anchor_days)
            artifact = ROOT / "real_world_camels/final_execution/results/trajectories" / f"{gauge}.npz"
            assert archive.read(f"results/trajectories/{gauge}.npz") == artifact.read_bytes()
    before, after = (json.loads((HERE / "provenance" / f"{a}.json").read_text()) for a in ("before", "after"))
    assert before == after
    counts = {
        "observed_gg_var_fits": int(var.fit_attempted.sum()),
        "new_gg_bootstrap_fits": 0,
        "synthetic_primary_pair_fits": int(synthetic.fit_attempted.sum()),
        "camels_off_diagonal_pair_fits": int(camels.fit_attempted.sum()),
        "camels_reused_diagonal_fits": int((~camels.fit_attempted).sum()),
        "deterministic_fixture_estimates": 12,
        "primary_estimates_total": 720,
        "preserved_workspace_paths": len(before["accepted"]),
        "preserved_github_checkout_paths": len(before["github"]),
    }
    assert var.fit_attempted.sum() + synthetic.fit_attempted.sum() + camels.fit_attempted.sum() == 720
    print(json.dumps(counts, indent=2))
    print("Verified frozen design, integration, decisions, regression support, trace indexing, and before/after evidence.")


if __name__ == "__main__":
    verify()
