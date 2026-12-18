"""Evaluate named, already prepared components with the frozen CAMELS adapter."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAMELS = ROOT / "real_world_camels/final_execution"
sys.path.insert(0, str(CAMELS))
import runner as frozen  # noqa: E402

NOTEBOOK = ROOT / "bandpass-granger.ipynb"
BANDS = ("low", "high")


class ComponentPairs:
    """Select source and target independently, retaining the estimator's native fit."""

    def __init__(self):
        self.namespace = frozen.load_notebook(NOTEBOOK)
        self.last_native = None
        owner = self
        base = self.namespace["VLGrangerCausality"]

        class Observer(base):
            def analyze_causality(self, *args, **kwargs):
                result = super().analyze_causality(*args, **kwargs)
                owner.last_native = result
                return result

        self.namespace["VLGrangerCausality"] = Observer

    def filter(self, values, fs, bands, order=4):
        filter_bank = self.namespace["FrequencyBandVLGranger"]()
        results = {}
        for name, edges in bands.items():
            filtered, info = filter_bank.apply_bandpass_filter(values, *edges, fs, order)
            if not info["success"] or not np.allclose(info["actual_frequencies"], edges, atol=1e-12, rtol=0):
                raise ValueError(f"Band {name}: invalid filter result or effective edges")
            results[name] = filtered
        return results

    def evaluate(self, source, target, source_band, target_band, horizon, trim, fs, unit):
        x = np.asarray(source[source_band], dtype=float)
        y = np.asarray(target[target_band], dtype=float)
        row = dict(source_band=source_band, target_band=target_band, lag_unit=unit,
                   sampling_rate=fs, regression_order=int(frozen.ORDER), alpha=.05, gamma=.5,
                   horizon=horizon, timing_trim=trim, signed_search=True, inclusive_dtw=True,
                   fit_attempted=False)
        if x.ndim != 1 or x.shape != y.shape or trim < horizon or len(x) <= max(2*trim, 3*frozen.ORDER+1):
            return row | dict(fit_status="failed", error="Invalid shape or common support"), {}, None
        if any(not np.isfinite(a).all() or np.ptp(a) == 0 for a in (x, y)):
            return row | dict(fit_status="failed", error="Nonfinite or constant component"), {}, None
        self.last_native = None
        fit, trace = frozen.fit(self.namespace, y, x, horizon, trim)
        row.update(fit, fit_attempted=True, input_rows=len(x))
        if trace:
            native = self.last_native
            following = native["following_result"]
            short, full = native["model_H0"], native["model_H1"]
            trace.update(aligned_source=following["nX"], residual_h0=short.resid, residual_h1=full.resid,
                         coefficients_h0=short.params, coefficients_h1=full.params)
            row.update(native_follower_score=following["foll_val"], native_absolute_ccf=following["opt_corr"],
                       df_numerator=frozen.ORDER, df_denominator=int(full.df_resid))
            row["first_effective_source_at_target_share"] = np.mean(trace["effective_x_offsets"][:, 0] == 0)
            row["all_effective_source_at_target_share"] = np.mean(trace["effective_x_offsets"] == 0)
            row["mean_lag_seconds"] = row["characteristic_days"] / fs if unit == "samples" else row["characteristic_days"] * 86400
        try:
            reference, curve = frozen.correlation_reference(y, x, horizon, trim)
            row.update(reference, reference_status="ok")
        except ValueError as error:
            curve = None
            row.update(reference_status="failed", reference_error=str(error))
        if unit == "samples":
            row = {key.replace("_days", "_samples"): value for key, value in row.items()}
            if curve is not None:
                curve = curve.rename(columns={"lag_days": "lag_samples"})
        return row, trace, curve
