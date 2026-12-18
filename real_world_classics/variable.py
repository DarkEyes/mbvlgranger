"""Run the authoritative notebook on the frozen classic inputs and audit the fitted alignments."""
import argparse
from itertools import product
from pathlib import Path
import sys
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import f as f_dist
from statsmodels.stats.multitest import multipletests

from prepare import CFG, NOTEBOOK, ROOT, digest
sys.path.insert(0, str(ROOT / "mb_vlgc_search_sensitivity"))
from common import coordinates, invoke, load, recorder, timing  # noqa: E402


DIRECTIONS = ("forward", "reverse")


class Experiment:
    def __init__(self, out):
        if digest(NOTEBOOK) != CFG["notebook_sha256"]:
            raise ValueError("Authoritative notebook digest mismatch")
        import json
        notebook = json.loads(NOTEBOOK.read_text())["cells"]
        cells = CFG["notebook_cells"]
        self.ns = load({str(i): "".join(notebook[i]["source"]) for i in cells}, cells)
        self.traces = recorder(self.ns)
        self.out = out
        self.inputs = pd.read_csv(out / "inputs.csv")
        self.alpha = CFG["alpha"]
        self.gamma = CFG["gamma"]
        (out / "alignment").mkdir(exist_ok=True)

    def staged(self):
        for rec in self.inputs.itertuples(index=False):
            path = self.out / "inputs" / rec.filename
            assert digest(path) == rec.input_sha256
            d = pd.read_csv(path, float_precision="round_trip").to_numpy()
            assert d.shape == (rec.n, 2) and np.isfinite(d).all()
            yield rec.case, rec.variant, CFG["cases"][rec.case], d

    def diagnostics(self, trace, case, identifier, signed):
        fit, anchor, raw, radius, x, y, _ = trace
        following = fit["following_result"]
        selected = following["opt_index_vec"]
        mean = following["opt_delay"]
        p = fit["max_lag"]
        if not np.isfinite([fit["ftest"], fit["p_val"], fit["BIC_diff_ratio"], mean]).all():
            raise ValueError("Nonfinite fit diagnostics")
        if p < 1 or fit["model_H1"].model.rank != 2 * p + 1 or fit["model_H1"].df_resid <= 0:
            raise ValueError("Rank-deficient regression or nonpositive residual degrees of freedom")
        assert anchor["allow_negative"] == signed
        assert (np.abs(selected) <= anchor["horizon"]).all()
        if anchor["lag"] < 0:
            np.testing.assert_array_equal(selected, np.full(len(y), anchor["lag"]))
            assert raw is None
        if not signed:
            assert (selected >= 0).all()
        counts = timing(selected, mean, p, fit, anchor, x)
        rows, source = coordinates(selected, mean, p)
        ccf_support = max(case["horizons"])
        lag_grid = np.arange(-anchor["horizon"] if signed else 0, anchor["horizon"] + 1)
        interior = np.arange(ccf_support, len(y) - ccf_support)
        ccf = np.array([np.corrcoef(y[interior], x[interior - lag])[0, 1] for lag in lag_grid])
        if not np.isfinite(ccf).all():
            raise ValueError("Invalid fixed-lag CCF on common target support")
        best = min(range(len(lag_grid)), key=lambda i: (-abs(ccf[i]), abs(lag_grid[i]), lag_grid[i]))
        peak = np.abs(ccf)
        local = (peak >= np.r_[-np.inf, peak[:-1]]) & (peak >= np.r_[peak[1:], -np.inf])
        rivals = local & (peak >= peak[best] - .01) & (np.abs(lag_grid - lag_grid[best]) >= 2)
        offsets = rows[:, None] - source
        ix = np.arange(len(y))
        warped_index = ix if mean < 0 else ix - selected
        warped_index_pre_shift = warped_index.copy()
        if mean != 0:
            warped_index = np.r_[warped_index[1:], -1]
        np.savez_compressed(
            self.out / "alignment" / f"{identifier}.npz",
            source=x, target=y, selected_lag=selected, dtw_raw=np.array([]) if raw is None else raw,
            target_rows=rows, source_rows=source, effective_offsets=offsets,
            aligned_source=following["nX"], aligned_source_rows=warped_index_pre_shift,
            shifted_source_rows=warped_index, native_ccf=anchor["values"],
            ccf_lags=lag_grid, ccf_on_common_support=ccf, ccf_rival=rivals,
            residual_h0=fit["model_H0"].resid, residual_h1=fit["model_H1"].resid,
            coefficients_h0=fit["model_H0"].params, coefficients_h1=fit["model_H1"].params,
        )
        units = case["units_per_sample"]
        q25, med, q75 = np.quantile(selected, [.25, .50, .75])
        return dict(
            status="ok", error="", alpha=self.alpha, gamma=self.gamma,
            regression_order=p, p_value=fit["p_val"],
            p_survival=f_dist.sf(fit["ftest"], p, fit["model_H1"].df_resid),
            f_stat=fit["ftest"], bic_h0=fit["BIC_H0"], bic_h1=fit["BIC_H1"],
            bic_ratio=fit["BIC_diff_ratio"], bic_ratio_flag=fit["XgCsY"],
            ordinary_bic_flag=fit["XgCsY_BIC"], f_flag=fit["XgCsY_ftest"],
            enhanced_flag=fit["XgCsY"] or fit["XgCsY_ftest"], df_den=int(fit["model_H1"].df_resid),
            anchor_samples=anchor["lag"], anchor_r=anchor["corr"],
            anchor_boundary=abs(anchor["lag"]) == anchor["horizon"],
            fallback=anchor["lag"] < 0, dtw_radius=radius, lag_mean_samples=mean,
            lag_median_samples=med, lag_q25_samples=q25, lag_q75_samples=q75,
            lag_iqr_samples=q75 - q25, lag_mean_unit=mean * units,
            lag_median_unit=med * units, lag_iqr_unit=(q75 - q25) * units,
            ccf_lag_samples=lag_grid[best], ccf_lag_unit=lag_grid[best] * units, ccf_r=ccf[best],
            ccf_target_rows=len(interior), ccf_rivals=int(rivals.sum()),
            ccf_boundary=abs(lag_grid[best]) == anchor["horizon"], calendar_unit=case["calendar_unit"],
            **counts,
        )

    def native(self, key, case, d, horizon, direction, signed, partition):
        x, y = d.T if direction == "forward" else d[:, ::-1].T
        bands = case["partitions"].get(partition)
        fs = case["sampling_rate"]
        hz = None if bands is None else {b: tuple(np.asarray(edges) * fs) for b, edges in bands.items()}
        prefix = f"{'_'.join(key)}_{horizon}_{direction}_{partition}_{'signed' if signed else 'nonnegative'}"
        keys = dict(case=key[0], variant=key[1], horizon=horizon, direction=direction,
                    search="signed" if signed else "nonnegative", role="detection" if signed else "timing",
                    partition=partition, input_rows=len(d), sampling_rate=fs)
        start = perf_counter()
        fits = []
        result = {}
        notices = ""
        try:
            result, notices = invoke(
                self.ns, self.traces, x, y, fs, bands=hz, max_lag=horizon,
                alpha=self.alpha, gamma=self.gamma, combination_method=CFG["vlgc"]["combination"],
                adaptive_lag=CFG["vlgc"]["adaptive_lag"], noise_aware=CFG["vlgc"]["noise_aware"],
                allow_neg_lag=signed, filter_method=CFG["vlgc"]["filter"],
            )
            summaries = list(result["band_results"].itertuples()) if bands else [None]
            members = bands if bands else {"broadband": [0, .5]}
            for (band, edges), trace, summary in zip(members.items(), self.traces, summaries, strict=True):
                row = self.diagnostics(trace, case, f"{prefix}_{band}", signed)
                if summary is not None:
                    expected = np.array([summary.f_stat, summary.p_value, summary.bic_ratio])
                    np.testing.assert_array_equal(expected, [row["f_stat"], row["p_value"], row["bic_ratio"]])
                    assert summary.significant_individual == row["enhanced_flag"]
                else:
                    assert bool(result["overall_causality"]) == row["bic_ratio_flag"]
                    assert result["detected_lag"] == row["lag_mean_samples"]
                fits.append(keys | dict(band=band, low_cycles_per_sample=edges[0],
                                        high_cycles_per_sample=edges[1]) | row)
            values = [r["p_value"] for r in fits]
            for row, adjusted in zip(fits, multipletests(values, method="holm")[1], strict=True):
                row.update(holm_p=adjusted, holm_flag=adjusted <= self.alpha)
            outcome = dict(status="ok", error="", decision=bool(result["overall_causality"]) if bands
                           else fits[0]["enhanced_flag"],
                           native_wrapper_flag=bool(result["overall_causality"]),
                           native_p=result["combined_p_value"], valid_bands=len(values) if bands else 0)
        except (ValueError, AssertionError, KeyError) as error:
            message = f"{type(error).__name__}: {error}"
            fits = [keys | dict(band=b, status="failed", error=message) for b in (bands or ["broadband"])]
            outcome = dict(status="failed", error=message)
        elapsed = perf_counter() - start
        print(prefix, outcome["status"], outcome["error"], notices, f"{elapsed:.3f} s", flush=True)
        return keys | outcome | dict(warnings=notices, elapsed_s=elapsed), fits

    def run(self, stage):
        runs, fits = [], []
        partitions = ("broadband",) if stage == "broadband" else ("primary", "separated")
        for name, variant, case, d in self.staged():
            for horizon, partition in product(case["horizons"], partitions):
                searches = [(direction, True) for direction in DIRECTIONS]
                if case["nonnegative_variant"] == variant:
                    searches.append(("forward", False))
                for direction, signed in searches:
                    decision, rows = self.native((name, variant), case, d, horizon, direction, signed, partition)
                    runs.append(decision)
                    fits.extend(rows)
        pd.DataFrame(runs).to_csv(self.out / f"vl_{stage}_decisions.csv", index=False)
        pd.DataFrame(fits).to_csv(self.out / f"vl_{stage}_fits.csv", index=False)

    def cross(self):
        cross = CFG["cross_band"]
        screening, output = [], []
        filter_bank = self.ns["FrequencyBandVLGranger"]()
        observer = self.ns["VLGrangerCausality"]

        class FixedOrderWithHorizon(observer):
            def following_relation_analysis(self, Y, X, time_lag_window=None, lag_window=.2, allow_neg_lag=True):
                return super().following_relation_analysis(Y, X, self.search_horizon, lag_window, allow_neg_lag)

        for name, variant, case, d in self.staged():
            if variant != case["variants"][0]:
                continue
            fs = case["sampling_rate"]
            bands = case["partitions"][cross["partition"]]
            f, powers = signal.periodogram(d, detrend="linear", axis=0)
            responses, filtered, shares = [], {}, {}
            for band, edges in bands.items():
                low, high = edges
                mask = (f >= low) & (f <= high)
                shares[band] = powers[mask].sum(axis=0) / powers.sum(axis=0)
                sos, actual_low, actual_high = filter_bank.design_bandpass_filter(low * fs, high * fs, fs)
                np.testing.assert_allclose([actual_low, actual_high], np.array(edges) * fs, atol=1e-12, rtol=0)
                _, response = signal.sosfreqz(sos, worN=4096)
                responses.append(np.abs(response)**2)
                arrays = [filter_bank.apply_bandpass_filter(a, low * fs, high * fs, fs) for a in d.T]
                assert all(info["success"] for _, info in arrays)
                filtered[band] = np.column_stack([a for a, _ in arrays])
            a, b = responses
            overlap = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
            cycles = min(edges[0] for edges in bands.values()) * len(d)
            pass_power = min(np.min(share) for share in shares.values()) >= cross["minimum_band_power_share_per_series"]
            pass_cycles = cycles >= cross["minimum_cycles_at_low_edge"]
            pass_overlap = overlap <= cross["max_filter_response_overlap"]
            eligible = pass_power and pass_cycles and pass_overlap
            screening.append(dict(case=name, variant=variant, n=len(d), partition=cross["partition"],
                                  x_low_power=shares["low"][0], y_low_power=shares["low"][1],
                                  x_high_power=shares["high"][0], y_high_power=shares["high"][1],
                                  filter_overlap=overlap, slow_cycles=cycles, power_pass=pass_power,
                                  cycles_pass=pass_cycles, overlap_pass=pass_overlap, eligible=eligible))
            print(name, "cross eligibility", eligible, shares, cycles, overlap, flush=True)
            if not eligible:
                continue
            for horizon, direction, trim in product(case["horizons"], DIRECTIONS,
                                                     (0, cross["endpoint_trim_samples"])):
                results = []
                for source_band, target_band in product(bands, repeat=2):
                    ix = slice(trim, -trim if trim else None)
                    src, tgt = (0, 1) if direction == "forward" else (1, 0)
                    x, y = filtered[source_band][ix, src], filtered[target_band][ix, tgt]
                    key = f"{name}_{variant}_{horizon}_{direction}_cross_{trim}_{source_band}_{target_band}"
                    index = dict(case=name, variant=variant, direction=direction, horizon=horizon,
                                 trim_per_end=trim, input_rows=len(x), source_band=source_band,
                                 target_band=target_band, diagonal=source_band == target_band)
                    self.traces.clear()
                    fit = FixedOrderWithHorizon()
                    fit.search_horizon = horizon
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        try:
                            fit.analyze_causality(y, x, max_lag=cross["regression_order"], alpha=self.alpha,
                                                  gamma=self.gamma, auto_lag=False, allow_neg_lag=True)
                            assert len(self.traces) == 1
                            row = self.diagnostics(self.traces[0], case, key, True)
                        except (ValueError, AssertionError, KeyError) as error:
                            row = dict(status="failed", error=f"{type(error).__name__}: {error}")
                    row["warnings"] = " | ".join(dict.fromkeys(str(w.message) for w in caught))
                    print(key, row["status"], row["error"], row["warnings"], flush=True)
                    results.append(index | row)
                if all(row["status"] == "ok" for row in results):
                    adjusted = multipletests([row["p_value"] for row in results], method="holm")[1]
                    for row, p in zip(results, adjusted, strict=True):
                        row.update(holm_p=p, holm_flag=p <= self.alpha)
                output.extend(results)
        pd.DataFrame(screening).to_csv(self.out / "cross_screening.csv", index=False)
        if output:
            pd.DataFrame(output).to_csv(self.out / "cross_fits.csv", index=False)
        else:
            pd.DataFrame(columns=["case", "variant", "direction", "horizon", "trim_per_end",
                                  "source_band", "target_band", "status"]).to_csv(
                                      self.out / "cross_fits.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=["broadband", "bands", "cross"])
    args = parser.parse_args()
    experiment = Experiment(args.out)
    if args.stage == "cross":
        experiment.cross()
    else:
        experiment.run(args.stage)
