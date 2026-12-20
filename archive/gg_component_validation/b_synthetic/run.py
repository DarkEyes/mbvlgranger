"""Run one frozen two-band experiment, exactly four primary fits per case."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import sosfreqz

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from component_pairs import ComponentPairs, frozen  # noqa: E402
from generator import BANDS, CONFIG, FS, INDEX, OPPOSITE, array_digest, energy_fraction  # noqa: E402

H = CONFIG["alignment_horizon_samples"]
TRIM = CONFIG["timing_trim_samples"]
ORDER = CONFIG["regression_order"]
FILTER_ORDER = CONFIG["filter_order"]
ALPHA = CONFIG["alpha"]


def design_inputs():
    """Verify the generator, configuration, adapter and cases frozen before fitting."""
    expected = json.loads((HERE / "pre_fit_freeze.json").read_text())
    for name, digest in expected.items():
        assert sha256((HERE / name).read_bytes()).hexdigest() == digest, f"Changed prespecification {name}"
    assert json.loads((HERE / "fixture_results.json").read_text())["status"] == "pass"
    assert frozen.ORDER == ORDER


def analyze(record):
    case, cohort = record["case_id"], record["cohort"]
    path = HERE / "inputs" / f"{case}.npz"
    with np.load(path, allow_pickle=False) as bundle:
        arrays = dict(bundle)
    assert array_digest(arrays) == record["input_sha256"]
    est = ComponentPairs()
    components, audit = {}, []
    for role, band in (("x", record["profile_source"]), ("y", record["profile_target"])):
        raw, main, nuisance = (arrays[f"{role}{suffix}"] for suffix in ("", "_main", "_nuisance"))
        components[role] = est.filter(raw, FS, BANDS, FILTER_ORDER)
        main_filtered = est.filter(main, FS, BANDS, FILTER_ORDER)
        nuisance_filtered = est.filter(nuisance, FS, BANDS, FILTER_ORDER)
        for output_band in BANDS:
            np.testing.assert_allclose(components[role][output_band],
                                       main_filtered[output_band] + nuisance_filtered[output_band],
                                       rtol=0, atol=2e-13)
        leaked = main_filtered[OPPOSITE[band]]
        wanted = main_filtered[band]
        nuisance_other = nuisance_filtered[OPPOSITE[band]]
        core = slice(TRIM, -TRIM)
        end = np.r_[0:TRIM, len(raw)-TRIM:len(raw)]
        audit.append(record | dict(role=role, designed_band=band,
                     **{f"raw_{k}": v for k, v in energy_fraction(raw).items()},
                     **{f"main_{k}": v for k, v in energy_fraction(main).items()},
                     **{f"intended_filtered_{k}": v for k, v in energy_fraction(wanted).items()},
                     **{f"opposite_filtered_{k}": v for k, v in energy_fraction(leaked).items()},
                     main_leak_power_vs_intended=float(np.sum(leaked[core]**2) / np.sum(wanted[core]**2)),
                     main_leak_power_vs_opposite_nuisance=float(np.sum(leaked[core]**2) / np.sum(nuisance_other[core]**2)),
                     endpoint_share_main_filtered=float(np.sum(wanted[end]**2) / np.sum(wanted**2)),
                     endpoint_share_main_leakage=float(np.sum(leaked[end]**2) / np.sum(leaked**2)),
                     endpoint_share_observed_intended=float(np.sum(components[role][band][end]**2) /
                                                            np.sum(components[role][band]**2))))
    results, traces = [], {}
    trim_ref = (INDEX >= TRIM) & (INDEX < len(INDEX) - TRIM)
    traces["timing_mask"] = trim_ref
    traces["regression_sample"] = INDEX[ORDER:]
    for sb in BANDS:
        for tb in BANDS:
            evaluation, trace, curve = est.evaluate(components["x"], components["y"], sb, tb, H, TRIM, FS, "samples")
            matched = (sb, tb) == (record["profile_source"], record["profile_target"])
            label = "independent" if cohort == "independent" else "intended" if matched else "unintended"
            row = record | evaluation | dict(truth=label, profile_match=matched)
            name = f"{sb}_to_{tb}"
            if trace:
                traces.update({f"{name}__{key}": value for key, value in trace.items()})
                support = trim_ref[ORDER:]
                rss_gain = trace["residual_h0"]**2 - trace["residual_h1"]**2
                row.update(interior_rss_gain=float(rss_gain[support].sum()),
                           endpoint_rss_gain=float(rss_gain[~support].sum()))
            if curve is not None:
                traces[f"{name}__reference_ccf"] = curve.r.to_numpy()
            if label == "intended" and trace and curve is not None:
                mask = arrays["active"] & trim_ref
                assert mask.sum() == arrays["active"].sum()
                actual = (INDEX - arrays["mapping"])[mask]
                selected = trace["hybrid"][mask]
                effective = trace["effective_x_offsets"][mask[ORDER:], 0]
                w = arrays["y_main"][mask]**2
                hybrid_err = abs(selected - actual)
                ccf_err = abs(row["ccf_delay"] - actual)
                row.update(active_hybrid_mae=float(hybrid_err.mean()), active_ccf_mae=float(ccf_err.mean()),
                           power_weighted_hybrid_mae=float(np.average(hybrid_err, weights=w)),
                           power_weighted_ccf_mae=float(np.average(ccf_err, weights=w)),
                           active_effective_x1_mae=float(abs(effective - actual).mean()),
                           active_signed_bias=float((selected - actual).mean()),
                           active_ground_truth_mean=float(actual.mean()), active_ground_truth_min=float(actual.min()),
                           active_ground_truth_max=float(actual.max()),
                           active_anchor_below_truth_share=float(np.mean(actual > row["anchor_samples"])),
                           active_regression_lag_zero_share=float(np.mean(effective == 0)))
            results.append(row)
    target = HERE / "trajectories" / f"{case}.npz"
    with target.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **traces)
    target.with_suffix(".tmp").replace(target)
    return results, audit


def adjust(group):
    valid = group.fit_status.eq("ok")
    p = group.p_val.where(valid, 1.).to_numpy()
    order = np.argsort(p, kind="stable")
    holm = np.empty(4)
    holm[order] = np.minimum(1, np.maximum.accumulate(np.arange(4, 0, -1) * p[order]))
    return group.assign(nominal_reject=group.p_val.le(ALPHA) & valid,
                        bonferroni_p=np.where(valid, np.minimum(1, 4*p), np.nan),
                        holm_p=np.where(valid, holm, np.nan),
                        bonferroni_reject=(4*p <= ALPHA) & valid, holm_reject=(holm <= ALPHA) & valid)


def response():
    notebook = ComponentPairs().namespace["FrequencyBandVLGranger"]()
    f = np.unique(np.r_[np.linspace(0, FS/2, 2501), np.ravel(list(BANDS.values()))])
    rows = []
    for name, edges in BANDS.items():
        sos, _, _ = notebook.design_bandpass_filter(*edges, FS, FILTER_ORDER)
        _, h = sosfreqz(sos, worN=f, fs=FS)
        power = abs(h)**4
        for freq, gain in zip(f, power, strict=True):
            rows.append(dict(filter_band=name, hz=freq, zero_phase_power_gain=gain))
    pd.DataFrame(rows).to_csv(HERE / "filter_response.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    design_inputs()
    (HERE / "trajectories").mkdir(exist_ok=True)
    inventory = pd.read_csv(HERE / "input_fingerprints.csv")
    assert 4 * len(inventory) == CONFIG["evaluation_fit_limit"]
    results, energy = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for rows, audit in workers.map(analyze, inventory.to_dict("records")):
            results.extend(rows)
            energy.extend(audit)
            print(rows[0]["case_id"], sum(r["fit_attempted"] for r in rows),
                  sum(r["fit_status"] == "ok" for r in rows), flush=True)
    points = pd.DataFrame(results)
    points = pd.concat([adjust(g) for _, g in points.groupby("case_id", sort=False)], ignore_index=True)
    assert len(points) == 360 and points.fit_attempted.sum() <= CONFIG["evaluation_fit_limit"]
    points.to_csv(HERE / "fits.csv", index=False)
    pd.DataFrame(energy).to_csv(HERE / "spectral_audit.csv", index=False)
    response()


if __name__ == "__main__":
    main()
