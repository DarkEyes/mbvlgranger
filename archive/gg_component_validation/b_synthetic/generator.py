"""Generate a matched, fixed-seed packet experiment without running the estimator."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
FS = CONFIG["sample_rate_hz"]
N = CONFIG["samples"]
INDEX = np.arange(N)
BANDS = CONFIG["bands_hz"]
OPPOSITE = {"low": "high", "high": "low"}


def packets(rng, band):
    width = CONFIG["source_packet_half_width_samples"][band]
    margin = CONFIG["packet_last_center_margin_samples"]
    start, stop = CONFIG["packet_start_range_samples"]
    center = int(rng.integers(start, stop + 1))
    centers = []
    while center <= N - 1 - margin:
        centers.append(center)
        left, right = CONFIG["packet_spacing_range_samples"]
        center += int(rng.integers(left, right + 1))
    result = np.zeros(N)
    for center in centers:
        t = np.arange(-width, width + 1)
        taper = (1 + np.cos(np.pi * t / width)) / 2
        jitter = CONFIG["carrier_relative_jitter"]
        freq = CONFIG["carrier_base_hz"][band] * rng.uniform(1 - jitter, 1 + jitter)
        phase = rng.uniform(0, 2 * np.pi)
        amplitude = rng.uniform(*CONFIG["packet_amplitude_range"])
        result[center + t] = amplitude * taper * np.cos(2 * np.pi * freq * t / FS + phase)
    return result, np.array(centers)


def delayed(source, centers, source_band, target_band):
    widths = CONFIG["source_packet_half_width_samples"]
    rs, rt = widths[source_band], widths[target_band]
    delay = CONFIG["target_minus_source_center_lag_samples"]
    target_centers = centers + delay
    source_knots = np.r_[0, (centers[:, None] + [-rs, rs]).ravel(), N - 1 - delay]
    target_knots = np.r_[1, (target_centers[:, None] + [-rt, rt]).ravel(), N - 1]
    assert np.all(np.diff(source_knots) > 0) and np.all(np.diff(target_knots) > 0)
    mapping = np.interp(INDEX, target_knots, source_knots)
    active = np.any(abs(INDEX[:, None] - target_centers) < rt, axis=1)
    lo = np.floor(mapping[1:]).astype(int)
    hi = np.ceil(mapping[1:]).astype(int)
    assert np.all(lo >= 0) and np.all(hi < INDEX[1:])
    assert np.all(np.diff(mapping[1:]) > 0)
    assert np.all(INDEX[1:] - mapping[1:] <= CONFIG["alignment_horizon_samples"])
    y = np.zeros(N)
    y[1:] = np.interp(mapping[1:], INDEX, source)
    assert np.allclose(y[~active], 0, atol=1e-14)
    np.testing.assert_allclose(mapping[active, None] - centers[np.argmin(abs(INDEX[active, None] - target_centers), axis=1), None],
                               ((INDEX[active] - target_centers[np.argmin(abs(INDEX[active, None] - target_centers), axis=1)]) * (rs/rt))[:, None],
                               atol=1e-12)
    mapping[0] = np.nan
    return y, mapping, active


def energy_fraction(signal):
    centered = signal - np.mean(signal)
    power = abs(np.fft.rfft(centered))**2
    power[1:-1] *= 2
    f = np.fft.rfftfreq(len(signal), d=1 / FS)
    total = power.sum()
    return {name: power[(f >= lo) & (f <= hi)].sum() / total for name, (lo, hi) in BANDS.items()} | {
        "peak_hz": f[np.argmax(power)], "mean_square": np.mean(centered**2)}


def array_digest(signals):
    h = sha256()
    for name, array in sorted(signals.items()):
        a = np.ascontiguousarray(array)
        h.update(name.encode() + b"\x00" + a.dtype.str.encode() + b"\x00")
        h.update(a.tobytes())
    return h.hexdigest()


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cohort, strata in CONFIG["cohorts"].items():
        for sb, tb, count in strata:
            for index in range(1, count + 1):
                name = f"{cohort}_{sb}_{tb}_{index:02}"
                seed = CONFIG["seed_start"] + len(rows)
                x_main_rng, donor_rng, x_alt_rng, y_alt_rng, noise_rng = (
                    np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5))
                x_main, x_centers = packets(x_main_rng, sb)
                donor, centers = packets(donor_rng, sb) if cohort == "independent" else (x_main, x_centers)
                y_main, mapping, active = delayed(donor, centers, sb, tb)
                trim = CONFIG["timing_trim_samples"]
                assert not np.any(active[:trim]) and not np.any(active[-trim:])
                assert not np.any(x_main[:trim]) and not np.any(x_main[-trim:])
                for signal, main_band in ((x_main, sb), (y_main, tb)):
                    spec = energy_fraction(signal)
                    assert spec[main_band] > .85 and spec[OPPOSITE[main_band]] < .01
                    assert BANDS[main_band][0] <= spec["peak_hz"] <= BANDS[main_band][1]
                x_other, _ = packets(x_alt_rng, OPPOSITE[sb])
                y_other, _ = packets(y_alt_rng, OPPOSITE[tb])
                a = CONFIG["opposite_band_background_amplitude"]
                x_noise, y_noise = noise_rng.normal(0, CONFIG["independent_white_noise_sd"], (2, N))
                x_nuisance, y_nuisance = a*x_other+x_noise, a*y_other+y_noise
                data = dict(x=x_main+x_nuisance, y=y_main+y_nuisance, x_main=x_main, y_main=y_main,
                            x_nuisance=x_nuisance, y_nuisance=y_nuisance, active=active, mapping=mapping,
                            x_centers=x_centers, donor_centers=centers)
                np.savez_compressed(out / f"{name}.npz", **data)
                rows.append(dict(case_id=name, cohort=cohort, profile_source=sb, profile_target=tb,
                                 seed=seed, shared_realization=cohort != "independent",
                                 x_packets=len(x_centers), donor_packets=len(centers),
                                 active_samples=int(active.sum()), input_sha256=array_digest(data)))
    inventory = pd.DataFrame(rows)
    assert inventory.groupby("cohort").size().eq(30).all() and inventory.seed.nunique() == 90
    return inventory


if __name__ == "__main__":
    generate(HERE / "inputs").to_csv(HERE / "input_fingerprints.csv", index=False)
