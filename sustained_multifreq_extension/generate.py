"""Prepare standalone, hash-linked inputs and spectral diagnostics before fitting."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
CONFIG = json.loads((ROOT / "config.json").read_text())

SOURCES = [
    "bandpass-granger.ipynb", "synthetic_final/notebook_before.ipynb",
    "synthetic_final/config.json", "synthetic_final/prepare.py",
    "synthetic_final/evaluate_notebook.py", "synthetic_final/dataset_hashes.csv",
    "synthetic_final/data/dataset_metadata.json", "synthetic_final/predictions.csv",
    "synthetic_final/mb_band_regressions_and_lags.csv", "synthetic_revision/generate.py",
    "synthetic_revision/full_benchmark/config.json",
    "synthetic_revision/full_benchmark/run_r.R",
    "synthetic_revision/full_benchmark/r_predictions.csv",
    "gg_differentiation/vlgc_paper_replication/generate.R",
    "gg_differentiation/vlgc_paper_replication/evaluate.R",
    "gg_differentiation/vlgc_paper_replication/additional.R",
    "gg_differentiation/vlgc_paper_replication/additional_pcmci.py",
    "gg_differentiation/vlgc_auto_order/variant.py", "granger_geweke_bc_audit/run.R",
]


def digest(path, method="sha256"):
    return hashlib.new(method, path.read_bytes()).hexdigest()


def canonical_inputs():
    for name in SOURCES:
        destination = ROOT / "sources" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(WORK / name, destination)
    inv = pd.read_csv(ROOT / "sources/synthetic_final/dataset_hashes.csv")
    selected = inv[inv.regime.isin(["random", "multifreq", "multifreq_variable", "variable"])]
    for row in selected.itertuples():
        destination = ROOT / "sources" / row.path
        assert digest(WORK / row.path, "md5") == row.md5
        shutil.copyfile(WORK / row.path, destination)
    return selected.set_index("filename")


def reconstruct(case):
    rng = np.random.RandomState(CONFIG["carrier_seed_base"] + case)
    n = rng.randint(500, 2001)
    t = np.arange(n) / CONFIG["fs"]
    amp, phase, carriers = [], [], []
    x = np.zeros(n)
    for f in CONFIG["frequencies_hz"]:
        amp.append(rng.uniform(.8, 1.2))
        phase.append(rng.uniform(0, 2 * np.pi))
        carrier = amp[-1] * np.sin(2 * np.pi * f * t + phase[-1])
        carriers.append(carrier)
        x += carrier
    nx = .3 * rng.randn(n)
    x += nx
    coeff = [rng.normal() for _ in carriers]
    ny = .3 * rng.randn(n)
    return x, nx, ny, np.array(carriers), np.array(coeff), amp, phase


def seeded(case, turn, stream):
    return np.random.default_rng(np.random.SeedSequence(
        [*CONFIG["schedule_seed_prefix"], case, turn, stream]))


def schedule(n, case, base):
    t = np.arange(n)
    src = t[None, :] - base[:, None]
    total = round(CONFIG["hold_fraction"] * n)
    entry = round(CONFIG["hold_entry_delay_fraction"] * n)
    hold = np.zeros_like(src, dtype=bool)
    schedules = []
    for turn, (left, right) in enumerate(CONFIG["start_windows"]):
        duration = (total // 2, total - total // 2)[turn]
        bounds = np.linspace(int(left * n), int(right * n), 4, dtype=int)
        starts = []
        for i, slot in enumerate(seeded(case, turn, 0).permutation(3)):
            h = int(seeded(case, turn, i + 1).integers(bounds[slot], bounds[slot + 1]))
            q = h - entry
            end = h + duration
            assert 0 <= q < h < end < n and q < src[i, h - 1]
            assert not hold[i, h:end].any()
            starts.append(h)
            src[i, h:end] = q
            hold[i, h:end] = True
            schedules.append(dict(case=case, frequency=CONFIG["frequencies_hz"][i],
                                  round=turn, start=h, end=end, source=q,
                                  duration=duration, entry_delay=entry))
        assert len(set(starts)) == 3
    delay = t - src
    valid = src >= 0
    H = (205*n + 999) // 1000
    assert np.array_equal(valid, t[None, :] >= base[:, None])
    assert np.all((delay[valid] >= 1) & (delay[valid] <= H)) and H <= n // 4
    assert np.array_equal(delay != base[:, None], hold)
    for i, f in enumerate(CONFIG["frequencies_hz"]):
        expected_jumps = [row["start"] - 1 for row in schedules if row["frequency"] == f]
        np.testing.assert_array_equal(np.flatnonzero(np.diff(src[i]) < 0), expected_jumps)
    return src, hold, schedules, H


def contributions(carriers, coeff, source):
    valid = source >= 0
    return np.where(valid, coeff[:, None] * np.take_along_axis(carriers, source, axis=1), 0)


def powers(series, fs):
    """One-sided full-record power including DC, with correct endpoint weights."""
    n = len(series)
    fq = np.fft.rfftfreq(n, 1 / fs)
    power = np.abs(np.fft.rfft(series)) ** 2
    power[1:(-1 if n % 2 == 0 else None)] *= 2
    np.testing.assert_allclose(power.sum() / n**2, np.mean(series**2))
    return fq, power


def spectral_row(case, regime, label, series, freq=None):
    fq, power = powers(series, CONFIG["fs"])
    shares = [power[(fq >= low) & (fq < high)].sum() / power.sum()
              for low, high in CONFIG["effective_bands"]]
    return dict(case=case, regime=regime, signal=label, carrier_hz=freq,
                dc=power[0] / power.sum(), peak_hz=fq[np.argmax(power)],
                peak_non_dc_hz=fq[1 + np.argmax(power[1:])],
                share_10=shares[0], share_40=shares[1], share_80=shares[2],
                outside_bands=1-sum(shares))


def generate():
    inv = canonical_inputs()
    (ROOT / "data").mkdir(exist_ok=True)
    jobs, spectral, holds, delays, parameters = [], [], [], [], []
    base = np.array(CONFIG["base_delays"])
    fs = CONFIG["fs"]
    single = inv[inv.regime == "variable"]
    single.assign(nonbase_fraction=single.hold_duration / single.n).to_csv(
        ROOT / "single_component_reference.csv")
    for case in range(1, 31):
        near = f"multifreq_variable_{case:03d}.mat"
        fixed = f"multifreq_{case:03d}.mat"
        old = loadmat(ROOT / "sources" / inv.loc[near, "path"], simplify_cells=True)
        ref = loadmat(ROOT / "sources" / inv.loc[fixed, "path"], simplify_cells=True)
        x, nx, ny, carriers, coeff, amps, phases = reconstruct(case)
        n = len(x)
        t = np.arange(n)
        source, mask, schedule_rows, H = schedule(n, case, base)
        holds.extend(schedule_rows)
        ns = old["source_indices"]
        fixed_parts = contributions(carriers, coeff, t[None, :] - base[:, None])
        near_parts = contributions(carriers, coeff, ns)
        sustained_parts = contributions(carriers, coeff, source)
        for data, parts in [(ref, fixed_parts), (old, near_parts)]:
            np.testing.assert_array_equal(data["x"], x)
            np.testing.assert_array_equal(data["y"], parts.sum(axis=0) + ny)
            np.testing.assert_array_equal(data["coupling_coeffs"], coeff)
            np.testing.assert_array_equal(data["frequencies"], CONFIG["frequencies_hz"])
            assert data["fs"] == fs
        new_y = sustained_parts.sum(axis=0) + ny
        unchanged = ~(mask | (ns != t - base[:, None])).any(axis=0)
        np.testing.assert_array_equal(new_y[unchanged], old["y"][unchanged])
        name = f"multifreq_sustained_{case:03d}.mat"
        path = ROOT / "data" / name
        savemat(path, dict(x=x, y=new_y, fs=fs, source_indices=source, valid=source >= 0,
                          delay_trajectories=t-source, hold_mask=mask, near_source_indices=ns,
                          source_carriers=carriers, target_carriers=sustained_parts,
                          near_target_carriers=near_parts, noise_x=nx, noise_y=ny,
                          coupling_coeffs=coeff, base_delays=base,
                          frequencies=CONFIG["frequencies_hz"], horizon=H), do_compression=True)
        with path.open("r+b") as stream:
            stream.write(b"MATLAB 5.0 MAT-file, MB-VLGC sustained extension".ljust(116, b" "))
        for cohort, filename, dest in [("sustained",name,path), ("near_matched",near,ROOT/"sources"/inv.loc[near,"path"])]:
            jobs.append(dict(case=case, cohort=cohort, filename=filename, n=n, horizon=H, actual=True,
                             rng_index=inv.loc[near,"rng_index"], path=dest.relative_to(ROOT)))
        for i, f in enumerate(CONFIG["frequencies_hz"]):
            parameters.append(dict(case=case, n=n, seed=5000+case, frequency=f, base_delay=base[i],
                                   coefficient=coeff[i], amplitude=amps[i], phase=phases[i]))
            spectral.append(spectral_row(case, "shared", "source_carrier", carriers[i], f))
            for regime, part, si in [("near_matched",near_parts,ns), ("sustained",sustained_parts,source)]:
                intrinsic = t - si[i]
                changed = (intrinsic != base[i]) & (si[i] >= 0)
                delays.append(dict(case=case, regime=regime, frequency=f, n=n, horizon=H,
                                   base_delay=base[i], max_delay=intrinsic.max(), nonbase_samples=changed.sum(),
                                   nonbase_fraction=changed.mean(), nonbase_fraction_valid=changed.sum()/(si[i]>=0).sum()))
                spectral.append(spectral_row(case, regime, "target_carrier", part[i], f))
        spectral.append(spectral_row(case,"shared","observed_x",x))
        for regime, part in [("near_matched",near_parts),("sustained",sustained_parts)]:
            spectral.append(spectral_row(case,regime,"latent_y",part.sum(axis=0)))
            spectral.append(spectral_row(case,regime,"observed_y",part.sum(axis=0)+ny))
    for name,d in inv[inv.regime=="random"].iterrows():
        jobs.append(dict(case=int(name[-7:-4]),cohort="control",filename=name,n=d.n,
                         horizon=(205*d.n+999)//1000,actual=False,rng_index=d.rng_index,path=Path("sources")/d.path))
    for row in jobs:
        path = ROOT / row["path"]
        row.update(md5=digest(path,"md5"),sha256=digest(path))
    for name, rows in [("inputs",jobs),("carrier_parameters",parameters),("hold_schedule",holds),
                       ("delay_diagnostics",delays),("spectra",spectral)]:
        pd.DataFrame(rows).to_csv(ROOT / f"{name}.csv",index=False)
    print("Verified exact reconstruction of X and Y on all 30 frozen fixed and near-fixed pairs.")


if __name__ == "__main__":
    generate()
