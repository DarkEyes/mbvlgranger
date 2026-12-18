"""Fit the prespecified EEG comparison or run the surrogate jobs into a separate shard set."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import multiprocessing as mp
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import signal

from prepare import CFG, FS
from stats import var_outputs
from variable import NativeVL, build

H = CFG["primary_horizon_samples"]
P = CFG["vl_regression_order"]
TRIM = CFG["trim_samples_each_end"]
NORMAL = "recorded_reference"
SEP = {f"sep_{name}": bounds for name, bounds in CFG["separated_hz"].items()}
BANDS = CFG["bands_hz"]
DIRECTIONS = [(0, 1, "forward"), (1, 0, "reverse")]


def init(library):
    global native
    native = NativeVL(library)


def bank(d):
    central = d[TRIM:-TRIM]
    z = (d - central.mean(axis=0)) / central.std(axis=0)
    arrays = {"broadband": z[TRIM:-TRIM]}
    for band, edges in (BANDS | SEP).items():
        arrays[band] = np.column_stack([native.filter(a, edges)[TRIM:-TRIM] for a in z.T])
    return arrays


def power(d):
    f, psd = signal.welch(d[TRIM:-TRIM], fs=FS, nperseg=512, axis=0)
    interval = (f >= 1) & (f <= 45)
    base = np.trapezoid(psd[interval], f[interval], axis=0)
    response = []
    rows = []
    for band, (lo, hi) in (BANDS | SEP).items():
        mask = (f >= lo) & (f <= hi)
        energy = np.trapezoid(psd[mask], f[mask], axis=0)
        rows.append(dict(band=band, x_power_v2=energy[0], y_power_v2=energy[1],
                         x_share=energy[0]/base[0], y_share=energy[1]/base[1]))
        if band in SEP:
            sos, *_ = native.bank.design_bandpass_filter(lo, hi, FS)
            _, rr = signal.sosfreqz(sos, worN=4096)
            response.append(np.abs(rr)**2)
    a, b = response
    overlap = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    share = min(min(r["x_share"], r["y_share"]) for r in rows if r["band"] in SEP)
    eligible = share >= CFG["cross_min_power_share_1_45hz"] and overlap <= CFG["cross_max_response_overlap"]
    return rows, dict(cross_eligible=eligible, min_component_power_share=float(share), response_overlap=overlap,
                      raw_abs_peak_uv=float(np.max(np.abs(d))*1e6),
                      raw_rms_x_uv=float(d[:, 0].std()*1e6), raw_rms_y_uv=float(d[:, 1].std()*1e6))


def vlgc(arrays, horizon, p, eligible, observed, traces=None, cross_enabled=True):
    result = []
    for src, tgt, direction in DIRECTIONS:
        members = []
        for band in ["broadband", *BANDS]:
            row, trace = native.fit(arrays[band][:, src], arrays[band][:, tgt], horizon, p, observed)
            rec = dict(direction=direction, family="within", band=band, source_band=band, target_band=band)
            result.append(rec | row)
            if band != "broadband":
                members.append(row)
            if traces is not None:
                for label, values in zip(("lags", "offsets", "ccf_lags", "ccf_r"), trace, strict=True):
                    traces[f"{direction}_{band}_{label}"] = values
        result.append(dict(direction=direction, family="mb", band="all", vl_order=p, horizon=horizon) | native.fisher(members))
        if eligible and cross_enabled:
            for sb, tb in product(SEP, repeat=2):
                row, trace = native.fit(arrays[sb][:, src], arrays[tb][:, tgt], horizon, p, observed)
                rec = dict(direction=direction, family="cross", band=f"{sb[4:]}_to_{tb[4:]}", source_band=sb, target_band=tb)
                result.append(rec | row)
                if traces is not None:
                    for label, values in zip(("lags", "offsets", "ccf_lags", "ccf_r"), trace, strict=True):
                        traces[f"{direction}_{rec['band']}_{label}"] = values
    return result


def phase_surrogate(d, rng):
    s = np.fft.rfft(d[:, 0])
    stop = len(s) - (len(d) % 2 == 0)
    s[1:stop] *= np.exp(2j*np.pi*rng.random(stop-1))
    x = np.fft.irfft(s, n=len(d))
    return np.column_stack((x, d[:, 1]))


def execute(job):
    index, subject, run, pair, out, stage = job
    start = perf_counter()
    key = dict(subject=subject, run=run, condition=CFG["runs"][run], pair=pair)
    label = f"{subject}{run}_{pair}"
    shard = out / "shards" / stage
    with np.load(out / "staged" / (subject + run + ".npz")) as raw:
        ch = list(raw["channels"])
        cols = [ch.index(v) for v in CFG["pairs"][pair]]
        process = CFG["comparison_preprocess"] if subject == "S001" and stage == "observed" else [NORMAL]
        gg, vl, pw, screening, events = [], [], [], [], []
        for prep in process:
            d = raw[prep][:, cols]
            powers, score = power(d)
            eligible = score["cross_eligible"]
            a = bank(d)
            if stage == "observed":
                meta = key | dict(preprocess=prep, input_rows=len(a["broadband"]))
                pw.extend([meta | r for r in powers])
                screening.append(meta | score)
                hs = CFG["horizons_samples"] if prep == NORMAL else [H]
                for h in hs:
                    traces = {} if prep == NORMAL and h == H else None
                    vv, fax, curves = var_outputs(a["broadband"], h, True)
                    gg.extend(meta | dict(horizon=h) | r for r in vv)
                    vl.extend(meta | r for r in vlgc(a, h, P, eligible, True, traces, cross_enabled=prep == NORMAL))
                    if traces is not None:
                        np.savez_compressed(shard / f"{label}_alignment.npz", frequency_hz=fax,
                                            gg_forward=curves[0], gg_reverse=curves[1], **traces)
                if subject == "S001" and prep == NORMAL:
                    p = CFG["s001_vl_order_sensitivity"]
                    vl.extend(meta | r for r in vlgc(a, H, p, False, True))
            else:
                opts = CFG["surrogates"]
                rng = np.random.default_rng(np.random.SeedSequence([opts["seed"], index]))
                min_shift = opts["minimum_circular_shift_samples"]
                n = len(a["broadband"])
                shifts = rng.choice(np.arange(min_shift, n - min_shift + 1), opts["circular_reps"], replace=False)
                for j, shift in enumerate(shifts):
                    m = key | dict(surrogate="circular", replicate=j+1, shift_samples=int(shift))
                    shifted = {b: np.column_stack((np.roll(v[:, 0], int(shift)), v[:, 1]))
                               for b, v in a.items()}
                    vv, _, _ = var_outputs(shifted["broadband"], H, False)
                    gg.extend(m | r for r in vv)
                    vl.extend(m | r for r in vlgc(shifted, H, P, eligible, False))
                    events.append(m)
                if subject == "S001":
                    seq = rng.integers(0, 2**32, opts["phase_reps_s001"], dtype=np.uint32)
                    for j, seed in enumerate(seq):
                        m = key | dict(surrogate="phase", replicate=j+1, phase_seed=int(seed))
                        b = bank(phase_surrogate(d, np.random.default_rng(int(seed))))
                        vv, _, _ = var_outputs(b["broadband"], H, False)
                        gg.extend(m | r for r in vv)
                        vl.extend(m | r for r in vlgc(b, H, P, eligible, False))
                        events.append(m)
        for name, records in (("var", gg), ("vl", vl), ("power", pw), ("cross_screen", screening), ("surrogate_index", events)):
            if records:
                pd.DataFrame(records).to_csv(shard / f"{label}_{name}.csv", index=False)
    return label, len(gg), len(vl), len(events), perf_counter() - start


def main(out, stage, workers):
    shard = out / "shards" / stage
    shard.mkdir(parents=True, exist_ok=True)
    library = build(out)
    jobs = [(j, subject, run, pair, out, stage) for j, (subject, run, pair) in
            enumerate(product(CFG["subjects"], CFG["runs"], CFG["pairs"]))]
    failures = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=init, initargs=(library,)) as pool:
        from concurrent.futures import as_completed
        running = {pool.submit(execute, job): job for job in jobs}
        for task in as_completed(running):
            try:
                label, g, v, s, seconds = task.result()
                print(f"{stage} {label} VAR rows={g} VL rows={v} surrogates={s} {seconds:.2f}s", flush=True)
            except Exception as err:
                job = running[task]
                print(f"{stage} FAILED {job[1:4]} {err}", flush=True)
                failures.append((job[1:4], repr(err)))
    (out / f"{stage}_failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    if failures:
        raise RuntimeError(f"{len(failures)} unsuccessful jobs; see failure output")
    for name in ("var", "vl", "power", "cross_screen", "surrogate_index"):
        files = sorted(shard.glob(f"*_{name}.csv"))
        if files:
            assert len(files) == len(jobs)
            pd.concat([pd.read_csv(f, float_precision="round_trip") for f in files], ignore_index=True
                      ).to_csv(out / f"{stage}_{name}.csv", index=False)


if __name__ == "__main__":
    out, stage, cores = sys.argv[1:]
    assert stage in ("observed", "surrogates")
    main(Path(out), stage, int(cores))
