"""Freeze archived inputs, then run one native PCMCI+ fit per planned member."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
from importlib.metadata import version
import inspect
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import time
import warnings
from zipfile import ZipFile
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIG_PATH = HERE / "configuration.json"
CONFIG = json.loads(CONFIG_PATH.read_text())
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = str(CONFIG["blas_threads_per_worker"])

import numpy as np
import pandas as pd
from tigramite import data_processing
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI


def stamp():
    return datetime.now(ZoneInfo("Asia/Bangkok")).isoformat(timespec="seconds")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archived_inputs(archive, basis, gauge):
    member = f"inputs/{gauge}.npz"
    raw = archive.read(member)
    if digest(raw) != basis["staged_sha256"][gauge]:
        raise ValueError(f"Staged archive member failed frozen checksum: {member}")
    support = basis["support"]
    trim = support["inner_trim_days_each_side"]
    outer = basis["preprocessing"]["filter_edge_trim_each_side_days"]
    with np.load(BytesIO(raw), allow_pickle=False) as staged:
        dates = staged["dates"][outer + trim: -outer - trim]
        expected = np.arange(np.datetime64(support["fit_start"]),
                             np.datetime64(support["fit_end"]) + 1)
        np.testing.assert_array_equal(dates, expected)
        if len(dates) != support["fit_days"]:
            raise ValueError(f"Invalid fit support for {gauge}")
        values = {}
        for band in CONFIG["representations"]:
            a = staged[band][trim:-trim]
            sd = a.std(axis=0)
            if a.shape != (len(dates), 2) or not np.isfinite(a).all() or np.any(sd <= 0):
                raise ValueError(f"Invalid staged input for {gauge} {band}")
            values[band] = (a - a.mean(axis=0)) / sd
    original = pd.read_csv(BytesIO(archive.read(f"results/gg_inputs/{gauge}.csv")),
                           float_precision="round_trip")
    if list(original.columns) != ["x", "y"]:
        raise ValueError(f"Unexpected archived GG column order for {gauge}")
    np.testing.assert_array_equal(values["broadband"], original.to_numpy())
    return values


def archive_metadata(archive):
    basis = json.loads(archive.read("config.json"))
    cohort = archive.read("cohort.csv")
    if digest(cohort) != basis["selection"]["cohort_csv_sha256"]:
        raise ValueError("Frozen cohort checksum mismatch")
    gauges = pd.read_csv(BytesIO(cohort), dtype={"gauge_id": str})["gauge_id"].tolist()
    if len(gauges) != CONFIG["cohort_size"] or len(set(gauges)) != len(gauges):
        raise ValueError("Frozen cohort count or uniqueness check failed")
    for band, rep in CONFIG["representations"].items():
        archived = basis["representations"][band]
        if rep["period_days"] != archived["period_days"] or rep["tau_max"] != archived["search_limit_days"]:
            raise ValueError(f"Representation settings differ from archive for {band}")
    return basis, sorted(gauges)


def validate_environment():
    versions = {name: version(name) for name in CONFIG["dependencies"]}
    if versions != CONFIG["dependencies"]:
        raise ValueError(f"Unexpected dependency versions: {versions}")
    return versions


def make_ledger(path):
    versions = validate_environment()
    archive_path = ROOT / CONFIG["archive"]
    synthetic_path = ROOT / CONFIG["synthetic_reference"]
    signature = str(inspect.signature(PCMCI.run_pcmciplus))
    if signature not in synthetic_path.read_text():
        raise ValueError("Tigramite signature differs from archived benchmark")
    jobs = []
    with ZipFile(archive_path) as archive:
        basis, gauges = archive_metadata(archive)
        for gauge in gauges:
            arrays = archived_inputs(archive, basis, gauge)
            for band, rep in CONFIG["representations"].items():
                jobs.append(dict(
                    gauge_id=gauge, representation=band, role=rep["role"], tau_max=rep["tau_max"],
                    input_days=len(arrays[band]), fit_start=basis["support"]["fit_start"],
                    fit_end=basis["support"]["fit_end"],
                    source_member=f"inputs/{gauge}.npz", staged_sha256=basis["staged_sha256"][gauge],
                    standardized_sha256=digest(arrays[band].astype("<f8", copy=False).tobytes()),
                    broadband_exact_gg_input=True,
                ))
    if len(jobs) != CONFIG["fit_budget"]:
        raise ValueError("Planned job count differs from frozen budget")
    ledger = dict(
        frozen_at_bangkok=stamp(), config_sha256=digest(CONFIG_PATH.read_bytes()),
        runner_sha256=digest(Path(__file__).read_bytes()),
        archive_sha256=digest(archive_path.read_bytes()), synthetic_sha256=digest(synthetic_path.read_bytes()),
        tigramite_signature=signature, dependencies=versions, python=platform.python_version(),
        archive_preprocessing=basis["preprocessing"], input_support=basis["support"],
        schedule=jobs,
    )
    with path.open("x") as stream:
        json.dump(ledger, stream, indent=2)
        stream.write("\n")
    print(f"Frozen {len(jobs)} jobs across {len(gauges)} basins at {ledger['frozen_at_bangkok']}", flush=True)


def fit(job, values, out):
    gauge, band, tau_max = job["gauge_id"], job["representation"], job["tau_max"]
    started = stamp()
    clock = time.monotonic()
    meta = dict(started_at_bangkok=started)
    result = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            data = data_processing.DataFrame(values, var_names=CONFIG["variables"])
            ci = ParCorr(significance=CONFIG["ci_test"]["significance"])
            pcmci = PCMCI(dataframe=data, cond_ind_test=ci, verbosity=0)
            native = pcmci.run_pcmciplus(tau_max=tau_max, **CONFIG["run_pcmciplus"])
            result = {key: native[key] for key in ("graph", "p_matrix", "val_matrix")}
            if any(matrix.shape != (2, 2, tau_max + 1) for matrix in result.values()):
                raise ValueError("Unexpected native output shape")
            if not np.isin(result["graph"][:, :, 1:], ["", "-->"]).all():
                raise ValueError("Unexpected positive-lag graph marks")
            result["pc_stable_parent"] = np.zeros((2, 2, tau_max + 1), dtype=bool)
            for target, parents in pcmci.all_lagged_parents.items():
                for source, lag in parents:
                    result["pc_stable_parent"][source, target, -lag] = True
            meta["status"] = "ok"
        except Exception as error:
            meta.update(status="failed", error_type=type(error).__name__, error=str(error))
            result.clear()
    meta.update(warnings=sorted({f"{w.category.__name__}: {w.message}" for w in caught}),
                elapsed_s=round(time.monotonic() - clock, 6), finished_at_bangkok=stamp())
    path = out / f"{gauge}_{band}.npz"
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(meta), **result)
    path.with_suffix(".tmp").replace(path)
    return gauge, band, meta["status"], meta["elapsed_s"]


def run(ledger_path, out):
    validate_environment()
    ledger = json.loads(ledger_path.read_text())
    archive_path = ROOT / CONFIG["archive"]
    for path, key in ((CONFIG_PATH, "config_sha256"), (Path(__file__), "runner_sha256"),
                      (archive_path, "archive_sha256")):
        if digest(path.read_bytes()) != ledger[key]:
            raise ValueError(f"Frozen checksum mismatch for {path}")
    with ZipFile(archive_path) as archive:
        basis, gauges = archive_metadata(archive)
        jobs = ledger["schedule"]
        if [(j["gauge_id"], j["representation"]) for j in jobs] != [
            (gauge, band) for gauge in gauges for band in CONFIG["representations"]
        ] or len(jobs) != CONFIG["fit_budget"]:
            raise ValueError("Frozen schedule differs from the requested basin and representation grid")
        arrays = {gauge: archived_inputs(archive, basis, gauge) for gauge in gauges}
    for job in jobs:
        band = job["representation"]
        if job["tau_max"] != CONFIG["representations"][band]["tau_max"]:
            raise ValueError(f"Changed maximum lag for {band}")
        raw = arrays[job["gauge_id"]][band].astype("<f8", copy=False).tobytes()
        if digest(raw) != job["standardized_sha256"]:
            raise ValueError("Frozen standardized-array checksum mismatch")
    out.mkdir()
    bands = CONFIG["representations"]
    ordered = sorted(jobs, key=lambda job: list(bands).index(job["representation"]))
    (out / "execution.json").write_text(json.dumps({
        "started_at_bangkok": stamp(), "ledger_sha256": digest(ledger_path.read_bytes()),
        "scheduled_fits": len(jobs), "workers": CONFIG["workers"],
    }, indent=2) + "\n")
    with ProcessPoolExecutor(max_workers=CONFIG["workers"]) as pool:
        futures = [pool.submit(fit, job, arrays[job["gauge_id"]][job["representation"]], out)
                   for job in ordered]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"{i}/{len(jobs)}", *future.result(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("ledger", type=Path)
    execute = subparsers.add_parser("run")
    execute.add_argument("ledger", type=Path)
    execute.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        make_ledger(args.ledger)
    else:
        run(args.ledger, args.output)
