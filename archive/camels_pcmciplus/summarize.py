"""Export cross-variable results and reproduce the comparison tables without fitting."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from run import CONFIG, HERE, ROOT, digest

DIRECTIONS = ("P_to_Q", "Q_to_P")
BANDS = tuple(CONFIG["representations"])
LABELS = {"broadband": "Broadband", "high": "High frequency (3–10 days)",
          "low": "Low frequency (30–240 days)"}
KEYS = ["gauge_id", "representation", "direction"]


def read_csv(archive, member):
    return pd.read_csv(BytesIO(archive.read(member)), dtype={"gauge_id": str})


def holm(pvalues):
    """Adjusted p-values in original order, with missing entries counted as 1."""
    p = np.where(np.isfinite(pvalues), pvalues, 1)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def comparison_inputs(ledger):
    archive_path = ROOT / CONFIG["archive"]
    if archive_path.is_file():
        if digest(archive_path.read_bytes()) != ledger["archive_sha256"]:
            raise ValueError("Archived results checksum differs from the frozen ledger")
    else:
        archive_path = HERE / "comparison-evidence.zip"
        released = json.loads((HERE / "comparison-evidence.json").read_text())
        if released["source_archive_sha256"] != ledger["archive_sha256"] or digest(archive_path.read_bytes()) != released["review_archive_sha256"]:
            raise ValueError("Review comparator archive checksum mismatch")
        with ZipFile(archive_path) as subset:
            assert set(subset.namelist()) == set(released["member_sha256"])
            for name, expected in released["member_sha256"].items():
                assert digest(subset.read(name)) == expected
    gauges = sorted({job["gauge_id"] for job in ledger["schedule"]})
    with ZipFile(archive_path) as archive:
        gg = pd.concat([read_csv(archive, f"results/gg/{gauge}_bands.csv") for gauge in gauges],
                       ignore_index=True).rename(columns={
            "band": "representation", "inference_status": "gg_status",
            "native_bonferroni_any": "gg_detected", "native_pointwise_any": "gg_pointwise",
        })
        np.testing.assert_array_equal(gg.input_days, ledger["input_support"]["fit_days"])
        gg = gg[KEYS + ["gg_status", "gg_detected", "gg_pointwise"]]
        vlgc = read_csv(archive, "results/fits.csv").query("setting == 'primary'").rename(columns={
            "band": "representation", "fit_status": "vlgc_status", "native_enhanced": "vlgc_detected",
            "characteristic_days": "vlgc_characteristic_days",
            "iqr_days": "vlgc_alignment_iqr_days",
        })
        vlgc = vlgc[KEYS + ["vlgc_status", "vlgc_detected", "vlgc_characteristic_days",
                            "vlgc_alignment_iqr_days"]]
        integrated = read_csv(archive, "results/decisions.csv").query(
            "setting == 'primary' and method == 'MB_VLGC'")
        broadband = read_csv(archive, "results/decisions.csv").query(
            "setting == 'primary' and method == 'broadband_VLGC'")
        archived_vlgc = broadband.set_index(["gauge_id", "direction"]).sort_index()
        per_fit_vlgc = vlgc.query("representation == 'broadband'").set_index(
            ["gauge_id", "direction"]).sort_index()
        pd.testing.assert_index_equal(archived_vlgc.index, per_fit_vlgc.index)
        np.testing.assert_array_equal(archived_vlgc.detected, per_fit_vlgc.vlgc_detected)
        np.testing.assert_array_equal(archived_vlgc.fit_status, per_fit_vlgc.vlgc_status)
    if set(integrated.gauge_id) != set(gauges) or len(integrated) != 2 * len(gauges):
        raise ValueError("Integrated MB-VLGC archive coverage does not match the cohort")
    for frame, method in ((gg, "gg"), (vlgc, "vlgc")):
        expected = {(gauge, band, direction) for gauge in gauges for band in BANDS
                    for direction in DIRECTIONS}
        if len(frame) != len(expected) or set(frame[KEYS].itertuples(index=False, name=None)) != expected:
            raise ValueError(f"{method} archive coverage does not match the scheduled fits")
        frame[f"{method}_detected"] = (frame[f"{method}_detected"].astype("boolean")
                                        .where(frame[f"{method}_status"].eq("ok")))
    gg["gg_pointwise"] = gg.gg_pointwise.astype("boolean").where(gg.gg_status.eq("ok"))
    return gg, vlgc, integrated


def extract_fit(job, path):
    base = {key: job[key] for key in ("gauge_id", "representation", "tau_max")}
    if not path.is_file():
        return base | {"status": "missing_result", "error": "No native fit file"}, [], None, []
    with np.load(path, allow_pickle=False) as native:
        status = json.loads(native["metadata"].item())
        status["warnings"] = " | ".join(status["warnings"])
        if status["status"] != "ok":
            return base | status, [], None, []
        graph = native["graph"]
        pvals, vals = native["p_matrix"], native["val_matrix"]
        screened = native["pc_stable_parent"]

    p_all = pvals[[0, 1], [1, 0], 1:]
    adjusted = holm(p_all.ravel()).reshape(p_all.shape)
    lag_rows, detections = [], []
    for i, direction in enumerate(DIRECTIONS):
        j = 1 - i
        native_edges = []
        for lag in range(1, job["tau_max"] + 1):
            detected = graph[i, j, lag] == "-->"
            p, r = pvals[i, j, lag], vals[i, j, lag]
            if np.isfinite(p) and not 0 <= p <= 1:
                raise ValueError(f"Out-of-range p-value for {path.name}, {direction}, lag {lag}")
            if detected and (not np.isfinite(r) or not np.isfinite(p) or
                             p > CONFIG["run_pcmciplus"]["pc_alpha"] or not screened[i, j, lag]):
                raise ValueError(f"Unexpected directed edge statistics for {path.name}, {direction}, lag {lag}")
            row = base | dict(direction=direction, lag_days=lag, graph_mark=graph[i, j, lag],
                              statistic_stage="MCI skeleton" if screened[i, j, lag] else "PC1 screening",
                              parcorr=r, p_value=p, holm_p_value=adjusted[i, lag-1],
                              native_directed=detected,
                              holm_retained=detected and adjusted[i, lag-1] <= CONFIG["lag_sensitivity"]["alpha"])
            lag_rows.append(row)
            if detected:
                native_edges.append(row)
        strongest = max(native_edges, key=lambda e: abs(e["parcorr"]), default=None)
        detections.append(base | dict(
            direction=direction, pcmci_detected=bool(native_edges),
            pcmci_holm_detected=any(edge["holm_retained"] for edge in native_edges),
            native_edge_count=len(native_edges),
            holm_edge_count=sum(edge["holm_retained"] for edge in native_edges),
            shortest_lag_days=native_edges[0]["lag_days"] if native_edges else None,
            strongest_lag_days=strongest["lag_days"] if strongest else None,
            strongest_parcorr=strongest["parcorr"] if strongest else None,
            strongest_p_value=strongest["p_value"] if strongest else None,
        ))
    marks = tuple(graph[[0, 1], [1, 0], 0])
    orientation = {("", ""): "absent", ("o-o", "o-o"): "unoriented", ("x-x", "x-x"): "conflict",
                   ("-->", "<--"): "P_to_Q", ("<--", "-->"): "Q_to_P"}[marks]
    contemporary = base | dict(
        P_Q_mark=marks[0], Q_P_mark=marks[1], adjacency=bool(marks[0]), orientation=orientation,
        P_Q_parcorr=vals[0, 1, 0], P_Q_p_value=pvals[0, 1, 0],
        Q_P_parcorr=vals[1, 0, 0], Q_P_p_value=pvals[1, 0, 0],
    )
    status.update(pc1_P_self=int(screened[0, 0, 1:].sum()),
                  pc1_Q_self=int(screened[1, 1, 1:].sum()),
                  pc1_P_to_Q=int(screened[0, 1, 1:].sum()),
                  pc1_Q_to_P=int(screened[1, 0, 1:].sum()))
    return base | status, lag_rows, contemporary, detections


def tabulate(decisions):
    summaries, comparisons = [], []
    for direction in DIRECTIONS:
        for band in BANDS:
            rows = decisions.loc[(decisions.direction == direction) & (decisions.representation == band)]
            pcmci = rows.pcmci_detected
            shortest = rows.shortest_lag_days.dropna()
            strongest = rows.strongest_lag_days.dropna()
            summaries.append(dict(
                direction=direction, representation=band, selected=len(rows),
                pcmci_successful=pcmci.count(), pcmci_detected=pcmci.sum(),
                pcmci_holm_detected=rows.pcmci_holm_detected.sum(),
                pcmci_native_edges=int(rows.native_edge_count.sum()),
                pcmci_holm_edges=int(rows.holm_edge_count.sum()),
                gg_successful=rows.gg_detected.count(), gg_detected=rows.gg_detected.sum(),
                gg_pointwise=rows.gg_pointwise.sum(), vlgc_successful=rows.vlgc_detected.count(),
                vlgc_detected=rows.vlgc_detected.sum(),
                median_shortest_lag_days=shortest.median() if len(shortest) else np.nan,
                median_strongest_lag_days=strongest.median() if len(strongest) else np.nan,
            ))
            for method in ("gg", "vlgc"):
                other = rows[f"{method}_detected"]
                paired = pcmci.notna() & other.notna()
                a, b = pcmci[paired], other[paired]
                both_positive, both_negative = (a & b).sum(), (~a & ~b).sum()
                pcmci_only, comparator_only = (a & ~b).sum(), (~a & b).sum()
                comparisons.append(dict(
                    direction=direction, representation=band, comparator=method.upper(), selected=len(rows),
                    paired=paired.sum(), unavailable=(~paired).sum(), both_positive=both_positive,
                    pcmci_only=pcmci_only, comparator_only=comparator_only, both_negative=both_negative,
                    agree=both_positive + both_negative, discordant=pcmci_only + comparator_only,
                ))
    return pd.DataFrame(summaries), pd.DataFrame(comparisons)


def band_ordering(decisions):
    rows = decisions.query("direction == 'P_to_Q' and representation != 'broadband'")
    wide = rows.pivot(index="gauge_id", columns="representation", values=[
        "pcmci_detected", "shortest_lag_days", "strongest_lag_days", "vlgc_characteristic_days",
        "vlgc_alignment_iqr_days",
    ])
    wide.columns = [f"{band}_{field}" for field, band in wide.columns]
    eligible = wide.high_pcmci_detected.eq(True) & wide.low_pcmci_detected.eq(True)
    for field in ("shortest_lag_days", "strongest_lag_days"):
        wide[f"low_minus_high_{field}"] = (wide[f"low_{field}"] - wide[f"high_{field}"]).where(eligible)
    return wide.reset_index()


def table_text(summary, integrated, direction):
    title = ("Proposed Table 7 · Lagged precipitation-to-streamflow detection"
             if direction == "P_to_Q" else "Supplement · Lagged streamflow-to-precipitation detection")
    table = [f"# {title}", "",
             "| Representation | PCMCI+ native | PCMCI+ Holm | GG adjusted | VLGC native |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for row in summary.query("direction == @direction").itertuples():
        table.append(
            f"| {LABELS[row.representation]} | {row.pcmci_detected}/{row.pcmci_successful} | "
            f"{row.pcmci_holm_detected}/{row.pcmci_successful} | {row.gg_detected}/{row.gg_successful} | "
            f"{row.vlgc_detected}/{row.vlgc_successful} |"
        )
    rows = integrated.query("direction == @direction and fit_status == 'ok'")
    table += [f"| Integrated MB-VLGC | — | — | — | {rows.detected.sum()}/{len(rows)} |", "",
              "Counts are detections per successful fit or available archived decision, out of 30 selected "
              "basins per row. Broadband is primary. PCMCI+ uses at least one directed edge at a positive lag. "
              "Holm counts retain native edges at adjusted p ≤ 0.01 within each basin and representation. "
              "The GG band flags come from the archived broadband VAR spectrum. The integrated row "
              "carries forward the archived MB-VLGC decision.", ""]
    return "\n".join(table)


def summarize(ledger_path, native_dir, output):
    ledger = json.loads(ledger_path.read_text())
    execution = json.loads((native_dir / "execution.json").read_text())
    if execution["ledger_sha256"] != digest(ledger_path.read_bytes()) or (
        ledger["config_sha256"] != digest((HERE / "configuration.json").read_bytes())
    ):
        raise ValueError("Execution, ledger and configuration checksums do not match")
    gg, vlgc, integrated = comparison_inputs(ledger)
    fits, lags, contemporary, detections = [], [], [], []
    for job in ledger["schedule"]:
        file = native_dir / f"{job['gauge_id']}_{job['representation']}.npz"
        status, lag_rows, contemp, decisions = extract_fit(job, file)
        fits.append(status | {key: job[key] for key in ("role", "input_days", "fit_start", "fit_end")}
                    | dict(native_ci_target_days=job["input_days"] - 2 * job["tau_max"]))
        lags.extend(lag_rows)
        if contemp:
            contemporary.append(contemp)
        detections.extend(decisions)
    fits, lags, contemporary = map(pd.DataFrame, (fits, lags, contemporary))
    decisions = (gg.merge(vlgc, on=KEYS, validate="one_to_one")
                 .merge(fits[KEYS[:2] + ["tau_max", "status"]], on=KEYS[:2], validate="many_to_one")
                 .merge(pd.DataFrame(detections), on=KEYS + ["tau_max"], how="left", validate="one_to_one"))
    decisions["pcmci_detected"] = decisions.pcmci_detected.astype("boolean")
    decisions["pcmci_holm_detected"] = decisions.pcmci_holm_detected.astype("boolean")

    summary, agreement = tabulate(decisions)
    bands = band_ordering(decisions)
    contemporary_summary = (contemporary.groupby(["representation", "orientation"]).size()
                            .rename("basins").reset_index())
    output.mkdir(exist_ok=True)
    for name, frame in dict(
        fit_coverage=fits, all_cross_lag_statistics=lags, detected_lagged_edges=lags[lags.native_directed],
        contemporaneous_edges=contemporary, contemporaneous_summary=contemporary_summary,
        basin_decisions=decisions, detection_summary=summary, agreement=agreement,
        forward_component_lag_ordering=bands,
    ).items():
        frame.to_csv(output / f"{name}.csv", index=False)
    for filename, direction in (("proposed_table_7.md", "P_to_Q"),
                                ("supplement_reverse_direction.md", "Q_to_P")):
        (output / filename).write_text(table_text(summary, integrated, direction))
    print(f"Wrote {len(fits)} fit records, {len(lags)} positive-lag statistic rows, "
          f"{int(lags.native_directed.sum())} directed edges, and {len(contemporary)} lag-zero records.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.ledger, args.native, args.output)
