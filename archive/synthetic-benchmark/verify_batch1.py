"""Verify Batch 1 against saved predictions and isolated implementation fixtures."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch
import warnings
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import chi2

from benchmark_mb import ARCHIVE, CONFIG, ROOT, benchmark_namespace, benchmark_settings


DIAGNOSTICS = ROOT / "provenance" / "diagnostics"
ALPHA, GAMMA = (CONFIG["notebook_call"][k] for k in ("alpha", "gamma"))
CONFIG_LABELS = {"horizon-coupled MB-VLGC": "HC", "automatic-order MB-VLGC": "AO"}
ARCHIVED_LABELS = {v["archived_method"]: key for key, v in CONFIG["variants"].items()}
OLD_LABELS = {"before": "HC", "after": "AO"}


def verify_rules():
    x = np.zeros(80)
    x[[2, 7, 11, 17, 21]] = [4, 1, -6, 2, 3]
    y = np.roll(x, 22)
    for policy, expected in (("HC", 20), ("AO", 22)):
        ns = benchmark_namespace(policy)
        analyzer = ns["VLGrangerCausality"]()
        assert ns["r_ccf_peak"](y, x, 25) == 22
        assert ns["r_ccf_peak"](x, y, 25) == -22
        assert ns["r_regression_order"](x, y, 25) == 1
        assert ns["r_regression_order"](x, x, 25) == 1
        assert ns["r_regression_order"](x, np.ones(len(x)), 25) == 1
        assert ns["r_ccf_peak"]([0, 1, 0], [1, 0, 1], 100) == 0
        # Equal absolute peaks at +/-1: the lower signed lag wins.
        assert ns["r_ccf_peak"]([0, 1, 0], [1, 0, -1], 1) == -1
        dtw = ns["dtw"]
        with patch.object(dtw, "warping_paths", return_value=(0, None)) as stub:
            for bound in (0, 7):
                analyzer.dtw_variable_alignment(y, x, bound)
                assert stub.call_args.kwargs == {"window": bound + 1, "use_pruning": True}
        # Stop at regression-matrix construction. No OLS, DTW or fit execution.
        with patch.object(analyzer, "following_relation_analysis", return_value={"opt_delay": 7, "nX": x}) as alignment:
            with patch.object(analyzer, "create_regression_matrices", side_effect=ValueError("fixture stop")) as matrices:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    for auto, order in ((True, expected), (False, 20)):
                        returned = analyzer.analyze_causality(y, x, max_lag=25, auto_lag=auto)
                        assert alignment.call_args.args[2] == 20
                        assert matrices.call_args.args[2] == returned["max_lag"] == order
                        assert returned["error"] == "fixture stop"
        with patch.object(analyzer, "cross_correlation_analysis", return_value=(-7, -0.8, [])):
            with patch.object(analyzer, "dtw_variable_alignment") as stub:
                result = analyzer.following_relation_analysis(y, x, 20)
                stub.assert_not_called()
                np.testing.assert_array_equal(result["nX"], x)

    # On a deterministic toy pair, the pinned symmetric DTW library admits
    # cells at the intended boundary and excludes the next offset.
    probe = np.zeros(8)
    for bound in (0, 2):
        _, costs = dtw.warping_paths(probe, probe, window=bound + 1, use_pruning=False)
        assert np.isfinite(costs[2 + bound, 2])
        assert np.isfinite(costs[2, 2 + bound])
        assert np.isinf(costs[3 + bound, 2])
        assert np.isinf(costs[2, 3 + bound])

    assert benchmark_settings("variable", 1480)["max_lag"] == 296
    assert benchmark_settings("random", 1480)["bands"] is None
    assert benchmark_settings("multifreq", 1480)["bands"] == CONFIG["requested_bands_hz"]["multifreq_variable"]
    analyzer = benchmark_namespace("AO")["FrequencyBandVLGranger"]()
    for regime, bands in CONFIG["requested_bands_hz"].items():
        for name, (low, high) in (bands or {}).items():
            # Design only. No filtering or fitting any time series.
            _, effective_low, effective_high = analyzer.design_bandpass_filter(low, high, 250, 4)
            np.testing.assert_allclose([effective_low, effective_high], CONFIG["effective_bands_hz"][regime][name])
    print("PASS isolated order, alignment bounds, DTW API and band-cutoff fixtures")


def bic_and_f(frame):
    m = frame.n_used
    p = frame.fit_order
    assert m.eq(frame.n - p).all()
    penalty = m.pow(p / m)
    reduction = 1 - frame.rss1 / frame.rss0
    required = 1 - (1 - GAMMA) / penalty
    ratio = 1 - (frame.rss1 / frame.rss0) * penalty
    np.testing.assert_allclose(ratio, frame.bic_ratio, atol=1e-12)
    assert frame.regression_bic_decision.eq(reduction.ge(required)).all()
    assert frame.ftest_decision.eq(frame.p_value.le(ALPHA)).all()
    return reduction, required


def verify_archive():
    with ZipFile(ARCHIVE) as archive:
        inputs = pd.read_csv(archive.open("synthetic_final/dataset_hashes.csv"))
        predictions = pd.read_csv(archive.open("synthetic_final/predictions.csv"))
        frozen_ao = pd.read_csv(archive.open("synthetic_final/mb_band_regressions_and_lags.csv"))

    assert inputs.groupby("regime").size().to_dict() == dict.fromkeys(
        CONFIG["requested_bands_hz"], 30) | {"random": 150}
    target = inputs[inputs.regime.isin(["multifreq", "multifreq_variable", "random"])]
    assert target.filename.is_unique and target.actual.value_counts().to_dict() == {False: 150, True: 60}
    assert len(target) == 210
    mb = predictions[predictions.method.isin(ARCHIVED_LABELS)].copy()
    mb["policy"] = mb.method.map(ARCHIVED_LABELS)
    subset = mb.pivot(index="filename", columns="policy", values="md5")
    assert len(subset) == 300 and subset.HC.equals(subset.AO)
    assert mb.status.eq("success").all()
    assert not mb.loc[mb.policy.eq("HC") & mb.regime.eq("variable"), "predicted"].astype(bool).any()

    gg = predictions[predictions.method.eq("GG (analytical BC)")]
    failed = gg[gg.status.ne("success")]
    assert len(gg) == 300 and len(failed) == 30 and failed.predicted.isna().all()
    assert failed.regime.eq("basic").all() and failed.error.str.contains("singular").all()
    common = gg.loc[gg.status.eq("success"), "filename"]
    hh = mb[mb.filename.isin(common)].assign(correct=lambda r: r.predicted.eq(r.actual))
    assert hh.groupby("policy").correct.sum().to_dict() == {"AO": 260, "HC": 233}
    assert gg.loc[gg.filename.isin(common)].eval("predicted == actual").sum() == 261
    assert len(predictions.query("method == 'GG (bootstrap)' and status == 'success'")) == 240

    retained = pd.read_csv(DIAGNOSTICS / "benchmark_regressions.csv").query("regime != 'variable'").copy()
    retained["policy"] = retained.variant.map(OLD_LABELS)
    scaled = pd.read_csv(DIAGNOSTICS / "scaled_paper_regression_order_diagnostics.csv").rename(
        columns={"frozen_filename": "filename"})
    scaled["policy"] = scaled.configuration.map(CONFIG_LABELS)
    fits = pd.concat([retained, scaled], ignore_index=True)
    assert len(fits) == 900 and fits.groupby("policy").size().to_dict() == {"AO": 450, "HC": 450}
    assert fits.loc[fits.policy.eq("HC"), "fit_order"].eq(fits.loc[fits.policy.eq("HC"), "max_lag"]).all()
    joined = fits[fits.policy.eq("AO")].merge(frozen_ao, on=["filename", "band"], validate="one_to_one")
    assert len(joined) == 450
    for field in ("fit_order", "n_used", "rss0", "rss1", "bic_ratio", "p_value", "alignment_mean_delay"):
        np.testing.assert_allclose(joined[f"{field}_x"], joined[f"{field}_y"], rtol=1e-10, atol=1e-12)
    regime_by_file = inputs.set_index("filename").regime
    for row in fits.itertuples():
        regime = regime_by_file.at[row.filename]
        settings = benchmark_settings(regime, row.n)
        assert settings["max_lag"] == row.max_lag == row.alignment_search_horizon
        assert row.band in (settings["bands"] or {"unfiltered": None})

    reference = pd.read_csv(DIAGNOSTICS / "reference_regressions.csv").query(
        "version == 'scaled' and actual and variant == 'after'")
    native_orders = pd.read_csv(DIAGNOSTICS / "r_selected_orders.csv").query("version == 'scaled'")
    paper = scaled.query("policy == 'AO'").merge(reference, left_on=["paper_filename", "max_lag"],
                right_on=["filename", "max_lag"], suffixes=("_diagnostic", "_archive"), validate="one_to_one")
    paper = paper.merge(native_orders, left_on=["paper_filename", "max_lag"], right_on=["filename", "max_lag"],
                        validate="one_to_one")
    assert len(paper) == 30 and paper.fit_order_diagnostic.eq(paper.native_order).all()
    assert paper.r_ccf_peak_archive.eq(paper.native_ccf_peak).all()

    fits["achieved"], fits["required"] = bic_and_f(fits)
    scaled = fits[fits.filename.isin(scaled.filename)]
    controls = fits[fits.filename.isin(inputs.loc[~inputs.actual, "filename"])]
    fixed = fits[fits.filename.isin(inputs.loc[inputs.regime.eq("multifreq"), "filename"])].copy()
    fixed_details = pd.read_csv(DIAGNOSTICS / "band_fits.csv").assign(
        policy=lambda d: d.configuration.map(CONFIG_LABELS))
    checks = fixed.merge(fixed_details, on=["filename", "band", "policy"], validate="one_to_one")
    assert len(checks) == 180
    auto = checks[checks.policy.eq("AO")]
    assert auto.fit_order_x.eq(auto.r_ccf_peak_y.clip(lower=1)).all()
    assert fixed_details.alignment_parity_verified_in_archived_run.all()
    assert scaled.paired_alignment_parity_logged.all()
    assert "Verified 300 paired cases/horizons with identical alignment outputs." in (
        DIAGNOSTICS / "benchmark_execution.log").read_text()
    paired_rss = fixed.assign(rss_per_row=fixed.rss0 / fixed.n_used).pivot(
        index=["filename", "band"], columns="policy", values="rss_per_row")
    assert len(paired_rss) == 90 and paired_rss.HC.lt(paired_rss.AO).all()

    fixed["flag"] = fixed.regression_bic_decision | fixed.ftest_decision
    assert checks.eval("(regression_bic_decision_x | ftest_decision_x) == band_significant").all()
    banded = fits[fits.band.ne("unfiltered")].copy()
    with np.errstate(divide="ignore"):
        banded["fisher_term"] = -2 * np.log(banded.p_value)
    grouped = banded.groupby(["filename", "policy"]).fisher_term.agg(["sum", "size"])
    grouped["result"] = (1 - chi2.cdf(grouped["sum"], 2 * grouped["size"])) <= ALPHA
    broad = fits[fits.band.eq("unfiltered")].set_index(["filename", "policy"]).regression_bic_decision
    rebuilt = pd.concat([broad, grouped.result])
    assert rebuilt.sort_index().eq(mb.set_index(["filename", "policy"]).predicted.sort_index()).all()
    assert len(rebuilt) == len(mb) == 600 and rebuilt.index.is_unique

    reversals = pd.read_csv(DIAGNOSTICS / "broadband_control_reversals.csv")
    ctrl_pairs = controls.pivot(index="filename", columns="policy", values="regression_bic_decision")
    names = set(ctrl_pairs.index[ctrl_pairs.HC.ne(ctrl_pairs.AO)])
    assert not (ctrl_pairs.HC & ~ctrl_pairs.AO).any()
    assert names == {f"random_noise_{n:03d}.mat" for n in (4, 9, 84, 97)}
    assert names == set(reversals.filename)
    margins = controls[controls.filename.isin(names)].pivot(index="filename", columns="policy",
                                                              values=["achieved", "required"])
    assert (margins.achieved.HC >= margins.required.AO).all()
    assert (margins.achieved.AO < margins.required.HC).all()

    def counts(frame, field, denom):
        values = frame.groupby("policy")[field].sum()
        return [f"{values[p]:.0f}/{denom}" for p in ("HC", "AO")]

    fixed_fisher = grouped.loc[grouped.index.get_level_values("filename").isin(fixed.filename)].reset_index()
    saved_fisher = pd.read_csv(DIAGNOSTICS / "fisher_decisions.csv").assign(
        policy=lambda d: d.configuration.map(CONFIG_LABELS))
    compare_fisher = fixed_fisher.merge(saved_fisher, on=["filename", "policy"], validate="one_to_one")
    assert len(compare_fisher) == 60 and compare_fisher.result.eq(compare_fisher.fisher_predicted).all()
    np.testing.assert_allclose(compare_fisher["sum"], compare_fisher.fisher_statistic, atol=1e-12)
    fisher_pairs = fixed_fisher.pivot(index="filename", columns="policy", values="sum")
    assert fisher_pairs.AO.gt(fisher_pairs.HC).sum() == 26
    rows = {
        "Median order": [str(int(scaled.loc[scaled.policy.eq(p), "fit_order"].median())) for p in ("HC", "AO")],
        "Median achieved RSS reduction": [f"{scaled.loc[scaled.policy.eq(p), 'achieved'].median():.1%}" for p in ("HC", "AO")],
        "Median required RSS reduction": [f"{scaled.loc[scaled.policy.eq(p), 'required'].median():.1%}" for p in ("HC", "AO")],
        "BIC passes": counts(scaled, "regression_bic_decision", 30),
        r"Nominal $F$ passes": counts(scaled, "ftest_decision", 30),
        "Band BIC passes": counts(fixed, "regression_bic_decision", 90),
        r"Band nominal $F$ passes": counts(fixed, "ftest_decision", 90),
        "Band flags": counts(fixed, "flag", 90),
        "Fisher detections": counts(fixed_fisher, "result", 30),
        "BIC false positives": counts(controls, "regression_bic_decision", 150),
        r"control Nominal $F$ passes": counts(controls, "ftest_decision", 150),
    }
    assert rows["BIC false positives"] == ["6/150", "10/150"]
    assert rows[r"control Nominal $F$ passes"] == ["77/150", "78/150"]
    print("PASS prediction and coverage checks, 900 BIC and F rows, 600 headline decisions, and full control evidence")
    for field, values in rows.items():
        print(f"  {field} | {' | '.join(values)}")
    return rows


def verify_interband_evidence():
    csv_path = DIAGNOSTICS / "orthogonality_results_fixed.csv"
    script_path = ROOT / "provenance" / "scripts" / "band_orthogonaliy.r"
    assert sha256(csv_path.read_bytes()).hexdigest() == "417bc3319ddc86e014be5e78425b8a86ee001db62e053ae82f48f0f0e95614ee"
    assert sha256(script_path.read_bytes()).hexdigest() == "33fdf6fd6feda3e4b59b6306ba0053767cdb538165ad934ba905b9b523cc0839"
    frame = pd.read_csv(csv_path)
    assert len(frame) == 480 and not frame.duplicated(["Filename", "Signal"]).any()
    assert set(frame.Signal) == {"X", "Y"} and frame.groupby("Filename").size().eq(2).all()
    groups = frame.Filename.str.extract(r"^(.*)_\d{3}\.mat$")[0]
    assert groups.value_counts().to_dict() == {
        "basic_causation": 60, "broadband": 60, "multifreq": 60,
        "random_noise": 240, "variable_lag": 60,
    }
    correlation = frame.Correlation.abs()
    assert correlation.notna().all()
    mean, sample_sd = correlation.mean(), correlation.std(ddof=1)
    assert f"{mean:.3f} ± {sample_sd:.3f}" == "0.099 ± 0.031"
    print(f"PASS historical inter-band correlation provenance: 240 datasets, 480 values, "
          f"mean {mean:.6f}, sample SD {sample_sd:.6f}")
    return mean, sample_sd


def verify_manuscript(source, original_zip, diagnostics, regenerated, interband):
    changed = {"03-method.tex", "04-Exp.tex", "05-result.tex", "06-conclusion.tex", "07-appendix.tex"}
    with ZipFile(original_zip) as archive:
        names = {name for name in archive.namelist() if not name.endswith("/")}
        assert {p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()} == names
        assert {name for name in names if (source / name).read_bytes() != archive.read(name)} == changed
        for name, marker in [
            ("04-Exp.tex", r"\subsubsection{Real-World Datasets}"),
            ("05-result.tex", r"\subsection{Impact of Frequency Band Configuration}"),
        ]:
            assert (source / name).read_text().split(marker)[1] == archive.read(name).decode().split(marker)[1]
        old_appendix = archive.read("07-appendix.tex").decode()
        new_appendix = (source / "07-appendix.tex").read_text()
        for first, last in [(r"\section{Detailed Proofs}", r"\section{Computational Complexity Details}"),
                            (r"\subsection{Real-World Dataset Details}", r"\section{Filter-Implementation Discussion}")]:
            assert old_appendix.split(first)[1].split(last)[0] == new_appendix.split(first)[1].split(last)[0]

        original_conclusion = archive.read("06-conclusion.tex").decode().split(r"\section{Conclusion}")[1]
        conclusion = (source / "06-conclusion.tex").read_text().split(r"\section{Conclusion}")[1]
        assert "Final theory review" in conclusion
        strip_comments = lambda text: "\n".join(line for line in text.split("\n") if not line.startswith("%"))
        assert strip_comments(conclusion) == original_conclusion

    methods = (source / "03-method.tex").read_text()
    assert "Propagation delay" in methods and "Predictive memory" in methods
    assert "DTAIDistance" not in methods
    assert r"$\chi^2_{2K}$" in methods and "weak inter-band signal correlations" in methods
    limitations = (source / "06-conclusion.tex").read_text().split(r"\section{Conclusion}")[0]
    mean, sample_sd = interband
    assert "$" + rf"{mean:.3f} \pm {sample_sd:.3f}" + "$" in limitations
    assert all(part in limitations for part in ("240 synthetic datasets", "480 source and target series",
                                                "1--25 and 26--50~Hz", "uniform null $p$-values"))
    assert "minimal impact" not in limitations

    tex = "\n".join(p.read_text() for p in sorted(source.glob("*.tex")))
    uncommented = re.sub(r"(?<!\\)%[^\n]*", "", tex)
    labels = re.findall(r"\\label\{([^{}]+)\}", uncommented)
    assert len(labels) == len(set(labels))
    assert set(re.findall(r"\\(?:ref|eqref|autoref)\{([^{}]+)\}", uncommented)).issubset(labels)
    citations = re.findall(r"\\cite\w*(?:\[[^\]]*\])*\{([^{}]+)\}", uncommented)
    bib = (source / "ref.bib").read_text()
    keys = set(re.findall(r"@\w+\s*\{\s*([^,]+),", bib))
    assert {k.strip() for c in citations for k in c.split(",")}.issubset(keys)
    for name in re.findall(r"\\input\{([^{}]+)\}", uncommented):
        assert (source / name).with_suffix(".tex").is_file()
    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^{}]+)\}", uncommented):
        assert (source / name).is_file()

    approved = regenerated / "tables_1_and_2.tex"
    results = (source / "05-result.tex").read_text().split(r"\subsection{Impact of Frequency Band Configuration}")[0]
    extract_tables = lambda content: re.findall(r"\\begin\{table\}.*?\\end\{table\}", content, flags=re.S)
    assert extract_tables(results) == extract_tables((regenerated / "final_tables_1_and_2.tex").read_text())
    rows = lambda content: re.findall(r"(?m)^([^\n&]+ & (?:\d|--|\\textbf\{\d)[^\n]+)\\\\$", content)
    expected = rows(approved.read_text())
    actual = rows(results)
    assert len(expected) == len(actual) == 13
    for frozen, printed in zip(expected, actual, strict=True):
        _, *values = [cell.strip() for cell in frozen.split("&")]
        _, *cells = [cell.strip() for cell in printed.split("&")]
        assert len(values) == len(cells) == 8
        assert [re.sub(r"\\textbf\{([^{}]+)\}", r"\1", cell) for cell in cells] == values
        if frozen.startswith("Coverage &"):
            assert cells == values
        else:
            maximum = max(float(cell) for cell in values if cell != "--")
            for value, cell in zip(values, cells, strict=True):
                bold = value != "--" and float(value) == maximum
                assert cell.startswith(r"\textbf") == bold
    print("PASS headline layout matches regenerated LaTeX, with every row maximum and tie bolded")
    appendix = (source / "07-appendix.tex").read_text()
    assert "larger Fisher statistic in 26 of 30 matched pairs" in appendix
    assert "classify 233, 260 and 261 correctly" in results
    for label, cells in diagnostics.items():
        cells = [c.replace("%", r"\%") for c in cells]
        needle = f"{label.removeprefix('control ')} & {' & '.join(cells)}"
        assert needle in appendix, needle

    pairs = pd.read_csv(regenerated / "paired_comparisons.csv")
    assert pairs.test_id.nunique() == 50
    assert set(pairs.groupby("scope").n.unique()["Table 2 largest pairwise"]) == {270, 300}
    ao_gg = pairs.query("scope == 'Table 2 common' and a == 'MB-VLGC auto' and b == 'GG-BC'").iloc[0]
    accuracy_text = f"$[{100 * ao_gg.accuracy_lo:.2f},{100 * ao_gg.accuracy_hi:.2f}]$"
    assert accuracy_text in results and f"${100 * ao_gg.delta_accuracy:.2f}$" in results
    print(f"PASS matched MB-VLGC-AO minus GG-BC accuracy CI from accuracy_lo/accuracy_hi: {accuracy_text} pp")
    names = {"MB-VLGC old": "MB-VLGC-HC", "MB-VLGC auto": "MB-VLGC-AO", "GG-BC": "GG-BC"}
    scopes = ["Table 1", "Table 2 common", "Table 2 largest pairwise"]
    for row in pairs[pairs.scope.isin(scopes) & pairs.a.isin(names) & pairs.b.isin(names)].drop_duplicates("test_id").itertuples():
        prefix = f"{row.n} & {names[row.a]} & {names[row.b]}"
        line = next((l for l in appendix.splitlines() if l.startswith(prefix)), None)
        if row.n == 270 and row.scope == scopes[2]:
            continue
        assert line is not None, prefix
        columns = [c.strip() for c in line.split("&")]
        assert columns[3] == f"{row.a_only}, {row.b_only}"
        for displayed, value in zip(columns[4:6], (row.exact_p, row.holm_all_distinct)):
            number = float(displayed.strip("$").replace(r"\times10^{", "e").replace("}", ""))
            assert abs(number - value) <= (0.00051 if value >= 0.1 else value * 0.005)
        for rendered, value in zip(re.findall(r"-?\d+\.\d+", columns[6]),
                                   (row.delta_macro_f1, row.macro_f1_lo, row.macro_f1_hi), strict=True):
            assert abs(float(rendered) - 100 * value) < 0.0051

    setup = (source / "04-Exp.tex").read_text()
    for fragment in (r"\operatorname{round}(0.20N)", "108--397", "1.25--80", "81--118.75",
                     "1.25--20", "20--60", "60--100", "0.01", "0.95", "1--20", "0.01--0.49"):
        assert fragment in setup
    print("PASS 104 manuscript table entries, appendix diagnostics and paired cells, source scope, labels, citations and assets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for regenerated tables")
    parser.add_argument("--manuscript", type=Path)
    parser.add_argument("--original-zip", type=Path)
    parser.add_argument("--authoritative-notebook", type=Path)
    args = parser.parse_args()
    if args.authoritative_notebook:
        data = args.authoritative_notebook.read_bytes()
        assert sha256(data).hexdigest() == CONFIG["authoritative_notebook_sha256"]
        cells = json.loads(data)["cells"]
        assert "".join(cells[3]["source"]).encode() == (ROOT / "provenance" / "notebook_cell3.txt").read_bytes()
        with ZipFile(ARCHIVE) as archive:
            snapshot = json.loads(archive.read(CONFIG["notebook_member"]))
        for index in (5, 7, 9, 30, 33):
            assert cells[index]["source"] == snapshot["cells"][index]["source"], index
        print("PASS authoritative notebook digest and exact implementation source")
    verify_rules()
    diagnostics = verify_archive()
    interband = verify_interband_evidence()
    subprocess.run([sys.executable, str(ROOT / "regenerate_tables.py"), str(args.output)], check=True)
    if args.manuscript:
        if not args.original_zip:
            parser.error("--original-zip is required with --manuscript")
        assert sha256(args.original_zip.read_bytes()).hexdigest() == \
            "c474c3c8e7d57bb5c1c0d37e80ba8a70b419e93ed2e9d54ae7b55af3a6358be2"
        verify_manuscript(args.manuscript, args.original_zip, diagnostics, args.output, interband)


if __name__ == "__main__":
    main()
