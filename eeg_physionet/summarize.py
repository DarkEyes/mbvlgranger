"""Assemble the review's paired comparisons and prespecified empirical null tests."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from prepare import CFG, FS

KEY = ["subject", "run", "condition", "pair", "preprocess", "horizon", "direction"]
BY_RECORD = ["subject", "run", "condition", "pair"]
P = CFG["vl_regression_order"]
H = CFG["primary_horizon_samples"]
REF = "recorded_reference"
UNIT = 1000 / FS


def csv(out, groups):
    return pd.read_csv(out / (groups + ".csv"), float_precision="round_trip")


def empirical(observed, surrogates, metric, family, context):
    assert not observed.empty and surrogates.groupby("replicate").size().nunique() == 1
    assert surrogates.groupby("replicate").size().iloc[0] == len(observed)
    maxes = surrogates.groupby("replicate")[metric].max().to_numpy()
    for row in observed.itertuples(index=False):
        value = getattr(row, metric)
        matched = surrogates[(surrogates.direction == row.direction) & (surrogates.band == row.band)][metric].to_numpy()
        assert len(matched) == len(maxes)
        p = (1 + np.count_nonzero(matched >= value)) / (1 + len(maxes))
        p_max = (1 + np.count_nonzero(maxes >= value)) / (1 + len(maxes))
        yield context | dict(direction=row.direction, band=row.band, metric=metric, family=family,
                             observed=value, n_surrogates=len(maxes), point_p=p, max_p=p_max,
                             max_flag=p_max <= CFG["alpha"], null_median=np.median(matched),
                             null95=np.quantile(matched, .95), null_max95=np.quantile(maxes, .95))


def match_controls(out, var, vl):
    sg = csv(out, "surrogates_var")
    sl = csv(out, "surrogates_vl")
    key = [*BY_RECORD, "surrogate"]
    assert len(sg.drop_duplicates([*key, "replicate"])) == 1716
    assert len(sl.drop_duplicates([*key, "replicate"])) == 1716
    key_index = sl.groupby(key, sort=False).indices
    cfgkey = BY_RECORD
    vs = var[(var.horizon == H) & (var.preprocess == REF)]
    ls = vl[(vl.horizon == H) & (vl.vl_order == P) & (vl.preprocess == REF)]
    rows = []
    for identification, g in sg.groupby(key, sort=False):
        l = sl.iloc[key_index[identification]]
        ctx = dict(zip(key, identification, strict=True))
        m = np.logical_and.reduce([vs[k] == ctx[k] for k in cfgkey])
        gv = vs[m]
        m = np.logical_and.reduce([ls[k] == ctx[k] for k in cfgkey])
        lv = ls[m]
        def group_v(d, kind):
            return d[d.family == kind]
        def bb(d):
            return d[d.band == "broadband"]
        def spec(d):
            return d[d.band != "broadband"]
        def off(d):
            return d[d.source_band != d.target_band]
        within, ctrl_w = [group_v(x, "within") for x in (lv, l)]
        cross, ctrl_c = [group_v(x, "cross") for x in (lv, l)]
        families = [
            (bb(gv), bb(g), "gc_strength", "gc_broadband"),
            (bb(gv), bb(g), "gg_mean", "gg_broadband"),
            (spec(gv), spec(g), "gg_mean", "gg_bands"),
            (bb(within), bb(ctrl_w), "vl_f", "vl_broadband"),
            (spec(within), spec(ctrl_w), "vl_f", "vl_bands"),
            (bb(within), bb(ctrl_w), "ccf_abs", "ccf_broadband"),
            (spec(within), spec(ctrl_w), "ccf_abs", "ccf_bands"),
            (group_v(lv, "mb"), group_v(l, "mb"), "mb_statistic", "mb_fisher"),
        ]
        if not cross.empty:
            families.extend([(cross, ctrl_c, "vl_f", "cross_full"), (off(cross), off(ctrl_c), "vl_f", "cross_off")])
        for args in families:
            rows.extend(empirical(*args, ctx))
    result = pd.DataFrame(rows)
    result.to_csv(out / "empirical.csv", index=False)
    return result


def comparisons(out, var, vl, e):
    v = vl[vl.vl_order == P]
    mb = v[v.family == "mb"][KEY + ["mb_flag", "mb_p_native", "mb_statistic"]]
    within = v[v.family == "within"].drop(columns=["mb_flag", "mb_p_native", "mb_statistic"])
    w = within.merge(var, on=KEY + ["band"], validate="one_to_one")
    w = w.merge(mb, on=KEY, validate="many_to_one")
    for c in ["anchor", "alignment_mean", "alignment_median", "alignment_iqr", "ccf_lag"]:
        w[f"{c}_ms"] = w[f"{c}_samples"] * UNIT
    w.to_csv(out / "band_comparison.csv", index=False)
    broad = w[w.band == "broadband"].copy()
    for fam in ("gc_broadband", "gg_broadband", "vl_broadband", "ccf_broadband", "mb_fisher"):
        hit = e[(e.surrogate == "circular") & (e.family == fam)][[*BY_RECORD, "direction", "max_p"]].copy()
        hit["horizon"] = H
        hit["preprocess"] = REF
        broad = broad.merge(hit.rename(columns={"max_p": fam + "_shift_p"}), on=KEY, how="left",
                            validate="one_to_one")
    broad.to_csv(out / "broadband_comparison.csv", index=False)
    return w, broad


def reproducibility(out, broad, bands, vl):
    raw = broad[(broad.preprocess == REF) & (broad.horizon == H)]
    forward = raw[raw.direction == "forward"]
    reverse = raw[raw.direction == "reverse"]
    pairwise = forward.merge(reverse, on=BY_RECORD, suffixes=("_forward", "_reverse"), validate="one_to_one")
    vals = ["gc_strength", "gg_mean", "vl_f", "mb_statistic"]
    for value in vals:
        pairwise[f"{value}_forward_minus_reverse"] = pairwise[f"{value}_forward"] - pairwise[f"{value}_reverse"]
    pairwise.to_csv(out / "paired_directional_strength.csv", index=False)
    cohorts = []
    for pair, gr in pairwise.groupby("pair"):
        for value in vals:
            col = value + "_forward_minus_reverse"
            pair_vals = gr.pivot(index="subject", columns="run", values=col)
            for name, subset in (("all_ten", pair_vals), ("S002_to_S010", pair_vals.drop(index="S001"))):
                a, b = subset.R01, subset.R02
                cohorts.append(dict(pair=pair, cohort=name, contrast=value, n=len(a),
                                    open_forward_larger=int((a>0).sum()), closed_forward_larger=int((b>0).sum()),
                                    same_sign=int((np.sign(a)==np.sign(b)).sum()),
                                    open_median=np.median(a), closed_median=np.median(b),
                                    median_closed_minus_open=np.median(b-a), spearman=spearmanr(a,b).statistic))
    pd.DataFrame(cohorts).to_csv(out / "cohort_reproducibility.csv", index=False)

    times = bands[(bands.preprocess == REF) & (bands.band != "broadband")]
    a = times.pivot(index=BY_RECORD + ["direction", "band"], columns="horizon",
                    values=["anchor_samples", "ccf_lag_samples", "alignment_median_samples", "alignment_iqr_samples"])
    idx = a.index.to_frame(index=False)
    for metric in a.columns.levels[0]:
        for h in CFG["horizons_samples"]:
            idx[f"{metric}_{h}"] = a[(metric, h)].to_numpy()
        idx[f"{metric}_range"] = (a[metric].max(axis=1) - a[metric].min(axis=1)).to_numpy()
    idx.to_csv(out / "lag_horizon_sensitivity.csv", index=False)
    rows = []
    for label, condition in vl.groupby(["preprocess", "pair", "run", "horizon", "vl_order", "direction", "family", "band"],
                                       sort=True):
        names = ["preprocess", "pair", "run", "horizon", "vl_order", "direction", "family", "band"]
        rows.append(dict(zip(names, label, strict=True)) | dict(n=len(condition),
            vl_flags=condition.vl_flag.eq(True).sum(), mb_flags=condition.mb_flag.eq(True).sum(),
            negative_fallback=condition.fallback.eq(True).sum(), median_selected_ms=condition.alignment_median_samples.dropna().median()*UNIT,
            median_ccf_ms=condition.ccf_lag_samples.dropna().median()*UNIT,
            median_iqr_ms=condition.alignment_iqr_samples.dropna().median()*UNIT,
            median_same_row_share=condition.same_row_x1_share.dropna().median()))
    pd.DataFrame(rows).to_csv(out / "configuration_sensitivity.csv", index=False)


def markdown(out, broad, e):
    names = {"published": "F1 → FC1", "legacy": "FC5 → FC3"}
    rows = ["# Resting EEG comparison", "",
            "Native 160 Hz, recorded reference, 19-sample horizon. Values are GC log RSS ratios or GG mean spectral strengths.",
            "",
            "| Pair | Condition | GC median F / R | GG median F / R | GC nominal F / R | GG–BC F / R | MB nominal F / R | MB shift F / R |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    primary = broad[(broad.preprocess == REF) & (broad.horizon == H)]
    for pair in ("published", "legacy"):
        for run in ("R01", "R02"):
            d = primary[(primary.pair == pair) & (primary.run == run)]
            counts = d.groupby("direction")
            assert tuple(counts.size()) == (10, 10)
            gc = [f"{g.gc_strength.median():.3f}" for _, g in counts]
            gg = [f"{g.gg_mean.median():.3f}" for _, g in counts]
            cf = [f"{g.gc_flag.sum()}/10" for _, g in counts]
            gf = [f"{g.bc_flag.sum()}/10" for _, g in counts]
            mf = [f"{g.mb_flag.sum()}/10" for _, g in counts]
            ms = [f"{(g.mb_fisher_shift_p <= .05).sum()}/10" for _, g in counts]
            row = [names[pair], "Eyes open" if run=="R01" else "Eyes closed",
                   *(" · ".join(v) for v in (gc, gg, cf, gf, mf, ms))]
            rows.append("| " + " | ".join(row) + " |")
    rows.extend(["", "F / R follows the listed electrode ordering. MB shift uses the maximum across directions "
                 "within each pair and recording. GG–BC uses the directional adjusted spectral grid. "
                 "Native flags and surrogate exceedances quantify different reference distributions.", "",
                 "[Directional rows](broadband_comparison.csv) · [Band comparisons](band_comparison.csv) · "
                 "[Empirical nulls](empirical.csv) · [Subject-level contrasts](cohort_reproducibility.csv)"])
    (out / "comparison_table.md").write_text("\n".join(rows) + "\n")


def main(out):
    var, vl = [csv(out, "observed_" + key) for key in ("var", "vl")]
    e = match_controls(out, var, vl)
    sur = csv(out, "surrogates_vl")
    surrogate_rows = []
    for label, group in sur.groupby(["surrogate", "pair", "family", "band"]):
        surrogate_rows.append(dict(zip(["surrogate", "pair", "family", "band"], label, strict=True)) |
                              dict(n=len(group), vl_nominal_flags=group.vl_flag.eq(True).sum(),
                                   mb_nominal_flags=group.mb_flag.eq(True).sum()))
    pd.DataFrame(surrogate_rows).to_csv(out / "nominal_surrogate_flags.csv", index=False)
    bands, broad = comparisons(out, var, vl, e)
    reproducibility(out, broad, bands, vl)
    markdown(out, broad, e)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
