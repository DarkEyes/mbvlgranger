"""Generate the discussion report from verified tables."""
import pandas as pd

from generate import ROOT
from summarize import METHODS

TABLE = pd.read_csv(ROOT/"metrics.csv")
PAIRS = pd.read_csv(ROOT/"paired_comparisons.csv")
BANDS = pd.read_csv(ROOT/"mb_band_summary.csv")
LAGS = pd.read_csv(ROOT/"lag_errors.csv")


def frac(p,n):
    return f"{int(p)}/{int(n)}"


def metric(value):
    return f"{value:.3f}" if pd.notna(value) else "Undefined"


def pp(value):
    return f"{100*value:.1f}"


def interval(r):
    return f"{pp(r.difference)} [{pp(r.lo)}, {pp(r.hi)}]"


def md(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|",
                     *["| "+" | ".join(map(str,row))+" |" for row in rows]])


primary = TABLE[TABLE.panel.eq("sustained")].set_index("method")
near = TABLE[TABLE.panel.eq("near_matched")].set_index("method")
frozen = TABLE[TABLE.panel.eq("near_frozen")].set_index("method")
lines = ["# Sustained multi-frequency variable-lag experiment",
"""Thirty new cases reproduce the frozen multi-frequency source signals, carrier frequencies, phase, amplitudes, coupling, target noise and source noise exactly. Target carrier source indices differ by design. See the [frozen protocol](protocol.md), [input hashes](inputs.csv), [carrier settings](carrier_parameters.csv) and [hold schedule](hold_schedule.csv).

## Detection and specificity

The primary panel combines 30 sustained positives and 150 independent Gaussian controls. Each method uses the same configuration rule for the positive and negative cases. MB-VLGC uses the three frequency bands on both classes. The frozen benchmark used broadband MB-VLGC for the controls. Metrics below are conditional on a scored result. Confidence intervals for individual sensitivity and specificity are Wilson intervals in [metrics.csv](metrics.csv). GC precision is undefined because it never predicted a positive. The scored fits returned no warning or failure messages."""]
rows = []
for method,r in primary.iterrows():
    rows.append([method,frac(r.tp,r.tp+r.fn),frac(r.tn,r.tn+r.fp),
                 *[metric(r[key]) for key in ("accuracy","precision","recall","binary_f1","macro_f1")],
                 frac(r.n_scored,r.n_attempted),int(r.failures)])
lines.append(md(["Method","Sensitivity","Specificity","Accuracy","Precision","Recall","Binary F1","Class-macro F1","Coverage","Failures"],rows))
auto, old, bc = (primary.loc[m] for m in [METHODS[1],METHODS[0],"GG-BC"])
fits = pd.read_csv(ROOT/"mb_band_fits.csv")
orders = fits[fits.cohort.eq("sustained")].groupby("method").fit_order.median()
lines.append(
    f"Automatic order detected {int(auto.tp)} of 30 positives and made {int(auto.fp)} false-positive decisions. "
    f"The old rule detected {int(old.tp)} and made {int(old.fp)} false-positive decisions. "
    f"Analytical GG-BC detected {int(bc.tp)} and made {int(bc.fp)} false-positive decisions. "
    f"Median order across the 90 positive band fits was "
    f"{orders.loc[METHODS[1]]:g} "
    f"for automatic and "
    f"{orders.loc[METHODS[0]]:g} "
    f"for the old rule.")

lines.append("""## Comparison with the near-fixed regime

The matched-horizon panel uses the same 30 realization seeds, the same settings and the same 150 controls as the sustained panel. Its only input change is the positive-case timing map. The historical columns reproduce the frozen H=25 regime and its original control choices, including unfiltered MB-VLGC controls. GC retains its implicit length-scaled CCF search in all columns, and TE has no explicit lag cap. Matched and historical results are separate estimands.""")
rows = []
for method in METHODS:
    s,n,f = primary.loc[method],near.loc[method],frozen.loc[method]
    q = PAIRS[(PAIRS.panel.eq(method)) & PAIRS.metric.eq("sensitivity")].iloc[0]
    rows.append([method,frac(s.tp,s.tp+s.fn),frac(n.tp,n.tp+n.fn),frac(f.tp,f.tp+f.fn),
                 frac(f.tn,f.tn+f.fp),interval(q),f"{q.mcnemar_exact:.4g}"])
lines.append(md(["Method","Sustained","Near-fixed matched H","Near-fixed frozen","Frozen controls","Sustained − matched near-fixed (pp, 95% CI)","Exact p"],rows))
lines.append("""## Paired comparisons of the MB-VLGC variants and GG-BC

Differences are A minus B in percentage points. Intervals use 50,000 paired, class-stratified percentile resamples with a fixed seed. McNemar tests are two-sided and exact. The pooled test compares correctness, and subgroup tests compare correctness within positives or controls. P-values and intervals are pointwise. When paired outcomes are identical, the empirical interval may collapse to zero. [Paired results](paired_comparisons.csv) contain subgroup tests and the matched near-fixed comparisons.""")
rows = []
pooled = PAIRS[(PAIRS.panel.eq("sustained")) & PAIRS.scope.eq("pooled")]
for (a,b),group in pooled.groupby(["a","b"],sort=False):
    q=group.set_index("metric")
    r=q.loc["accuracy"]
    rows.append([a,b,interval(q.loc["sensitivity"]),interval(q.loc["specificity"]),
                 interval(r),interval(q.loc["binary_f1"]),interval(q.loc["macro_f1"]),
                 f"{int(r.a_only_correct)}, {int(r.b_only_correct)}",f"{r.mcnemar_exact:.4g}"])
lines.append(md(["A","B","Sensitivity","Specificity","Accuracy","Binary F1","Class-macro F1","A-only, B-only correct","Exact p"],rows))
rows = []
for (a,b,scope),group in PAIRS[(PAIRS.panel.eq("sustained")) & PAIRS.scope.ne("pooled")].groupby(
        ["a","b","scope"],sort=False):
    r=group.iloc[0]
    rows.append([a,b,scope,r.both_scored, f"{int(r.a_only_correct)}, {int(r.b_only_correct)}",f"{r.mcnemar_exact:.4g}"])
lines.append(md(["A","B","Scope","Both scored","A-only, B-only correct","Exact p"],rows))
lines.append("""## Generator validity and spectral effects

The sustained cases average 30.50% non-base delay per carrier (30.45–30.56%) compared with 0.79% in the near-fixed cases and 30.50% in the frozen single-component cases. The source index moves backward at each hold entry, as in the single-component mechanism, and resumes its baseline mapping at exit. The two holds are staggered across carriers and can overlap. Each valid source is a prior sample in the available record. Early samples with no source from a particular carrier retain that carrier's frozen zero contribution.

The new maximum delays are 104–401 samples, covered by the configured H range of 106–407 on the same cases. The horizon is ceil(0.205N) and remains within the notebook's floor(N/4) cap. The broader nominal horizon applies to MB-VLGC, original VLGC, VLTE, analytical GG-BC and the fit and decision ranges for PCMCI+. GC retains its native automatic CCF horizon ceil(0.20N); TE keeps its no-cap interface. The [protocol](protocol.md) documents each change.

Whole-record one-sided FFT power fractions include DC and use the effective band cutoffs of 1.25–20, 20–60 and 60–100 Hz. The 10/40/80 Hz target carriers retain 70.8%, 69.7% and 70.9% in their own bands, versus 99.6%, 99.1% and 98.9% near fixed. Outside-band power in the observed Y mixture increases from 2.5% to 23.3%, including an increase in DC from 0.02% to 3.88%. The underlying X mixture is identical between the regimes. The strongest non-DC peak stays within 1 Hz of the carrier in 28/30, 27/30 and 29/30 sustained cases, respectively. The remaining peaks shift into the sub-Hz range. The filter outputs can contain signal from other carriers. [Per-case spectra](spectra.csv), [power allocation figure](figures/spectral_allocation.pdf), [case 001 spectra](figures/spectra_case_001.pdf).""")
lines.append("""## Regression orders, band detections and lag trajectories

The old inclusive variant uses the pre-correction regression-order rule. The automatic variant selects order by the raw signed R-style CCF peak, floored at one. The variants have identical hybrid and raw DTW paths. A negative alignment anchor skips DTW, and a nonnegative anchor is the actual inclusive DTW bound. The configured H covers generated delays. DTW ran on 52 of 90 sustained band fits per variant. Among fits with DTW, each band's mean proportion of non-base samples inside the actual window was only 7.7–22.5%. A band detection below is the notebook's F-test-or-BIC flag. Fisher aggregation uses the p-values for the pooled MB-VLGC decision.""")
rows=[]
for r in BANDS.itertuples():
    if r.cohort == "near_matched":
        continue
    rows.append([r.cohort,r.method,r.band.replace("band_",""),frac(r.detected,r.attempts),
                 f"{r.order_min:g} / {r.order_median:g} / {r.order_max:g}",f"{r.anchor_min:g} to {r.anchor_max:g}",
                 f"{int(r.dtw_used)}; {r.dtw_min:g} to {r.dtw_max:g}"])
lines.append(md(["Panel","MB order rule","Band","Band detections","Order min / median / max","Signed CCF anchor range","DTW fits; bound range"],rows))
lines.append("""[Band-level fits](mb_band_fits.csv) include nominal and effective search bounds, actual orders, anchors and results. [Baseline diagnostics](baseline_diagnostics.csv) summarize selected VLGC, GC and GG-BC orders and TE/VLTE embeddings, and the [individual predictions](predictions.csv) include PCMCI+ detected lags. TE and PCMCI+ have no selected VAR-style regression order. Analytical GG-BC does not estimate a time-varying lag path.""")
rows=[]
for (cohort,band), frames in LAGS[(LAGS.method.eq(METHODS[1])) & LAGS.scope.eq("nonbase")].groupby(["cohort","band"]):
    rows.append([cohort,band.replace("band_",""),len(frames),frames.fraction_within_dtw_bound.notna().sum(),
                 f"{frames.fraction_within_dtw_bound.mean():.1%}",f"{frames.hybrid_mae.median():.1f}",
                 f"{frames.effective_mae.median():.1f}"])
lines.append(md(["Panel","Band","Cases","DTW available","Non-base truth within bound, mean among DTW fits","Median case hybrid MAE","Median case effective first-regressor MAE"],rows))
lines.append("""These errors compare each filtered-band path to the nominal carrier's truth. Cross-carrier leakage and sinusoidal phase ambiguity limit that interpretation. The hybrid output for a skipped negative-anchor fit contains the signed CCF anchor as a placeholder. Its MAE describes that output, while the effective trajectory reflects contemporaneous unwarped X at the first regressor. The order rules can retain different initial observations. The plots show the current variant's effective path. [Lag error table](lag_errors.csv), [representative plots](figures/), [raw, hybrid and effective arrays](mb_paths/), [original R alignment arrays](r_paths/).""")
lines.append("""## Reproducibility

[Inputs and hashes](inputs.csv), [frozen source manifest](source_hashes.sha256), [pre-run freeze](pre_evaluation.sha256), [coverage and failures](failures.csv), [analytical frequency tests](bc_frequencies/), and [execution instructions](README.md). Bootstrap GG was excluded. The paired confidence intervals use resampling of saved predictions.""")
(ROOT/"report.md").write_text("\n\n".join(lines)+"\n")
