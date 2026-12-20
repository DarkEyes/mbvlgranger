"""Build the result tables and matched inference from saved predictions."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

from generate import CONFIG, ROOT

METHODS = ["MB-VLGC old order", "MB-VLGC automatic", "VLGC (original)", "GC", "TE", "VLTE", "PCMCI+", "GG-BC"]
FROZEN_NAMES = {"MB-VLGC (inclusive DTW)":"MB-VLGC old order",
                "MB-VLGC (inclusive DTW, R auto order)":"MB-VLGC automatic",
                "PCMCI+ (notebook)":"PCMCI+", "GG (analytical BC)":"GG-BC"}
SOURCES = ROOT / "sources"
BOOT = CONFIG["bootstrap_resamples"]


def ratio(num, den, zero=np.nan):
    return np.divide(num, den, out=np.full(np.shape(num), zero, dtype=float), where=np.asarray(den)!=0)


def metrics(tp, tn, fp, fn):
    one = ratio(2*tp, 2*tp+fp+fn, 0)
    zero = ratio(2*tn, 2*tn+fp+fn, 0)
    return dict(sensitivity=ratio(tp,tp+fn), specificity=ratio(tn,tn+fp),
                accuracy=ratio(tp+tn,tp+tn+fp+fn), precision=ratio(tp,tp+fp),
                recall=ratio(tp,tp+fn), binary_f1=one, macro_f1=(one+zero)/2)


def wilson(k,n):
    if not n:
        return np.nan,np.nan
    z = norm.ppf(.975)
    center = (k+z*z/2)/(n+z*z)
    radius = z*np.sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return max(0,center-radius),min(1,center+radius)


def summarize(group):
    seen = group.predicted.notna()
    pos = group.actual
    pred = group.predicted.eq(True)
    tp,tn,fp,fn = (int(mask.sum()) for mask in
                    (seen & pos & pred,seen & ~pos & ~pred,seen & ~pos & pred,seen & pos & ~pred))
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,**metrics(tp,tn,fp,fn),
                sensitivity_lo=wilson(tp,tp+fn)[0], sensitivity_hi=wilson(tp,tp+fn)[1],
                specificity_lo=wilson(tn,tn+fp)[0], specificity_hi=wilson(tn,tn+fp)[1],
                n_attempted=len(group),n_scored=seen.sum(),coverage=seen.mean(),
                positive_attempted=pos.sum(),negative_attempted=(~pos).sum(),
                failures=(~seen).sum())


def paired(data, method_a, method_b, panel, scope):
    data = data.dropna(subset=["pred_a","pred_b"])
    yes = data[data.actual].sort_values("pair_id")
    no = data[~data.actual].sort_values("pair_id")
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    counts = {}
    for group, correct, good, bad in [(yes,True,"tp","fn"),(no,False,"tn","fp")]:
        a = group.pred_a.eq(correct).to_numpy()
        b = group.pred_b.eq(correct).to_numpy()
        # Multinomial resampling of the four paired correctness categories gives
        # the same bootstrap law as drawing matched dataset rows with replacement.
        key = 2*a.astype(int)+b.astype(int)
        dist = np.bincount(key,minlength=4)
        draws = rng.multinomial(len(group),dist/max(1,len(group)),size=BOOT) if len(group) else np.zeros((BOOT,4),int)
        counts[good] = (a.sum(),b.sum(),draws[:,2]+draws[:,3],draws[:,1]+draws[:,3])
        counts[bad] = (len(group)-a.sum(),len(group)-b.sum(),draws[:,0]+draws[:,1],draws[:,0]+draws[:,2])
    correct_a = data.pred_a.eq(data.actual)
    correct_b = data.pred_b.eq(data.actual)
    a_only = int((correct_a & ~correct_b).sum())
    b_only = int((correct_b & ~correct_a).sum())
    p = binomtest(a_only,a_only+b_only,.5).pvalue if a_only+b_only else 1.
    scores = [metrics(*(counts[c][i] for c in ("tp","tn","fp","fn"))) for i in range(4)]
    wanted = ["sensitivity"] if scope == "positives" else (
        ["specificity"] if scope == "controls" else ["sensitivity","specificity","accuracy","binary_f1","macro_f1"])
    rows = []
    for name in wanted:
        difference = scores[0][name]-scores[1][name]
        interval = np.quantile(scores[2][name]-scores[3][name],[.025,.975])
        rows.append(dict(panel=panel,scope=scope,a=method_a,b=method_b,metric=name,
                         both_scored=len(data),positives=len(yes),controls=len(no),
                         a_only_correct=a_only,b_only_correct=b_only,mcnemar_exact=p,
                         difference=difference,lo=interval[0],hi=interval[1]))
    return rows


def load_predictions():
    inv = pd.read_csv(ROOT/"inputs.csv")
    samples = pd.concat([pd.read_csv(ROOT/"python_predictions.csv"),pd.read_csv(ROOT/"r_predictions.csv")],
                        ignore_index=True)
    samples = samples.merge(inv,on=["filename","cohort","case"],validate="many_to_one")
    assert len(samples)==210*8 and not samples.duplicated(["filename","method"]).any()
    assert samples.predicted.isna().eq(samples.error.notna()).all()
    samples["status"] = np.where(samples.predicted.notna(),"success","failure")
    samples.to_csv(ROOT/"predictions.csv",index=False)
    samples[samples.status.eq("failure")].to_csv(ROOT/"failures.csv",index=False)
    frozen = pd.read_csv(SOURCES/"synthetic_final/predictions.csv")
    frozen["method"] = frozen["method"].replace(FROZEN_NAMES)
    frozen = frozen[frozen.method.isin(METHODS) & frozen.regime.isin(["random","multifreq_variable"])].copy()
    assert len(frozen)==180*8
    frozen["cohort"] = np.where(frozen.actual,"near_frozen","frozen_control")
    historical = samples[samples.cohort.ne("sustained") & samples.method.isin(["GC","TE"])].merge(
        frozen,on=["filename","method","md5","rng_index"],suffixes=("_new","_frozen"),validate="one_to_one")
    assert len(historical)==360 and historical.predicted_new.eq(historical.predicted_frozen).all()
    frozen.to_csv(ROOT/"frozen_reference_predictions.csv",index=False)
    return samples, frozen


def detection_tables(samples,frozen):
    panels = {
        "sustained":samples[samples.cohort.ne("near_matched")],
        "near_matched":samples[samples.cohort.ne("sustained")],
        "near_frozen":frozen,
    }
    metric_rows, comparisons = [], []
    for panel, rows in panels.items():
        for m in METHODS:
            metric_rows.append(dict(panel=panel,method=m,**summarize(rows[rows.method.eq(m)])))
        if panel == "near_frozen":
            continue
        wide = rows.pivot(index=["filename","actual"],columns="method",values="predicted").reset_index()
        for a,b in combinations([*METHODS[:2],"GG-BC"],2):
            two = wide.rename(columns={a:"pred_a",b:"pred_b","filename":"pair_id"})
            for scope, group in [("pooled",two),("positives",two[two.actual]),("controls",two[~two.actual])]:
                comparisons.extend(paired(group,a,b,panel,scope))
    for m in METHODS:
        x = samples[samples.actual & samples.method.eq(m)]
        assert len(x)==60
        wide = x.pivot(index="case",columns="cohort",values="predicted").reset_index().rename(
            columns={"sustained":"pred_a","near_matched":"pred_b","case":"pair_id"})
        comparisons.extend(paired(wide.assign(actual=True),"sustained","near_matched",m,"positives"))
    table = pd.DataFrame(metric_rows)
    table.to_csv(ROOT/"metrics.csv",index=False)
    pd.DataFrame(comparisons).to_csv(ROOT/"paired_comparisons.csv",index=False)
    return table


def lag_diagnostics():
    fits = pd.read_csv(ROOT/"mb_band_fits.csv")
    for suffix, method in [("old",METHODS[0]),("auto",METHODS[1])]:
        assert len(fits[fits.method.eq(method)])==210*3
    fit_results = []
    for (cohort, name), group in fits[fits.cohort.ne("control")].groupby(["cohort","filename"]):
        with np.load(ROOT/"mb_paths"/(name.removesuffix(".mat")+".npz")) as paths:
            for row in group.itertuples():
                j = list(CONFIG["bands"]).index(row.band)
                prefix = "old" if row.method==METHODS[0] else "auto"
                truth = paths["truth"][j]
                valid = paths["source_valid"][j]
                valid_warp = valid & (truth != CONFIG["base_delays"][j])
                raw = paths[f"{prefix}_{j}_raw"]
                hybrid = paths[f"{prefix}_{j}_hybrid"]
                effective = paths[f"{prefix}_{j}_effective"]
                for scope, mask in [("all_valid",valid),("nonbase",valid_warp)]:
                    use = mask & np.isfinite(effective)
                    raw_use = mask & np.isfinite(raw)
                    fit_results.append(dict(filename=name,cohort=cohort,case=row.case,band=row.band,
                          method=row.method,scope=scope,truth_n=mask.sum(),effective_n=use.sum(),
                          raw_n=raw_use.sum(),
                          fraction_within_dtw_bound=np.mean(truth[mask]<=row.dtw_bound) if mask.any() and pd.notna(row.dtw_bound) else np.nan,
                          hybrid_mae=np.mean(np.abs(hybrid[mask]-truth[mask])) if mask.any() else np.nan,
                          raw_mae=np.mean(np.abs(raw[raw_use]-truth[raw_use])) if raw_use.any() else np.nan,
                          effective_mae=np.mean(np.abs(effective[use]-truth[use])) if use.any() else np.nan))
    pd.DataFrame(fit_results).to_csv(ROOT/"lag_errors.csv",index=False)
    fits.groupby(["cohort","method","band"]).agg(
        attempts=("filename","size"), detected=("individual_detection","sum"),
        order_min=("fit_order","min"), order_median=("fit_order","median"), order_max=("fit_order","max"),
        horizon_min=("ccf_search","min"), horizon_max=("ccf_search","max"),
        anchor_min=("ccf_anchor","min"), anchor_median=("ccf_anchor","median"), anchor_max=("ccf_anchor","max"),
        dtw_used=("dtw_bound","count"), dtw_min=("dtw_bound","min"), dtw_max=("dtw_bound","max")
    ).to_csv(ROOT/"mb_band_summary.csv")
    r = pd.read_csv(ROOT/"r_predictions.csv")
    r.groupby(["cohort","method"]).agg(
        attempts=("filename","size"), successful=("predicted","count"),
        order_min=("fit_order","min"),order_median=("fit_order","median"),order_max=("fit_order","max"),
        horizon_min=("search_horizon","min"),horizon_max=("search_horizon","max"),
        dtw_used=("dtw_bound","count"),dtw_min=("dtw_bound","min"),dtw_max=("dtw_bound","max"),
        embedding_min=("embedding_order","min"),embedding_max=("embedding_order","max")
    ).to_csv(ROOT/"baseline_diagnostics.csv")


if __name__ == "__main__":
    samples, frozen = load_predictions()
    lag_diagnostics()
    print(detection_tables(samples,frozen).to_string(index=False))
