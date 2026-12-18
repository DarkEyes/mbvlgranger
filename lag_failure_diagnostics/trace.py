"""Trace native fits and compare alignments on shared in-bounds observation rows."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import f as f_dist

OUT = Path("lag_failure_diagnostics")
DATA = Path("vlgranger_test_data")


def notebook_class():
    path = Path("bandpass-granger.ipynb")
    cell = json.loads(path.read_text())["cells"][3]
    tree = ast.parse("".join(cell["source"]), filename=f"{path}:cell[3]")
    tree.body = [node for node in tree.body if isinstance(
        node, (ast.Import, ast.ImportFrom, ast.ClassDef)
    )]
    ns = {}
    exec(compile(tree, f"{path}:cell[3]", "exec"), ns)
    return ns["VLGrangerCausality"]


def paired_fit(y, restricted, extra, n_for_penalty):
    h0 = np.column_stack([np.ones(len(y)), restricted])
    h1 = np.column_stack([h0, extra])
    b0, _, rank0, _ = np.linalg.lstsq(h0, y, rcond=None)
    b1, _, rank1, _ = np.linalg.lstsq(h1, y, rcond=None)
    r0, r1 = y-h0@b0, y-h1@b1
    s0, s1 = r0@r0, r1@r1
    n = len(y)
    df0, df1 = rank1-rank0, n-rank1
    f = max(0., (s0-s1)/df0/(s1/df1)) if df0 > 0 and s1 > 0 else np.nan
    bic0 = (s0/n_for_penalty)*n_for_penalty**(h0.shape[1]/n_for_penalty)
    bic1 = (s1/n_for_penalty)*n_for_penalty**(h1.shape[1]/n_for_penalty)
    return dict(n_used=n, rss0=s0, rss1=s1, rank0=rank0, rank1=rank1, bic0=bic0, bic1=bic1,
                ratio=1-bic1/bic0, f=f, f_p=f_dist.sf(f,df0,df1) if df0 else np.nan,
                f_df_num=df0, f_df_den=df1)


def compare(y, x, truth, estimated, estimated_lag, delay, p, shift, alternatives, original_n):
    t = np.arange(max(p, p + max(truth.max(), delay) - shift), len(y))
    history = t[:, None] - np.arange(1, p+1)
    aligned_history = history + shift
    source = aligned_history - truth[aligned_history]
    assert (source >= 0).all() and (source < t[:,None]).all()
    h0 = y[history]
    regressors = {"estimated": estimated[aligned_history], "oracle": x[source],
                  "ordinary": x[history]}
    if delay > 0:
        regressors["cross_correlation_fixed"] = x[aligned_history-delay]
    regressors.update({name: series[aligned_history] for name, (series, _) in alternatives.items()})
    strictly_past = np.ones(len(t), dtype=bool)
    for lag in [estimated_lag, *(lag for _, lag in alternatives.values())]:
        strictly_past &= (aligned_history - lag[aligned_history] < t[:, None]).all(axis=1)
    for scope, mask in (("in_bounds", np.ones(len(t), dtype=bool)), ("strictly_past_X", strictly_past)):
        if not mask.any():
            continue
        for name, h1 in regressors.items():
            yield dict(alignment=name, row_scope=scope, first_row=int(t[mask][0]), last_row=int(t[mask][-1]),
                       **paired_fit(y[t[mask]], h0[mask], h1[mask], len(y) if original_n else int(mask.sum())))


if __name__ == "__main__":
    base = notebook_class()

    class Trace(base):
        def __init__(self, inclusive=False):
            super().__init__()
            self.raw = None
            self.inclusive = inclusive

        def dtw_variable_alignment(self, Y, X, window_size):
            self.raw = super().dtw_variable_alignment(Y, X, window_size + int(self.inclusive))
            return self.raw

    inventory = pd.read_csv("mb_vlgc_benchmark/dataset_hashes.csv").query("regime in ['basic','variable']")
    predictions = pd.read_csv("mb_vlgc_benchmark/predictions.csv")
    predictions = predictions.pivot(index="filename", columns="method", values="predicted")
    r_models = pd.read_csv(OUT / "r_models.csv")
    r_trace = pd.read_csv(OUT / "r_trajectories.csv")
    sources = []
    traces = []
    generator = []
    models = []
    comparisons = []
    assert len(inventory) == 60
    for row in inventory.itertuples():
        filename = row.filename
        path = DATA / filename
        assert hashlib.md5(path.read_bytes()).hexdigest() == row.md5
        d = loadmat(path, simplify_cells=True)
        x, y = d["x"], d["y"]
        truth = np.full(len(y), 20, dtype=int) if row.regime == "basic" else d["variable_lags"].astype(int)
        t = np.arange(len(y))
        valid = t >= truth
        oracle = t[valid]-truth[valid]
        c = d["metadata"]["coupling_coeff"]
        eps = y[valid] - c*x[oracle]
        if row.regime == "basic":
            assert np.max(np.abs(eps)) == 0
        runs = np.r_[0,np.flatnonzero(np.diff(truth))+1,len(y)]
        generator.append(dict(filename=filename, regime=row.regime, n=len(y), coupling=c,
                              true_profile=";".join(f"{a}:{b-1}={truth[a]}" for a,b in zip(runs[:-1],runs[1:])),
                              noise_rms=np.sqrt(np.mean(eps**2)),
                              source_backsteps=int((np.diff(oracle)<0).sum())))
        model = Trace()
        native = model.analyze_causality(y, x, max_lag=25, alpha=.05, gamma=.5, auto_lag=True,
                                         allow_neg_lag=True)
        assert bool(native["XgCsY"]) == predictions.loc[filename,"MB-VLGC"]
        p = int(native["max_lag"])
        cc, cc_cor, _ = model.cross_correlation_analysis(y, x, 25)
        foll = native["following_result"]
        inclusive_model = Trace(inclusive=True)
        inclusive = inclusive_model.following_relation_analysis(y, x, 25, allow_neg_lag=True)
        shift = int(foll["opt_delay"] != 0)
        m0, m1 = native["model_H0"], native["model_H1"]
        models.append(dict(filename=filename, method="MB-VLGC", n=len(y), p=p, n_used=len(m1.resid),
                           rss0=m0.ssr, rss1=m1.ssr, rank0=m0.model.rank, rank1=m1.model.rank,
                           bic0=native["BIC_H0"], bic1=native["BIC_H1"], ratio=native["BIC_diff_ratio"],
                           f=native["ftest"], f_p=native["p_val"], bic_prefers_h1=native["XgCsY_BIC"],
                           predicted=native["XgCsY"], f_df_num=p, f_df_den=len(y)-3*p-1))
        r = r_trace[r_trace.filename.eq(filename)].reset_index(drop=True)
        assert np.array_equal(r.t,t)
        rp = r_models[(r_models.filename==filename) & (r_models.method=="VLGC")].iloc[0]
        rg = r_models[(r_models.filename==filename) & (r_models.method=="GC")].iloc[0]
        assert bool(rp.predicted) == predictions.loc[filename,"VLGC"]
        assert bool(rg.predicted) == predictions.loc[filename,"GC"]
        mb_selected = foll["opt_index_vec"] if cc >= 0 else np.zeros_like(t)
        assert np.allclose(foll["nX"], (1 if cc_cor >= 0 or cc < 0 else -1)*x[t-mb_selected])
        rt = r.selected.to_numpy(dtype=int)
        corr = r.corrected.to_numpy(dtype=int)
        for method, ccf, corrcoef, raw, lag, candidate, order, offset in (
            ("MB-VLGC",cc,cc_cor,model.raw,mb_selected,inclusive["opt_index_vec"],p,shift),
            ("VLGC",r.cc[0],r.cc_cor[0],r.raw_dtw.to_numpy(),rt,corr,int(rp.p),int(r.cc[0]!=0)),
        ):
            raw = np.asarray(raw, dtype=float) if raw is not None else np.full(len(t),np.nan)
            idx = np.arange(order,len(y)) + offset - 1
            # First aligned regressor uses X[t+offset-1-lag].
            nonpast = int(((offset-1-lag[idx]) >= 0).sum())
            sources.append(dict(filename=filename, method=method, ccf_delay=ccf, ccf_cor=corrcoef,
                                order=order, shift=offset, raw_min=np.nanmin(raw) if np.isfinite(raw).any() else np.nan,
                                raw_max=np.nanmax(raw) if np.isfinite(raw).any() else np.nan,
                                raw_mae=np.nanmean(abs(raw[valid]-truth[valid])) if np.isfinite(raw).any() else np.nan,
                                raw_outside_cc_window=int((abs(raw)>max(0,ccf)).sum()),
                                alignment_match=np.mean(lag[valid]==truth[valid]),
                                alignment_mae=np.mean(abs(lag[valid]-truth[valid])),
                                true_above_cc=np.mean(truth[valid]>ccf),
                                selected_negative=int((lag<0).sum()), regression_first_term_nonpast=nonpast,
                                selected_min=lag.min(), selected_max=lag.max(),
                                candidate_match=np.mean(candidate[valid]==truth[valid])))
        inclusive_lag = inclusive["opt_index_vec"] if cc >= 0 else np.zeros_like(t)
        variants = [
            ("MB-VLGC", foll["nX"], mb_selected, cc, p, shift,
             {"inclusive_window": (inclusive["nX"], inclusive_lag)}, False),
            ("VLGC", r.aligned.to_numpy(), rt, int(r.cc[0]), int(rp.p), int(r.cc[0]!=0),
             {"grouped_path_lookup": (r.corrected_aligned.to_numpy(), corr)}, True),
        ]
        for method, est, lag, ccf, order, offset, other, original_n in variants:
            for change in compare(y, x, truth, est, lag, ccf, order, offset, other, original_n):
                comparisons.append(dict(filename=filename, method=method, p=order, **change))
        traces.append(pd.DataFrame(dict(filename=filename, t=t, truth=truth, truth_valid=valid,
                                       mb_cc=cc, mb_raw_dtw=model.raw, mb_selected=mb_selected,
                                       mb_inclusive=inclusive["opt_index_vec"], r_cc=r.cc, r_raw_dtw=r.raw_dtw,
                                       r_selected=r.selected, r_grouped_dtw=r.grouped_dtw, r_corrected=r.corrected)))
    for filename, rows in (("generator.csv",generator),("alignment.csv",sources),
                           ("models.csv",models + r_models.to_dict("records")),("common_rows.csv",comparisons)):
        result = pd.DataFrame(rows)
        if filename in ("models.csv","common_rows.csv"):
            for i in (0,1):
                result[f"variance{i}"] = result[f"rss{i}"]/result.n_used
                result[f"residual_variance{i}"] = result[f"rss{i}"]/(result.n_used-result[f"rank{i}"])
        result.to_csv(OUT/filename,index=False)
    pd.concat(traces).to_csv(OUT/"trajectories.csv",index=False)
    print("Verified hashes and canonical results for all 60 files and three methods.")
