"""Check staged coverage, model consistency, and all saved alignment traces."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy import stats

from prepare import CFG, FS, HERE, sha
from variable import NativeVL, build

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path)
parser.add_argument("--archive-only", action="store_true", help="Check official recorded digests without requiring EDF files")
args = parser.parse_args()
out = args.out
inputs = pd.read_csv(out / "edf_manifest.csv")
observed = pd.read_csv(out / "observed_vl.csv")
var = pd.read_csv(out / "observed_var.csv")
screen = pd.read_csv(out / "observed_cross_screen.csv")
sur = pd.read_csv(out / "surrogates_surrogate_index.csv")
empirical = pd.read_csv(out / "empirical.csv")
primary = observed[(observed.preprocess == "recorded_reference") & (observed.horizon == 19) & (observed.vl_order == 3)]
assert len(inputs) == 20 and inputs.official_checksum_match.all() and (inputs.fs == FS).all()
assert set(inputs.n) == {9760} and (inputs.annotations == "T0").all()
if args.archive_only:
    official = {name: digest for digest, name in (line.split() for line in (HERE / "inputs/SHA256SUMS.txt").read_text().splitlines())}
    assert all(official[f"{row.subject}/{row.source_file}"] == row.sha256 for row in inputs.itertuples(index=False))
else:
    assert all(sha(HERE / "inputs" / row.source_file) == row.sha256 for row in inputs.itertuples(index=False))
assert len(var.groupby(["subject","run","pair","preprocess","horizon"])) == 128
assert (var.max_root < 1).all()
assert len(sur) == 1716 and not sur.duplicated(["subject","run","pair","surrogate","replicate"]).any()
n_shift = sur.surrogate.eq("circular")
assert n_shift.sum() == 1560
assert sur.loc[n_shift,"shift_samples"].between(800,8640).all()
assert (empirical.n_surrogates == 39).all() and (empirical.point_p <= empirical.max_p).all()
assert empirical.max_flag.eq(empirical.max_p <= CFG["alpha"]).all()
assert not pd.read_json(out / "observed_failures.json").shape[0]
assert not pd.read_json(out / "surrogates_failures.json").shape[0]
checks = 0
for (sub,run,pair), op in primary.groupby(["subject","run","pair"]):
    assert len(op) == 14 + 8*int(screen[(screen.subject == sub)&(screen.run == run)&(screen.pair == pair)&
                                         (screen.preprocess == "recorded_reference")].cross_eligible.iloc[0])
    with np.load(out / "shards/observed" / f"{sub}{run}_{pair}_alignment.npz") as trace:
        for r in op[op.family != "mb"].itertuples(index=False):
            tag = f"{r.direction}_{r.band}"
            lag, offsets, fixed = [trace[f"{tag}_{k}"] for k in ("lags","offsets","ccf_r")]
            np.testing.assert_allclose([lag.mean(), np.median(lag), np.diff(np.quantile(lag,[.25,.75]))[0]],
                                       [r.alignment_mean_samples,r.alignment_median_samples,r.alignment_iqr_samples])
            assert abs(lag).max() <= 19 and (offsets >= 0).all()
            assert abs((offsets==0).mean() - r.same_row_x1_share) < 1e-12
            assert abs(abs(fixed).max() - r.ccf_abs) < 1e-12
            if r.fallback:
                assert np.all(lag == r.anchor_samples) and np.all(offsets == 0)
            checks += 1
for group_id, group in observed.groupby(["subject","run","pair","preprocess","horizon","vl_order","direction"]):
    v = group[(group.family=="within") & (group.band!="broadband")]
    m = group[group.family=="mb"].iloc[0]
    with np.errstate(divide="ignore"):
        p = 1-stats.chi2.cdf(-2*np.log(v.vl_p_native).sum(),2*len(v))
    assert len(v)==5 and np.isclose(m.mb_p_native,p,atol=1e-13) and bool(m.mb_flag)==(p<=CFG["alpha"])
p = pd.read_csv(out / "paper_gc.csv")
p=p[(p.preprocess=="recorded_reference")&(p.direction=="F1_to_FC1")]
assert all(a == round(b, i) for a,b,i in zip(p.published_log_gc,p.gc_log_ratio,[2,3],strict=True))
print(f"Verified input coverage, {len(observed)} observed VL rows, {len(var)} observed VAR rows, "
      f"{len(sur)} surrogate jobs, {len(empirical)} empirical rows, and {checks} saved alignment/offset traces.")
