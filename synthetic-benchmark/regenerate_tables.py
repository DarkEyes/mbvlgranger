"""Regenerate approved Batch 1 tables and paired results from archived decisions."""
import argparse
from json import loads
from hashlib import md5, sha256
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
PROVENANCE = ROOT / "provenance"
ARCHIVE = ROOT / "archive" / "synthetic_final.zip"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="New directory for regenerated results")
args = parser.parse_args()
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=False)

OLD="MB-VLGC (inclusive DTW)"
AUTO="MB-VLGC (inclusive DTW, R auto order)"
GG="GG (analytical BC)"
METHODS={OLD:"MB-VLGC old",AUTO:"MB-VLGC auto","VLGC (original)":"VLGC","GC":"GC","TE":"TE","VLTE":"VLTE","PCMCI+ (notebook)":"PCMCI+",GG:"GG-BC"}
REGIMES={"basic":"fixed_lag","variable":"paper_scaled_variable_lag","broadband":"spectrally_rich",
         "multifreq":"multi_frequency_fixed","multifreq_variable":"multi_frequency_variable","random":"independent_noise"}
archive_hash = "48199754333c4a45f3ede03a1d7f5e90b4ea0f458d5cfd114ee28bbf89e5c770"
release = loads((ROOT / "release_archive.json").read_text())
assert release["original_archive_sha256"] == archive_hash
assert sha256(ARCHIVE.read_bytes()).hexdigest() in {archive_hash, release["review_archive_sha256"]}
with ZipFile(ARCHIVE) as z:
    def read(name):
        return pd.read_csv(z.open(f"synthetic_final/{name}.csv"))
    final=read("dataset_hashes")
    predictions=read("predictions")
    frozen_i=read("table_i")
    frozen_ii=read("table_ii")
    members=read("matched_membership").set_index("filename")
    for r in final.itertuples():
        data=z.read(f"synthetic_final/data/{r.filename}")
        assert md5(data).hexdigest()==r.md5
assert len(final) == 300 and final.md5.nunique() == 300
config = loads((PROVENANCE / "config.json").read_text())
with ZipFile(ARCHIVE) as z:
    frozen_config = loads(z.read("synthetic_final/config.json"))
source_hashes = config["source_sha256"] | frozen_config["source_sha256"]
source_files = {
    "revised_inputs.csv": "synthetic_revision/full_benchmark/inputs.csv",
    "revised_predictions.csv": "synthetic_revision/full_benchmark/predictions.csv",
    "dataset_hashes.csv": "gg_differentiation/vlgc_paper_replication/dataset_hashes.csv",
    "predictions.csv": "gg_differentiation/vlgc_paper_replication/predictions.csv",
    "reference_predictions.csv": "gg_differentiation/vlgc_auto_order/reference_predictions.csv",
    "benchmark_predictions.csv": "gg_differentiation/vlgc_auto_order/benchmark_predictions.csv",
    "variant.py": "gg_differentiation/vlgc_auto_order/variant.py",
}
for filename, original in source_files.items():
    assert sha256((PROVENANCE / filename).read_bytes()).hexdigest() == source_hashes[original]

revised = pd.read_csv(PROVENANCE / "revised_inputs.csv").query("cohort=='revised'")
raw = pd.read_csv(PROVENANCE / "revised_predictions.csv").query("cohort=='revised'")
reference = pd.read_csv(PROVENANCE / "predictions.csv").query(
    "version=='scaled' and actual and fraction==0.2 and method=='MB-VLGC inclusive'")
mapping=final.merge(revised,on="filename",suffixes=("_final","_revised"),validate="one_to_one")
mismatch=mapping.md5_final.ne(mapping.md5_revised)
assert mismatch.sum()==30 and mapping.loc[mismatch,"regime_final"].eq("variable").all()
paper=reference.merge(final[final.regime.eq("variable")],left_on=["filename","reference_length_file","md5","n","max_lag"],
                      right_on=["paper_filename","filename","md5","n","max_lag"],validate="one_to_one")
assert len(paper)==30
ref=pd.read_csv(PROVENANCE/"reference_predictions.csv").query("version=='scaled' and actual")
benchmark=pd.read_csv(PROVENANCE/"benchmark_predictions.csv")
keys=["filename","md5","n","actual","regime","max_lag"]
prior_manifest=pd.read_csv(PROVENANCE/"dataset_hashes.csv")
assert len(prior_manifest.merge(reference,on=["filename","version","md5","n"]))==30
audit=[]
for method,variant in [(OLD,"before"),(AUTO,"after")]:
    sealed=predictions[predictions.method.eq(method)]
    assert len(sealed)==300 and sealed.filename.nunique()==300
    assert len(sealed.merge(final,on=keys,validate="one_to_one"))==300
    assert sealed.predicted.notna().all() and sealed.status.eq("success").all()
    base=benchmark[benchmark.variant.eq(variant)].merge(revised,on=["filename","n","actual","regime"],validate="one_to_one")
    kept=sealed[sealed.regime.ne("variable")].merge(base,on=keys,suffixes=("_sealed","_archived"),validate="one_to_one")
    assert len(kept)==270 and kept.predicted_sealed.eq(kept.predicted_archived).all()
    replace=ref[ref.variant.eq(variant)].rename(columns={"filename":"paper_filename"}).merge(
        sealed[sealed.regime.eq("variable")],on=["paper_filename","n","max_lag","actual"],suffixes=("_archived","_sealed"),validate="one_to_one")
    assert len(replace)==30 and replace.predicted_sealed.eq(replace.predicted_archived).all()
    assert len(replace.merge(reference,left_on=["paper_filename","filename","md5","n","max_lag"],
                            right_on=["filename","reference_length_file","md5","n","max_lag"]))==30
    if method==OLD:
        old_kept=sealed[sealed.regime.ne("variable")].merge(raw[raw.method.eq(OLD)],
            on=keys[:-1],suffixes=("_sealed","_raw"),validate="one_to_one")
        assert len(old_kept)==270 and old_kept.predicted_sealed.eq(old_kept.predicted_raw).all()
        old_ref=sealed[sealed.regime.eq("variable")].merge(reference,left_on=["paper_filename","filename","md5","n","max_lag"],
            right_on=["filename","reference_length_file","md5","n","max_lag"],suffixes=("_sealed","_raw"),validate="one_to_one")
        assert len(old_ref)==30 and old_ref.predicted_sealed.eq(old_ref.predicted_raw).all()
    for r in sealed.itertuples():
        audit.append(dict(method=METHODS[method],filename=r.filename,regime=r.regime,md5=r.md5,n=r.n,nominal_horizon=r.max_lag,
                          predicted=r.predicted,source_filename=r.paper_filename if r.regime=="variable" else r.filename,
                          provenance=r.reused_from))
pd.DataFrame(audit).to_csv(OUT/"hash_audit.csv",index=False)

p=predictions[predictions.method.isin(METHODS)].copy()
assert len(p)==2400 and len(p.merge(final,on=keys,validate="many_to_one"))==2400
p.method=p.method.map(METHODS)
wide=p.pivot(index="filename",columns="method",values="predicted").join(final.set_index("filename")[["actual","regime"]])
target=wide[wide.regime.isin(["multifreq","multifreq_variable","random"])]
common=wide.dropna(subset=list(METHODS.values()))
historical=wide.loc[members.all_methods_scored]
assert (len(target),len(common),len(historical))==(210,270,240)
assert target.index.is_unique and target.actual.value_counts().to_dict() == {False:150, True:60}
assert set(wide.loc[wide["GG-BC"].isna()].regime)=={"basic"}
assert common.index.equals(wide.index[wide.regime.ne("basic")])
assert len(wide.loc[wide["GG-BC"].isna()]) == 30
assert p.loc[p.status.ne("success"), "method"].eq("GG-BC").all()
old_variable = wide.loc[wide.regime.eq("variable"), "MB-VLGC old"]
assert len(old_variable) == 30 and old_variable.eq(False).all()
common[["regime", "actual"]].join(final.set_index("filename")[["md5"]]).to_csv(
    OUT / "common270_membership.csv")


def ratio(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)

def metrics(counts):
    tn,fp,fn,tp=np.moveaxis(counts,-1,0)
    f1=ratio(2*tp,2*tp+fp+fn)
    return dict(accuracy=ratio(tp+tn,tp+tn+fp+fn),precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                binary_f1=f1,macro_f1=(f1+ratio(2*tn,2*tn+fp+fn))/2)

def score(frame,m):
    k=np.bincount(frame.actual.astype(int)*2+frame[m].astype(int),minlength=4)
    return metrics(k),k

def summarize(label,frame):
    columns={}
    for source,m in METHODS.items():
        valid=frame.dropna(subset=[m])
        stats,k=score(valid,m)
        result=dict(**stats,scored=len(valid),tn=k[0],fp=k[1],fn=k[2],tp=k[3])
        table=frozen_i[frozen_i.panel.eq("multi_frequency_pooled")] if label=="table1" else frozen_ii
        if label in {"table1","table2"}:
            row=table[table.method.eq(source)].iloc[0]
            for key,value in stats.items():
                archived_key="overall_accuracy" if label=="table2" and key=="accuracy" else key
                assert np.isclose(value,row[archived_key])
            assert len(valid)==row.n_scored
        for regime,key in REGIMES.items():
            block=valid[valid.regime.eq(regime)]
            result[key]=block[m].eq(block.actual).mean()
            if label=="table2":
                assert np.isclose(result[key],row[key],equal_nan=True)
        columns[m]=result
    frame=pd.DataFrame(columns)
    frame.to_csv(OUT/f"{label}.csv")
    return frame

summaries = {
    label: summarize(label, frame)
    for label, frame in [("table1", target), ("table2", wide),
                         ("common270", common), ("historical240", historical)]
}

# Use the approved source as a layout template. Replace every score cell
# with its independently recomputed result before comparing the output.
display_rows = {
    "table1": {
        "Accuracy": "accuracy", "Precision": "precision", "Recall": "recall",
        "F1-Score": "binary_f1",
    },
    "table2": {
        "Fixed-lag": "fixed_lag", "Variable-lag (scaled paper)": "paper_scaled_variable_lag",
        "Spectrally rich": "spectrally_rich", "Multi-frequency fixed": "multi_frequency_fixed",
        "Multi-frequency variable": "multi_frequency_variable", "Random Noise": "independent_noise",
        "Pooled accuracy": "accuracy", "Macro-F1": "macro_f1", "Coverage": "scored",
    },
}
approved = ROOT / "approved"
expected_tex = (approved / "tables_1_and_2.tex").read_text()
tex_lines = []
verified_rows = []
for line in expected_tex.splitlines(keepends=True):
    label = line.partition(" & ")[0]
    for table, labels in display_rows.items():
        if label in labels:
            values = summaries[table].loc[labels[label]]
            if label == "Coverage":
                cells = [f"{int(value)}/{len(wide)}" for value in values]
            else:
                cells = ["--" if pd.isna(value) else f"{value:.3f}" for value in values]
            line = " & ".join([label, *cells]) + " " + chr(92) * 2 + "\n"
            verified_rows.append(label)
            break
    tex_lines.append(line)
assert len(verified_rows) == len(set(verified_rows)) == 13
(OUT / "tables_1_and_2.tex").write_text("".join(tex_lines))

comparisons=[(a,b) for a,b in combinations(METHODS.values(),2) if a.startswith("MB-VLGC")]
comparisons=[(b,a) if a=="MB-VLGC old" and b=="MB-VLGC auto" else (a,b) for a,b in comparisons]
cache={}
rows=[]
for scope,frame in [("Table 1",target),("Table 2 common",common),("Table 2 largest pairwise",wide),("Earlier common 240",historical)]:
    for a,b in comparisons:
        group=frame.dropna(subset=[a,b])
        key=(a,b,tuple(group.index))
        if key not in cache:
            rng=np.random.default_rng(761216)
            draws=np.zeros((50000,8),dtype=int)
            for _,part in group.groupby("regime"):
                labels=4*part.actual.astype(int)+2*part[a].astype(int)+part[b].astype(int)
                frequency=np.bincount(labels,minlength=8)
                draws+=rng.multinomial(len(part),frequency/len(part),size=len(draws))
            masks=[(np.arange(8)>>1),2*(np.arange(8)>>2)+(np.arange(8)&1)]
            boot=[metrics(draws@(mask[:,None]==np.arange(4))) for mask in masks]
            acc_a=group[a].eq(group.actual)
            acc_b=group[b].eq(group.actual)
            n10=int((acc_a & ~acc_b).sum())
            n01=int((~acc_a & acc_b).sum())
            result=dict(n=len(group),a_only=n10,b_only=n01,
                        exact_p=binomtest(n10,n10+n01,.5).pvalue if n10+n01 else 1.)
            point_a,point_b=score(group,a)[0],score(group,b)[0]
            for metric in point_a:
                result[f"delta_{metric}"]=point_a[metric]-point_b[metric]
                result[f"{metric}_lo"],result[f"{metric}_hi"]=np.quantile(boot[0][metric]-boot[1][metric],[.025,.975])
            cache[key]=dict(test_id=len(cache)+1,**result)
        rows.append(dict(scope=scope,a=a,b=b,**cache[key]))
pairs=pd.DataFrame(rows)
pvals=pairs.drop_duplicates("test_id").set_index("test_id").exact_p.sort_values()
pairs["holm_all_distinct"]=pairs.test_id.map((pvals*np.arange(len(pvals),0,-1)).cummax().clip(upper=1))
pairs.to_csv(OUT/"paired_comparisons.csv",index=False)
print(f"Holm across {len(cache)} distinct tests")
print(pairs[(pairs.b.eq("GG-BC")|pairs.b.eq("MB-VLGC old")) & pairs.scope.ne("Earlier common 240")]
      [["scope","a","b","n","a_only","b_only","exact_p","holm_all_distinct","delta_accuracy","accuracy_lo","accuracy_hi",
        "delta_macro_f1","macro_f1_lo","macro_f1_hi"]].to_string(index=False))
print(p[p.status.ne("success")].groupby(["method","regime","status"]).size())
print(p[p.status.ne("success")].error.head(2).to_list())

for name in ("table1.csv", "table2.csv", "common270.csv", "historical240.csv",
             "paired_comparisons.csv", "hash_audit.csv", "tables_1_and_2.tex", "common270_membership.csv"):
    assert (OUT / name).read_bytes() == (approved / name).read_bytes(), name

# Preserve the dated approval export and produce the final manuscript styling
# from the very same regenerated cells.
final_lines = []
for line in tex_lines:
    label = line.partition(" & ")[0]
    if label in verified_rows and label != "Coverage":
        _, *cells = line.removesuffix(" " + "\\" * 2 + "\n").split(" & ")
        best = max(float(cell) for cell in cells if cell != "--")
        cells = [rf"\textbf{{{cell}}}" if cell != "--" and float(cell) == best else cell for cell in cells]
        if label == "Pooled accuracy":
            final_lines.append("\\hline\n")
        if label == "Macro-F1":
            label = r"\textbf{Macro-F1}"
        line = " & ".join([label, *cells]) + " " + "\\" * 2 + "\n"
    elif line.startswith(r"\begin{tabular}"):
        final_lines.append("\\resizebox{\\linewidth}{!}{%\n")
    elif line.startswith(r"\end{tabular}"):
        line = "\\end{tabular}%\n}\n"
    for policy, earlier in (("HC", "old order"), ("AO", "auto order")):
        line = line.replace(
            rf"\shortstack{{\textbf{{MB-VLGC}}\\\textbf{{({earlier})}}}}",
            rf"\shortstack{{\rule{{0pt}}{{2.1ex}}\textbf{{MB-VLGC-}}\\\textbf{{{policy}}}}}",
        )
    final_lines.append(line)
(OUT / "final_tables_1_and_2.tex").write_text("".join(final_lines))
print("Verified both 300-case MB-VLGC hash mappings, every approved export and all 104 table entries.")
