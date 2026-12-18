"""Summarize the single-setting follow-up separately from the primary lag sweep."""
from pathlib import Path

import pandas as pd

OUT=Path("gg_differentiation/vlgc_paper_replication")
inputs=pd.read_csv(OUT/"dataset_hashes.csv")
parts=[pd.read_csv(OUT/name) for name in (
    "additional_r_predictions.csv","additional_pcmci_predictions.csv","additional_bootstrap_predictions.csv")]
preds=pd.concat(parts,ignore_index=True).merge(inputs,on=["version","filename"],validate="many_to_one")
assert not preds.duplicated(["version","filename","method"]).any()
assert preds.predicted.isna().equals(preds.error.notna())
expected={"GG analytical":(60,60),"TE":(60,60),"VLTE":(60,60),
          "PCMCI+ (notebook)":(60,60),"PCMCI+ (default alpha)":(60,60),"GG bootstrap":(60,1)}
assert preds.groupby(["method","version"]).size().unstack().apply(tuple,axis=1).to_dict()==expected
preds.to_csv(OUT/"additional_predictions.csv",index=False,na_rep="NA")
primary=preds[~(preds.method.eq("GG bootstrap")&preds.version.eq("scaled"))]
rows=[]
for (v,m,g),r in pd.concat((primary,primary.assign(model="pooled"))).groupby(["version","method","model"]):
    scored=r[r.predicted.notna()]
    tp=scored.actual & scored.predicted.eq(True)
    tn=~scored.actual & scored.predicted.eq(False)
    positives=int(scored.actual.sum())
    negatives=len(scored)-positives
    rows.append(dict(version=v,method=m,model=g,tp=int(tp.sum()),fn=positives-int(tp.sum()),tn=int(tn.sum()),
        fp=negatives-int(tn.sum()),sensitivity=tp.sum()/positives if positives else None,
        specificity=tn.sum()/negatives if negatives else None,coverage=len(scored)/len(r),
        n_total=len(r),n_scored=len(scored)))
metrics=pd.DataFrame(rows)
metrics.to_csv(OUT/"additional_metrics.csv",index=False,na_rep="NA")
print(metrics[metrics.model.eq("pooled")].to_string(index=False))
print("Scaled bootstrap compute probe:")
print(preds[preds.method.eq("GG bootstrap")&preds.version.eq("scaled")][
    ["filename","n","max_lag","predicted","runtime_sec","error"]].to_string(index=False))
