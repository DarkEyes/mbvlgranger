"""Write the R-generated samples into the benchmark's MAT format and record their hashes."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat,loadmat

OUT=Path("gg_differentiation/vlgc_paper_replication")
rows=json.loads((OUT/"generator_manifest.json").read_text())
with (OUT/"series.bin").open("rb") as stream:
    for r in rows:
        n,lag=r["n"],r["lag"]
        samples=np.fromfile(stream,dtype="<f8",count=2*n)
        assert samples.size==2*n
        x,y=samples.reshape(2,n)
        dir=OUT/r["version"]
        dir.mkdir(exist_ok=True)
        path=dir/r["filename"]
        meta=dict(type="variable" if r["actual"] else "random",dataset_num=r["dataset_num"],
                  length=n,true_causality=int(r["actual"]),true_lag=lag if r["actual"] else 0,
                  regime=r["model"],seed=r["seed"],generator="SimpleSimulationVLtimeseries",
                  description="Native VLGC package replication; temporal sampling in indices")
        payload=dict(x=x,y=y,fs=np.array([250.]),metadata=meta)
        if r["actual"]:
            t=np.arange(n)
            src=t-lag
            lo=r["hold_start_raw"]-lag-1
            hi=r["hold_end_raw"]-lag
            src[lo:hi]=r["held_source_raw"]-lag-1
            r["source_backsteps"]=int(np.sum(np.diff(src)<0))
            # Native X appends lag-1 zeros on trimming, outside the causal source window.
            np.testing.assert_array_equal(y[lo:hi],x[src[lo:hi]])
            payload.update(variable_lags=t-src,source_indices=src,
                           switch_points=np.array([0,lo,hi,n]))
        savemat(path,payload)
        check=loadmat(path,simplify_cells=True)
        np.testing.assert_array_equal(check["x"],x)
        np.testing.assert_array_equal(check["y"],y)
        r["md5"]=hashlib.md5(path.read_bytes()).hexdigest()
        r["path"]=str(path)
        r["fs"]=250
    assert not stream.read(1)
for version in ("original_200","scaled"):
    series=[dict(r,type="variable" if r["actual"] else "random",length=r["n"],
                 true_causality=r["actual"],true_lag=r["lag"] if r["actual"] else None)
            for r in rows if r["version"]==version]
    (OUT/version/"dataset_metadata.json").write_text(json.dumps(series,indent=2)+"\n")
df=pd.DataFrame(rows)
assert df.groupby(["version","model","actual"]).size().eq(15).all()
df.to_csv(OUT/"dataset_hashes.csv",index=False)
print("Saved 120 MAT files, with 30 causal and 30 independent samples per version.")
