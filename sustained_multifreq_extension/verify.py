"""Validate preserved content, input hashes, and result join keys."""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from generate import ROOT, digest


def files_from_manifest(name):
    for line in (ROOT/name).read_text().splitlines():
        expected, path = line.split("  ",1)
        assert expected==digest(ROOT/path),path


def verify_inputs():
    files_from_manifest("pre_evaluation.sha256")
    files_from_manifest("source_hashes.sha256")
    inv=pd.read_csv(ROOT/"inputs.csv")
    assert inv.cohort.value_counts().to_dict()=={"control":150,"sustained":30,"near_matched":30}
    for d in inv.itertuples():
        p=ROOT/d.path
        assert digest(p)==d.sha256 and digest(p,"md5")==d.md5
        data=loadmat(p,simplify_cells=True)
        assert len(data["x"])==len(data["y"])==d.n
        assert d.horizon==(205*d.n+999)//1000
        if d.cohort=="sustained":
            sources=data["source_indices"]
            valid=data["valid"].astype(bool)
            lag=np.arange(d.n)-sources
            np.testing.assert_array_equal(lag,data["delay_trajectories"])
            assert np.all((sources[valid]>=0) & (sources[valid]<d.n))
            assert ((lag[valid]>0) & (lag[valid]<=d.horizon)).all()
            np.testing.assert_array_equal(data["hold_mask"].sum(axis=1),[round(.305*d.n)]*3)
    print("Verified pre-evaluation freeze, 259 archived source hashes and 210 scored-panel input hashes.")


def verify_workspace():
    import hashlib
    source_zip=ROOT.parent/"research/frozen/synthetic_final.zip"
    if source_zip.exists():
        with zipfile.ZipFile(source_zip) as z:
            names=[name for name in z.namelist() if name.startswith("synthetic_final/") and not name.endswith("/")]
            for name in names:
                assert digest(ROOT.parent/name)==hashlib.sha256(z.read(name)).hexdigest(),name
        print(f"Verified {len(names)} sealed synthetic_final files against the workspace.")
    live=ROOT.parent/"bandpass-granger.ipynb"
    if live.exists():
        assert digest(live)==digest(ROOT/"sources/bandpass-granger.ipynb")
        print("Verified the authoritative notebook matches the staged source.")


def verify_predictions():
    pred=pd.read_csv(ROOT/"predictions.csv")
    assert len(pred)==1680 and len(pred[["filename","method"]].drop_duplicates())==1680
    assert pred.groupby("method").size().eq(210).all()
    assert not pred.method.str.contains("bootstrap",case=False).any()
    mb=pd.read_csv(ROOT/"mb_band_fits.csv")
    assert len(mb)==1260 and mb.groupby(["filename","method"]).size().eq(3).all()
    assert mb.ccf_search.eq(mb.nominal_horizon).all()
    assert not (mb.dtw_bound>mb.nominal_horizon).any()
    assert mb[mb.dtw_bound.notna()].dtw_bound.eq(mb[mb.dtw_bound.notna()].ccf_anchor).all()
    for (name,band),rows in mb.groupby(["filename","band"]):
        for k in ["ccf_search","ccf_anchor","dtw_bound"]:
            assert rows[k].nunique(dropna=False)==1,(name,band,k)
    print("Verified 1,680 distinct estimator attempts, 1,260 MB band traces and matched alignment bounds.")
    print("Frozen GC and TE reproduction across 360 predictions is asserted in summarize.py.")


if __name__=="__main__":
    verify_inputs()
    verify_workspace()
    if (ROOT/"predictions.csv").exists():
        verify_predictions()
