"""Collect checked source artifacts from the repository for standalone reproduction."""
from pathlib import Path
import json
import shutil

import pandas as pd

from common import CUR_HASH, OUT, PRIMARY, SRC, sha

ROOT = Path(".")
FROZEN = ROOT / "synthetic_final"
PRIOR = ROOT / "mb_vlgc_fixed_lag"


def main():
    for p in (SRC, SRC/"data", SRC/"frozen_traces", OUT):
        p.mkdir(parents=True, exist_ok=True)
    config = json.loads((FROZEN/"config.json").read_text())
    nb = ROOT/"bandpass-granger.ipynb"
    assert sha(nb) == CUR_HASH == config["source_sha256"][str(nb)]
    manifest = FROZEN/"dataset_hashes.csv"
    assert sha(manifest) == config["source_sha256"][str(manifest)]
    defs = json.loads(nb.read_text())["cells"]
    current = {str(i): "".join(defs[i]["source"]) for i in (3, 5, 7, 33)}
    assert current == json.loads((PRIOR/"source/notebook_definitions.json").read_text())
    (SRC/"current.json").write_text(json.dumps(current, indent=2)+"\n")
    for name in ("june03_definitions.json", "june03_saved.csv", "june04_saved.csv", "june04_definitions.json"):
        shutil.copyfile(PRIOR/"source"/name, SRC/name)
    shutil.copyfile(PRIOR/"results/june04_parity.csv", SRC/"june04_prior_current.csv")
    inputs = pd.read_csv(manifest).sort_values("filename")
    assert len(inputs) == 300 and inputs.actual.sum() == 150
    assert inputs.query("not actual").regime.eq("random").all()
    historical = pd.read_csv(PRIOR/"source/inputs.csv").set_index("filename")
    for r in inputs.itertuples():
        path = Path(r.path)
        assert sha(path, "md5") == r.md5
        if r.regime == "multifreq":
            assert sha(path) == historical.loc[r.filename, "sha256"]
        shutil.copyfile(path, SRC/"data"/r.filename)
        shutil.copyfile(FROZEN/"lag_trajectories"/(path.stem+".npz"),
                        SRC/"frozen_traces"/(path.stem+".npz"))
    inputs.to_csv(SRC/"inputs.csv", index=False)
    fits = FROZEN/"mb_band_regressions_and_lags.csv"
    previous = json.loads((ROOT/"lag_recovery_final/verification.json").read_text())
    assert sha(fits) == previous["source_sha256"][str(fits)]
    shutil.copyfile(fits, SRC/"signed_band_fits.csv")
    prediction = pd.read_csv(FROZEN/"predictions.csv").query("method == @PRIMARY").sort_values("filename")
    live = pd.read_csv(FROZEN/"integrated_verification_predictions.csv").sort_values("filename")
    assert len(prediction) == len(live) == 300 and prediction.status.eq("success").all()
    assert prediction.filename.tolist() == live.filename.tolist()
    assert prediction.predicted.tolist() == live.predicted.tolist()
    live[["filename", "predicted", "p_value", "warnings"]].to_csv(SRC/"signed_predictions.csv", index=False)
    for name in ("table_i.csv", "table_ii.csv", "matched_membership.csv", "config.json"):
        shutil.copyfile(FROZEN/name, SRC/("frozen_"+name))
    restricted = pd.read_csv(PRIOR/"results/diagnostics.csv", float_precision="round_trip").query(
        "configuration == 'wide_25_nonnegative'")
    assert len(restricted) == 90 and restricted.evidence.eq("live_notebook").all()
    restricted.to_csv(SRC/"restricted_fixed_band_fits.csv", index=False)
    prior_meta = json.loads((PRIOR/"results/reference_check.json").read_text())
    assert prior_meta["notebook_sha256"] == CUR_HASH
    (SRC/"prior_reference.json").write_text(json.dumps(prior_meta, indent=2)+"\n")
    for fname in historical.index:
        shutil.copyfile(PRIOR/"results/trajectories"/(Path(fname).stem+".npz"),
                        SRC/"frozen_traces"/(Path(fname).stem+"_restricted.npz"))
    provenance = dict(notebook_sha256=CUR_HASH, frozen_manifest_sha256=sha(manifest),
                      signed_band_fits_sha256=sha(fits), june_reference_commit="c6eb9d85",
                      signed_prediction_parity=300, restricted_fixed_matches=30)
    (SRC/"provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    real = SRC/"original_cases"
    real.mkdir(exist_ok=True)
    original = json.loads((FROZEN/"notebook_before.ipynb").read_text())["cells"]
    case_sources = {}
    for index, filename in {13: "OldFFGeyserData.mat", 16: "ChickEgg.csv",
                            18: "gasfurnace.mat", 20: "eegdata_Fc5._Fc3.csv"}.items():
        assert defs[index] == original[index]
        shutil.copyfile(ROOT/"data"/filename, real/filename)
        cell = defs[index]
        case_sources[str(index)] = dict(filename=filename, source="".join(cell["source"]),
                                        printed="".join("".join(o.get("text", []))
                                                        for o in cell.get("outputs", [])))
    (real/"cells.json").write_text(json.dumps(case_sources, indent=2)+"\n")
    (real/"notebook_before.json").write_text(json.dumps({
        str(i): "".join(original[i]["source"]) for i in (3, 5, 7)
    }, indent=2)+"\n")
    checks = {str(p.relative_to(SRC)): sha(p) for p in sorted(SRC.rglob("*"))
              if p.is_file() and p.name != "sha256.json"}
    (SRC/"sha256.json").write_text(json.dumps(checks, indent=2)+"\n")


if __name__ == "__main__":
    main()
