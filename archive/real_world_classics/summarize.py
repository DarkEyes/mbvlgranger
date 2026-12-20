"""Join comparable outputs and render the proposed results table from the saved fits."""
import argparse
from pathlib import Path

import pandas as pd

from prepare import CFG

CASE_LABELS = {
    "faithful": ("Old Faithful", "Duration → following interval", "Following interval → duration"),
    "furnace": ("Gas Furnace", "Methane feed → outlet CO₂", "Outlet CO₂ → methane feed"),
    "chickegg": ("Chicken–Egg", "Egg production → chicken population", "Chicken population → egg production"),
}


def flag(value):
    return "—" if pd.isna(value) else str(int(bool(value)))


def main(out):
    gc_gg = pd.read_csv(out / "gc_gg.csv")
    diagnostics = pd.read_csv(out / "diag.csv")
    gg = gc_gg.merge(diagnostics[["fit_id", "cap", "order_rule", "var_order", "stable",
                                  "portmanteau_p", "native_inference_status"]], on="fit_id", validate="many_to_one")
    vl = pd.read_csv(out / "vl_broadband_decisions.csv")
    mb = pd.read_csv(out / "vl_bands_decisions.csv")
    fits = pd.read_csv(out / "vl_bands_fits.csv")
    keys = ["case", "variant", "horizon", "direction"]
    broad = vl.loc[vl.search == "signed", keys + ["status", "decision", "native_wrapper_flag", "native_p"]]
    broad.columns = keys + ["vlgc_status", "vlgc_enhanced", "vlgc_strict", "vlgc_p"]
    mb_signed = mb.loc[mb.search == "signed", keys + ["partition", "status", "decision", "native_p"]]
    mb_signed.columns = keys + ["partition", "mb_status", "mb_fisher_flag", "mb_fisher_p"]
    gg_broad = gg[(gg.partition == "broadband") & (gg.order_rule == "SC")].rename(columns={"cap": "horizon"})
    cols = ["var_order", "stable", "portmanteau_p", "gc_flag", "gc_p", "gg_bc_flag",
            "bc_min_p_adjusted", "gg_native_flag", "gg_mean", "native_adjusted_bins"]
    matched = (mb_signed.merge(broad, on=keys, validate="many_to_one")
               .merge(gg_broad[keys + cols], on=keys, validate="many_to_one"))
    matched.to_csv(out / "sensitivity.csv", index=False)

    gg_bands = gg[(gg.partition != "broadband") & (gg.order_rule == "SC")].rename(columns={"cap": "horizon"})
    band_keys = keys + ["partition", "band"]
    extra = ["gg_bc_flag", "gg_native_flag", "gg_mean", "bc_min_p_adjusted", "gg_peak_cycles_per_sample",
             "gg_peak_cycles_per_unit", "native_adjusted_bins"]
    bands = fits.merge(gg_bands[band_keys + extra], on=band_keys, validate="many_to_one")
    bands.to_csv(out / "band_comparison.csv", index=False)

    table = [
        "# Proposed replacement · Classic real-world results",
        "",
        "| Dataset (input N) | Direction | GC | GG–BC | GG native | VLGC | MB-VLGC | MB bands flagged |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, spec in CFG["cases"].items():
        selected = matched[(matched.case == name) & (matched.variant == spec["variants"][0])
                           & (matched.horizon == spec["horizons"][0]) & (matched.partition == "primary")]
        for direction, description in zip(("forward", "reverse"), CASE_LABELS[name][1:], strict=True):
            (row,) = selected[selected.direction == direction].itertuples(index=False)
            use = bands[(bands.case == name) & (bands.variant == row.variant) &
                        (bands.horizon == row.horizon) & (bands.direction == direction) &
                        (bands.partition == "primary") & (bands.search == "signed")]
            num = int(vl[(vl.case == name) & (vl.variant == row.variant)].input_rows.iloc[0])
            if direction == "reverse":
                label = ""
            else:
                label = f"{CASE_LABELS[name][0]} ({num})"
            values = [flag(v) for v in (row.gc_flag, row.gg_bc_flag, row.gg_native_flag, row.vlgc_enhanced,
                                        row.mb_fisher_flag)]
            member = f"{int(use.enhanced_flag.sum())}/{len(use)}"
            table.append("| " + " | ".join([label, description, *values, member]) + " |")
    table.extend([
        "",
        "A 1 denotes a flag under the method’s own decision rule and 0 denotes no flag. Each direction is evaluated separately. "
        "GC is the directional F test on the Schwarz-selected broadband VAR. GG–BC is any interior grid point surviving Bonferroni "
        "in the Breitung–Candelon test on that same VAR. GG native uses the archived package’s adjusted any-bin rule. "
        "Broadband VLGC uses signed search and the enhanced nominal F-or-BIC-ratio flag. "
        "Signed MB-VLGC uses the native Fisher aggregate. Its final column counts the individual bands flagged by nominal F or BIC ratio.",
        "",
        "The primary horizons are 4 eruption steps, 6 furnace samples (54 seconds) and 3 years. "
        "Old Faithful uses completion indexing of the documented following interval, leaving 271 of the 272 published pairs. "
        "The Old Faithful and furnace reverse MB-VLGC flags used the same-row source in the first source regressor throughout. "
        "The decision rules describe fitted predictability under different estimators. The underlying data provide a physical input–output direction "
        "only for the furnace and a temporal ordering for the indexed geyser intervals.",
        "",
        "[Configuration sensitivity](sensitivity.csv) · [Band results](band_comparison.csv) · "
        "[Scientific interpretation](../report.md)",
    ])
    (out / "proposed_real_world_table.md").write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
