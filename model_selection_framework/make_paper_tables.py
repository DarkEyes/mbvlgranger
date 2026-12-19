"""LaTeX tables of the paper, generated from the saved results (no method is run).
Output: paper_tables/*.tex. The numbers are those of pair_scores_summary.txt."""
import contextlib, io
import numpy as np
import pandas as pd
import bench_common as bc

with contextlib.redirect_stdout(io.StringIO()):
    import rescore_pairs as rp

OUT = bc.HERE / "paper_tables"
OUT.mkdir(exist_ok=True)
ORDER = [("MB-VLGC (ours)", "ours"), ("PCMCI+", "pcmci"), ("Granger--Geweke", "gg"), ("Normal Granger", "granger"),
         ("VLGC, F test", "vlgcF"), ("VLGC, main flag", "vlgc"), ("VLTE", "vlte"), ("TE", "te")]
f3 = lambda v: "--" if v != v else f"{v:.3f}"


def bold_max(vals):
    m = max(v for v in vals if v == v)
    return [("\\textbf{" + f3(v) + "}") if v == v and np.isclose(v, m) else f3(v) for v in vals]


# ---- simulation, main table
allr = rp.table("x", rp.ca, rp.s0)
cols = [res for _, res in rp.by_p] + [allr]
cells = {c: [] for _, c in ORDER}
for res in cols:
    b = bold_max([res[c]["f1"] for _, c in ORDER])
    for (_, c), s in zip(ORDER, b):
        cells[c].append(s)
lines = [f"{l} & " + " & ".join(cells[c]) + f" & {allr[c]['tp']} & {allr[c]['fc']} \\\\" for l, c in ORDER]
(OUT / "sim_main.tex").write_text("\n".join(lines) + "\n")

# ---- CAMELS
r = rp.r90
b = bold_max([r[c]["f1"] for _, c in ORDER])
lines = [f"{l} & {r[c]['tp']} & {r[c]['both']} & {r[c]['rev']} & {r[c]['none']} & {r[c]['fc']} & {f3(r[c]['p'])} & {f3(r[c]['r'])} & {s} \\\\"
         for (l, c), s in zip(ORDER, b)]
(OUT / "camels.tex").write_text("\n".join(lines) + "\n")
coh = "\n".join(f"{l} & {f3(rp.r30[c]['f1'])} & {f3(rp.r60[c]['f1'])} \\\\" for l, c in ORDER)
(OUT / "camels_cohorts.tex").write_text(coh + "\n")

# ---- simulation by family and by coupling (appendix)
rows = []
for name, res in rp.by_f:
    rows.append(name + " & " + " & ".join(bold_max([res[c]["f1"] for _, c in ORDER])) + " \\\\")
(OUT / "sim_family.tex").write_text("\n".join(rows) + "\n")
rows = []
for name, res in rp.by_c:
    rows.append(name + " & " + " & ".join(bold_max([res[c]["f1"] for _, c in ORDER])) + " \\\\")
(OUT / "sim_coupling.tex").write_text("\n".join(rows) + "\n")
errs = "\n".join(f"{l} & {allr[c]['tp']} & {allr[c]['both']} & {allr[c]['rev']} & {allr[c]['none']} & {allr[c]['fc']} & {f3(allr[c]['p'])} & {f3(allr[c]['r'])} & {f3(allr[c]['f1'])} \\\\" for l, c in ORDER)
(OUT / "sim_counts.tex").write_text(errs + "\n")

# ---- single pairs: accuracy per pair
cl = pd.read_csv(bc.HERE / "table6" / "classic_pairs.csv", keep_default_na=False).set_index("pair")
po = pd.read_csv(bc.HERE / "river" / "pilot_potomac_2018.csv", keep_default_na=False)
po = po[po.case == "observed"].iloc[0]
tf = lambda v: str(v).upper() in ("TRUE", "1")
ans = {c: {} for _, c in ORDER}
for name, key in (("Old Faithful", "faithful"), ("Gas Furnace", "furnace")):
    for c, col in (("ours", "ours"), ("pcmci", "pcmci"), ("gg", "gg"), ("granger", "granger")):
        a, b_ = cl.loc[name, col].split("/")
        ans[c][key] = (a == "1", b_ == "1")
for c in ("ours", "pcmci", "gg", "granger"):
    ans[c]["potomac"] = (tf(po[f"{c}_fwd"]), tf(po[f"{c}_rev"]))
for c, col in (("vlgc", "vlgc"), ("vlgcF", "vlgc_ftest"), ("te", "te"), ("vlte", "vlte")):
    for key in ("faithful", "furnace", "potomac"):
        ans[c][key] = (tf(rp.R.loc[key, f"{col}_fwd"]), tf(rp.R.loc[key, f"{col}_rev"]))
acc = lambda a: (int(a[0]) + int(not a[1])) / 2
lines = []
for l, c in ORDER:
    v = [acc(ans[c][k]) for k in ("faithful", "furnace", "potomac")]
    lines.append(f"{l} & " + " & ".join(f"{x:.1f}" for x in v) + f" & {np.mean(v):.3f} \\\\")
    print(l, {k: ("yes" if ans[c][k][0] else "no") + "/" + ("yes" if ans[c][k][1] else "no") for k in ans[c]}, round(float(np.mean(v)), 3))
(OUT / "single.tex").write_text("\n".join(lines) + "\n")
for f in sorted(OUT.glob("*.tex")):
    print("==", f.name); print(f.read_text())

# ---- small case for the test per band (appendix)
bc_ = pd.read_csv(bc.HERE / "bandcase" / "bandcase.csv")
LAB = ["above $1/4$", "$1/8$ to $1/4$", "$1/16$ to $1/8$", "$1/32$ to $1/16$", "$1/64$ to $1/32$", "below $1/64$"]
fa, bo = bc_[(bc_.case == "FAST") & (bc_.form == "H3")], bc_[(bc_.case == "BOTH") & (bc_.form == "H3")]
rows = [f"{LAB[i]} & {'yes' if i < 3 else 'no'} & {int(fa[f'in_{i}'].sum())} & {int(fa[f'pass_{i}'].sum())} & yes & {int(bo[f'in_{i}'].sum())} & {int(bo[f'pass_{i}'].sum())} \\\\" for i in range(6)]
(OUT / "bandcase.tex").write_text("\n".join(rows) + "\n")
print("== bandcase.tex (pairs with a reported H3: fast", len(fa), ", both", len(bo), ")"); print("\n".join(rows))

# ---- EEG showcase (appendix): number of subjects whose band passes the test per band
eg = pd.read_csv(bc.HERE / "eeg_showcase" / "eeg_showcase.csv")
EXP = {"delta": "none", "theta": "F1 $\\to$ FC1", "alpha": "FC1 $\\to$ F1", "beta": "FC1 $\\to$ F1", "low_gamma": "none"}
NAME = {"delta": "Delta (1 to 4 Hz)", "theta": "Theta (4 to 8 Hz)", "alpha": "Alpha (8 to 13 Hz)", "beta": "Beta (13 to 30 Hz)", "low_gamma": "Low gamma (30 to 45 Hz)"}
ec, eo = eg[eg.condition == "eyes closed"], eg[eg.condition == "eyes open"]
rows = [f"{NAME[b]} & {EXP[b]} & {int(ec[f'pass_{b}_fwd'].sum())} & {int(ec[f'pass_{b}_rev'].sum())} & {int(eo[f'pass_{b}_fwd'].sum())} & {int(eo[f'pass_{b}_rev'].sum())} \\\\" for b in NAME]
rows.append("\\midrule")
rows.append(f"Positive decisions & & {int(ec.flag_fwd.sum())} & {int(ec.flag_rev.sum())} & {int(eo.flag_fwd.sum())} & {int(eo.flag_rev.sum())} \\\\")
(OUT / "eeg.tex").write_text("\n".join(rows) + "\n")
print("== eeg.tex"); print("\n".join(rows))
print("chosen model, 40 cases:", pd.concat([eg.selected_fwd, eg.selected_rev]).value_counts().to_dict(), "| both directions yes:", int((eg.flag_fwd & eg.flag_rev).sum()), "of", len(eg))
first = pd.read_csv(bc.HERE / "eeg_showcase" / "eeg_showcase_first_run.csv")
print("decisions equal to the first run:", bool((first.flag_fwd.values == eg.flag_fwd.values).all() and (first.flag_rev.values == eg.flag_rev.values).all() and (first.selected_fwd.values == eg.selected_fwd.values).all()))
