"""Summary of run_final_sim.py: precision, recall, and F score per method, by family group, plus the reported form."""
import warnings
import pandas as pd
import bench_common as bc

warnings.simplefilter("ignore")
d = pd.read_csv(bc.HERE / "final_sim" / "final_sim.csv")
b = lambda s: s.map(lambda v: str(v) == "True")
M = [("MB-VLGC (ours)", "ours"), ("PCMCI+", "pcmci"), ("Variable-Lag Granger", "vlg"), ("Normal Granger", "granger"), ("Granger-Geweke", "gg")]
s0, ca = d[d.family == "S0"], d[d.family != "S0"]
out = []
say = out.append


def table(title, pos):
    say(f"{title}: {len(pos)} causal pairs, {len(pos) + 2 * len(s0)} negatives")
    say(f"  {'method':22s}{'fwd':>5s}{'rev':>5s}{'indep.':>9s}{'precision':>11s}{'recall':>8s}{'F1':>7s}")
    for l, c in M:
        tp, rv = int(b(pos[c + "_fwd"]).sum()), int(b(pos[c + "_rev"]).sum())
        z = int(b(s0[c + "_fwd"]).sum() + b(s0[c + "_rev"]).sum())
        p = tp / (tp + rv + z) if tp + rv + z else float("nan")
        r = tp / len(pos)
        f = 2 * p * r / (p + r) if p + r else float("nan")
        say(f"  {l:22s}{tp:5d}{rv:5d}{z:5d}/{2 * len(s0):<3d}{p:11.3f}{r:8.3f}{f:7.3f}")
    say("")


table("All families, coupling 0.5 and 1.0", ca)
table("Coupling 0.5", ca[ca.coupling == 0.5])
table("Coupling 1.0", ca[ca.coupling == 1.0])
for pre, name in (("P1", "Fixed response over short lags"), ("P2", "One delay, long or moving"), ("P3", "Moving delay per band"), ("B", "Constant delay per band")):
    table(name, ca[ca.family.str.startswith(pre)])
say("Form reported by ours, forward, counts per family (both couplings)")
say(ca.groupby("family", sort=False).form_fwd.value_counts().unstack(fill_value=0).to_string())
EXP = {"P1": ("H1",), "P2": ("H2",), "P3": ("H3",), "B": ("H1", "H3")}
ok = [r in EXP[f.split("-")[0]] for r, f in zip(ca.form_fwd, ca.family)]
say(f"Matching form reported: {sum(ok)} of {len(ca)} causal pairs ({100 * sum(ok) / len(ca):.0f}%)")
say(f"H1 said yes in both directions: {int(b(ca.h1_both).sum())} of {len(ca)} causal pairs, {int(b(s0.h1_both).sum())} of {len(s0)} independent pairs")
text = "\n".join(out)
print(text)
(bc.HERE / "final_sim_summary.txt").write_text(text + "\n")
