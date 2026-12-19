"""Pair-level scores from saved results. No method is run here.

Definitions
  causal pair      a pair (X, Y) where X causes Y by construction (simulation) or by physics (rainfall and discharge)
  unrelated pair   a pair with no relation (independent series, or rainfall shifted by 5 or 9 years)
  answer           the two decisions of a method on a pair: "X causes Y" (true direction) and "Y causes X" (reverse)
  correct answer   causal pair: yes for the true direction and no for the reverse. Unrelated pair: no for both.
  claim            a pair where the method says yes in at least one direction
  true positive    a causal pair with a correct answer
  precision        true positives / pairs with a claim (causal and unrelated)
  recall           true positives / causal pairs
  F1               2 * precision * recall / (precision + recall)
  both             causal pairs with yes in both directions (counted as wrong)
  reverse only     causal pairs with yes for the reverse direction only (a claim, not a true positive)
  no claim         causal pairs with no in both directions
  false claims     unrelated pairs with a claim
  average row      the plain mean over the rows above it

Methods from the R package VLTimeCausality 0.1.5 (CRAN), run by vl_run/run_vl.R on the same series (export_vl_run.py)
  VLGC             Variable-Lag Granger causality, main flag of the package (BIC difference ratio >= 0.5)
  VLGC, F test     the same method with its F test flag at level 0.05 (shown for information)
  TE               transfer entropy, yes if TE(X -> Y) / TE(Y -> X) > 1 (no test, nboot = 0)
  VLTE             variable-lag transfer entropy, flag of the package with nboot = 0 (ratio > 1, no test)
The Python port of Variable-Lag Granger used in earlier summaries is replaced by the R package here.

Inputs: final_sim/final_sim.csv, ms7/camels.csv and pc/camels.csv (30 basins), camels_new/camels_new.csv (60 basins),
        vl_run/vl_results_all.csv (R package), table6/classic_pairs.csv (single pairs).
Output: pair_scores_summary.txt
"""
import numpy as np
import pandas as pd

import bench_common as bc

M = [("MB-VLGC (ours)", "ours"), ("PCMCI+", "pcmci"), ("Granger-Geweke", "gg"), ("Normal Granger", "granger"),
     ("VLGC (R)", "vlgc"), ("TE (R)", "te"), ("VLTE (R)", "vlte"), ("VLGC, F test (R)", "vlgcF")]
R = pd.read_csv(bc.HERE / "vl_run" / "vl_results_all.csv", keep_default_na=False).set_index("id")


def add_r(frame, ids):
    """Attach the answers of the R package to a result frame. ids: the identifiers of export_vl_run.py, one per row."""
    r = R.loc[list(ids)]
    for t in ("fwd", "rev"):
        for new, old in (("vlgc", "vlgc"), ("te", "te"), ("vlte", "vlte"), ("vlgcF", "vlgc_ftest")):
            frame[f"{new}_{t}"] = [str(v).upper() == "TRUE" for v in r[f"{old}_{t}"]]
    return frame
tf = lambda s: s.map(lambda v: str(v) == "True").to_numpy()
out = []
say = out.append


def score(ca, un, c):
    f, r = tf(ca[c + "_fwd"]), tf(ca[c + "_rev"])
    tp, both, rev, none = int((f & ~r).sum()), int((f & r).sum()), int((~f & r).sum()), int((~f & ~r).sum())
    fc = int((tf(un[c + "_fwd"]) | tf(un[c + "_rev"])).sum())
    claims = tp + both + rev + fc
    p = tp / claims if claims else float("nan")
    rc = tp / len(ca)
    f1 = 2 * p * rc / (p + rc) if tp else 0.0
    return dict(tp=tp, both=both, rev=rev, none=none, fc=fc, p=p, r=rc, f1=f1)


def table(title, ca, un):
    say(f"{title}: {len(ca)} causal pairs, {len(un)} unrelated pairs")
    say(f"  {'method':22s}{'correct':>8s}{'both':>6s}{'rev.only':>9s}{'no claim':>9s}{'false claims':>13s}{'precision':>10s}{'recall':>8s}{'F1':>7s}")
    res = {}
    for l, c in M:
        s = res[c] = score(ca, un, c)
        say(f"  {l:22s}{s['tp']:8d}{s['both']:6d}{s['rev']:9d}{s['none']:9d}{s['fc']:9d}/{len(un):<3d}{s['p']:10.3f}{s['r']:8.3f}{s['f1']:7.3f}")
    say("")
    return res


def f1_rows(title, rows):
    say(title)
    say(f"  {'row':34s}" + "".join(f"{l[:15]:>17s}" for l, _ in M))
    acc = []
    for name, res in rows:
        v = [res[c]["f1"] for _, c in M]
        acc.append(v)
        say(f"  {name:34s}" + "".join(f"{x:17.3f}" for x in v))
    say(f"  {'Average':34s}" + "".join(f"{x:17.3f}" for x in np.mean(acc, axis=0)))
    best = np.sum([np.isclose(v, max(v)) for v in acc], axis=0)
    say(f"  {'Rows with the highest F1 (ties)':34s}" + "".join(f"{int(x):17d}" for x in best))
    say("")


say(__doc__.split("Inputs:")[0].strip() + "\n")

# ---------------------------------------------------------------- simulation
d = pd.read_csv(bc.HERE / "final_sim" / "final_sim.csv", keep_default_na=False)
d = add_r(d, [f"sim_{i:03d}" for i in d.idx])
s0, ca = d[d.family == "S0"], d[d.family != "S0"]
say("=" * 30 + " SIMULATION (4000 samples, maximum delay 60 for every method)\n")
table("All families, coupling 0.5 and 1.0", ca, s0)
by_c = [(f"Coupling {c}", table(f"Coupling {c}", ca[ca.coupling == c], s0)) for c in (0.5, 1.0)]
PROP = (("P1", "Fixed response over short lags"), ("P2", "One delay, long or moving"), ("P3", "Moving delay per band"), ("B", "Constant delay per band"))
by_p = [(name, table(name, ca[ca.family.str.startswith(pre)], s0)) for pre, name in PROP]
by_f = [(fam, table(f"Family {fam}", ca[ca.family == fam], s0)) for fam in ca.family.unique()]
f1_rows("F1 by coupling", by_c)
f1_rows("F1 by property of the data", by_p)
f1_rows("F1 by family", by_f)

# ---------------------------------------------------------------- CAMELS
say("=" * 30 + " CAMELS (6575 daily samples, maximum delay 45 days for every method)\n")
a, b = pd.read_csv(bc.HERE / "ms7" / "camels.csv", keep_default_na=False), pd.read_csv(bc.HERE / "pc" / "camels.csv", keep_default_na=False)
assert (a.family == b.family).all() and (a.rep.astype(str) == b.rep.astype(str)).all()
old = pd.DataFrame(dict(family=a.family, basin=a.rep.astype(str)))
for t in ("fwd", "rev"):
    old[f"ours_{t}"] = a[f"flag_{t}"]
    old[f"granger_{t}"] = a[f"granger_p_{t}"].astype(float) <= 0.05
    old[f"pcmci_{t}"], old[f"gg_{t}"] = b[f"pcmci_flag_{t}"], b[f"gg_flag_{t}"]
old = add_r(old, "camels30_" + old.family + "_" + old.basin.str.zfill(8))
new = pd.read_csv(bc.HERE / "camels_new" / "camels_new.csv", keep_default_na=False, dtype={"basin": str})
new = add_r(new, "camels60_" + new.family + "_" + new.basin.str.zfill(8))
allb = pd.concat([old, new[old.columns]], ignore_index=True)
obs = lambda x: (x[x.family == "observed"], x[x.family != "observed"])
r30 = table("30 basins of the first cohort", *obs(old))
r60 = table("60 basins of the second cohort", *obs(new))
r90 = table("All 90 basins", *obs(allb))
f1_rows("F1 by cohort", [("30 basins", r30), ("60 basins", r60)])

# ---------------------------------------------------------------- single pairs
say("=" * 30 + " SINGLE PAIRS (answer for the true direction / for the reverse direction)\n")
c = pd.read_csv(bc.HERE / "table6" / "classic_pairs.csv", keep_default_na=False).set_index("pair")
yn = lambda v: "yes" if str(v).upper() == "TRUE" else "no"
for ident, name in (("faithful", "Old Faithful"), ("furnace", "Gas Furnace"), ("potomac", "Potomac River")):
    r = R.loc[ident]
    say(f"  {name:14s} n = {r['n']:>5}, maximum delay {r['max_delay']:>2}:  " + "  ".join(
        f"{l} {yn(r[k + '_fwd'])}/{yn(r[k + '_rev'])}" for l, k in (("VLGC", "vlgc"), ("VLGC F test", "vlgc_ftest"), ("TE", "te"), ("VLTE", "vlte"))))

text = "\n".join(out)
print(text)
(bc.HERE / "pair_scores_summary.txt").write_text(text + "\n")
