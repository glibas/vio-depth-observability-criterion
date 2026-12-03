"""Paired per-sequence comparison behind Table 1 (strict 1 deg vs loose 0.3 deg with the criterion).

Reads results/full/summary_all_runs.csv (full precision, written by the notebook) when present,
otherwise results/runs_three_starts.csv (4 decimals). Writes results/table1_paired_per_sequence.csv
with every value at full float precision and prints the counts behind "15 of 17".

usage: python tools/paired_per_sequence.py [results_dir]
"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

R = sys.argv[1] if len(sys.argv) > 1 else "results"
ARMS = {"strict": (1.0, "none"), "loose": (0.3, "none"), "loose_criterion": (0.3, "ratio")}

def tag_of(par, gate, shift=0.0):
    base = "agg_" + gate if par == 0.3 else ("std_none" if par == 1.0 and gate == "none" else f"par{par:g}_{gate}")
    return base + (f"_s{shift:g}" if shift else "")

full = os.path.join(R, "full", "summary_all_runs.csv")
if os.path.isfile(full):
    S = pd.read_csv(full); src = full
    runs = {a: pd.DataFrame({sh: S[S.config == tag_of(p, g, sh)].set_index("sequence")["ate_se3_m"].astype(float)
                             for sh in (0.0, 0.1, 0.2)}) for a, (p, g) in ARMS.items()}
else:
    src = os.path.join(R, "runs_three_starts.csv"); T = pd.read_csv(src)
    cols = {"strict": "strict_1deg", "loose": "loose_0.3deg", "loose_criterion": "loose_0.3deg_criterion"}
    runs = {a: T.pivot(index="sequence", columns="start_delay_s", values=c) for a, c in cols.items()}

out = pd.DataFrame(index=runs["strict"].index)
for a, X in runs.items():
    for sh in X.columns: out[f"{a}_start{sh:g}s_m"] = X[sh]
    out[f"{a}_median_m"] = X.median(axis=1)
out["diff_median_m"] = out["loose_criterion_median_m"] - out["strict_median_m"]      # negative = criterion arm better
out["diff_median_mm"] = 1000 * out["diff_median_m"]
out["better"] = np.where(out["diff_median_m"] < 0, "yes", np.where(out["diff_median_m"] > 0, "no", "tie"))
out["strict_above_1m_all_starts"] = (runs["strict"] > 1).all(axis=1)
out.to_csv(os.path.join(R, "table1_paired_per_sequence.csv"), float_format="%.10g")

d = out["diff_median_m"].values
print("source:", src)
print(f"sequence medians better: {(d < 0).sum()} of {len(d)}, worse {(d > 0).sum()}, equal {(d == 0).sum()}")
print(f"better by less than 1 mm: {((d < 0) & (d > -0.001)).sum()}")
print(f"Wilcoxon over sequence medians p = {stats.wilcoxon(d).pvalue:.2g}, sign test p = {stats.binomtest(int((d < 0).sum()), int((d != 0).sum())).pvalue:.2g}")
print(out[["strict_median_m", "loose_criterion_median_m", "diff_median_mm", "better"]].to_string())
