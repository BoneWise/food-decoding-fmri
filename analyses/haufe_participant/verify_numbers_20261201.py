"""Check the numbers written into the paper on 2026-12-01 (participant-level SVM
forward pattern x 05 CNN Layer-CAM) against the joined ROI table behind Figure 4C-D.

Run from the repository root:
    python analyses/haufe_participant/verify_numbers_20261201.py
"""
from pathlib import Path

import pandas as pd
from scipy import stats

root = Path(__file__).resolve().parents[2]
df = pd.read_csv(root / "outputs/fig3_fig4_workbench_20261128/fig4CD/regions_participant_x_05.csv")
n = len(df)
df["r_svm"] = df["absz"].rank(ascending=False, method="min").astype(int)
df["r_cam"] = df["lc_mean"].rank(ascending=False, method="min").astype(int)
df["r_low"] = df["lc_low"].rank(ascending=False, method="min").astype(int)
df["r_high"] = df["lc_high"].rank(ascending=False, method="min").astype(int)
d = df.set_index("roi")

rho, p = stats.spearmanr(df["absz"], df["lc_mean"])
top_s = set(df.nsmallest(20, "r_svm")["roi"])
top_c = set(df.nsmallest(20, "r_cam")["roi"])
both = sorted(top_s & top_c)
hyper = stats.hypergeom.sf(len(both) - 1, n, 20, 20)
above = df[(df["absz"] > df["absz"].median()) & (df["lc_mean"] > df["lc_mean"].median())]

print(f"ROIs {n}; Spearman rho {rho:.4f}, p {p:.3g}")
print(f"top-20 shared {len(both)} (expected {20 * 20 / n:.2f}); hypergeometric P {hyper:.4f}")
print("shared:", both)
print("top-10 Layer-CAM:", [(r, int(d.loc[r, 'r_svm'])) for r in df.nsmallest(10, 'r_cam')['roi']])
print(f"above median in both: {len(above)}")
print("rank columns in file agree:", (df["r_svm"] == df["rank_svm"]).all(), (df["r_cam"] == df["rank_cam"]).all())
print("forward only:", sorted(top_s - top_c))
print("Layer-CAM only:", sorted(top_c - top_s))
print("low peak:", df.loc[df["lc_low"].idxmax(), ["roi", "lc_low"]].tolist(),
      "| high peak:", df.loc[df["lc_high"].idxmax(), ["roi", "lc_high"]].tolist())

keys = ["Cingulate Gyrus, posterior", "Precuneous", "Paracingulate", "Cingulate Gyrus, anterior",
        "Inferior Frontal Gyrus", "Middle Frontal", "Angular", "Frontal Medial", "Frontal Orbital",
        "Parahippocampal Gyrus, posterior", "Hippocampus", "Accumbens", "Caudate", "Putamen",
        "Pallidum", "Thalamus", "Insular", "Cuneal", "Amygdala"]
cols = ["z", "absz", "lc_low", "lc_high", "r_svm", "r_cam", "r_low", "r_high"]
pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 200)
sel = df[df["roi"].apply(lambda r: any(k in r for k in keys))].set_index("roi")[cols]
print(sel.round(3).to_string())
# Methods 5.8: forward pattern with and without the four participants with < 3 inputs in a class
import numpy as np

R = root / "outputs/svm-forward-participant-20261118/results/per_subject"
subs = sorted(p.stem for p in (R / "fit_k01_seed42").glob("sub-*.npz"))
pat = {s: np.mean([np.load(R / f"fit_k01_seed{sd}" / f"{s}.npz")["a"] for sd in range(42, 47)], axis=0) for s in subs}
few = {"sub-004", "sub-011", "sub-020", "sub-025"}
m30 = np.mean([pat[s] for s in subs], axis=0)
m26 = np.mean([pat[s] for s in subs if s not in few], axis=0)
print(f"participants {len(subs)}; mean forward pattern, 30 vs 26 participants: r = {np.corrcoef(m30, m26)[0, 1]:.4f}")

print("above-median-in-both members among named ROIs:")
for r in ["Left Frontal Medial Cortex", "Left Frontal Orbital Cortex", "Right Frontal Orbital Cortex",
          "Right Parahippocampal Gyrus, posterior division", "Right Right Hippocampus", "Right Insular Cortex",
          "Left Left Thalamus", "Right Right Thalamus"]:
    print("  ", r, r in set(above["roi"]))
