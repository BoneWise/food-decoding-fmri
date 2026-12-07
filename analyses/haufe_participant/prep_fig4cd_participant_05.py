"""Figure 4C-D inputs (2026-11-28): participant-level SVM forward pattern x 05 CNN Layer-CAM, 112 ROIs.

Nothing is recomputed from images here; the two ROI tables already in the project are joined:
  SVM forward pattern, participant level (k = 6):  outputs/svm-forward-participant-20261118/results/regions_match_k6_testset.csv
      columns used: roi, group, voxels, absz (mean |z|), z
  Layer-CAM, 05 CNN (k = 6):                       outputs/cnn_v2/pipeline_05/agreement/roi_comparison.csv
      columns used: lc_low, lc_high, lc_mean (whole-brain mean = 1)
Categories as in a23 / c01: top 20 of 112 by mean |z| and by mean Layer-CAM.

Usage: python prep_fig4cd_participant_05.py <repo_root> <out_dir>
Writes <out_dir>/regions_participant_x_05.csv, summary.json, and the per-vertex category keys for the
Workbench label view (keys_L.npy, keys_R.npy; 0 none, 1 CNN only, 2 SVM only, 3 both).

Vertex categories: Harvard-Oxford cortical maxprob thr25 2 mm (the FSL file used by the regional analysis,
outputs/svm-forward-participant-20261118/inputs/fsl_atlases/), split into left and right at x = 0; each
fsLR 32k midthickness vertex takes the label of the nearest labelled voxel of its hemisphere within 3 mm
(as render_fig4c.py; fills the thin gap between the 25 % map and the surface). Display only.
"""
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage, stats

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SVM = ROOT / "outputs/svm-forward-participant-20261118/results/regions_match_k6_testset.csv"
CAM = ROOT / "outputs/cnn_v2/pipeline_05/agreement/roi_comparison.csv"
ATL = ROOT / "outputs/svm-forward-participant-20261118/inputs/fsl_atlases"
SURF = ROOT / "experiments/searchlight_mvpa1/WORKBENCH/searchlight_rating4_vs_rating1_ses3fold_n30_cluster_p001_cluster_fwe/surfaces"

svm = {r["roi"]: r for r in csv.DictReader(open(SVM))}
cam = {r["roi"]: r for r in csv.DictReader(open(CAM))}
rois = sorted(svm)
assert set(rois) == set(cam) and len(rois) == 112
for r in rois:                                            # same ROI definition in both tables
    assert svm[r]["group"] == cam[r]["group"] and svm[r]["voxels"] == cam[r]["voxels"], r
a = np.array([float(svm[r]["absz"]) for r in rois])
l = np.array([float(cam[r]["lc_mean"]) for r in rois])
ra, rl = stats.rankdata(-a, method="ordinal"), stats.rankdata(-l, method="ordinal")
assert len(set(a)) == 112 and len(set(l)) == 112          # no ties
rows = []
for i, r in enumerate(rois):
    s, c = ra[i] <= 20, rl[i] <= 20
    rows.append(dict(roi=r, group=svm[r]["group"], voxels=int(svm[r]["voxels"]), absz=a[i], z=float(svm[r]["z"]),
                     lc_low=float(cam[r]["lc_low"]), lc_high=float(cam[r]["lc_high"]), lc_mean=l[i],
                     rank_svm=int(ra[i]), rank_cam=int(rl[i]),
                     category="both" if s and c else "svm" if s else "cnn" if c else ""))
with open(OUT / "regions_participant_x_05.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
rho = stats.spearmanr(a, l)
cats = {c: [r["roi"] for r in rows if r["category"] == c] for c in ("both", "svm", "cnn")}
summary = dict(
    n_rois=112, spearman_rho=float(rho.correlation), spearman_p=float(rho.pvalue),
    shared_top20=len(cats["both"]), svm_only=len(cats["svm"]), cnn_only=len(cats["cnn"]),
    hypergeom_p=float(stats.hypergeom.sf(len(cats["both"]) - 1, 112, 20, 20)), expected_shared=20 * 20 / 112,
    svm_top20_threshold=float(np.sort(a)[-20]), cam_top20_threshold=float(np.sort(l)[-20]),
    svm_21st=float(np.sort(a)[-21]), cam_21st=float(np.sort(l)[-21]),
    absz_range=[float(a.min()), float(a.max())], lc_range=[float(l.min()), float(l.max())],
    categories=cats,
    subcortical={c: [r["roi"] for r in rows if r["category"] == c and r["group"] == "Subcortical"] for c in cats},
    sources=dict(svm=str(SVM.relative_to(ROOT)), layercam=str(CAM.relative_to(ROOT))),
)

# ---------------------------------------------------------------- vertex categories for the cortical ROIs
labels = {int(e.get("index")) + 1: e.text.strip() for e in ET.parse(ATL / "HarvardOxford-Cortical.xml").getroot().iter("label")}
img = nib.load(str(ATL / "HarvardOxford/HarvardOxford-cort-maxprob-thr25-2mm.nii.gz"))
lab = np.asarray(img.dataobj).astype(int)
ijk = np.indices(lab.shape).reshape(3, -1)
x = (img.affine[:3, :3] @ ijk + img.affine[:3, 3:4])[0].reshape(lab.shape)
KEY = {"cnn": 1, "svm": 2, "both": 3}
cat_of = {r["roi"]: r["category"] for r in rows}
inv = np.linalg.inv(img.affine)
vox = np.abs(np.diag(img.affine)[:3])
counts = {}
for hemi, side, sel in (("L", "Left", x < 0), ("R", "Right", x >= 0)):
    lab_side = np.where(sel, lab, 0)
    dist, (ii, jj, kk) = ndimage.distance_transform_edt(lab_side == 0, sampling=vox, return_indices=True)
    fill = np.where(dist <= 3.0, lab_side[ii, jj, kk], 0)
    v = nib.load(str(SURF / f"tpl-fsLR_den-32k_hemi-{hemi}_midthickness.surf.gii")).darrays[0].data.astype(float)
    p = np.rint(nib.affines.apply_affine(inv, v)).astype(int)
    for d in range(3):
        p[:, d] = np.clip(p[:, d], 0, lab.shape[d] - 1)
    vlab = fill[p[:, 0], p[:, 1], p[:, 2]]
    keys = np.zeros(len(v), np.int32)
    for idx, name in labels.items():
        c = cat_of.get(f"{side} {name}", "")
        if c:
            keys[vlab == idx] = KEY[c]
            counts[f"{side} {name}"] = int((vlab == idx).sum())
    np.save(OUT / f"keys_{hemi}.npy", keys)
cortical_named = [r["roi"] for r in rows if r["category"] and r["group"] != "Subcortical"]
assert sorted(counts) == sorted(cortical_named), set(cortical_named) ^ set(counts)
assert min(counts.values()) > 0
summary["vertices_per_cortical_roi"] = counts
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k not in ("categories", "vertices_per_cortical_roi")}, indent=1))
