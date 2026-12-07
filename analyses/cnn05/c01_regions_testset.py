# Source: outputs/svm-forward-participant-20261118/code/cloud/c01_regions_testset.py. Select input Layer-CAM table and local c01 script; use the requested output directory for c01 initialization.
"""c01: regional comparison of the test-set SVM forward pattern with Layer-CAM, with exactly the a23 procedure
(outputs/averaging-granularity-20261020/code/a23_regions_match.py); only the forward pattern differs.

Forward pattern (b01): for each held-out participant, Haufe pattern on that participant's own test inputs scored by the
fold that held them out (k = 6, fixed k = 1 partition, groupings 42-46), averaged over the 30 participants and five
groupings, then z-scored. a23 pattern H: z(mean_s z(haufe_mean_s)) of the training folds (for validation).
ROIs: Harvard-Oxford maxprob thr25 2 mm (FSL; copies from neurodata/neuroparc), resampled to the group mask (nearest),
hemisphere split by world x, white matter / ventricle / cerebral cortex labels skipped, >= 30 feature voxels, names
present in the Layer-CAM table. Validation: the a23 pattern must reproduce regions_match_k6.csv.
Usage: python c01_regions_testset.py <upload_root> <out_dir> [<fsl atlases dir>]
  With the FSL atlases dir (layout of $FSLDIR/data/atlases, as a23), labels are read from the XML files exactly as a23;
  without it, the neuroparc copies next to this script and the FSL label order below are used."""
import csv, json, sys
from pathlib import Path
import nibabel as nib
import numpy as np
from nibabel import processing
from scipy import stats

UP, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
FSL = Path(sys.argv[3]) if len(sys.argv) > 3 else None
HERE = Path(__file__).resolve().parent
AG = UP / "outputs/averaging-granularity-20261020"; SF = UP / "outputs/svm-forward-participant-20261118/results"
CORT = ["Frontal Pole", "Insular Cortex", "Superior Frontal Gyrus", "Middle Frontal Gyrus", "Inferior Frontal Gyrus, pars triangularis",
        "Inferior Frontal Gyrus, pars opercularis", "Precentral Gyrus", "Temporal Pole", "Superior Temporal Gyrus, anterior division",
        "Superior Temporal Gyrus, posterior division", "Middle Temporal Gyrus, anterior division", "Middle Temporal Gyrus, posterior division",
        "Middle Temporal Gyrus, temporooccipital part", "Inferior Temporal Gyrus, anterior division", "Inferior Temporal Gyrus, posterior division",
        "Inferior Temporal Gyrus, temporooccipital part", "Postcentral Gyrus", "Superior Parietal Lobule", "Supramarginal Gyrus, anterior division",
        "Supramarginal Gyrus, posterior division", "Angular Gyrus", "Lateral Occipital Cortex, superior division",
        "Lateral Occipital Cortex, inferior division", "Intracalcarine Cortex", "Frontal Medial Cortex",
        "Juxtapositional Lobule Cortex (formerly Supplementary Motor Cortex)", "Subcallosal Cortex", "Paracingulate Gyrus",
        "Cingulate Gyrus, anterior division", "Cingulate Gyrus, posterior division", "Precuneous Cortex", "Cuneal Cortex",
        "Frontal Orbital Cortex", "Parahippocampal Gyrus, anterior division", "Parahippocampal Gyrus, posterior division", "Lingual Gyrus",
        "Temporal Fusiform Cortex, anterior division", "Temporal Fusiform Cortex, posterior division", "Temporal Occipital Fusiform Cortex",
        "Occipital Fusiform Gyrus", "Frontal Operculum Cortex", "Central Opercular Cortex", "Parietal Operculum Cortex", "Planum Polare",
        "Heschl's Gyrus (includes H1 and H2)", "Planum Temporale", "Supracalcarine Cortex", "Occipital Pole"]
SUB = ["Left Cerebral White Matter", "Left Cerebral Cortex", "Left Lateral Ventrical", "Left Thalamus", "Left Caudate", "Left Putamen",
       "Left Pallidum", "Brain-Stem", "Left Hippocampus", "Left Amygdala", "Left Accumbens", "Right Cerebral White Matter",
       "Right Cerebral Cortex", "Right Lateral Ventricle", "Right Thalamus", "Right Caudate", "Right Putamen", "Right Pallidum",
       "Right Hippocampus", "Right Amygdala", "Right Accumbens"]                    # FSL HarvardOxford-*.xml order (index + 1 = value)

FEAT = np.load(AG / "cache/feature_mask.npy")
ref = nib.load(str(AG / "inputs/group_mask_intersection.nii.gz"))
rs = lambda f: np.asarray(processing.resample_from_to(nib.load(str(f)), ref, order=0).dataobj).astype(int)
if FSL is not None:
    import xml.etree.ElementTree as ET
    xl = lambda f: [e.text.strip() for e in sorted(ET.parse(f).getroot().iter("label"), key=lambda e: int(e.get("index")))]
    lab_c, lab_s = xl(FSL / "HarvardOxford-Cortical.xml"), xl(FSL / "HarvardOxford-Subcortical.xml")
    fix = lambda L: [n.replace("Ventrical", "Ventricle") for n in L]                 # older FSL spelling
    assert fix(lab_c) == fix(CORT) and fix(lab_s) == fix(SUB), "label order differs from the hard-coded FSL order"
    CORT, SUB = lab_c, lab_s
    cort = rs(FSL / "HarvardOxford/HarvardOxford-cort-maxprob-thr25-2mm.nii.gz"); sub = rs(FSL / "HarvardOxford/HarvardOxford-sub-maxprob-thr25-2mm.nii.gz")
else:
    cort = rs(HERE / "HarvardOxfordcort-maxprob-thr25_space-MNI152NLin6_res-2x2x2.nii.gz"); sub = rs(HERE / "HarvardOxfordsub-maxprob-thr25_space-MNI152NLin6_res-2x2x2.nii.gz")
ijk = np.indices(ref.shape).reshape(3, -1); x = (ref.affine[:3, :3] @ ijk + ref.affine[:3, 3:4])[0].reshape(ref.shape)
RO = {}
for img, labs, skip in ((cort, CORT, False), (sub, SUB, True)):
    for v, n in enumerate(labs, start=1):
        if skip and any(t in n.lower() for t in ("white matter", "ventricle", "ventrical", "cerebral cortex")):
            continue
        for side, sm in (("Left", x < 0), ("Right", x >= 0)):
            m = ((img == v) & sm).reshape(-1)[FEAT]
            if m.sum() >= 30:
                RO[f"{side} {n}"] = m
lc = {}
for t in csv.DictReader(open(__import__("os").environ["LAYER_CAM_TABLE"])):
    lc.setdefault(t["roi_name"], {})[int(t["rating"])] = float(t["mean_layercam_whole_brain_1"]); lc[t["roi_name"]]["group"] = t["division"]
names = sorted(n for n in RO if n in lc)
z = lambda v: (v - v.mean()) / v.std()


def table(H):
    rows = [dict(roi=n, group=lc[n]["group"], voxels=int(RO[n].sum()), absz=float(np.abs(H[RO[n]]).mean()), z=float(H[RO[n]].mean()),
                 lc_low=lc[n][1], lc_high=lc[n][4], lc_mean=(lc[n][1] + lc[n][4]) / 2, lc_high_minus_low=lc[n][4] - lc[n][1]) for n in names]
    a = np.array([r["absz"] for r in rows]); l = np.array([r["lc_mean"] for r in rows])
    for r, p, q in zip(rows, stats.rankdata(-a), stats.rankdata(-l)):
        r["rank_svm"], r["rank_cam"] = int(p), int(q)
    return rows


# validation: the a23 pattern must reproduce the paper's table
old = table(np.load(SF / "fig4d_pattern_H.npy").astype(np.float64))
paper = {r["roi"]: r for r in csv.DictReader(open(AG / "results_summary/regions_match_k6.csv"))}
assert len(old) == len(paper) == 112, (len(old), len(paper))
dev = max(abs(r["absz"] - float(paper[r["roi"]]["absz"])) + abs(r["z"] - float(paper[r["roi"]]["z"])) for r in old)
same_rank = all(r["rank_svm"] == int(paper[r["roi"]]["rank_svm"]) and r["voxels"] == int(paper[r["roi"]]["voxels"]) for r in old)
a_old = np.array([r["absz"] for r in old]); l_old = np.array([r["lc_mean"] for r in old])
both_old = {r["roi"] for r in old if r["rank_svm"] <= 20 and r["rank_cam"] <= 20}
both_paper = {n for n, r in paper.items() if int(r["rank_svm"]) <= 20 and int(r["rank_cam"]) <= 20}
valid = dict(exact=bool(dev < 1e-4 and same_rank), max_abs_diff=dev,
             voxel_count_mismatch=sum(r["voxels"] != int(paper[r["roi"]]["voxels"]) for r in old),
             spearman_absz_vs_paper=float(stats.spearmanr(a_old, [float(paper[r["roi"]]["absz"]) for r in old]).correlation),
             spearman_layercam=float(stats.spearmanr(a_old, l_old).correlation), top20_overlap=len(both_old), same_overlap_set_as_paper=both_old == both_paper)
print("validation (a23 pattern with this atlas vs regions_match_k6.csv):", json.dumps(valid))

# test-set, participant-level pattern
M = z(np.load(SF / "mean_pattern_k01x5.npy").astype(np.float64))
rows = table(M)
for r in rows:
    r["category"] = "both" if r["rank_svm"] <= 20 and r["rank_cam"] <= 20 else "svm" if r["rank_svm"] <= 20 else "cnn" if r["rank_cam"] <= 20 else ""
with open(OUT / "regions_match_k6_testset.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
a = np.array([r["absz"] for r in rows]); l = np.array([r["lc_mean"] for r in rows])
both = sorted([r for r in rows if r["category"] == "both"], key=lambda r: r["rank_svm"] + r["rank_cam"])
k = len(both)
summ = dict(n_rois=len(rows), spearman_magnitude=float(stats.spearmanr(a, l).correlation), top20_overlap=k, top20_chance=400 / len(rows),
            top20_overlap_p_hypergeom=float(stats.hypergeom.sf(k - 1, len(rows), 20, 20)), median_absz=float(np.median(a)), median_cam=float(np.median(l)),
            whole_brain_mean_absz=float(np.abs(M).mean()), n_forward_only=sum(r["category"] == "svm" for r in rows), n_layercam_only=sum(r["category"] == "cnn" for r in rows),
            top20_both=[(r["roi"], r["rank_svm"], r["rank_cam"]) for r in both],
            top20_forward_only=[(r["roi"], r["rank_svm"], round(r["z"], 3)) for r in sorted(rows, key=lambda r: r["rank_svm"]) if r["category"] == "svm"],
            top20_layercam_only=[(r["roi"], r["rank_cam"]) for r in sorted(rows, key=lambda r: r["rank_cam"]) if r["category"] == "cnn"],
            most_positive_z=[(r["roi"], round(r["z"], 3)) for r in sorted(rows, key=lambda r: -r["z"])[:12]],
            most_negative_z=[(r["roi"], round(r["z"], 3)) for r in sorted(rows, key=lambda r: r["z"])[:12]],
            validation_vs_a23=valid)
json.dump(summ, open(OUT / "regions_match_k6_testset.json", "w"), indent=1)
print(json.dumps({k_: v for k_, v in summ.items() if not k_.startswith("top20_") and not k_.startswith("most_")}, indent=1))
print("both:", summ["top20_both"])
print("\nnamed regions (rank_svm / rank_cam; median rank 56.5; z):")
for n in ["Right Parahippocampal Gyrus, posterior division", "Left Parahippocampal Gyrus, posterior division", "Right Right Hippocampus",
          "Right Precuneous Cortex", "Left Precuneous Cortex", "Right Cingulate Gyrus, posterior division", "Left Cingulate Gyrus, posterior division",
          "Left Cingulate Gyrus, anterior division", "Right Insular Cortex", "Left Left Accumbens", "Right Right Accumbens", "Right Right Thalamus",
          "Left Left Thalamus", "Right Right Pallidum", "Right Right Putamen", "Right Right Amygdala", "Left Left Caudate", "Right Right Caudate",
          "Left Frontal Medial Cortex", "Right Frontal Medial Cortex", "Left Paracingulate Gyrus", "Right Paracingulate Gyrus"]:
    r = next(r for r in rows if r["roi"] == n)
    print(f"  {n[:46]:46s} SVM {r['rank_svm']:3d}  CAM {r['rank_cam']:3d}  absz {r['absz']:.2f}  z {r['z']:+.2f}")
