# Source: outputs/svm-forward-participant-20261118/code/cloud/c04_final_summary.py. Select input Layer-CAM table and local c01 script; use the requested output directory for c01 initialization.
"""c04: test-pooled variant: forward pattern = test set pooled over the 30 held-out participants.
Writes final_forward_pattern_testpooled.nii.gz (z map, k = 6, groupings 42-46) and final_summary.json with the summary numbers
of this variant (Figure 4C-D layout). Usage: python c04_final_summary.py <upload_root> <out_dir>"""
import csv, json, sys
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import stats
UP, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SF = UP / "outputs/svm-forward-participant-20261118/results"; AG = UP / "outputs/averaging-granularity-20261020"
rows = list(csv.DictReader(open(OUT / "regions_match_k6_testpooled.csv")))
paper = {r["roi"]: r for r in csv.DictReader(open(AG / "results_summary/regions_match_k6.csv"))}
f = lambda r, k: float(r[k]); i = lambda r, k: int(r[k])
M = np.load(SF / "test_pooled_total_x5.npy").astype(np.float64); M = (M - M.mean()) / M.std()
ref = nib.load(str(AG / "inputs/group_mask_intersection.nii.gz")); FEAT = np.load(AG / "cache/feature_mask.npy")
vol = np.zeros(ref.shape, np.float32); vol.reshape(-1)[FEAT] = M
nib.save(nib.Nifti1Image(vol, ref.affine), str(OUT / "final_forward_pattern_testpooled.nii.gz"))
a = np.array([f(r, "absz") for r in rows]); l = np.array([f(r, "lc_mean") for r in rows])
cat = lambda c: sorted([r for r in rows if r["category"] == c], key=lambda r: i(r, "rank_svm") + i(r, "rank_cam"))
both = cat("both")
med = (len(rows) + 1) / 2
named = ["Right Parahippocampal Gyrus, posterior division", "Left Precuneous Cortex", "Right Precuneous Cortex", "Left Cingulate Gyrus, posterior division",
         "Right Cingulate Gyrus, posterior division", "Left Left Accumbens", "Right Right Accumbens", "Left Left Thalamus", "Right Right Thalamus",
         "Left Left Caudate", "Right Right Caudate", "Right Right Pallidum", "Right Right Putamen", "Right Insular Cortex", "Left Cingulate Gyrus, anterior division",
         "Left Frontal Medial Cortex", "Right Frontal Medial Cortex", "Left Paracingulate Gyrus", "Right Paracingulate Gyrus"]
summ = dict(
    definition="SVM k = 6 (fixed k = 1 participant partition, groupings 42-46); Haufe forward pattern on the test inputs of the 30 held-out "
               "participants pooled, each input scored by the fold that held its participant out; per grouping z-scored, averaged, z-scored (as a23). "
               "ROI procedure identical to a23 (FSL Harvard-Oxford maxprob thr25 2 mm, 112 ROIs).",
    n_rois=len(rows), spearman_magnitude=float(stats.spearmanr(a, l).correlation), top20_overlap=len(both), top20_chance=400 / len(rows),
    top20_overlap_p_hypergeom=float(stats.hypergeom.sf(len(both) - 1, len(rows), 20, 20)),
    n_forward_only=len(cat("svm")), n_layercam_only=len(cat("cnn")), whole_brain_mean_absz=float(np.abs(M).mean()),
    median_absz=float(np.median(a)), median_cam=float(np.median(l)),
    shared=[(r["roi"], i(r, "rank_svm"), i(r, "rank_cam")) for r in both],
    forward_only=[(r["roi"], i(r, "rank_svm"), round(f(r, "z"), 3)) for r in sorted(cat("svm"), key=lambda r: i(r, "rank_svm"))],
    layercam_only=[(r["roi"], i(r, "rank_cam")) for r in sorted(cat("cnn"), key=lambda r: i(r, "rank_cam"))],
    shared_set_same_as_paper=set(r["roi"] for r in both) == {n for n, r in paper.items() if int(r["rank_svm"]) <= 20 and int(r["rank_cam"]) <= 20},
    spearman_roi_ranking_vs_paper=float(stats.spearmanr(a, [f(paper[r["roi"]], "absz") for r in rows]).correlation),
    most_positive_z=[(r["roi"], round(f(r, "z"), 3)) for r in sorted(rows, key=lambda r: -f(r, "z"))[:12]],
    most_negative_z=[(r["roi"], round(f(r, "z"), 3)) for r in sorted(rows, key=lambda r: f(r, "z"))[:12]],
    named_regions={n: dict(rank_svm=i(r, "rank_svm"), rank_cam=i(r, "rank_cam"), z=round(f(r, "z"), 3), above_median_both=i(r, "rank_svm") <= med and i(r, "rank_cam") <= med,
                           paper_rank_svm=int(paper[n]["rank_svm"]), paper_z=round(float(paper[n]["z"]), 3)) for n in named for r in rows if r["roi"] == n},
    between_participant_share_of_norm_by_grouping=[0.636, 0.63, 0.604, 0.607, 0.639],
    components=dict(within_only=dict(spearman=0.307, shared=3), between_only=dict(spearman=0.449, shared=13)))
json.dump(summ, open(OUT / "final_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summ.items() if k not in ("named_regions", "most_positive_z", "most_negative_z", "forward_only", "layercam_only", "definition")}, indent=1))
print("forward only:", summ["forward_only"]); print("layercam only:", summ["layercam_only"])
for n, d in summ["named_regions"].items(): print(f"  {n[:44]:44s} {d}")
