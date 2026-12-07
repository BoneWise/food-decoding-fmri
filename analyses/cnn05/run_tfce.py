"""TFCE-FWE for the 05 CNN Layer-CAM participant maps (k = 6), 2026-11-28.

Same call as the archived v3 analysis (analyses/layercam/gradcam_subject_tfce.py, run_randomise_tfce):
    randomise -i rating_<r>_subject_4d.nii.gz -o <out>/rating_<r>_randomise -1 -m common_brain_mask.nii.gz -n 5000 -T -R --seed=42
and the same thresholding: significant = TFCE corrected p >= 0.95 (FWE p <= .05); masked t = randomise tstat1 inside it.
The display map of Figure 4A-B is the top 20 % of the masked t values (>= 80th percentile inside the significant mask).

Inputs (read-only): outputs/cnn_v2/pipeline_05/layercam_k06/
Usage: python run_tfce.py <repo_root> <FSLDIR> [permutations=5000]
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT, FSLDIR = Path(sys.argv[1]), Path(sys.argv[2])
NPERM = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
SRC = ROOT / "outputs/cnn_v2/pipeline_05/layercam_k06"
OUT = ROOT / "outputs/cnn_v2/pipeline_05/layercam_k06_tfce_20261128"
env = dict(os.environ, FSLDIR=str(FSLDIR), FSLOUTPUTTYPE="NIFTI_GZ", PATH=str(FSLDIR / "bin") + os.pathsep + os.environ["PATH"])
mask_img = nib.load(str(SRC / "common_brain_mask.nii.gz"))
mask = mask_img.get_fdata() > 0
hdr = mask_img.header.copy()
hdr.set_data_dtype(np.float32)          # the mask header is uint8; the archived v3 masked-t files were quantised by it
hdr.set_slope_inter(1, 0)
summary = {"permutations": NPERM, "seed": 42, "mask_voxels": int(mask.sum()),
           "fsl_version": (FSLDIR / "etc/fslversion").read_text().strip()}
for rating in (1, 4):
    n = nib.load(str(SRC / f"rating_{rating}_subject_4d.nii.gz")).shape[-1]
    root = OUT / f"rating_{rating}_randomise"
    cmd = [str(FSLDIR / "bin/randomise"), "-i", str(SRC / f"rating_{rating}_subject_4d.nii.gz"), "-o", str(root), "-1",
           "-m", str(SRC / "common_brain_mask.nii.gz"), "-n", str(NPERM), "-T", "-R", "--seed=42"]
    with open(OUT / f"rating_{rating}_randomise.log", "w") as log:
        subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    corrp = nib.load(str(root) + "_tfce_corrp_tstat1.nii.gz").get_fdata()
    t = nib.load(str(root) + "_tstat1.nii.gz").get_fdata()
    sig = (corrp >= 0.95) & mask
    masked_t = np.where(sig, t, 0.0).astype(np.float32)
    nib.save(nib.Nifti1Image(sig.astype(np.float32), mask_img.affine, hdr), str(OUT / f"rating_{rating}_tfce_fwe05_mask.nii.gz"))
    nib.save(nib.Nifti1Image(masked_t, mask_img.affine, hdr), str(OUT / f"rating_{rating}_tfce_fwe05_masked_t.nii.gz"))
    v = t[sig]
    thr = float(np.percentile(v, 80))
    top = np.where(sig & (t >= thr), t, 0.0).astype(np.float32)
    nib.save(nib.Nifti1Image(top, mask_img.affine, hdr), str(OUT / f"rating_{rating}_tfce_fwe05_masked_t_top20.nii.gz"))
    own = nib.load(str(SRC / f"rating_{rating}_subject_t_map.nii.gz")).get_fdata()
    summary[f"rating_{rating}"] = dict(
        command=" ".join(cmd), participants=int(n), significant_voxels=int(sig.sum()), fraction_of_mask=float(sig.sum() / mask.sum()),
        min_corrp=float(corrp[mask].min()), masked_t_min=float(v.min()), masked_t_max=float(v.max()),
        top20_threshold=thr, top20_voxels=int((top > 0).sum()),
        randomise_t_vs_subject_t_map_r=float(np.corrcoef(t[mask], own[mask])[0, 1]),
        randomise_t_vs_subject_t_map_max_abs_diff=float(np.abs(t[mask] - own[mask]).max()))
json.dump(summary, open(OUT / "tfce_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
