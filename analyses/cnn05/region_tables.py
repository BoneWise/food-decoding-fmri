"""Write paper-schema tables from regional_means outputs and verify matching per-rating quantities."""
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scripts.reproduce_results import DIVISIONS

P=Path(os.environ.get("FOODPREF_CNN05_ROOT", "outputs/cnn_v2/pipeline_05"))
CAM=P/"layercam_k06"
REG=P/"regions"
OUT=REG/"tables"
REF=Path("results/reference/tables")
VALUE="mean_layercam_whole_brain_1"
OUT.mkdir(exist_ok=True)
mask=nib.load(CAM/"common_brain_mask.nii.gz").get_fdata()>0
all_roi=[]
macro=[]
denom=[]
maps=[]
for r in (1,4):
    roi=pd.read_csv(REG/f"rating_{r}_roi_means.csv")
    src=pd.read_csv(CAM/f"rating_{r}_roi_subject_stats.csv")
    roi=roi.merge(src[["roi_name","atlas_group"]],on="roi_name",validate="one_to_one").assign(rating=r)
    roi=roi.rename(columns={"mean_layercam":"roi_mean_layercam","whole_brain_mean":"whole_brain_mean_layercam"})
    group=pd.read_csv(REG/f"rating_{r}_division_means.csv").assign(rating=r).rename(
        columns={"mean_layercam":"division_mean_layercam","whole_brain_mean":"whole_brain_mean_layercam"})
    vox=nib.load(CAM/f"rating_{r}_group_mean_layercam.nii.gz").get_fdata()[mask]
    assert np.isfinite(vox).all() and len(roi)==112
    np.testing.assert_allclose(vox.mean(),roi.whole_brain_mean_layercam,rtol=1e-12)
    for d in (roi,group):
        d["division"]=pd.Categorical(d.division,categories=DIVISIONS,ordered=True)
    all_roi.append(roi.sort_values(["division","roi_name"]))
    macro.append(group.sort_values("division"))
    denom.append(dict(rating=r,common_mask_voxels=int(mask.sum()),whole_brain_mean_layercam=vox.mean()))
    maps.append(vox)
roi=pd.concat(all_roi)
top=roi.sort_values(["rating","division",VALUE,"roi_name"],ascending=[True,True,False,True]).copy()
top["rank_within_division"]=top.groupby(["rating","division"],observed=True).cumcount()+1
for stem,table in [("all_rois",roi),("macroregions",pd.concat(macro)),("whole_brain_means",pd.DataFrame(denom)),("top5_rois",top[top.rank_within_division<=5])]:
    name=f"layercam_{stem}.csv"
    cols=pd.read_csv(REF/name,nrows=0).columns
    table[cols].to_csv(OUT/name,index=False)
pred=pd.read_csv(CAM/"heldout_trial_predictions.csv")
oof=pd.read_csv("outputs/cnn_v2/runs/20261122_141916_k06_05_ABDEF_wide/oof_predictions.csv")
keys=["sample_path","subject_id","fold_index"]
joined=pred.merge(oof,on=keys,validate="one_to_one")
assert len(joined)==len(pred)==len(oof)==1147 and (joined.pred_target==joined.pred).all() and (joined.true_rating==joined.rating).all()
correct=pred[pred.correct]
subs={r:set(correct[correct.true_rating==r].subject_id) for r in [1,4]}
assert all({p.name.split("_")[0] for p in (CAM/f"subject_maps/rating_{r}").glob("*.nii.gz")}==subs[r] for r in subs)
out=dict(n=int(mask.sum()),n_inputs=len(pred),group_map_pearson=float(np.corrcoef(*maps)[0,1]),n_both=len(subs[1]&subs[4]),
         n_correct={r:int(correct.true_rating.eq(r).sum()) for r in subs},n_subjects={r:len(v) for r,v in subs.items()})
(REG/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
