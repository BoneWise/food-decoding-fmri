"""Compare frozen and new CAM rankings and derive fields not computed by the archived c04 script."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

P=Path(os.environ.get("FOODPREF_CNN05_ROOT", "outputs/cnn_v2/pipeline_05"))
OUT=P/"agreement"
OLD=Path("outputs/svm-forward-participant-20261118/results")
NAME="regions_match_k6_testpooled.csv"
old=pd.read_csv(OLD/NAME).set_index("roi",verify_integrity=True).sort_index()
new=pd.read_csv(OUT/NAME).set_index("roi",verify_integrity=True).sort_index()
assert len(new)==112 and old.index.equals(new.index)
np.testing.assert_allclose(old[["absz","z","rank_svm"]],new[["absz","z","rank_svm"]],atol=1e-12,rtol=0)
assert (old.voxels==new.voxels).all()
top_old=set(old.index[old.rank_cam<=20])
top_new=set(new.index[new.rank_cam<=20])
assert len(top_new)==len(top_old)==20
above=(new.absz>new.absz.median())&(new.lc_mean>new.lc_mean.median())
tbl=old[["lc_low","lc_high","lc_mean","rank_cam"]].add_prefix("old_").join(new)
tbl["above_median_both"]=above
tbl.to_csv(OUT/"roi_comparison.csv")
parts=json.loads((OUT/"regions_match_k6_testpooled.json").read_text())
summary=json.loads((OUT/"final_summary.json").read_text())
# c04 embeds two historical CAM comparisons as constants. Reconcile the exported
# JSON against this run's c03 calculations. The copied c04 code stays intact.
summary["components"]={f"{key}_only":dict(spearman=parts[key]["spearman_layercam"],shared=parts[key]["top20_overlap"])
                       for key in ("within","between")}
summary["above_median_both"]=new.index[above].tolist()
summary["old_vs_new_cam"]=dict(spearman=float(stats.spearmanr(old.lc_mean,new.lc_mean).statistic),
                               top20_common=len(top_old & top_new),shared=sorted(top_old & top_new))
(OUT/"final_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(summary["old_vs_new_cam"])
print("above median",len(summary["above_median_both"]))
print(summary["components"])
