# Source: verify_zero_outputs.py. Audit both new trained CNNs in their run-specific output directories.
"""Independent read-back of frozen row identities, saved fold probabilities, and endpoint counts."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

P=Path(os.environ.get("FOODPREF_CNN05_ROOT", "outputs/cnn_v2/pipeline_05"))
FROZEN=Path("outputs/ds007693_zero_shot/zero_shot_20261102")


def audit(mode):
    reference=(mode=="v6")
    models=["cnn_k1","cnn_k6"] if reference else [f"cnn_k{int(mode.removeprefix('05_k'))}"]
    folder=P/"validation/zero_shot_paper" if reference else P/"zero_shot/trained05"/mode.removeprefix("05_")
    inputs=single=low=high=0
    fold_max={m:0. for m in models}
    average_max=fold_max.copy()
    paths=sorted((folder/"per_subject").glob("sub-*.csv"))
    assert len(paths)==52
    for path in paths:
        a=pd.read_csv(FROZEN/"per_subject"/path.name,keep_default_na=False)
        if not reference:
            a=a[a.k==1].reset_index(drop=True)
        b=pd.read_csv(path,keep_default_na=False)
        keys=["sub","k","seed","cls","group","n_members","members","foods","wtp_mean"]
        pd.testing.assert_frame_equal(a[keys],b[keys],check_dtype=False)
        inputs+=len(b)
        low+=int(((b.k==1)&(b.cls=="low")).sum())
        high+=int(((b.k==1)&(b.cls=="high")).sum())
        single+=int((b.k==1).sum())
        for m in models:
            cols=[f"{m}_f{i:02}" for i in range(1,11)]
            probs=b[cols].to_numpy()
            assert np.isfinite(probs).all() and ((probs>=0)&(probs<=1)).all()
            np.testing.assert_allclose(probs.mean(axis=1),b[m],atol=1e-14,rtol=0)
            if reference:
                saved=expit(a[cols].to_numpy())
                fold_max[m]=max(fold_max[m],float(abs(saved-probs).max()))
                average_max[m]=max(average_max[m],float(abs(saved.mean(axis=1)-b[m]).max()))
    assert (low,high,single)==(1440,1437,5765)
    if reference:
        assert max(fold_max.values())<=1e-4 and max(average_max.values())<=1e-4
    result=dict(n_subjects=len(paths),inputs=inputs,single_trials=single,low=low,high=high,
                finite_fold_probabilities=inputs*len(models)*10)
    if reference:
        result.update(max_fold_probability_errors=fold_max,max_ensemble_probability_errors=average_max)
    (P/"validation"/f"trained_{mode}_saved_scores_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["05_k01","05_k03"])
    audit(parser.parse_args().mode)
