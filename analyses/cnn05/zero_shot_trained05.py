# Source: zero_shot_v2.py. Route new outputs separately and allow k=3 as a supplemental condition.
"""Torch CPU zero-shot scoring. Input identities, bids, labels, and memberships are frozen.
Source of preprocessing: zero_shot_20261102/code/{run_subject,npcnn}.py.
Ten probabilities are averaged. The first Conv3d's output channels are evaluated together
on one input, then each fold continues through its own unmodified modules in eval mode.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
import torch
import torch.nn.functional as F

from layercam_v2 import load_model_for_fold, load_input_mask

P = Path(os.environ.get("FOODPREF_CNN05_ROOT", "outputs/cnn_v2/pipeline_05"))
FROZEN = Path("outputs/ds007693_zero_shot/zero_shot_20261102")
EXPORT = Path("data/ds007693_lsa_export")
SV6 = Path("outputs/ds007693_zero_shot_svm_k6_20261118")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external_zero_shot"))
from npcnn import preprocess
PAPER = {"cnn_k1":Path("experiments/20260503_190547_fmri_rating14_mergedk01_seed42_fixed5"),
         "cnn_k6":Path("experiments/20260503_200532_fmri_rating14_mergedk06_seed42_fixed5")}
GATE = P / "validation/v6.json"


class FoldModels:
    def __init__(self, runs):
        self.models = []
        self.names = list(runs)
        self.mask = None
        for run in runs.values():
            cfg = json.loads((run / "run_config.json").read_text())
            self.mask = load_input_mask(cfg,torch.device("cpu"))
            for f in range(1,11):
                model, _ = load_model_for_fold(checkpoint_path=run/f"fold_{f:02}/final.pt",
                                               run_config=cfg,device=torch.device("cpu"))
                self.models.append(model)
        layers = [m.feature_extractor[0] for m in self.models]
        self.widths = [l.out_channels for l in layers]
        self.stride = layers[0].stride
        assert all(l.stride==self.stride and l.padding==(0,0,0) and l.kernel_size==(7,7,7) for l in layers)
        self.weight = torch.cat([l.weight for l in layers])
        self.bias = torch.cat([l.bias for l in layers])
        self.tails = [m.feature_extractor[1:] for m in self.models]

    @torch.inference_mode()
    def probabilities(self, volume):
        x = torch.from_numpy(np.ascontiguousarray(volume))[None,None]
        if self.mask is not None:
            x = x * self.mask
        acts = F.conv3d(x, self.weight, self.bias, stride=self.stride).split(self.widths,dim=1)
        logits = [m.classifier(tail(a)).item() for m,tail,a in zip(self.models,self.tails,acts)]
        return expit(np.array(logits)).reshape(len(self.names),10)


def group_stats(frame):
    out = []
    for name,g in frame.groupby("model"):
        test = stats.ttest_1samp(g.ba,0.5)
        row = dict(model=name,n=len(g),ba_t=test.statistic,ba_p=test.pvalue,n_above=int((g.ba>.5).sum()))
        for key in ["ba","auc","frac_pred_high","spearman_wtp"]:
            row[key+"_mean"]=g[key].mean()
            row[key+"_sd"]=g[key].std()
        out.append(row)
    return pd.DataFrame(out)


def single_stats(sub, frame, name):
    all_trials = frame[frame.k==1]
    endpoints = all_trials[all_trials.cls.isin(["low","high"])]
    y = endpoints.cls.eq("high")
    s = endpoints[name]
    high = s>.5
    return dict(sub=sub,model=name,ba=(high[y].mean()+(~high[~y]).mean())/2,
                auc=stats.mannwhitneyu(s[y],s[~y]).statistic/(y.sum()*(~y).sum()),
                frac_pred_high=high.mean(),spearman_wtp=stats.spearmanr(all_trials[name],all_trials.wtp_mean).statistic)


def score_subject(models, sub, source, reference, validate):
    meta=json.loads((FROZEN/"groups"/f"{sub}.json").read_text())
    single=reference[reference.k==1]
    assert len(single)==meta["n_trials"]==len(source) and single.members.is_unique
    assert (single.cls=="low").sum()==meta["n_low"] and (single.cls=="high").sum()==meta["n_high"]
    source=source.set_index("member",verify_integrity=True).loc[single.members]
    w=source.rating_value.to_numpy()
    np.testing.assert_allclose(w,single.wtp_mean,rtol=0,atol=5.1e-7)
    assert np.array_equal(single.cls, np.where(w<=meta["q_low"],"low",np.where(w>=meta["q_high"],"high","mid")))
    assert np.array_equal(source.image_identity_key,single.foods)
    mask_vol=np.asarray(nib.load(EXPORT/"cache/masks"/f"{sub}_space-MNI152NLin2009cAsym_res-2_desc-brain_mask.nii").dataobj)
    mask=np.isfinite(mask_vol)&(mask_vol>0)
    inputs={}
    for member,row in source.iterrows():
        path=EXPORT/Path(row.beta_file).relative_to(os.environ["FOODPREF_DS007693_BETA_PREFIX"])
        inputs[member]=np.asarray(nib.load(path).dataobj,dtype=np.float32)[mask]
    rows=reference if validate else single
    out=rows[["sub","k","seed","cls","group","n_members","members","foods","wtp_mean"]].copy()
    probs=np.empty((len(rows),len(models.names),10))
    buffer=np.zeros(mask.shape,dtype=np.float32)
    for i,row in enumerate(rows.itertuples()):
        members=row.members.split(";")
        assert len(members)==row.n_members==row.k
        if row.k==1:
            vals=inputs[members[0]]
        else:
            with np.errstate(invalid="ignore"):
                vals=np.nan_to_num(np.nanmean([inputs[m] for m in members],axis=0,dtype=np.float32),
                                   nan=0.,posinf=0.,neginf=0.)
        buffer[mask]=vals
        probs[i]=models.probabilities(preprocess(buffer,mask))
    for j,name in enumerate(models.names):
        cols=[f"{name}_f{f:02}" for f in range(1,11)]
        out[cols]=probs[:,j]
        out[name]=probs[:,j].mean(axis=1)
        if validate:
            ref=expit(rows[cols].to_numpy())
            out[name+"_max_fold_error"]=np.abs(probs[:,j]-ref).max(axis=1)
            out[name+"_ensemble_error"]=np.abs(out[name]-ref.mean(axis=1))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["validate","score"])
    parser.add_argument("--run",type=Path)
    parser.add_argument("--k",type=int,choices=[1,3,6])
    parser.add_argument("--out", type=Path)
    args=parser.parse_args()
    validate=args.mode=="validate"
    if validate:
        runs=PAPER
        dest=P/"validation/zero_shot_paper"
    else:
        assert args.run and args.k and json.loads(GATE.read_text())["passed"]
        runs={f"cnn_k{args.k}":args.run}
        dest=args.out or P/"zero_shot"/f"k{args.k:02}"
        assert json.loads((args.run / "summary.json").read_text())["complete"]
    models=FoldModels(runs)
    (dest/"per_subject").mkdir(parents=True,exist_ok=True)
    index=pd.read_csv(EXPORT/"beta_index.csv")
    index["member"]=index.run+":"+index.trial_in_run.astype(str)
    parts=[]
    max_fold={name:0. for name in runs}
    max_ensemble=max_fold.copy()
    files=sorted((FROZEN/"per_subject").glob("sub-*.csv"))
    assert len(files)==52
    n=0
    for path in files:
        sub=path.stem
        rows=pd.read_csv(path,keep_default_na=False)
        target=dest/"per_subject"/path.name
        if target.exists():
            out=pd.read_csv(target,keep_default_na=False)
        else:
            out=score_subject(models,sub,index[index["sub"]==sub],rows,validate)
            out.to_csv(target.with_suffix(".tmp"),index=False)
            target.with_suffix(".tmp").replace(target)
        expected=rows if validate else rows[rows.k==1]
        assert len(out)==len(expected) and np.array_equal(out.members,expected.members)
        n+=len(out)
        for name in runs:
            parts.append(single_stats(sub,out,name))
            if validate:
                max_fold[name]=max(max_fold[name],float(out[name+"_max_fold_error"].max()))
                max_ensemble[name]=max(max_ensemble[name],float(out[name+"_ensemble_error"].max()))
        print(sub,len(out),max_fold if validate else "",flush=True)
    part=pd.DataFrame(parts)
    part.to_csv(dest/"participant_metrics.csv",index=False)
    group=group_stats(part)
    group.to_csv(dest/"group_metrics.csv",index=False)
    if validate:
        ba=(group.set_index("model")[["ba_mean","ba_sd"]]*100).round(2)
        passed=ba.loc["cnn_k1"].tolist()==[51.97,4.93] and ba.loc["cnn_k6"].tolist()==[52.82,6.74] and max(max_fold.values())<=1e-4 and max(max_ensemble.values())<=1e-4
        result=dict(passed=bool(passed),n_inputs=n,n_subjects=len(files),max_fold_probability_errors=max_fold,
                    max_ensemble_probability_errors=max_ensemble,participant_ba_percent=ba.to_dict("index"))
        GATE.write_text(json.dumps(result,indent=2)+"\n")
        if not passed: raise SystemExit(1)
    print(group.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
