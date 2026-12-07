# Source: table1_stats.py. Route all outputs to the specified run analysis directory.
"""Recompute OOF participant inference, separate sensitivity cohorts and pooled descriptions."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from foodpref.cnn_v2_report import auc_score, balanced_accuracy, sample_key, sign_flip_p

P=Path(os.environ.get("FOODPREF_CNN05_ROOT", "outputs/cnn_v2/pipeline_05"))
REF=Path("results/reference/decoding")
SIZES={1:7038,3:2326,6:1147}
SEED=20260720
N=100_000


def frame(df, y, score, k):
    x=df.rename(columns={y:"y",score:"score"}).copy()
    x["input"]=x.sample_path.map(sample_key)
    x=x.set_index("input",verify_integrity=True).sort_index()
    assert len(x)==SIZES[k] and x.subject_id.nunique()==30 and "sub-016" not in set(x.subject_id)
    assert np.isfinite(x.score).all() and x.y.isin([0,1]).all()
    assert set(x.fold_index)==set(range(1,11))
    return x[["subject_id","fold_index","y","score"]]


def participant_data(x):
    rows=[]
    for s,g in x.groupby("subject_id"):
        low=int(g.y.eq(0).sum())
        high=len(g)-low
        assert min(low,high)>0
        rows.append(dict(subject_id=s,low=low,high=high,ba=balanced_accuracy(g.y.to_numpy(),g.score.ge(0).astype(int).to_numpy()),
                         auc=auc_score(g.y.to_numpy(),g.score.to_numpy())))
    return pd.DataFrame(rows).set_index("subject_id")


def summary(g,x):
    v=g.ba.to_numpy()
    rng=np.random.default_rng(SEED)
    ci=np.percentile(v[rng.integers(len(v),size=(N,len(v)))].mean(axis=1),[2.5,97.5])
    t=stats.ttest_1samp(v,.5,alternative="greater")
    return dict(n=len(v),inputs=len(x),above=int((v>.5).sum()),ba_percent=100*v.mean(),sd_pp=100*v.std(ddof=1),
                ci_low=100*ci[0],ci_high=100*ci[1],df=len(v)-1,t=t.statistic,p_greater=t.pvalue,
                pooled_ba_percent=100*balanced_accuracy(x.y.to_numpy(),x.score.ge(0).astype(int).to_numpy()),mean_auc=g.auc.mean())


def paired(a,b):
    a,b=a.align(b,join="inner")
    d=(a-b).to_numpy()
    test=stats.ttest_rel(a,b)
    return dict(n=len(d),df=len(d)-1,diff_pp=100*d.mean(),t=test.statistic,p_two_sided=test.pvalue,
                sign_flip_p=sign_flip_p(d,n_flips=N,seed=SEED))


def holm(p):
    order=np.argsort(p)
    out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1)))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",nargs=2,action="append",metavar=("K","RUN"),default=[])
    parser.add_argument("--out", type=Path, required=True)
    args=parser.parse_args()
    runs={int(k):Path(run) for k,run in args.run}
    paper=pd.read_csv(REF/"cnn/oof_predictions_k136.csv")
    groups,pairs,cross,parts,exclusions=[],[],[],[],[]
    for k in SIZES:
        old=frame(paper[paper.k==k],"true_target","logit_rating4",k)
        svm=frame(pd.read_csv(REF/f"svm/k{k:02}/oof_predictions.csv"),"target","decision_score",k)
        frames={"paper_cnn":old,"svm":svm}
        if k in runs:
            info=json.loads((runs[k]/"summary.json").read_text())
            assert info["complete"] and info["num_participants"]==30
            frames["05_cnn"]=frame(pd.read_csv(runs[k]/"oof_predictions.csv"),"target","logit",k)
        for x in frames.values():
            assert old.index.equals(x.index) and old.drop(columns="score").equals(x.drop(columns="score"))
        all_parts={name:participant_data(x) for name,x in frames.items()}
        low_n=all_parts["svm"][["low","high"]].min(axis=1)<=2
        omitted=low_n.index[low_n].tolist()
        exclusions.append(dict(k=k,n_excluded=len(omitted),subjects=",".join(omitted)))
        for cohort,idx in [("primary",low_n.index),("sensitivity",low_n.index[~low_n])]:
            for name,g in all_parts.items():
                selected=g.loc[idx]
                x=frames[name]
                metadata=dict(k=k,cohort=cohort,model=name)
                groups.append({**metadata,**summary(selected,x[x.subject_id.isin(idx)])})
                parts.append(selected.reset_index().assign(**metadata))
                if name!="svm":
                    pairs.append(dict(k=k,cohort=cohort,contrast="svm_minus_"+name,**paired(all_parts["svm"].loc[idx].ba,selected.ba)))
    groups,pairs,parts=pd.DataFrame(groups),pd.DataFrame(pairs),pd.concat(parts,ignore_index=True)
    for (name,cohort),g in parts[parts.model.str.endswith("cnn")].groupby(["model","cohort"]):
        if set(g.k)!={1,3,6}:
            continue
        block=[]
        for hi,lo in [(3,1),(6,1),(6,3)]:
            a=g[g.k==hi].set_index("subject_id").ba
            b=g[g.k==lo].set_index("subject_id").ba
            block.append(dict(model=name,cohort=cohort,contrast=f"k{hi}_minus_k{lo}",**paired(a,b)))
        for row,ph,ps in zip(block,holm([r["p_two_sided"] for r in block]),holm([r["sign_flip_p"] for r in block])):
            cross.append(dict(**row,t_p_holm=ph,sign_flip_p_holm=ps))
    arch=groups[(groups.cohort=="primary")&(groups.model=="paper_cnn")].sort_values("k")
    deltas=pairs[(pairs.cohort=="primary")&(pairs.contrast=="svm_minus_paper_cnn")].sort_values("k")
    numbers=dict(ba=arch.ba_percent.round(2).tolist(),sd=arch.sd_pp.round(2).tolist(),gap=deltas.diff_pp.round(2).tolist(),t6=round(float(arch.iloc[-1].t),3))
    passed=numbers==dict(ba=[53.71,54.58,57.24],sd=[6.56,8.43,10.60],gap=[4.16,9.23,6.08],t6=3.745)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"v5.json").write_text(json.dumps(dict(passed=passed,**numbers),indent=2)+"\n")
    if not passed: raise RuntimeError(numbers)
    out=args.out
    pd.DataFrame(exclusions).to_csv(out/"sensitivity_exclusions.csv",index=False)
    parts.to_csv(out/"participant_metrics.csv",index=False)
    for cohort in ["primary","sensitivity"]:
        groups[groups.cohort==cohort].to_csv(out/f"{cohort}_metrics.csv",index=False)
        pairs[pairs.cohort==cohort].to_csv(out/f"{cohort}_paired.csv",index=False)
        pd.DataFrame([r for r in cross if r["cohort"]==cohort]).to_csv(out/f"{cohort}_cross_k.csv",index=False)
    print(numbers)
    print(groups[groups.model=="05_cnn"].to_string(index=False))
    print(pairs[pairs.contrast=="svm_minus_05_cnn"].to_string(index=False))


if __name__=="__main__":
    main()
