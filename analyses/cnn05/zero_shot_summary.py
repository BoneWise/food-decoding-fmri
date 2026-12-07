"""Four-test Holm families for the paper and 05, computed only when all four models exist."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from table1_stats import holm
from zero_shot_v2 import FROZEN, SV6, P, group_stats


def main():
    folder=P/"zero_shot"
    paper=[]
    for name,path in [("svm_k1",FROZEN),("svm_k6_s42",SV6)]:
        records=[]
        for f in sorted((path/"per_subject").glob("sub-*.csv")):
            g=pd.read_csv(f)
            g=g[g.k==1].copy()
            cols=[f"{name}_f{fold:02}" for fold in range(1,11)]
            # Keep native decision values for rank, mean-fold threshold and tie handling.
            score=g[cols].mean(axis=1)
            y=g.cls.isin(["low","high"])
            high=g.loc[y,"cls"].eq("high")
            pred=score[y]>0
            r=dict(sub=f.stem,model=name,ba=(pred[high].mean()+(~pred[~high]).mean())/2,
                   auc=stats.mannwhitneyu(score[y][high],score[y][~high]).statistic/(high.sum()*(~high).sum()),
                   frac_pred_high=pred.mean(),spearman_wtp=stats.spearmanr(score,g.wtp_mean).statistic)
            records.append(r)
        part=pd.DataFrame(records)
        assert part["sub"].nunique()==52
        part.to_csv(folder/f"{name}_participant_metrics.csv",index=False)
        metrics=group_stats(part).iloc[0].to_dict()
        ref=pd.read_csv(path/"summary/group_metrics.csv")
        ref=ref[(ref.model==name)&(ref.k==1)].iloc[0]
        for c in ["ba_mean","ba_sd","ba_p","auc_mean","frac_pred_high_mean","spearman_wtp_mean"]:
            np.testing.assert_allclose(metrics[c], ref[c],rtol=0,atol=1e-12)
        paper.append(metrics)
    source=pd.read_csv(FROZEN/"summary/group_metrics.csv")
    old=[]
    for _,r in source[(source.k==1)&source.model.str.startswith("cnn")].iterrows():
        row={key:r[key] for key in ["model","ba_mean","ba_sd","ba_t","ba_p","auc_mean","auc_sd","frac_pred_high_mean","frac_pred_high_sd","spearman_wtp_mean","spearman_wtp_sd"]}
        old.append(dict(**row,n=int(r.n_subjects),n_above=int(r.ba_n_above)))
    baseline=pd.DataFrame(paper+old)
    baseline["holm_4_p"]=holm(baseline.ba_p.to_numpy())
    baseline.to_csv(folder/"paper_four_tests.csv",index=False)
    new=[]
    for k in (1,6):
        path=folder/f"k{k:02}"/"group_metrics.csv"
        if path.is_file():
            assert json.loads((P/"validation/v6.json").read_text())["passed"]
            row=pd.read_csv(path).iloc[0].to_dict()
            assert row["n"]==52 and row["model"]==f"cnn_k{k}"
            new.append(row)
    current=pd.DataFrame(paper+new)
    current["holm_4_p"]=holm(current.ba_p.to_numpy()) if len(current)==4 else np.nan
    current.to_csv(folder/"05_four_tests.csv",index=False)


if __name__=="__main__":
    main()
