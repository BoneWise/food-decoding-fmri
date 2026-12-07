"""b04: separate the two choices (training vs test inputs; pooled vs per participant).
Test-set pooled pattern: the 30 held-out participants' test inputs pooled (each scored by the fold that held it out),
a = sum_i (x_i - xbar)(s_i - sbar) / sum (s_i - sbar)^2, split exactly into within and between participants as b03.
Compared with the training-set pooled pattern (b03 total, same seed) and the participant-level t map.
Usage: python b04_test_pooled.py <seed>   (fit_k01)"""
import csv, json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(os.environ.get("FOODPREF_SVM_FORWARD_ROOT", "outputs/svm-forward-participant-20261118")); RES = HERE / "results"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "granularity"))
import common  # noqa: E402
AG = common.ROOT

SEED = int(sys.argv[1]); fd = AG / f"results/k06_seed{SEED}/fit_k01"
idx = list(csv.DictReader(open(AG / f"results/k06_seed{SEED}/index.csv")))
pred = {int(p["row"]): p for p in csv.DictReader(open(fd / "predictions.csv"))}
within = np.zeros(common.P); css = 0.0; xbar, sbar, npart = {}, {}, {}
for s in common.SUBJECTS:
    rows = [i for i, r in enumerate(idx) if r["subject"] == s]
    g = [tuple(int(v) for v in idx[i]["source_rows"].split("|")) for i in rows]
    X = common.standardize(common.merged_maps(common.raw(s), g, 6), common.feat_pos(s), 6).astype(np.float64)
    sc = np.array([float(pred[i]["decision"]) for i in rows]); c = sc - sc.mean()
    within += X.T @ c; css += c @ c; xbar[s] = X.mean(0); sbar[s] = sc.mean(); npart[s] = len(rows)
n = sum(npart.values()); xb = sum(npart[s] * xbar[s] for s in npart) / n; sb = sum(npart[s] * sbar[s] for s in npart) / n
between = sum(npart[s] * (xbar[s] - xb) * (sbar[s] - sb) for s in npart)
tot_cc = css + sum(npart[s] * (sbar[s] - sb) ** 2 for s in npart)
test_total = (within + between) / tot_cc
c = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 3)
H = np.load(RES / "fig4d_pattern_H.npy").astype(np.float64); T = np.load(RES / "t_k01x5.npy").astype(np.float64)
out = dict(seed=SEED, score_var_share_between_test=round(1 - css / tot_cc, 3),
           norm_share_between_test=round(float(np.linalg.norm(between) / (np.linalg.norm(within) + np.linalg.norm(between))), 3),
           r_test_pooled_vs_fig4d=c(test_total, H), r_test_pooled_vs_participant_t=c(test_total, T),
           r_test_within_vs_participant_t=c(within, T), r_test_total_vs_test_between=c(test_total, between))
dp = RES / f"decomp_seed{SEED}.npz"                         # training-set decomposition (b03), if computed
if dp.exists():
    D = np.load(dp)
    out.update(r_test_pooled_vs_train_pooled=c(test_total, D["total"].astype(np.float64)),
               r_test_between_vs_train_between=c(between, D["between"].astype(np.float64)),
               r_test_within_vs_train_within=c(within, D["within"].astype(np.float64)))
np.savez(RES / f"test_pooled_seed{SEED}.npz", total=test_total.astype(np.float32), within=(within / tot_cc).astype(np.float32), between=(between / tot_cc).astype(np.float32))
print(json.dumps(out, indent=1))
