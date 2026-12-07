"""b01: participant-level forward (Haufe) patterns of the k = 6 linear SVM (seed-42 groupings, k06 partition).

For each held-out participant p, the decoder of the fold that held p out gives decision scores s_p for p's own
test inputs X_p (rebuilt exactly as averaging-granularity a02: same groupings, z-scoring and feature mask).
  a_p = X_p^T (s_p - mean s_p) / sum (s_p - mean s_p)^2        (Haufe et al. 2014; same formula as a05,
                                                                 but on p's test inputs instead of the training fold)
  r_p = corr(X_p[:, v], s_p) per voxel                           (scale-free version, for a robustness check)
All test inputs of p are used (correct and incorrect), because the forward pattern describes the decision
function on the data, not the attribution for a target class.
Usage: python b01_participant_haufe.py <fit: fit_k06|fit_k01> <seed> [sub-XXX ...]   (no subject = all; resumable)
  fit_k06 seed 42: the decoder of Table 1;  fit_k01 seeds 42-46: the fits behind the Figure 4D forward pattern.
Writes results/per_subject/<fit>_seed<seed>/<sub>.npz (a, r: float32 [222441]; n_low, n_high, var_s, ba, fold).
"""
import csv, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(os.environ.get("FOODPREF_SVM_FORWARD_ROOT", "outputs/svm-forward-participant-20261118"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "granularity"))
import common  # noqa: E402
AG = common.ROOT

K = 6
FIT, SEED = sys.argv[1], int(sys.argv[2])
OUT = HERE / "results" / "per_subject" / f"{FIT}_seed{SEED}"; OUT.mkdir(parents=True, exist_ok=True)
pred = list(csv.DictReader(open(AG / f"results/k06_seed{SEED}/{FIT}/predictions.csv")))
ref_index = list(csv.DictReader(open(AG / f"results/k06_seed{SEED}/index.csv")))

# rebuild the input order of a02 (subjects sorted; rating 1 groups, then rating 4 groups) and check it
G = common.groups(K, SEED)
index = [(s, r, g) for s in common.SUBJECTS for r in (1, 4) for g in G[(s, r)]]
assert len(index) == len(pred), (len(index), len(pred))
byrow = {int(p["row"]): p for p in pred}
assert sorted(byrow) == list(range(len(index)))
for i, (s, r, g) in enumerate(index):
    assert byrow[i]["subject"] == s and int(byrow[i]["target"]) == int(r == 4), i
    assert ref_index[i]["subject"] == s and ref_index[i]["source_rows"] == "|".join(map(str, g)), i   # same groupings as the fit
folds_of = {}
for p in pred:
    folds_of.setdefault(p["subject"], set()).add(int(p["fold"]))
assert all(len(v) == 1 for v in folds_of.values())

W = AG / f"results/k06_seed{SEED}/{FIT}/weights.npy"            # saved for fit_k01: check the rebuilt inputs
W, B = (np.load(W, mmap_mode="r"), np.load(W.with_name("intercepts.npy"))) if W.exists() else (None, None)
todo = sys.argv[3:] or common.SUBJECTS
for s in todo:
    f = OUT / f"{s}.npz"
    if f.exists():
        continue
    t0 = time.time()
    rows = [i for i, (ss, _, _) in enumerate(index) if ss == s]
    X = common.standardize(common.merged_maps(common.raw(s), [index[i][2] for i in rows], K), common.feat_pos(s), K).astype(np.float64)
    sc = np.array([float(byrow[i]["decision"]) for i in rows])
    y = np.array([int(byrow[i]["target"]) for i in rows]); yhat = np.array([int(byrow[i]["pred"]) for i in rows])
    if W is not None:
        fo = next(iter(folds_of[s]))
        dev = np.abs(X @ np.asarray(W[fo - 1], dtype=np.float64) + float(np.ravel(B)[fo - 1]) - sc).max()
        assert dev < 1e-3, (s, dev)
    c = sc - sc.mean()
    a = X.T @ c / (c @ c)
    Xc = X - X.mean(axis=0)
    den = np.sqrt((Xc ** 2).sum(axis=0)) * np.sqrt(c @ c)
    r = np.divide(Xc.T @ c, den, out=np.zeros(X.shape[1]), where=den > 0)
    ba = 0.5 * ((yhat[y == 1] == 1).mean() + (yhat[y == 0] == 0).mean())
    np.savez(f, a=a.astype(np.float32), r=r.astype(np.float32), n_low=int((y == 0).sum()), n_high=int((y == 1).sum()),
             var_s=float(c @ c / len(c)), ba=float(ba), fold=int(next(iter(folds_of[s]))))
    print(f"{s}: n={len(rows)} (low {int((y == 0).sum())}, high {int((y == 1).sum())}), BA {ba:.3f}, {time.time() - t0:.0f} s", flush=True)
