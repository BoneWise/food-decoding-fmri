"""b02: group statistics of the participant-level forward patterns (b01).
Main map ('k01x5'): each participant's pattern averaged over the five fit_k01 groupings (seeds 42-46; the fits behind
the Figure 4D forward pattern), then a one-sample t against 0 across the 30 held-out participants (two-sided; + = higher
activity with a higher-value decision score). Also: Table 1 decoder (fit_k06 seed 42), and r_p (Fisher z) as a
scale-free check. Voxel-wise FWE by sign flipping (5,000 flips, max |t|).
Reference: the Figure 4D pattern, H = z(mean_s z(haufe_mean of k06_seed{s}/fit_k01)), s = 42-46 (as a23).
Writes results/t_<version>.npy (float32 [222441]) and results/summary.json.
"""
import json
import os
from pathlib import Path
import numpy as np

HERE = Path(os.environ.get("FOODPREF_SVM_FORWARD_ROOT", "outputs/svm-forward-participant-20261118")); RES = HERE / "results"; PS = RES / "per_subject"
AG = Path(os.environ.get("FOODPREF_GRANULARITY_ROOT", "outputs/analyses/granularity"))
z = lambda v: (v - v.mean()) / v.std()
H = z(np.mean([z(np.load(AG / f"results/k06_seed{s}/fit_k01/haufe_mean.npy").astype(np.float64)) for s in range(42, 47)], axis=0))
subs = sorted(p.stem for p in (PS / "fit_k01_seed42").glob("sub-*.npz"))
n = len(subs)

def load(dirs, key):
    return np.stack([np.mean([np.load(PS / d / f"{s}.npz")[key].astype(np.float64) for d in dirs], axis=0) for s in subs])

def tstat(M):
    m = M.mean(0); sd = M.std(0, ddof=1)
    return np.divide(m, sd / np.sqrt(n), out=np.zeros_like(m), where=sd > 0)

def fwe(M, nperm=5000, seed=20261118):
    rng = np.random.default_rng(seed); M = M.astype(np.float32); ss = (M ** 2).sum(0); out = []
    for _ in range(nperm // 200):
        S = rng.choice([-1.0, 1.0], size=(200, n)).astype(np.float32)
        m = (S @ M) / n; var = (ss[None, :] - n * m ** 2) / (n - 1)
        out.append(np.abs(m / np.sqrt(np.maximum(var, 1e-30) / n)).max(1))
    return float(np.percentile(np.concatenate(out), 95))

corr = lambda x, y: float(np.corrcoef(x, y)[0, 1])
top = lambda x: np.abs(x) >= np.percentile(np.abs(x), 80)
dice = lambda a, b: float(2 * (a & b).sum() / (a.sum() + b.sum()))
summary = {}
for name, dirs in (("k01x5", [f"fit_k01_seed{s}" for s in range(42, 47)]), ("k06", ["fit_k06_seed42"])):
    A = load(dirs, "a"); R = load(dirs, "r")
    t = tstat(A); tr = tstat(np.arctanh(np.clip(R, -0.999999, 0.999999))); thr = fwe(A)
    tt = top(t)
    summary[name] = dict(
        participant_mean_ba=float(np.mean([np.mean([float(np.load(PS / d / f"{s}.npz")["ba"]) for d in dirs]) for s in subs])),
        corr_t_vs_t_scale_free=corr(t, tr), corr_t_vs_fig4d_pattern=corr(t, H), corr_mean_pattern_vs_fig4d=corr(A.mean(0), H),
        dice_top20_abs=dice(tt, top(H)), sign_agreement_in_top20_t=float(np.mean(np.sign(t[tt]) == np.sign(H[tt]))),
        top20_abs_t_threshold=float(np.percentile(np.abs(t), 80)), fwe_abs_t=thr,
        n_fwe_pos=int((t > thr).sum()), n_fwe_neg=int((t < -thr).sum()), t_range=[float(t.min()), float(t.max())])
    np.save(RES / f"t_{name}.npy", t.astype(np.float32)); np.save(RES / f"mean_pattern_{name}.npy", A.mean(0).astype(np.float32))
np.save(RES / "fig4d_pattern_H.npy", H.astype(np.float32))
json.dump(summary, open(RES / "summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
