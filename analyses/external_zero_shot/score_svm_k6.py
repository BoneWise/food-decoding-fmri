"""Post hoc zero-shot scoring of ds007693 with the frozen k=6 linear SVMs (no retraining).
Inputs are rebuilt row by row from the frozen package's per_subject/<sub>.csv (same single trials, k=3/6 groupings
and quartile labels), with the loading, averaging and standardization of zero_shot_20261102/code/run_subject.py.
Check: the frozen SVM k=1 scores are recomputed and must match the package (max |diff| < 1e-5).
Usage: python score_svm_k6.py <export_dir> sub-02 [sub-03 ...]   -> ../per_subject/<sub>.csv, ../checks/<sub>.json"""
import os, sys, csv, json, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np, nibabel as nib
sys.dont_write_bytecode = True
from common_k6 import ROOT, ZS, FEAT, SEEDS, features, load_models

PREFIX = os.environ.get('FOODPREF_DS007693_BETA_PREFIX', '/path/recorded/in/beta_index.csv')
EXP = sys.argv[1]
K6 = [f'svm_k6_s{s}' for s in SEEDS]
W, B = load_models(['svm_k1'] + K6)                                 # rows 0-9: k1 check; 10-59: k6 seeds 42-46
OUT, CHK = f'{ROOT}/per_subject', f'{ROOT}/checks'
KEYS = ['sub', 'k', 'seed', 'cls', 'group', 'n_members', 'members', 'wtp_mean', 'n_quality_exclude']
INDEX = list(csv.DictReader(open(f'{EXP}/beta_index.csv')))

def run(sub):
    t0 = time.time()
    rows = sorted([r for r in INDEX if r['sub'] == sub], key=lambda r: (r['run'], int(r['trial_in_run'])))
    where = {f"{r['run']}:{r['trial_in_run']}": i for i, r in enumerate(rows)}; assert len(where) == len(rows)
    m = np.asarray(nib.load(f'{EXP}/cache/masks/{sub}_space-MNI152NLin2009cAsym_res-2_desc-brain_mask.nii').dataobj)
    midx = np.flatnonzero(np.isfinite(m) & (m > 0))
    V = np.empty((len(rows), midx.size), np.float32)
    for i, r in enumerate(rows):
        V[i] = np.asarray(nib.load(r['beta_file'].replace(PREFIX, EXP)).dataobj, dtype=np.float32).ravel()[midx]
    pos = np.clip(np.searchsorted(midx, FEAT), 0, midx.size - 1); inmask = midx[pos] == FEAT
    ref = list(csv.DictReader(open(f'{ZS}/per_subject/{sub}.csv')))
    F = np.empty((len(ref), FEAT.size), np.float32)
    for j, r in enumerate(ref):
        mem = [where[x] for x in r['members'].split(';')]; assert len(mem) == int(r['k']) == int(r['n_members'])
        if r['k'] == '1': x = V[mem[0]]
        else:
            with np.errstate(invalid='ignore'): mb = np.nanmean(V[mem], axis=0, dtype=np.float32)
            x = np.nan_to_num(mb, nan=0.0, posinf=0.0, neginf=0.0)
        F[j] = features(x, r['k'] == '1', pos, inmask)
    S = np.vstack([F[a:a + 64].astype(np.float64) @ W.T + B for a in range(0, len(F), 64)])
    ref_k1 = np.array([[float(r[f'svm_k1_f{f:02d}']) for f in range(1, 11)] for r in ref])
    dev = float(np.abs(S[:, :10] - ref_k1).max()); assert dev < 1e-5, (sub, dev)
    with open(f'{OUT}/{sub}.csv.tmp', 'w', newline='') as fh:
        wr = csv.writer(fh); wr.writerow(KEYS + [f'{m}_f{f:02d}' for m in K6 for f in range(1, 11)])
        for r, s in zip(ref, S[:, 10:]): wr.writerow([r[k] for k in KEYS] + [f'{v:.7f}' for v in s])
    os.replace(f'{OUT}/{sub}.csv.tmp', f'{OUT}/{sub}.csv')
    json.dump({'sub': sub, 'n_inputs': len(ref), 'n_trials': len(rows), 'svm_k1_max_abs_diff_vs_frozen': dev, 't_s': round(time.time() - t0, 1)}, open(f'{CHK}/{sub}.json', 'w'), indent=1)
    print(sub, len(ref), f'k1 dev {dev:.1e}', round(time.time() - t0, 1), 's', flush=True)

if __name__ == '__main__':
    for sub in sys.argv[2:]:
        if os.path.exists(f'{OUT}/{sub}.csv'): print(sub, 'done'); continue
        run(sub)
