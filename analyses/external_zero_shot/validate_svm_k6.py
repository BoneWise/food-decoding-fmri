"""Check the k=6 SVM weights with the zero-shot feature function on training-dataset inputs:
rebuild k=6 merged inputs (same groupings as the fit, index.csv source_rows), score with the held-out fold's
weights, and compare with the frozen predictions.csv decisions. 15 inputs each from sub-001 and sub-017, 5 seeds."""
import sys, csv, numpy as np
sys.dont_write_bytecode = True
from common_k6 import AG, FEAT, SEEDS, MODELS, features
for s in SEEDS:
    pred = {int(r['row']): r for r in csv.DictReader(open(f"{MODELS[f'svm_k6_s{s}']}/predictions.csv"))}
    idx = list(csv.DictReader(open(f'{AG}/results/k06_seed{s}/index.csv')))
    W = np.load(f"{MODELS[f'svm_k6_s{s}']}/weights.npy").astype(np.float64); B = np.ravel(np.load(f"{MODELS[f'svm_k6_s{s}']}/intercepts.npy")).astype(np.float64)
    diffs = []
    for sub in ('sub-001', 'sub-017'):
        R = np.load(f'{AG}/cache/{sub}_betas.npy', mmap_mode='r'); midx = np.load(f'{AG}/cache/{sub}_mask.npy')
        pos = np.clip(np.searchsorted(midx, FEAT), 0, midx.size - 1); inmask = midx[pos] == FEAT
        rows = [i for i, r in enumerate(idx) if r['subject'] == sub][:15]
        for i in rows:
            p = pred[i]; assert p['subject'] == sub and int(p['target']) == int(idx[i]['target'])
            g = [int(x) for x in idx[i]['source_rows'].split('|')]; assert len(g) == 6
            with np.errstate(invalid='ignore'): mb = np.nanmean(np.asarray(R[g], np.float32), axis=0, dtype=np.float32)
            x = np.nan_to_num(mb, nan=0.0, posinf=0.0, neginf=0.0)
            fo = int(p['fold']) - 1
            diffs.append(features(x, False, pos, inmask).astype(np.float64) @ W[fo] + B[fo] - float(p['decision']))
    print(f'seed {s}: n {len(diffs)}, max |diff| {np.max(np.abs(diffs)):.2e}', flush=True)
