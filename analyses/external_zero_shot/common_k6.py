"""Shared paths and the SVM feature function (identical to svm_scores in zero_shot_20261102/code/run_subject.py,
split into features and a batched dot product so 60 models can be scored at once)."""
import os
import numpy as np
PROJ = os.path.abspath(os.environ.get('FOODPREF_PROJECT_ROOT', '.'))                      # food-decoding-fmri
ROOT = os.environ.get('FOODPREF_DS007693_SVM_K6_ROOT', f'{PROJ}/outputs/ds007693_zero_shot_svm_k6_20261118')
ZS = f'{PROJ}/outputs/ds007693_zero_shot/zero_shot_20261102'      # frozen package (read only)
AG = f'{PROJ}/outputs/averaging-granularity-20261020'
FEAT = np.load(f'{AG}/cache/feature_mask.npy')                     # C-order flat indices, 222,441
SEEDS = (42, 43, 44, 45, 46)
MODELS = {'svm_k1': f'{AG}/results/k01_seed42/fit_k01', **{f'svm_k6_s{s}': f'{AG}/results/k06_seed{s}/fit_k01' for s in SEEDS}}

def features(vals, k1, pos, inmask):
    v = vals[np.isfinite(vals)] if k1 else vals
    mean, std = float(v.mean()), float(v.std())
    f = np.zeros(FEAT.size, np.float32)
    x = vals[pos[inmask]]; ok = np.isfinite(x)
    if std > 0: tmp = np.zeros(x.shape, np.float32); tmp[ok] = (x[ok] - mean) / std; f[np.flatnonzero(inmask)] = tmp
    return f

def load_models(names):
    W = np.concatenate([np.load(f'{MODELS[m]}/weights.npy').astype(np.float64) for m in names])      # [10*len(names), P]
    B = np.concatenate([np.ravel(np.load(f'{MODELS[m]}/intercepts.npy')).astype(np.float64) for m in names])
    return W, B
