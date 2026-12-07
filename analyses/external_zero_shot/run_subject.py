"""Zero-shot scoring of ds007693 inputs with frozen models (no retraining).
Usage: python run_subject.py sub-02 [sub-03 ...]   -> writes ../per_subject/<sub>.csv and ../groups/<sub>.json
Pre-specified design: see ../README.md."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, csv, json, time, numpy as np, nibabel as nib
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from npcnn import NPConvNet, logits_many, preprocess

PROJ = os.path.abspath(os.environ.get('FOODPREF_PROJECT_ROOT', '.'))
EXP = os.environ.get('FOODPREF_DS007693_EXPORT', 'data/ds007693_lsa_export')
PREFIX = os.environ.get('FOODPREF_DS007693_BETA_PREFIX', '/path/recorded/in/beta_index.csv')
ZS = os.environ.get('FOODPREF_DS007693_ZERO_SHOT_ROOT', f'{PROJ}/outputs/ds007693_zero_shot/zero_shot_20261102'); OUT = os.path.join(ZS, 'per_subject'); GRP = os.path.join(ZS, 'groups')
CNN_RUNS = {'cnn_k1': '20260503_190547_fmri_rating14_mergedk01_seed42_fixed5', 'cnn_k6': '20260503_200532_fmri_rating14_mergedk06_seed42_fixed5'}
SVM_DIR = f'{PROJ}/outputs/averaging-granularity-20261020/results/k01_seed42/fit_k01'
FEAT = np.load(f'{PROJ}/outputs/averaging-granularity-20261020/cache/feature_mask.npy')   # C-order flat indices, 222,441
SHAPE = (97, 115, 97); NV = int(np.prod(SHAPE))
KS = (3, 6); SEEDS = (42, 43, 44, 45, 46); Q = 0.25; MAX_TRIES = 5000

def quartile_labels(w):
    s = np.sort(w); n = len(s)
    lo, hi = s[int(np.floor(n * Q)) - 1], s[int(np.ceil(n * (1 - Q)))]
    lab = np.full(n, '', dtype=object); lab[w <= lo] = 'low'; lab[w >= hi] = 'high'
    return lab, float(lo), float(hi)

def make_groups(idx, foods, k, seed, subnum, cls_code):
    """Random non-overlapping groups of k within one class; prefer groups without repeated foods
    (rejection sampling); leftovers dropped. Returns groups and number of groups with a repeated food."""
    rng = np.random.default_rng([seed + k * 100_003, subnum, cls_code])
    n_g = len(idx) // k
    if n_g == 0: return [], 0, 0
    best, best_dup = None, None
    for t in range(MAX_TRIES):
        order = rng.permutation(len(idx))
        gs = [[idx[i] for i in order[g * k:(g + 1) * k]] for g in range(n_g)]
        dup = sum(len({foods[i] for i in g}) < k for g in gs)
        if best is None or dup < best_dup: best, best_dup = gs, dup
        if dup == 0: return gs, 0, t + 1
    return best, best_dup, MAX_TRIES

G = {}
def _init():
    G['models'] = [NPConvNet(f"{PROJ}/experiments/{CNN_RUNS[m]}/fold_{f:02d}/final.pt") for m in ('cnn_k1', 'cnn_k6') for f in range(1, 11)]

def _score(j):
    vals = G['inputs'][j]
    vol = np.zeros(NV, np.float32); vol[G['midx']] = vals; vol = vol.reshape(SHAPE)
    return logits_many(preprocess(vol, G['mask']), G['models'])

def svm_scores(vals, k1, pos, inmask, W, B):
    v = vals[np.isfinite(vals)] if k1 else vals
    mean, std = float(v.mean()), float(v.std())
    f = np.zeros(FEAT.size, np.float32)
    x = vals[pos[inmask]]; ok = np.isfinite(x)
    if std > 0: tmp = np.zeros(x.shape, np.float32); tmp[ok] = (x[ok] - mean) / std; f[np.flatnonzero(inmask)] = tmp
    return f.astype(np.float64) @ W.T.astype(np.float64) + B

def run(sub):
    t0 = time.time()
    rows = [r for r in csv.DictReader(open(f'{EXP}/beta_index.csv')) if r['sub'] == sub]
    rows.sort(key=lambda r: (r['run'], int(r['trial_in_run'])))
    w = np.array([float(r['rating_value']) for r in rows]); lab, lo, hi = quartile_labels(w)
    m = np.asarray(nib.load(f'{EXP}/cache/masks/{sub}_space-MNI152NLin2009cAsym_res-2_desc-brain_mask.nii').dataobj)
    mask = np.isfinite(m) & (m > 0); midx = np.flatnonzero(mask)
    V = np.empty((len(rows), midx.size), np.float32)
    for i, r in enumerate(rows):
        V[i] = np.asarray(nib.load(r['beta_file'].replace(PREFIX, EXP)).dataobj, dtype=np.float32).ravel()[midx]
    t1 = time.time()
    foods = [r['image_identity_key'] for r in rows]
    specs = [dict(k=1, seed='', cls=lab[i] or 'mid', group=i, members=[i]) for i in range(len(rows))]
    glog = {'sub': sub, 'n_trials': len(rows), 'q_low': lo, 'q_high': hi, 'n_low': int((lab == 'low').sum()), 'n_high': int((lab == 'high').sum()), 'groups': []}
    subnum = int(sub.split('-')[1])
    for k in KS:
        for seed in SEEDS:
            for cc, cls in ((1, 'low'), (4, 'high')):
                idx = [i for i in range(len(rows)) if lab[i] == cls]
                gs, dup, tries = make_groups(idx, foods, k, seed, subnum, cc)
                glog['groups'].append({'k': k, 'seed': seed, 'cls': cls, 'n_class_trials': len(idx), 'n_groups': len(gs), 'groups_with_repeated_food': dup, 'tries': tries})
                for g_i, g in enumerate(gs): specs.append(dict(k=k, seed=seed, cls=cls, group=g_i, members=g))
    inputs = []
    for s in specs:
        if s['k'] == 1: inputs.append(V[s['members'][0]])
        else:
            with np.errstate(invalid='ignore'): mb = np.nanmean(V[s['members']], axis=0, dtype=np.float32)
            inputs.append(np.nan_to_num(mb, nan=0.0, posinf=0.0, neginf=0.0))
    # SVM (cheap, main process)
    W = np.load(f'{SVM_DIR}/weights.npy'); B = np.load(f'{SVM_DIR}/intercepts.npy')
    pos = np.searchsorted(midx, FEAT); pos = np.clip(pos, 0, midx.size - 1); inmask = midx[pos] == FEAT
    svm = [svm_scores(x, s['k'] == 1, pos, inmask, W, B) for x, s in zip(inputs, specs)]
    # CNN (parallel, fork shares inputs)
    G.update(inputs=inputs, midx=midx, mask=mask)
    with Pool(4, initializer=_init) as p: cnn = p.map(_score, range(len(inputs)), chunksize=4)
    t2 = time.time()
    os.makedirs(OUT, exist_ok=True); os.makedirs(GRP, exist_ok=True)
    hdr = ['sub', 'k', 'seed', 'cls', 'group', 'n_members', 'members', 'foods', 'wtp_mean', 'n_quality_exclude'] + \
          [f'cnn_k1_f{f:02d}' for f in range(1, 11)] + [f'cnn_k6_f{f:02d}' for f in range(1, 11)] + [f'svm_k1_f{f:02d}' for f in range(1, 11)]
    with open(f'{OUT}/{sub}.csv.tmp', 'w', newline='') as fh:
        wr = csv.writer(fh); wr.writerow(hdr)
        for s, c, d in zip(specs, cnn, svm):
            mem = s['members']
            wr.writerow([sub, s['k'], s['seed'], s['cls'], s['group'], len(mem), ';'.join(f"{rows[i]['run']}:{rows[i]['trial_in_run']}" for i in mem),
                         ';'.join(foods[i] for i in mem), f"{np.mean([w[i] for i in mem]):.6f}", sum(rows[i]['quality_label'] == 'exclude' for i in mem)] +
                        [f'{v:.7f}' for v in c] + [f'{v:.7f}' for v in d])
    os.replace(f'{OUT}/{sub}.csv.tmp', f'{OUT}/{sub}.csv')
    glog.update(n_inputs=len(specs), t_load_s=round(t1 - t0, 1), t_score_s=round(t2 - t1, 1))
    json.dump(glog, open(f'{GRP}/{sub}.json', 'w'), indent=1)
    print(sub, 'inputs', len(specs), 'load', round(t1 - t0, 1), 'score', round(t2 - t1, 1), flush=True)

if __name__ == '__main__':
    for sub in sys.argv[1:]:
        if os.path.exists(f'{OUT}/{sub}.csv'): print(sub, 'done'); continue
        run(sub)
