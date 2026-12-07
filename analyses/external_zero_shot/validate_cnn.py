"""Check NumPy CNN against frozen torch logits (k=1 and k=6 runs) on training samples from the averaging-granularity cache."""
import csv, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from npcnn import NPConvNet, logits_many, preprocess
P = os.path.abspath(os.environ.get('FOODPREF_PROJECT_ROOT', '.'))
C = f'{P}/outputs/averaging-granularity-20261020/cache'
RUN = {1: '20260503_190547_fmri_rating14_mergedk01_seed42_fixed5'}
ref = [r for r in csv.DictReader(open(f'{P}/results/reference/decoding/cnn/oof_predictions_k136.csv')) if r['k'] == '1']
rng = np.random.default_rng(0); pick = [ref[i] for i in rng.choice(len(ref), 12, replace=False)]
cache = {}
diffs = []
for r in pick:
    s = r['subject_id']
    if s not in cache:
        trials = list(csv.DictReader(open(f'{C}/{s}_trials.csv')))
        cache[s] = (np.load(f'{C}/{s}_betas.npy', mmap_mode='r'), np.load(f'{C}/{s}_mask.npy'), {(t['session'], t['run'], t['trial']): int(t['row']) for t in trials})
    B, idx, rowmap = cache[s]
    row = rowmap[(r['session_id'], r['run_id'], r['trial_id'])]
    vol = np.full(97 * 115 * 97, 0, np.float32); vol[idx] = B[row]; vol = vol.reshape(97, 115, 97)
    mask = np.zeros(97 * 115 * 97, bool); mask[idx] = True; mask = mask.reshape(97, 115, 97)
    m = NPConvNet(f"{P}/experiments/{RUN[1]}/fold_{int(r['fold_index']):02d}/final.pt")
    lg = logits_many(preprocess(vol, mask), [m])[0]
    diffs.append(lg - float(r['logit_rating4']))
    print(s, r['fold_index'], round(lg, 5), r['logit_rating4'][:9])
print('max |diff|', float(np.max(np.abs(diffs))))
