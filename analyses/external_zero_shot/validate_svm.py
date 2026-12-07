"""Check SVM scoring code (svm_scores in run_subject.py) against reproduced frozen decisions on training subjects."""
import sys, os, csv, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from run_subject import svm_scores, FEAT, SVM_DIR
G = os.path.join(os.path.abspath(os.environ.get('FOODPREF_PROJECT_ROOT', '.')), 'outputs/averaging-granularity-20261020')
W = np.load(f'{SVM_DIR}/weights.npy'); B = np.load(f'{SVM_DIR}/intercepts.npy')
idx_rows = list(csv.DictReader(open(f'{G}/results/k01_seed42/index.csv')))
pred = {int(r['row']): r for r in csv.DictReader(open(f'{SVM_DIR}/predictions.csv'))}
diffs = []
for sub in ('sub-001', 'sub-017'):
    trials = list(csv.DictReader(open(f'{G}/cache/{sub}_trials.csv'))); Bv = np.load(f'{G}/cache/{sub}_betas.npy', mmap_mode='r'); midx = np.load(f'{G}/cache/{sub}_mask.npy')
    pos = np.clip(np.searchsorted(midx, FEAT), 0, midx.size - 1); inmask = midx[pos] == FEAT
    key = {(t['session'], t['run'], t['trial']): int(t['row']) for t in trials}
    gl = [i for i, r in enumerate(idx_rows) if r.get('subject', r.get('sub')) == sub][:15]
    for gi in gl:
        r = idx_rows[gi]; p = pred[gi]
        lr = int(r['source_rows'].split(';')[0])
        d = svm_scores(np.asarray(Bv[lr], np.float32), True, pos, inmask, W, B)[int(p['fold']) - 1]
        diffs.append(d - float(p['decision']))
print('n', len(diffs), 'max |diff|', float(np.max(np.abs(diffs))))
