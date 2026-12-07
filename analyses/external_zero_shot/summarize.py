"""Participant-level zero-shot metrics and group tests (design fixed in ../README.md)."""
import os, csv, json, glob, numpy as np
from scipy import stats
Z = os.environ.get('FOODPREF_DS007693_ZERO_SHOT_ROOT', 'outputs/ds007693_zero_shot/zero_shot_20261102'); OUT = f'{Z}/summary'; os.makedirs(OUT, exist_ok=True)
MODELS = ['svm_k1', 'cnn_k1', 'cnn_k6']; KS = [1, 3, 6]; SEEDS = ['42', '43', '44', '45', '46']
sig = lambda x: 1 / (1 + np.exp(-x))

def ens(rows, m):
    X = np.array([[float(r[f'{m}_f{f:02d}']) for f in range(1, 11)] for r in rows])
    if m.startswith('cnn'): P = sig(X); return P.mean(1), P > 0.5, 0.5      # ensemble prob, per-fold preds
    return X.mean(1), X > 0, 0.0

def ba(y, pred):
    return 0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean())

def auc(y, s):
    return stats.mannwhitneyu(s[y == 1], s[y == 0]).statistic / ((y == 1).sum() * (y == 0).sum())

part = []
for f in sorted(glob.glob(f'{Z}/per_subject/sub-*.csv')):
    R = list(csv.DictReader(open(f))); sub = R[0]['sub']
    for m in MODELS:
        for k in KS:
            vals = {'ba': [], 'auc': [], 'ba_fold_mean': [], 'frac_pred_high': [], 'n_inputs': []}
            for seed in (SEEDS if k > 1 else ['']):
                rows = [r for r in R if int(r['k']) == k and r['seed'] == seed and r['cls'] in ('low', 'high')]
                y = np.array([r['cls'] == 'high' for r in rows], int)
                s, fold_pred, thr = ens(rows, m); pred = (s > thr).astype(int)
                vals['ba'].append(ba(y, pred)); vals['auc'].append(auc(y, s)); vals['frac_pred_high'].append(pred.mean())
                vals['ba_fold_mean'].append(np.mean([ba(y, fold_pred[:, j].astype(int)) for j in range(10)])); vals['n_inputs'].append(len(rows))
            rec = {'sub': sub, 'model': m, 'k': k, **{key: float(np.mean(v)) for key, v in vals.items()}}
            if k == 1:
                allr = [r for r in R if int(r['k']) == 1]
                s_all, _, _ = ens(allr, m)
                rec['spearman_wtp'] = float(stats.spearmanr(s_all, [float(r['wtp_mean']) for r in allr]).statistic)
                good = [r for r in allr if r['cls'] in ('low', 'high') and r['n_quality_exclude'] == '0']
                yg = np.array([r['cls'] == 'high' for r in good], int); sg, _, thr = ens(good, m)
                rec['ba_excl_quality'] = float(ba(yg, (sg > thr).astype(int)))
            part.append(rec)

keys = sorted({k for p in part for k in p}, key=lambda x: ['sub', 'model', 'k', 'n_inputs', 'ba', 'auc', 'ba_fold_mean', 'frac_pred_high', 'spearman_wtp', 'ba_excl_quality'].index(x))
with open(f'{OUT}/participant_metrics.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, keys); w.writeheader(); [w.writerow(p) for p in part]

grp = []
for m in MODELS:
    for k in KS:
        P = [p for p in part if p['model'] == m and p['k'] == k]
        row = {'model': m, 'k': k, 'n_subjects': len(P), 'mean_inputs_per_subject': np.mean([p['n_inputs'] for p in P])}
        for met, null in (('ba', .5), ('auc', .5), ('ba_fold_mean', .5), ('frac_pred_high', None), ('spearman_wtp', 0.), ('ba_excl_quality', .5)):
            if met not in P[0]: continue
            v = np.array([p[met] for p in P]); row[f'{met}_mean'] = v.mean(); row[f'{met}_sd'] = v.std(ddof=1)
            if null is not None:
                t = stats.ttest_1samp(v, null); row[f'{met}_t'] = t.statistic; row[f'{met}_p'] = t.pvalue
                row[f'{met}_wilcoxon_p'] = stats.wilcoxon(v - null).pvalue; row[f'{met}_n_above'] = int((v > null).sum())
        grp.append(row)
# Holm over the 9 BA tests
ps = np.array([g['ba_p'] for g in grp]); order = np.argsort(ps); adj = np.empty_like(ps); run = 0
for rank, i in enumerate(order): run = max(run, min(1, (len(ps) - rank) * ps[i])); adj[i] = run
for g, a in zip(grp, adj): g['ba_p_holm'] = float(a)
keys = list(dict.fromkeys(k for g in grp for k in g))
with open(f'{OUT}/group_metrics.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, keys); w.writeheader(); [w.writerow(g) for g in grp]
json.dump(grp, open(f'{OUT}/group_metrics.json', 'w'), indent=1, default=float)
for g in grp:
    s = f"{g['model']} k={g['k']}: BA {100*g['ba_mean']:.2f}±{100*g['ba_sd']:.2f} (t={g['ba_t']:.2f}, p={g['ba_p']:.3g}, Holm {g['ba_p_holm']:.3g}, {g['ba_n_above']}/52>50) | AUC {g['auc_mean']:.3f}±{g['auc_sd']:.3f} p={g['auc_p']:.3g} | fold-mean BA {100*g['ba_fold_mean_mean']:.2f} | pred-high {g['frac_pred_high_mean']:.2f}"
    if 'spearman_wtp_mean' in g: s += f" | rho {g['spearman_wtp_mean']:.3f}±{g['spearman_wtp_sd']:.3f} p={g['spearman_wtp_p']:.3g} | BA excl-q {100*g['ba_excl_quality_mean']:.2f}"
    print(s)
