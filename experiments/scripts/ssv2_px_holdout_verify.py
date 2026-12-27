"""E034 check, numpy only, independent of ssv2_px_holdout.py: python ssv2_px_holdout_verify.py <results dir>"""
import csv, json, sys
import numpy as np
R = sys.argv[1]
r, z = np.load(R + '/results_E031_E032/E031/table.npz'), dict(np.load(R + '/results_E033/table.npz'))
J, G = json.load(open(R + '/results_E034/summary.json')), json.load(open(R + '/results_E033/gflops.json'))
names = {int(k): v.replace('[', '').replace(']', '') for k, v in json.load(open(R + '/results_E031_E032/E032/class_names.json', encoding='utf-8')).items()}
y, te, rng = r['label'], r['is_test'], np.random.default_rng(11)
GR = {'camera': ('camera', 'Turning the camera'), 'displacement': ('Moving something', 'Pushing', 'Pulling')}
def grp(c):
    n = names[c]
    return 'camera' if 'camera' in n else 'displacement' if n.startswith(GR['displacement']) else 'state_containment'
def pr(q, d, cl):
    v = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    m = np.array([d[cl == c].mean() for c in np.unique(cl)]); w = m[rng.integers(0, len(m), (5000, len(m)))].mean(1)
    return '%s %+.2f CI97.5 [%+.2f, %+.2f] CI95 [%+.2f, %+.2f] class CI95 [%+.2f, %+.2f]' % (q, 100 * d.mean(), *(100 * np.percentile(v, [1.25, 98.75])), *(100 * np.percentile(v, [2.5, 97.5])), *(100 * np.percentile(w, [2.5, 97.5])))
pairs = {}
for mode in ('group', 'pair'):
    for k in (2, 3):
        S = [tuple(s) for s in z[f'sets_k{k}'].tolist()]; S1 = z[f'sets_k{k+1}']
        ok, ok1 = z[f'pred_k{k}'] == y[:, None], z[f'pred_k{k+1}'] == y[:, None]
        P, F, M, I = (np.full(len(y), np.nan) for _ in range(4))
        for f in [q for q in J['folds'] if q['mode'] == mode and q['K'] == k]:
            if mode == 'group': cl = [c for c in np.unique(y) if grp(c) == f['fold']]
            else:
                sys.path.insert(0, 'experiments/scripts'); from make_ssv2_subset import SSV2_PAIRS
                cl = [c for c in np.unique(y) if names[c].lower() in SSV2_PAIRS[int(f['fold'][4:])].lower().split('|')]
            h, po = np.where(te & np.isin(y, cl))[0], ~te & ~np.isin(y, cl)
            assert len(h) == f['n_test'] and po.sum() == f['n_pool']
            fx, fx1 = z[f'tch_k{k}'][po].mean(0).argmax(), z[f'tch_k{k+1}'][po].mean(0).argmax()
            assert list(S[fx]) == f['fixed']
            pick = lambda s: [S.index(tuple(sorted(np.argsort(-q, kind='stable')[:k].tolist()))) for q in s]
            P[h] = np.mean([ok[h, pick(np.load(f"{R}/results_E034/{mode}_{f['fold']}_k{k}_s{s}.npy"))] for s in range(3)], 0)
            w = G['scorer']['px'] / (G['input'][str(k + 1)] - G['input'][str(k)])
            F[h] = (1 - w) * ok[h, fx] + w * ok1[h, fx1]; M[h] = ok[h, pick(r['motion'][h])]
        t = te; c = y[t]
        print(f'{mode} K{k} px {100*P[t].mean():.2f} fixed_eqG {100*F[t].mean():.2f} motion {100*M[t].mean():.2f}')
        print('   ', pr('px-fixed_eqG', (P - F)[t], c)); print('   ', pr('px-motion', (P - M)[t], c)); print('   ', pr('motion-fixed_eqG', (M - F)[t], c))
