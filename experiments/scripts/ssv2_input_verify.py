"""E033 check, independent of ssv2_input_select.py (only numpy; own subset lookup, own RNG).
python ssv2_input_verify.py <results_E033> <E031/table.npz> <class_names.json>
Beyond the pre-registered table (post-hoc): equal-latency baseline, px vs motion, best fixed subset chosen on the test set."""
import json
import sys

import numpy as np

R, r, names = sys.argv[1], np.load(sys.argv[2]), json.load(open(sys.argv[3], encoding='utf-8'))
z, lat = dict(np.load(R + '/table.npz')), json.load(open(R + '/latency.json'))
te, y0 = r['is_test'], r['label']
y, n, rng = y0[te], int(te.sum()), np.random.default_rng(7)
L = {k: lat[f'unif_K{k}']['latency_ms_b8'] for k in (2, 3, 4)}
print('rows', len(y0), 'test', n, {k: (v.shape, int(np.isnan(v).sum()) if v.dtype.kind == 'f' else '') for k, v in z.items()})
print('pool/test shared ids', len(set(r['vid'][te]) & set(r['vid'][~te])) if 'vid' in r.files else 'no id array: %s' % r.files)


def boot(d, g=None, q=2.5):
    if g is None:
        b = np.concatenate([d[rng.integers(0, n, (500, n))].mean(1) for _ in range(10)])
    else:
        m = np.array([d[g == c].mean() for c in np.unique(g)])
        b = m[rng.integers(0, len(m), (5000, len(m)))].mean(1)
    return '%+.2f [%+.2f, %+.2f]' % (100 * d.mean(), *(100 * np.percentile(b, [q, 100 - q])))


D = {}
for k in (2, 3, 4):
    sets = [tuple(s) for s in z[f'sets_k{k}'].tolist()]
    ok = (z[f'pred_k{k}'][te] == y[:, None]).astype(float)
    pool = z[f'tch_k{k}'][~te].mean(0)
    pick = lambda s: np.array([sets.index(tuple(sorted(np.argsort(-q, kind='stable')[:k].tolist()))) for q in s])  # noqa: E731
    F = ok[:, pool.argmax()]
    U = ok[:, sets.index(tuple(int((j + .5) * 8 / k) for j in range(k)))]
    M = ok[np.arange(n), pick(r['motion'][te])]
    ix = [pick(np.load(f'{R}/select/px_k{k}_s{s}_test_scores.npy')) for s in range(3)]
    P = np.mean([ok[np.arange(n), i] for i in ix], 0)
    sh = np.mean([ok[np.arange(n), i[rng.permutation(n)]] for i in ix for _ in range(200)], 0)
    within = np.zeros(n)
    for i in ix:
        for _ in range(100):
            q = np.arange(n)
            for c in np.unique(y):
                w = np.where(y == c)[0]
                q[w] = rng.permutation(w)
            within += ok[np.arange(n), i[q]] / 300
    D[k] = dict(F=F, P=P, M=M, U=U, best=ok[:, ok.mean(0).argmax()], bset=sets[ok.mean(0).argmax()], sh=sh, within=within, ix=ix, sets=sets, fset=sets[pool.argmax()])
D5 = (r['input_unif_pred'][te][:, 4] == y).astype(float)
lat5 = None
for k in (2, 3, 4):
    d = D[k]
    P, F, M, U = d['P'], d['F'], d['M'], d['U']
    print(f"\nK{k} px {100*P.mean():.2f} fixed {d['fset']} {100*F.mean():.2f} unif {100*U.mean():.2f} motion {100*M.mean():.2f}"
          f" best-fixed-on-test {d['bset']} {100*d['best'].mean():.2f} shuffled {100*d['sh'].mean():.2f} shuffled-within-class {100*d['within'].mean():.2f}")
    for nme, b in (('unif', U), ('fixed', F), ('motion', M), ('best fixed on test', d['best']), ('shuffled', d['sh']), ('shuffled within class', d['within'])):
        print(f'  px - {nme:22s} CI95 {boot(P-b)}  CI98.33 {boot(P-b, q=5/6)}  class-cluster CI95 {boot(P-b, y)}')
    if k < 4:
        t = lat[f'px_K{k}']['latency_ms_b8']
        w = (t - L[k]) / (L[k + 1] - L[k])
        b = (1 - w) * F + w * D[k + 1]['F']
        print(f'  equal latency ({t} ms, w={w:.3f}): fixed {100*b.mean():.2f}; px - fixed CI95 {boot(P-b)} CI98.33 {boot(P-b, q=5/6)} class {boot(P-b, y)}')
    print('  latency overhead %.1f%%' % (100 * (lat[f'px_K{k}']['latency_ms_b8'] / L[k] - 1)))
    per = sorted((100 * (P - F)[y == c].mean(), names[str(c)]) for c in np.unique(y))
    print('  per class px-fixed: wins', sum(v > 0 for v, _ in per), 'worst', [(round(a, 1), b) for a, b in per[:3]], 'best', [(round(a, 1), b) for a, b in per[-3:]])
    cnt = np.mean([[sum(t in d['sets'][q] for q in i) / n for t in range(8)] for i in d['ix']], 0)
    print('  px keep rate per segment', np.round(cnt, 2).tolist())
