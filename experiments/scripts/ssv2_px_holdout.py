"""E034: px / fixed trained WITHOUT the held-out classes, evaluated on them (leave-group-out, leave-pair-out).
python ssv2_px_holdout.py --table <E033>/table.npz --px <px.npy> --e031 <E031>/table.npz --names <class_names.json> \
    --cost <E033>/gflops.json --e033 <E033>/select --out <dir>          Criteria Y1-Y3: research/10 (written before the run)."""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ssv2_input_select as ss  # noqa: E402
from make_ssv2_subset import SSV2_PAIRS, norm  # noqa: E402
from ssv2_select_analyze import ci, lookup, marginal, top_sets  # noqa: E402

LOSS = {2: 'ranknet', 3: 'subset'}                             # picked in E033
GROUPS = {'camera': (9, 10, 11), 'displacement': (4, 5, 6, 7, 8), 'state_containment': (0, 1, 2, 3)}


def main():
    p = argparse.ArgumentParser()
    for q in ('--table', '--px', '--e031', '--names', '--cost', '--e033', '--out'):
        p.add_argument(q, required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    z, r = dict(np.load(a.table)), np.load(a.e031)
    te, y, N = r['is_test'], r['label'], len(r['label'])
    X, g = np.load(a.px, mmap_mode='r'), json.load(open(a.cost))
    names = {norm(v): int(k) for k, v in json.load(open(a.names, encoding='utf-8')).items()}
    pairs = [[names[norm(c)] for c in q.split('|')] for q in SSV2_PAIRS]
    assert sorted(c for q in pairs for c in q) == sorted(np.unique(y).tolist())
    folds = {'group': {n: sum((pairs[i] for i in ix), []) for n, ix in GROUPS.items()},
             'pair': {f'pair{i}': c for i, c in enumerate(pairs)}}
    ti, t0, rows, info = np.where(te)[0], time.time(), [], []
    tab = {}
    for k in (2, 3, 4):
        sets = z[f'sets_k{k}']
        tab[k] = (sets, lookup(sets), (z[f'pred_k{k}'] == y[:, None]).astype(float), z[f'tch_k{k}'])
    for mode, fs in folds.items():
        for k in (2, 3):
            sets, lut, ok, tch = tab[k]
            u, at = marginal(tch, sets), lambda i: ok[np.arange(N), i]
            P, F, F1 = np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan)
            for name, cl in fs.items():
                out = np.isin(y, cl)
                po, ho = np.where(~te & ~out)[0], np.where(te & out)[0]
                assert not set(y[po]) & set(y[ho])
                fx, fx1 = int(tch[po].mean(0).argmax()), int(tab[k + 1][3][po].mean(0).argmax())
                F[ho], F1[ho], P[ho] = ok[ho, fx], tab[k + 1][2][ho, fx1], 0
                for sd in ss.SEEDS:
                    m, v, ep = ss.train('px', X, u, tch, sets, k, sd, LOSS[k], po, 'cuda')
                    s = np.zeros((N, 8), np.float32)
                    s[ho] = ss.scores(m, X, ho, 'cuda')
                    np.save(os.path.join(a.out, f'{mode}_{name}_k{k}_s{sd}.npy'), s[ho])
                    P[ho] += at(top_sets(s, k, lut))[ho] / len(ss.SEEDS)
                info.append({'mode': mode, 'fold': name, 'K': k, 'n_pool': len(po), 'n_test': len(ho), 'fixed': sets[fx].tolist(),
                             'px': round(100 * float(P[ho].mean()), 2), 'fixed_top1': round(100 * float(F[ho].mean()), 2),
                             'px-fixed': ci(P[ho] - F[ho])})
                print(f'{time.time() - t0:.0f}s', info[-1], flush=True)
            seen = np.zeros(N)
            for sd in ss.SEEDS:
                s = np.zeros((N, 8), np.float32)
                s[ti] = np.load(os.path.join(a.e033, f'px_k{k}_s{sd}_test_scores.npy'))
                seen += at(top_sets(s, k, lut)) / len(ss.SEEDS)
            c = {int(q): v for q, v in g['input'].items()}
            w = g['scorer']['px'] / (c[k + 1] - c[k])
            un = ok[:, lut[tuple(sorted({int((j + .5) * 8 / k) for j in range(k)}))]]
            refs = {'fixed': F, 'fixed_eqG': (1 - w) * F + w * F1, 'unif': un, 'motion': at(top_sets(r['motion'], k, lut)), 'px_seen_classes': seen}
            row = {'mode': mode, 'K': k, 'px_unseen': round(100 * float(P[ti].mean()), 2)}
            for n, b in refs.items():
                d = (P - b)[ti]
                per = np.array([d[y[ti] == q].mean() for q in np.unique(y)])
                rb = np.random.default_rng(0).integers(0, len(per), (4000, len(per)))
                row[n] = round(100 * float(b[ti].mean()), 2)
                row[f'd_{n}'], row[f'd_{n}_lo95'], row[f'd_{n}_hi95'] = ci(d)
                _, row[f'd_{n}_lo97.5'], row[f'd_{n}_hi97.5'] = ci(d, 97.5, n=10000)
                row[f'd_{n}_class_lo95'], row[f'd_{n}_class_hi95'] = (round(100 * float(q), 2) for q in np.percentile(per[rb].mean(1), [2.5, 97.5]))
            rows.append(row)
            print(json.dumps(row), flush=True)
    with open(os.path.join(a.out, 'holdout_table.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump({'folds': info, 'loss': LOSS, 'wall_time_s': round(time.time() - t0, 1), 'command': ' '.join(sys.argv)},
              open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
    print('DONE', round(time.time() - t0))


if __name__ == '__main__':
    main()
