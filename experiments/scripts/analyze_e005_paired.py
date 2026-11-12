"""E005 post-hoc analysis (CPU, no GPU): paired comparison of every run against test_uniform_T16, per-class T4 vs T16.

    python analyze_e005_paired.py experiments/results/results_E004_E005/results/E005

Writes into that folder:
  paired_vs_uniform_T16.csv  top-1, difference vs uniform T16 with paired bootstrap 95% CI (2000 resamples, seed 0),
                             % videos whose prediction changed, videos lost/gained, exact two-sided McNemar p-value
  per_class_T4_vs_T16.csv    per-class top-1 at uniform T16 and T4 (101 classes)
test_uniform_T16_nondet is included: it is the same configuration in nondeterministic GPU mode, i.e. the noise floor.
"""
import csv
import os
import pickle
import sys
from math import comb

import numpy as np


def load(d, name):
    p = pickle.load(open(os.path.join(d, name, 'preds.pkl'), 'rb'))
    o = np.argsort(p['video'])
    return np.array(p['video'])[o], p['label'][o], p['logits'][o, 0], p['class_names']


def mcnemar_exact(ref_ok, ok):
    lost, gained = int((ref_ok & ~ok).sum()), int((~ref_ok & ok).sum())
    n, k = lost + gained, min(lost, gained)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return lost, gained, p


def main(d):
    v0, y, L0, classes = load(d, 'test_uniform_T16')
    ok0, pred0 = L0.argmax(1) == y, L0.argmax(1)
    rng = np.random.default_rng(0)
    rows = []
    for name in sorted(n for n in os.listdir(d) if n.startswith('test_') and os.path.exists(os.path.join(d, n, 'preds.pkl'))):
        if name == 'test_uniform_T16':
            continue
        v, yy, L, _ = load(d, name)
        assert (v == v0).all() and (yy == y).all(), name
        ok = L.argmax(1) == y
        diff = ok.astype(float) - ok0
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() * 100 for _ in range(2000)]
        lost, gained, p = mcnemar_exact(ok0, ok)
        rows.append({'run': name, 'top1': round(100 * ok.mean(), 2), 'diff_vs_uniform_T16': round(100 * diff.mean(), 2),
                     'ci95_low': round(float(np.percentile(boot, 2.5)), 2), 'ci95_high': round(float(np.percentile(boot, 97.5)), 2),
                     'pred_changed_pct': round(100 * float((L.argmax(1) != pred0).mean()), 2),
                     'videos_lost': lost, 'videos_gained': gained, 'mcnemar_p': round(p, 4)})
    with open(os.path.join(d, 'paired_vs_uniform_T16.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)

    _, _, L4, _ = load(d, 'test_uniform_T4')
    ok4 = L4.argmax(1) == y
    with open(os.path.join(d, 'per_class_T4_vs_T16.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['class_id', 'class', 'n', 'top1_T16', 'top1_T4', 'diff'])
        for k, c in enumerate(classes):
            m = y == k
            w.writerow([k, c, int(m.sum()), round(100 * ok0[m].mean(), 1), round(100 * ok4[m].mean(), 1),
                        round(100 * (ok4[m].mean() - ok0[m].mean()), 1)])


if __name__ == '__main__':
    main(sys.argv[1])
