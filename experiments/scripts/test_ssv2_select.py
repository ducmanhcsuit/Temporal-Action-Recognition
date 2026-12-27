"""CPU test of ssv2_select_analyze.py on a synthetic table whose useful tubelets are visible in the descriptor.

    python test_ssv2_select.py     (needs torch; no backbone, no data)
"""
import csv
import itertools
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N, C = 600, 20


def main():
    r = np.random.default_rng(0)
    use = r.normal(size=(N, 8)).astype(np.float32)                # per-video tubelet utility
    w = r.normal(size=1536)
    y = r.integers(0, C, N)
    z = {'is_test': np.arange(N) < 200, 'label': y, 'video': np.arange(N).astype(str),
         'full_logits': np.eye(C)[y] * 5, 'desc': (use[..., None] * w + 0.1 * r.normal(size=(N, 8, 1536))).astype(np.float16),
         'motion': use, 'input_unif_pred': np.stack([np.where(r.random(N) < .2 + .08 * k, y, (y + 1) % C) for k in range(1, 8)], 1)}
    for k in (2, 4):
        s = np.array(list(itertools.combinations(range(8), k)))
        v = use[:, s].mean(2)
        z.update({f'sets_k{k}': s, f'tch_k{k}': v - 3, f'gt_k{k}': v - 3,
                  f'pred_k{k}': np.where(v > 0.5, y[:, None], (y[:, None] + 1) % C)})
    with tempfile.TemporaryDirectory() as d:
        np.savez(os.path.join(d, 't.npz'), **z)
        json.dump({'internal': {'2': 2.5, '4': 4.5}, 'input': {str(k): k for k in range(1, 9)}}, open(os.path.join(d, 'g.json'), 'w'))
        subprocess.run([sys.executable, os.path.join(HERE, 'ssv2_select_analyze.py'), '--table', os.path.join(d, 't.npz'),
                        '--out', d, '--gflops', os.path.join(d, 'g.json')], check=True, stdout=subprocess.DEVNULL)
        t = {(int(q['K']), q['selector']): float(q['top1']) for q in csv.DictReader(open(os.path.join(d, 'select_table.csv')))}
        mix = json.load(open(os.path.join(d, 'summary.json')))['uniform_input_mix']
    for k in (2, 4):
        s = z[f'sets_k{k}']
        assert t[k, 'oracle_add*'] == t[k, 'oracle_tch*'] == t[k, 'motion'], 'utilities are additive here'
        assert t[k, 'gtim_tch'] > t[k, 'unif'] + 20 and t[k, 'gtim_tch'] > t[k, 'fixed'] + 20, t
        assert abs(t[k, 'rand'] - 100 * (z[f'pred_k{k}'] == y[:, None])[:200].mean()) < 0.01
        assert len(s) == {2: 28, 4: 70}[k]
    assert mix['2'].startswith('0.50 x K2 + 0.50 x K3'), mix
    print('OK', {k: v for k, v in t.items() if k[1] in ('unif', 'gtim_tch', 'oracle_add*')})


if __name__ == '__main__':
    main()
