"""Synthetic test of ssv2_input_select.py: the useful tubelets flicker in the pixels; b4* / emb descriptors are noise.

    python test_ssv2_input_select.py      (needs torch; no backbone, no data)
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
N, C = 500, 20


def main():
    r = np.random.default_rng(0)
    use = r.uniform(-1, 1, (N, 8)).astype(np.float32)
    y = r.integers(0, C, N)
    px = r.integers(90, 110, (N, 16, 3, 56, 56)).astype(np.float32)
    px[:, 1::2] += (60 * (use + 1))[:, :, None, None, None]            # second frame of a useful tubelet is brighter
    e31 = {'is_test': np.arange(N) < 150, 'label': y, 'full_logits': np.eye(C)[y] * 5, 'motion': use,
           'desc': r.normal(size=(N, 8, 1536)).astype(np.float16),
           'input_unif_pred': np.stack([np.where(r.random(N) < .1 * k, y, (y + 1) % C) for k in range(1, 8)], 1)}
    z = {'desc_emb': r.normal(size=(N, 8, 1536)).astype(np.float16)}
    for k in (2, 3, 4):
        s = np.array(list(itertools.combinations(range(8), k)))
        v = use[:, s].mean(2)
        z.update({f'sets_k{k}': s, f'tch_k{k}': 2 * v - 3, f'gt_k{k}': 2 * v - 3,
                  f'pred_k{k}': np.where(v > 0.3, y[:, None], (y[:, None] + 1) % C)})
    with tempfile.TemporaryDirectory() as d:
        f = lambda n: os.path.join(d, n)  # noqa: E731
        np.savez(f('t.npz'), **z); np.savez(f('e.npz'), **e31); np.save(f('px.npy'), px.clip(0, 255).astype(np.uint8))
        json.dump({'input': {str(k): 20 * k for k in range(1, 9)}, 'scorer': {'px': 1.0, 'emb': 1.0, 'b4*': 0.0}}, open(f('c.json'), 'w'))
        subprocess.run([sys.executable, os.path.join(HERE, 'ssv2_input_select.py'), '--table', f('t.npz'), '--px', f('px.npy'),
                        '--e031', f('e.npz'), '--cost', f('c.json'), '--out', d], check=True, stdout=subprocess.DEVNULL)
        rows = {(int(q['K']), q['selector']): q for q in csv.DictReader(open(f('select_table.csv')))}
        mix = json.load(open(f('summary.json')))['equal_gflops']
    top = {k: float(v['top1']) for k, v in rows.items()}
    print({k: v for k, v in top.items() if k[1] in ('unif', 'fixed', 'motion', 'px', 'emb', 'oracle_add*')})
    for k in (2, 3, 4):
        assert top[k, 'motion'] == top[k, 'oracle_add*'] == top[k, 'oracle_tch*']
        assert top[k, 'px'] > top[k, 'fixed'] + 15 and top[k, 'px'] > top[k, 'emb'] + 10
        assert float(rows[k, 'px']['vs_shuffled_lo95']) > 0
    assert mix['px_k2'] == '0.9500 x K2 + 0.0500 x K3', mix
    print('OK')


if __name__ == '__main__':
    main()
