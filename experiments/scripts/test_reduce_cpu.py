"""CPU self-tests for reduce_plan.py and analyze_reduce.py on synthetic preds (no torch needed).

    python experiments/scripts/test_reduce_cpu.py
"""
import csv
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reduce_plan as rp  # noqa: E402


def fake_preds(folder, videos, labels, acc, seed, C=5, extra=None):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(len(videos), 1, C))
    ok = rng.random(len(videos)) < acc
    logits[ok, 0, labels[ok]] += 10
    os.makedirs(folder, exist_ok=True)
    pickle.dump({'video': list(videos), 'label': labels, 'logits': logits}, open(os.path.join(folder, 'preds.pkl'), 'wb'))
    json.dump(extra or {}, open(os.path.join(folder, 'metrics.json'), 'w'))


class TestPlan(unittest.TestCase):
    def test_grid_and_pick(self):
        g = rp.grid('E006')
        self.assertEqual(len(g), 1 + len(rp.SCHEDULES) * (len(rp.SCORES) + len(rp.RAND_SEEDS)))
        self.assertEqual(g[1]['frames_per_block'][:2], [16, 3])
        dev = {}
        for c in g:
            top1 = 70.0 + (5 if c['name'].endswith('_red') else 0) + (1 if c['name'].endswith('_unif') else 0)
            dev[c['name']] = {'config': c['name'], 'top1': str(top1)}
        picked, log = rp.pick('E006', g, dev)
        self.assertTrue(all(l['picked'].endswith('_red') for l in log))
        names = [c['name'] for c in picked]
        self.assertEqual(names[0], 'none')
        self.assertEqual(len(names), 1 + len(rp.SCHEDULES) * 5)          # picked + unif + 3 rand per schedule
        tc, vifi, flags = rp.e008(picked)
        self.assertEqual(len(tc), 1 + 2 * len(rp.SCHEDULES))
        self.assertTrue(any(c['mode'] == 'prune_ctx' for c in tc))
        self.assertTrue(all(c['mode'] in ('none', 'prune') for c in vifi))

    def test_tie_prefers_unif(self):
        g = rp.grid('E006')
        dev = {c['name']: {'config': c['name'], 'top1': '70'} for c in g}
        _, log = rp.pick('E006', g, dev)
        self.assertTrue(all(l['picked'].endswith('_unif') for l in log))

    def test_attn_flag_for_vifi(self):
        test = [rp.none_cfg(), rp.prune_cfg((2,), 0.25, 'attn'), rp.prune_cfg((2,), 0.25, 'unif')]
        _, vifi, flags = rp.e008(test)
        self.assertTrue(flags)
        self.assertIn('A_L2_r0.25_red', [c['name'] for c in vifi])


class TestAnalyze(unittest.TestCase):
    def test_end_to_end(self):
        tmp = tempfile.mkdtemp()
        videos = np.array([f'v{i:04d}.avi' for i in range(400)])
        labels = np.arange(400) % 5
        uni = os.path.join(tmp, 'E005')
        for T, acc in ((4, 0.70), (6, 0.76), (8, 0.78), (12, 0.79), (16, 0.80)):
            fake_preds(os.path.join(uni, f'test_uniform_T{T}'), videos, labels, acc, T)
        red = os.path.join(tmp, 'E006')
        fake_preds(os.path.join(red, 'none'), videos, labels, 0.80, 99, extra={'vision_budget_analytic': 1.0})
        fake_preds(os.path.join(red, 'A_L2_r0.25_red'), videos, labels, 0.79, 7, extra={'vision_budget_analytic': 0.3125})
        cost = os.path.join(tmp, 'cost.json')
        json.dump([{'config': 'A_L2_r0.25_red', 'part': 'vision', 'gflops_fvcore': 96.0}], open(cost, 'w'))
        out = os.path.join(tmp, 'ana')
        r = subprocess.run([sys.executable, os.path.join(HERE, 'analyze_reduce.py'), '--reduce', red, '--uniform', uni,
                            '--cost', cost, '--out', out], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rows = list(csv.DictReader(open(os.path.join(out, 'analysis.csv'))))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['gflops_source'], 'fvcore')
        self.assertIn('T4', rows[0]['uniform_mix'])
        self.assertIn('T6', rows[0]['uniform_mix'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
