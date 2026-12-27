"""Self-tests for the Huong 3 CPU pipeline (ee_common, e018, e019, make_dev_lists) on a synthetic cache.

    python experiments/scripts/test_huong3_cpu.py

No GPU, no real data. Builds a tiny cache with the exact E017 layout, then runs every command end to end.
"""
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
import ee_common as ec  # noqa: E402

D = 16


def make_cache(root, dataset, n_classes, names, seed):
    """Synthetic cache: feature = class direction * strength(frame) + noise, so some videos are easy at 1 frame."""
    rng = np.random.default_rng(seed)
    folder = os.path.join(root, dataset)
    os.makedirs(os.path.join(folder, 'splits'), exist_ok=True)
    text = rng.normal(size=(n_classes, D)).astype(np.float32)
    labels = np.array([i % n_classes for i in range(len(names))])
    V = len(names)
    strength = rng.uniform(0.0, 3.0, size=(V, 1, 1))
    lattice = text[labels][:, None, :] * strength + rng.normal(scale=2.0, size=(V, 32, D))
    for k in ec.GRIDS:
        if k == 32:
            f = lattice
        else:   # segment-centre grid: own frames (different noise), same class signal
            f = text[labels][:, None, :] * strength + rng.normal(scale=2.0, size=(V, k, D))
        np.save(os.path.join(folder, f'feats_u{k}.npy'), f.astype(np.float16))
        np.save(os.path.join(folder, f'inds_u{k}.npy'), np.zeros((V, k), np.int32))
    np.save(os.path.join(folder, 'labels.npy'), labels.astype(np.int16))
    np.save(os.path.join(folder, 'total_frames.npy'), np.full(V, 100, np.int32))
    np.save(os.path.join(folder, 'done.npy'), np.ones(V, bool))
    np.save(os.path.join(folder, 'text_feats.npy'), text)
    open(os.path.join(folder, 'videos.txt'), 'w').write('\n'.join(names) + '\n')
    json.dump([f'class {i}' for i in range(n_classes)], open(os.path.join(folder, 'class_names.json'), 'w'))
    json.dump({'dataset': dataset, 'logit_scale_exp': 100.0, 'vifi_commit': 'test', 'ckpt_sha256': 'test',
               'created': 'test'}, open(os.path.join(folder, 'meta.json'), 'w'))
    return folder, labels


def write_list(path, vids, labels_of):
    open(path, 'w').write(''.join(f'{v} {labels_of[v]}\n' for v in vids))


class TestCommon(unittest.TestCase):
    def test_nested_sets(self):
        for c in range(32):
            prev = None
            for k in (1, 2, 4, 8, 16, 32):
                s = ec.nested_set(k, c)
                self.assertEqual(len(set(s)), k)
                if prev is not None:
                    self.assertTrue(set(prev) <= set(s), (c, k))
                prev = s
        self.assertEqual(list(ec.nested_set(32, 11)), list(range(32)))
        self.assertEqual(list(ec.nested_set(1, 11)), [11])
        self.assertEqual(list(ec.nested_set(4, 11)), [3, 11, 19, 27])     # research/07 section 3.3

    def test_logits_match_vifi_formula(self):
        rng = np.random.default_rng(0)
        f, t = rng.normal(size=(3, 5, D)), rng.normal(size=(4, D))
        tn = t / np.linalg.norm(t, axis=1, keepdims=True)
        v = f.mean(1)
        ref = 100 * (v / np.linalg.norm(v, axis=1, keepdims=True)) @ tn.T
        np.testing.assert_allclose(ec.logits_from_feats(f, tn, 100.0), ref, rtol=1e-10)

    def test_policy_extremes_and_monotone(self):
        rng = np.random.default_rng(1)
        lz = rng.normal(size=(5, 50, 7)) * 3
        conf = ec.confidence(lz, 'margin')
        _, k0, p0 = ec.apply_policy(conf, lz, 0.0)
        self.assertTrue((k0 == 1).all())
        np.testing.assert_array_equal(p0, lz[0].argmax(1))
        _, kn, pn = ec.apply_policy(conf, lz, 1.01)
        self.assertTrue((kn == 16).all())
        np.testing.assert_array_equal(pn, lz[-1].argmax(1))
        eks = [ec.apply_policy(conf, lz, t)[1].mean() for t in ec.tau_grid()]
        self.assertTrue(all(a <= b + 1e-12 for a, b in zip(eks, eks[1:])))

    def test_entropy_conf_range(self):
        p = ec.softmax(np.random.default_rng(2).normal(size=(10, 6)))
        h = ec.norm_entropy(p)
        self.assertTrue(((h >= 0) & (h <= 1 + 1e-9)).all())
        self.assertAlmostEqual(float(ec.norm_entropy(np.full((1, 6), 1 / 6))[0]), 1.0, places=9)

    def test_interp_baseline(self):
        pts = [(10.0, np.array([0, 0, 1, 1])), (20.0, np.array([1, 1, 1, 0]))]
        w, lo, hi, b = ec.interp_baseline(pts, 15.0)
        self.assertAlmostEqual(w, 0.5)
        np.testing.assert_allclose(b, [0.5, 0.5, 1.0, 0.5])
        self.assertEqual(ec.interp_baseline(pts, 5.0)[0], 0.0)
        self.assertEqual(ec.interp_baseline(pts, 25.0)[0], 1.0)

    def test_cost(self):
        self.assertAlmostEqual(float(ec.vifi_gflops(16)), 281.325, places=3)   # E003: 281.32 measured at 16f


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.cache = os.path.join(cls.tmp, 'cache')
        cls.out = os.path.join(cls.tmp, 'out')
        for ds, nc, seed in (('ucf101', 6, 0), ('hmdb51', 51, 1)):
            if ds == 'ucf101':
                names = [f'v_C{i % nc}_g{g:02d}_c{i:02d}.avi' for g in range(1, 26) for i in range(12)]
            else:
                names = [f'clip_{i}.avi' for i in range(51 * 12)]
            folder, labels = make_cache(cls.cache, ds, nc, names, seed)
            lab = dict(zip(names, labels))
            if ds == 'ucf101':   # test split s = groups 7(s-1)+1 .. 7s, like UCF101
                for s in (1, 2, 3):
                    test = [v for v in names if 7 * (s - 1) < int(v.split('_g')[1][:2]) <= 7 * s]
                    write_list(os.path.join(folder, 'splits', f'val{s}.txt'), test, lab)
            else:                # 3 disjoint-ish test splits, rest never test
                flags = {}
                for i, v in enumerate(names):
                    f = [1, 1, 1]
                    if i % 6 < 3:
                        f[i % 6] = 2
                    flags[v] = f
                json.dump(flags, open(os.path.join(folder, 'hmdb51_split_flags.json'), 'w'))
                for s in (1, 2, 3):
                    write_list(os.path.join(folder, 'splits', f'val{s}.txt'),
                               [v for v in names if flags[v][s - 1] == 2], lab)
        cls.lab_ucf = {}

    def run_py(self, *args, ok=True):
        r = subprocess.run([sys.executable, *args], capture_output=True, text=True)
        if ok:
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r

    def test_full_pipeline(self):
        cfg = os.path.join(self.tmp, 'configs')
        self.run_py(os.path.join(HERE, 'make_dev_lists.py'), '--cache', self.cache, '--out', cfg, '--per-class', '3')
        summ = json.load(open(os.path.join(cfg, 'dev_lists_summary.json')))
        self.assertEqual(sum(summ['ucf101_devG22-25']['overlap_with_test'].values()), 0)
        self.assertEqual(sum(summ['hmdb51_dev_HC']['overlap_with_test'].values()), 0)
        self.assertGreater(summ['hmdb51_dev_HB']['overlap_with_test']['val2'] + summ['hmdb51_dev_HB']['overlap_with_test']['val3'], 0)

        # self-check reference = the cache's own 32-frame logits -> must pass with 100% agreement
        c = ec.Cache(os.path.join(self.cache, 'hmdb51'))
        vids = ec.split_list(c, 1)
        idx = c.rows(vids)
        z = ec.fixed_logits(c, idx, 'U', 32)
        ref = os.path.join(self.tmp, 'ref.pkl')
        pickle.dump({'video': vids, 'label': c.labels[idx], 'logits': z[:, None, :]}, open(ref, 'wb'))

        e18 = os.path.join(self.out, 'E018')
        self.run_py(os.path.join(HERE, 'e018_fixed_k.py'), '--cache', self.cache, '--out', e18,
                    '--dev', f'ucf101={os.path.join(cfg, "ucf101_devG22-25.txt")}', '--ref', f'hmdb51:1={ref}')
        sc = json.load(open(os.path.join(e18, 'selfcheck.json')))
        self.assertTrue(sc['all_pass'])
        self.assertEqual(sc['checks'][0]['agreement_pct'], 100.0)

        e19 = os.path.join(self.out, 'E019')
        script = os.path.join(HERE, 'e019_early_exit.py')
        self.run_py(script, 'select', '--cache', self.cache, '--dataset', 'ucf101', '--dev',
                    os.path.join(cfg, 'ucf101_devG22-25.txt'), '--out', e19)
        # locked: a second select without --force must fail
        r = self.run_py(script, 'select', '--cache', self.cache, '--dataset', 'ucf101', '--dev',
                        os.path.join(cfg, 'ucf101_devG22-25.txt'), '--out', e19, ok=False)
        self.assertNotEqual(r.returncode, 0)
        # HMDB without explicit labels must fail
        r = self.run_py(script, 'select', '--cache', self.cache, '--dataset', 'hmdb51', '--dev',
                        os.path.join(cfg, 'hmdb51_dev_HC.txt'), '--out', e19, ok=False)
        self.assertNotEqual(r.returncode, 0)
        self.run_py(script, 'select', '--cache', self.cache, '--dataset', 'hmdb51', '--dev',
                    os.path.join(cfg, 'hmdb51_dev_HC.txt'), '--labels', 'fixed', '--out', e19)
        for ds in ('ucf101', 'hmdb51'):
            self.run_py(script, 'evaluate', '--cache', self.cache, '--dataset', ds,
                        '--ops', os.path.join(e19, f'op_locked_{ds}.json'), '--out', e19)
        res = json.load(open(os.path.join(e19, 'test_eval_hmdb51.json')))
        self.assertEqual(set(res['by_labels']), {'fixed', 'official'})
        self.assertIn('margin/OP-A', res['by_labels']['fixed']['ops'])
        self.run_py(script, 'decide', '--ucf', os.path.join(e19, 'test_eval_ucf101.json'),
                    '--hmdb', os.path.join(e19, 'test_eval_hmdb51.json'), '--out', e19)
        self.assertIn('GO', json.load(open(os.path.join(e19, 'go_nogo.json'))))
        self.run_py(script, 'curve', '--cache', self.cache, '--dataset', 'ucf101', '--out', e19)

        # dev overlapping the test splits (H-B on HMDB: train of split 1 = test of split 2/3) must be refused
        e19b = os.path.join(self.out, 'E019b')
        self.run_py(script, 'select', '--cache', self.cache, '--dataset', 'hmdb51', '--dev',
                    os.path.join(cfg, 'hmdb51_dev_HB.txt'), '--labels', 'fixed', '--out', e19b)
        r = self.run_py(script, 'evaluate', '--cache', self.cache, '--dataset', 'hmdb51',
                        '--ops', os.path.join(e19b, 'op_locked_hmdb51.json'), '--out', e19b, ok=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('overlap', r.stdout + r.stderr)
        self.run_py(script, 'evaluate', '--cache', self.cache, '--dataset', 'hmdb51', '--splits', '1',
                    '--ops', os.path.join(e19b, 'op_locked_hmdb51.json'), '--out', e19b)


if __name__ == '__main__':
    unittest.main(verbosity=2)
