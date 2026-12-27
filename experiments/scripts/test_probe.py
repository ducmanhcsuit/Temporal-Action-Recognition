"""Self-tests for order_probe.py (variant indices) and probe_analyze.py (vifi-preds, order, pairs) on synthetic data.

    python experiments/scripts/test_probe.py          # numpy only; apply_variant test needs torch (skipped otherwise)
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
import order_probe as op  # noqa: E402

try:
    import torch
except ImportError:
    torch = None


def run(*args):
    r = subprocess.run([sys.executable, os.path.join(HERE, 'probe_analyze.py'), *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def read(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


class TestVariants(unittest.TestCase):
    def test_indices(self):
        T = 16
        self.assertEqual(op.variant_index('rev', T, 'v').tolist(), list(range(15, -1, -1)))
        self.assertEqual(op.variant_index('static', T, 'v').tolist(), [8] * 16)
        self.assertEqual(op.variant_index('half1', T, 'v').tolist(), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7])
        self.assertEqual(op.variant_index('half2', T, 'v')[0], 8)
        a, b = op.variant_index('shuf_s0', T, 'v_a.avi'), op.variant_index('shuf_s0', T, 'v_a.avi')
        self.assertTrue((a == b).all() and sorted(a) == list(range(T)) and (a != np.arange(T)).any())
        self.assertFalse((a == op.variant_index('shuf_s1', T, 'v_a.avi')).all())
        self.assertFalse((a == op.variant_index('shuf_s0', T, 'v_b.avi')).all())
        with self.assertRaises(ValueError):
            op.variant_index('bad', T, 'v')

    @unittest.skipIf(torch is None, 'torch not installed')
    def test_apply(self):
        x = torch.arange(2 * 4).float().view(2, 4, 1, 1, 1).expand(2, 4, 3, 2, 2)
        r = op.apply_variant(x, 'rev', ['a', 'b'])
        self.assertEqual(r[:, :, 0, 0, 0].tolist(), [[3, 2, 1, 0], [7, 6, 5, 4]])
        self.assertTrue(r.is_contiguous())


class TestVideoMAE(unittest.TestCase):
    def test_segment_centres(self):
        # mmaction SampleFrames(clip_len=1, num_clips=T, test_mode=True): int(i*L/T + L/(2T))
        self.assertEqual(op.segment_centres(32, 16).tolist(), list(range(1, 32, 2)))
        self.assertEqual(op.segment_centres(45, 16).tolist(),
                         [int(i * 45 / 16 + 45 / 32) for i in range(16)])
        short = op.segment_centres(10, 16)            # fewer frames than T: repeats, stays in range
        self.assertEqual(len(short), 16)
        self.assertTrue((np.diff(short) >= 0).all() and short.max() <= 9 and short.min() >= 0)
        with self.assertRaises(ValueError):
            op.segment_centres(0, 16)

    def test_label_columns(self):
        id2label = {0: 'Approaching [something] with your camera', 5: 'Closing [something]',
                    46: 'Opening [something]', 7: 'Something else'}
        cols = op.map_label_columns(['Opening something', 'closing something ',
                                     'Approaching something with your camera'], id2label)
        self.assertEqual(cols.tolist(), [46, 5, 0])
        with self.assertRaises(AssertionError):
            op.map_label_columns(['Unfolding something'], id2label)

    def test_reducer(self):
        full = np.zeros((3, 1, 50), np.float32)
        cols = np.array([46, 5])
        full[0, 0, 46] = 9       # true 0 -> full id 46: correct
        full[1, 0, 5] = 9        # true 1 -> full id 5: correct
        full[2, 0, 7] = 9        # true 0, predicted a class outside the pair: wrong on 50, right on the 2 columns
        full[2, 0, 46] = 1
        lg, more, pk = op.subset_reducer(cols, [str(i) for i in range(50)])(full, np.array([0, 1, 0]))
        self.assertEqual(lg.shape, (3, 1, 2))
        self.assertEqual(lg[:, 0].argmax(1).tolist(), [0, 1, 0])
        self.assertAlmostEqual(more['top1_50'], round(200 / 3, 2))
        self.assertEqual(pk['label_full'].tolist(), [46, 5, 46])
        self.assertIs(pk['logits_full'], full)

    def test_preprocess_and_dataset(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest('PIL not installed')
        T, H, W = 4, 240, 427                          # SSv2 frames: height 240, width varies
        frames = np.zeros((T, H, W, 3), np.uint8)
        for t in range(T):
            frames[t] = 40 * t
        frames[:, :, :W // 2, 0] = 255                 # left half red: centre crop keeps both halves
        x = op.preprocess_frame(frames[1])
        self.assertEqual(x.shape, (3, 224, 224))
        self.assertAlmostEqual(float(x[1, 112, 112]), 40 / 255, places=5)
        self.assertGreater(x[0, :, :100].mean(), 0.99)
        self.assertAlmostEqual(float(x[0, 112, 200]), 40 / 255, places=5)
        tall = op.preprocess_frame(np.zeros((300, 200, 3), np.uint8))
        self.assertEqual(tall.shape, (3, 224, 224))
        with tempfile.TemporaryDirectory() as t:
            ann = os.path.join(t, 'list.txt')
            open(ann, 'w').write('a.webm 3\n\nb.webm 0\n')
            seen = []

            def reader(path, n):
                seen.append((os.path.basename(path), n))
                return frames
            ds = op.SegmentClips(ann, t, T, [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], reader=reader)
            self.assertEqual(len(ds), 2)
            v, y, i = ds[1]
            self.assertEqual((v.shape, v.dtype, y, i), ((T, 3, 224, 224), np.float32, 0, 1))
            self.assertEqual(seen, [('b.webm', T)])
            self.assertAlmostEqual(float(v[2, 1, 112, 112]), (80 / 255 - 0.5) / 0.25, places=4)
            # the time axis survives: rev of the clip = frames in reverse order
            if torch is not None:
                r = op.apply_variant(torch.from_numpy(v[None]), 'rev', ['b.webm'])[0].numpy()
                self.assertTrue(np.allclose(r[0], v[T - 1]))


def fake_run(d, variants, videos, labels, logits_fn, names):
    for v in variants:
        os.makedirs(os.path.join(d, v), exist_ok=True)
        lg = np.stack([logits_fn(v, i) for i in range(len(videos))])[:, None]
        with open(os.path.join(d, v, 'preds.pkl'), 'wb') as f:
            pickle.dump({'video': videos, 'label': labels, 'logits': lg, 'class_names': names, 'variant': v}, f)


class TestAnalyze(unittest.TestCase):
    def test_vifi_and_order(self):
        rng = np.random.default_rng(0)
        V, T, D, C = 40, 32, 8, 4
        names = ['sit', 'stand', 'run', 'walk']
        with tempfile.TemporaryDirectory() as t:
            cache = os.path.join(t, 'cache', 'hmdb51')
            os.makedirs(cache)
            vids = [f'v{i}.avi' for i in range(V)]
            y = np.arange(V) % C
            text = rng.normal(size=(C, D)).astype(np.float32)
            f = (text[y][:, None, :] + 0.3 * rng.normal(size=(V, T, D))).astype(np.float16)
            open(os.path.join(cache, 'videos.txt'), 'w').write('\n'.join(vids) + '\n')
            np.save(os.path.join(cache, 'labels.npy'), y.astype(np.int16))
            np.save(os.path.join(cache, 'done.npy'), np.ones(V, bool))
            np.save(os.path.join(cache, 'feats_u32.npy'), f)
            np.save(os.path.join(cache, 'text_feats.npy'), text)
            json.dump(names, open(os.path.join(cache, 'class_names.json'), 'w'))
            json.dump({'dataset': 'hmdb51', 'logit_scale_exp': 100.0}, open(os.path.join(cache, 'meta.json'), 'w'))
            lst = os.path.join(t, 'list.txt')
            open(lst, 'w').write(''.join(f'{v} {c}\n' for v, c in zip(vids, y)))
            vdir = os.path.join(t, 'vifi')
            run('vifi-preds', '--cache', cache, '--list', lst, '--out', vdir)
            # an order-aware fake model: rev swaps sit <-> stand
            tdir = os.path.join(t, 'tc')

            def fn(v, i):
                z = np.zeros(C)
                c = y[i]
                if v == 'rev' and c in (0, 1):
                    c = 1 - c
                z[c] = 5.0
                return z
            fake_run(tdir, ['orig', 'rev', 'static', 'half1', 'half2'], vids, y, fn, names)
            out = os.path.join(t, 'an')
            run('order', '--run', f'vifi_clip:hmdb51:{vdir}', f'tc_clip:hmdb51:{tdir}', '--out', out)
            rows = read(os.path.join(out, 'order_table.csv'))
            vr = [r for r in rows if r['model'] == 'vifi_clip' and r['variant'] == 'rev' and r['labels'] == 'repo'][0]
            self.assertEqual(float(vr['pred_changed_pct']), 0.0)
            self.assertLess(float(vr['mean_abs_logit_diff']), 1e-9)
            tr = [r for r in rows if r['model'] == 'tc_clip' and r['variant'] == 'rev' and r['labels'] == 'repo'][0]
            self.assertAlmostEqual(float(tr['pred_changed_pct']), 50.0)
            self.assertTrue(os.path.exists(os.path.join(out, 'class_vifi_clip_hmdb51.csv')))
            out2 = os.path.join(t, 'pairs')
            run('pairs', '--run', f'vifi_clip:hmdb51:{vdir}', f'tc_clip:hmdb51:{tdir}', '--pairs', 'sit|stand',
                'catch|throw', '--out', out2)
            pr = read(os.path.join(out2, 'pairs_table.csv'))
            v = [r for r in pr if r['model'] == 'vifi_clip' and r.get('subset') == 'both'][0]
            self.assertAlmostEqual(float(v['direction_score']), 0.0, places=6)
            self.assertEqual(float(v['flip_rate']), 0.0)
            tcp = [r for r in pr if r['model'] == 'tc_clip' and r.get('subset') == 'both'][0]
            self.assertEqual(float(tcp['rev_to_partner']), 100.0)
            self.assertAlmostEqual(float(tcp['direction_score']), 10.0)
            self.assertTrue(any(r.get('missing_class') == 'True' for r in pr))


if __name__ == '__main__':
    unittest.main(verbosity=2)
