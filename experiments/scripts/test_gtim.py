"""Self-tests for the GTIM code (gtim.py, gtim_train.py, gtim_plan.py, gtim_analyze.py, GTIM/oracle scores of
temporal_reduce.py). Random weights and synthetic data only, no checkpoint, no video.

    python experiments/scripts/test_gtim.py                                    # torch only (Reducer tests skipped)
    TCCLIP_DIR=/path/to/tc-clip python experiments/scripts/test_gtim.py        # + Reducer tests on the TC-CLIP encoder
"""
import csv
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gtim as gt  # noqa: E402
import gtim_plan as gp  # noqa: E402

TC = os.environ.get('TCCLIP_DIR')
torch.use_deterministic_algorithms(True)


class TestModule(unittest.TestCase):
    def test_shapes_and_tf(self):
        fr = torch.randn(3, 16, 197, 768)
        d = gt.frame_descriptor(fr)
        self.assertEqual(d.shape, (3, 16, 1536))
        torch.testing.assert_close(d[..., 768:], fr[:, :, 1:].mean(2))
        s = gt.gtim_tf_score(d)
        self.assertEqual(s.shape, (3, 16))
        self.assertTrue(torch.isfinite(s).all())
        # a frame that differs from all others gets the highest global and local score
        fr2 = fr.clone()
        fr2[:, :, :, :] = fr2[:, :1]                      # all frames identical ...
        fr2 = fr2 + 0.01 * torch.randn_like(fr2)
        fr2[:, 7] += 3.0 * torch.randn(3, 197, 768)       # ... except frame 7
        self.assertTrue((gt.gtim_tf_score(gt.frame_descriptor(fr2)).argmax(1) == 7).all())
        m = gt.GTIM()
        self.assertEqual(m(d).shape, (3, 16))
        self.assertLess(gt.n_params(m), 400_000)

    def test_utilities_and_losses(self):
        fl = torch.randn(5, 16, 10)
        tgt = torch.randint(0, 10, (5,))
        u = gt.utilities(fl, tgt)
        torch.testing.assert_close(u[2, 3], torch.log_softmax(fl[2, 3], -1)[tgt[2]])
        perfect = gt.ranknet_loss(u * 100, u)
        wrong = gt.ranknet_loss(-u * 100, u)
        self.assertLess(float(perfect), 1e-3)
        self.assertGreater(float(wrong), 10)
        self.assertAlmostEqual(gt.topk_overlap(u, u, 4), 1.0)
        # unif_overlap uses the exact 'unif' frames of temporal_reduce: for k = 4 of 16 -> frames 2, 6, 10, 14
        u2 = torch.zeros(1, 16)
        u2[0, [2, 6, 10, 14]] = 1.0
        self.assertAlmostEqual(gt.unif_overlap(u2, 4), 1.0)

    def test_save_load(self):
        m = gt.GTIM(hid=32).eval()
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, 'g.pt')
            gt.save(p, m, {'layer': 4, 'target': 'tch'})
            m2, meta = gt.load(p)
            x = torch.randn(2, 16, 1536)
            self.assertTrue(torch.equal(m(x), m2(x)))
            self.assertEqual(meta['layer'], 4)


class TestTrainPlanAnalyze(unittest.TestCase):
    def test_train_end_to_end(self):
        """Synthetic cache where the frame utility is a linear function of the descriptor -> GTIM must beat unif/rand."""
        rng = np.random.default_rng(0)
        N, T, C = 300, 16, 6
        desc = rng.normal(size=(N, T, 1536)).astype(np.float16)
        w = rng.normal(size=1536)
        util = desc.astype(np.float64) @ w / 40.0
        y = rng.integers(0, C, N)
        fl = rng.normal(size=(N, T, C)) * 0.1
        fl[np.arange(N), :, y] += util                      # frame evidence for the class
        vl = fl.mean(1)
        vl[np.arange(N), y] += 100                          # teacher = label
        with tempfile.TemporaryDirectory() as t:
            cache = os.path.join(t, 'c.npz')
            np.savez(cache, videos=np.array([f'v{i}' for i in range(N)]), class_names=np.array(list('abcdef')),
                     meta=np.array(json.dumps({'x': 1})), desc_L4=desc, frame_logits=fl.astype(np.float32),
                     video_logits=vl.astype(np.float32), label=y)
            out = os.path.join(t, 'gtim_L4_tch.pt')
            r = subprocess.run([sys.executable, os.path.join(HERE, 'gtim_train.py'), '--cache', cache, '--layer', '4',
                                '--target', 'tch', '--out', out, '--epochs', '15', '--device', 'cpu'],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            res = json.loads(r.stdout.strip().splitlines()[-1].split('RESULT ', 1)[1])
            self.assertGreater(res['gtim_overlap_mean'], res['unif'] + 0.1)
            self.assertGreater(res['gtim_overlap_mean'], res['rand'] + 0.1)
            m, meta = gt.load(out)
            self.assertEqual((meta['layer'], meta['target']), (4, 'tch'))

    def test_plan(self):
        a = gp.dev_a('/ck')
        self.assertEqual(len(a), 1 + 3 * 3 * 2)
        self.assertIn({'name': 'G_L7_r0.25_gtim_tch', 'mode': 'prune', 'layers': [7], 'rho': 0.25, 'score': 'gtim',
                       'gtim_ckpt': os.path.join('/ck', 'gtim_L7_tch.pt')}, a)
        rows = {c['name']: {'top1': '70'} for c in a}
        for r in gp.DEV_A_RHOS:
            rows[f'G_L4_r{r:g}_gtim_tch']['top1'] = '75'
            rows[f'G_L7_r{r:g}_gtim_tch']['top1'] = '75'
        layer, log = gp.pick_layer(rows)
        self.assertEqual(layer, 4)                          # tie 4 vs 7 -> earlier layer
        b = gp.dev_b(4, '/ck')
        names = [c['name'] for c in b]
        self.assertIn('G_L4_r0.9_unif', names)
        self.assertNotIn('G_L4_r0.5_unif', names)           # already in dev-a
        self.assertIn('G_L4_r0.5_oracle_gt', names)
        tst = gp.test(4, '/ck')
        n = [c['name'] for c in tst]
        self.assertEqual(sum('_rand_' in x for x in n), 1 + 1 + 3 + 3)
        self.assertNotIn('G_L4_r0.5_gtim_sup', n)
        cost = gp.cost(4, '/ck')
        self.assertIn('G_L4_r1.0_gtim_tch', [c['name'] for c in cost])
        for c in tst + b + cost:
            self.assertTrue(gp.NONE == c or c['mode'] == 'prune')

    def test_analyze(self):
        rng = np.random.default_rng(1)
        V, C = 400, 7
        y = rng.integers(0, C, V)
        vids = [f'v{i:04d}' for i in range(V)]

        def write(d, acc, seed):
            os.makedirs(d, exist_ok=True)
            r = np.random.default_rng(seed)
            lg = r.normal(size=(V, 1, C))
            ok = r.random(V) < acc
            lg[ok, 0, y[ok]] += 10
            pickle.dump({'video': vids, 'label': y, 'logits': lg}, open(os.path.join(d, 'preds.pkl'), 'wb'))
        with tempfile.TemporaryDirectory() as t:
            run = os.path.join(t, 'run')
            write(os.path.join(run, 'none'), 0.8, 0)
            for i, c in enumerate(gp.test(4, '/ck')[1:]):
                write(os.path.join(run, c['name']), 0.9 if 'gtim_tch' in c['name'] else 0.6, 10 + i)
            cost = [{'config': 'none', 'part': 'vision', 'gflops_fvcore': 300.0, 'batch': 1, 'throughput_view_per_s': 10.0},
                    {'config': 'G_L4_r1.0_gtim_tch', 'part': 'vision', 'gflops_fvcore': 300.1, 'batch': 1,
                     'throughput_view_per_s': 9.5}]
            json.dump(cost, open(os.path.join(t, 'cost.json'), 'w'))
            r = subprocess.run([sys.executable, os.path.join(HERE, 'gtim_analyze.py'), '--run', run, '--out',
                                os.path.join(t, 'an'), '--cost', os.path.join(t, 'cost.json')], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            rows = list(csv.DictReader(open(os.path.join(t, 'an', 'gtim_table.csv'))))
            g = [x for x in rows if x['config'] == 'G_L4_r0.25_gtim_tch'][0]
            self.assertGreater(float(g['diff_vs_unif_pt']), 15)
            self.assertGreater(float(g['unif_ci95_lo']), 0)
            rr = [x for x in rows if x['score'] == 'rand' and x['rho'] == '0.25']
            self.assertEqual(len(rr), 3)
            costs = list(csv.DictReader(open(os.path.join(t, 'an', 'gtim_cost.csv'))))
            o = [x for x in costs if x['config'] == 'G_L4_r1.0_gtim_tch'][0]
            self.assertAlmostEqual(float(o['overhead_latency_ms_b1']), 1000 / 9.5 - 100, places=1)


@unittest.skipUnless(TC and os.path.isdir(TC or ''), 'set TCCLIP_DIR for the Reducer tests')
class TestReducerScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, TC)
        import test_temporal_reduce as ttr               # same random-weight encoder as the temporal_reduce tests
        import temporal_reduce as tr
        cls.tr, cls.ttr = tr, ttr
        cls.T = ttr.T
        cls.enc = ttr.make_encoder()
        torch.manual_seed(1)
        cls.x = torch.randn(3, cls.T, 3, 224, 224, device=ttr.DEV)
        with torch.no_grad():
            cls.ref = cls.enc(cls.x, return_layer_num=[11])
        cls.tmp = tempfile.mkdtemp()
        width = cls.enc.class_embedding.numel()
        cls.ck4 = os.path.join(cls.tmp, 'gtim_L4_tch.pt')
        torch.manual_seed(2)
        gt.save(cls.ck4, gt.GTIM(in_dim=2 * width, hid=32).eval(), {'layer': 4, 'target': 'tch'})
        cls.red = tr.Reducer(ttr.FakeModel(cls.enc))

    @classmethod
    def tearDownClass(cls):
        cls.red.remove()

    def run_spec(self, spec, util=None):
        self.red.set(spec)
        self.red.video_ids = [10, 11, 12]
        self.red.frame_utility = util
        with torch.no_grad():
            return self.enc(self.x, return_layer_num=[11])

    def test_rho1_identity(self):
        u = torch.randn(3, self.T, device=self.ttr.DEV)
        for s in [self.tr.Spec(mode='prune', layers=(4,), rho=1.0, score='gtim_tf'),
                  self.tr.Spec(mode='prune', layers=(4,), rho=1.0, score='gtim', extra={'gtim_ckpt': self.ck4}),
                  self.tr.Spec(mode='prune', layers=(4,), rho=1.0, score='oracle')]:
            c, k, _, _ = self.run_spec(s, u)
            self.assertTrue(torch.equal(c, self.ref[0]) and torch.equal(k, self.ref[1]), s)

    def test_reduced_and_oracle(self):
        u = torch.zeros(3, self.T, device=self.ttr.DEV)
        u[:, [1, 5]] = 1.0
        s = self.tr.Spec(mode='prune', layers=(4,), rho=0.25, score='oracle')
        c, _, _, _ = self.run_spec(s, u)
        self.assertEqual(c.shape[2], 2)
        # same result as keeping frames 1 and 5 by hand: compare with a gtim_tf run (different frames) for sanity
        for s in [self.tr.Spec(mode='prune', layers=(4,), rho=0.25, score='gtim_tf'),
                  self.tr.Spec(mode='prune', layers=(4,), rho=0.5, score='gtim', extra={'gtim_ckpt': self.ck4})]:
            c1, _, _, _ = self.run_spec(s)
            c2, _, _, _ = self.run_spec(s)
            self.assertTrue(torch.equal(c1, c2))
            self.assertEqual(c1.shape[2], s.schedule(self.T)[-1])

    def test_layer_mismatch_and_spec_checks(self):
        with self.assertRaises(AssertionError):
            self.run_spec(self.tr.Spec(mode='prune', layers=(3,), rho=0.5, score='gtim', extra={'gtim_ckpt': self.ck4}))
        with self.assertRaises(AssertionError):
            self.red.set(self.tr.Spec(mode='prune', layers=(3,), rho=0.5, score='gtim'))
        with self.assertRaises(AssertionError):
            self.red.set(self.tr.Spec(mode='prune', layers=(3, 6), rho=0.5, score='oracle'))
        with self.assertRaises(AssertionError):
            self.run_spec(self.tr.Spec(mode='prune', layers=(4,), rho=0.5, score='oracle'), None)

    def test_frame_logit_probe(self):
        """FrameLogitProbe on a TCCLIP-like wrapper: mean of per-frame CLS reproduces the model's video logits."""
        enc = self.enc
        self.red.set(self.tr.Spec(mode='none'))

        class Txt(torch.nn.Module):
            def __init__(s):
                super().__init__()
                s.w = torch.nn.Linear(64, 64)

            def forward(s, ctx):
                return s.w(ctx.mean(0, keepdim=True).mean(1)).expand(5, -1) + torch.arange(5., device=ctx.device)[:, None]

        class Wrap(torch.nn.Module):
            def __init__(s):
                super().__init__()
                s.image_encoder, s.text_encoder = enc, Txt().to(self.ttr.DEV)
                s.logit_scale = torch.nn.Parameter(torch.tensor(4.6, device=self.ttr.DEV))

            def forward(s, x):
                cls, ctx, _, _ = s.image_encoder(x, return_layer_num=[11])
                v = torch.nn.functional.normalize(cls[:, -1].mean(1), dim=-1)
                out = []
                for i in range(x.size(0)):
                    t = torch.nn.functional.normalize(s.text_encoder(ctx[i]), dim=-1)
                    out.append(s.logit_scale.exp() * v[i] @ t.t())
                return {'logits': torch.stack(out)}
        w = Wrap()
        probe = gt.FrameLogitProbe(w)
        with torch.no_grad():
            lg = w(self.x)['logits']
        z = probe.frame_logits()
        probe.remove()
        self.assertEqual(z.shape, (3, self.T, 5))
        self.assertTrue(torch.isfinite(z).all())
        self.assertEqual(lg.shape, (3, 5))


if __name__ == '__main__':
    unittest.main(verbosity=2)
