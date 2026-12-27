"""Self-tests for temporal_reduce.py against the official TC-CLIP image encoder (random weights, no checkpoint).

    TCCLIP_DIR=/path/to/tc-clip python experiments/scripts/test_temporal_reduce.py      # GPU if available, else CPU

Needs the tc-clip code (@ 8728fe4) importable: torch, einops (timm only for trunc_normal_).
Checks:
  1. mode none, and prune / merge / prune_ctx with rho=1, give logits-level features IDENTICAL (bitwise) to the
     official TCVisionTransformer.forward (deterministic mode, fp32);
  2. prune / merge / prune_ctx with rho<1 run, follow the analytic schedule, keep 96 context tokens, and are
     deterministic across two calls; rand depends only on (seed, video id), not on batch position;
  3. absorb and merge sizes produce the size-weighted temporal mean;
  4. remove() restores the official forward.
"""
import os
import sys
import unittest

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TC = os.environ.get('TCCLIP_DIR')
assert TC and os.path.isdir(TC), 'set TCCLIP_DIR to a tc-clip checkout'
sys.path.insert(0, TC)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True

from clip.vision_transformer_tc import TCVisionTransformer  # noqa: E402
import temporal_reduce as tr  # noqa: E402

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
T = 8


class FakeModel(torch.nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.image_encoder = enc


def make_encoder(seed=0, layers=12, width=192, heads=4):
    torch.manual_seed(seed)
    dd = {'temporal_length': T, 'context_token_k': 96, 'seed_token_a': 0.3, 'local_global_bias': True,
          'tome_r': 100, 'tome_d': 0, 'positional_embedding_type': 'space', 'vision_block': 'TCAttentionBlock',
          'text_block': 'ResidualAttentionBlock'}
    enc = TCVisionTransformer(224, 16, T, width, layers, heads, 64, dd).to(DEV).eval()
    for b in enc.transformer.resblocks:        # official init leaves the bias table tiny; make it matter
        if b.attn.local_global_bias_table is not None:
            torch.nn.init.normal_(b.attn.local_global_bias_table, std=0.5)
    return enc


def video_feature(cls_tokens):
    v = cls_tokens[:, -1].mean(1)              # exactly what TCCLIP.forward does
    return v / v.norm(dim=-1, keepdim=True)


class TestReduce(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enc = make_encoder()
        torch.manual_seed(1)
        cls.x = torch.randn(3, T, 3, 224, 224, device=DEV)
        with torch.no_grad():
            cls.ref_cls, cls.ref_ctx, _, _ = cls.enc(cls.x, return_layer_num=[11])
        cls.red = tr.Reducer(FakeModel(cls.enc))

    @classmethod
    def tearDownClass(cls):
        cls.red.remove()

    def run_spec(self, spec, x=None, ids=None):
        self.red.set(spec)
        self.red.video_ids = ids
        with torch.no_grad():
            return self.enc(self.x if x is None else x, return_layer_num=[11])

    def test_identity_bitwise(self):
        specs = [tr.Spec(mode='none'),
                 tr.Spec(mode='prune', layers=(4,), rho=1.0, score='red'),
                 tr.Spec(mode='merge', layers=(4, 8), rho=1.0, sim='pos'),
                 tr.Spec(mode='prune_ctx', layers=(4,), rho=1.0, score='attn')]
        for s in specs:
            c, k, _, _ = self.run_spec(s)
            self.assertTrue(torch.equal(c, self.ref_cls), s)
            self.assertTrue(torch.equal(k, self.ref_ctx), s)

    def test_reduced_modes(self):
        for s in [tr.Spec(mode='prune', layers=(4,), rho=0.25, score=sc) for sc in ('rand', 'unif', 'red', 'dev', 'attn')] + \
                 [tr.Spec(mode='prune', layers=(3, 7), rho=0.5, score='red', absorb=True),
                  tr.Spec(mode='merge', layers=(4,), rho=0.25, sim='cls'),
                  tr.Spec(mode='merge', layers=(3, 7), rho=0.5, sim='pos'),
                  tr.Spec(mode='prune_ctx', layers=(4,), rho=0.5, score='attn'),
                  tr.Spec(mode='prune_ctx', layers=(3, 7), rho=0.5, score='dev')]:
            c1, k1, _, _ = self.run_spec(s, ids=[10, 11, 12])
            c2, k2, _, _ = self.run_spec(s, ids=[10, 11, 12])
            self.assertTrue(torch.equal(c1, c2) and torch.equal(k1, k2), f'not deterministic: {s}')
            self.assertEqual(self.red.last_schedule, s.schedule(T), s)
            self.assertEqual(c1.shape[2], s.schedule(T)[-1], s)
            self.assertEqual(k1.shape[2], 96, s)
            self.assertFalse(torch.equal(video_feature(c1), video_feature(self.ref_cls)), s)

    def test_rand_depends_on_video_id_only(self):
        s = tr.Spec(mode='prune', layers=(4,), rho=0.25, score='rand', seed=3)
        c, _, _, _ = self.run_spec(s, ids=[10, 11, 12])
        perm = torch.tensor([2, 0, 1])
        cp, _, _, _ = self.run_spec(s, x=self.x[perm], ids=[12, 10, 11])
        torch.testing.assert_close(video_feature(cp), video_feature(c)[perm], rtol=1e-4, atol=1e-5)

    def test_absorb_weights(self):
        sizes = torch.ones(1, 8)
        keep = torch.tensor([[1, 6]])
        new = tr.Reducer._absorb(sizes, keep)
        self.assertEqual(new.tolist(), [[4.0, 4.0]])          # 0,1,2,3 -> frame 1 ; 4,5,6,7 -> frame 6 (tie 3.5 -> earlier)

    def test_schedule_budget(self):
        s = tr.Spec(mode='prune', layers=(2,), rho=0.25)
        self.assertEqual(s.schedule(16), [16] + [4] * 11)
        self.assertAlmostEqual(tr.vision_budget(s), 60 / 192)

    def test_remove_restores(self):
        red = tr.Reducer(FakeModel(self.enc))
        red.remove()
        self.red.remove()
        with torch.no_grad():
            c, k, _, _ = self.enc(self.x, return_layer_num=[11])
        self.assertTrue(torch.equal(c, self.ref_cls))
        type(self).red = tr.Reducer(FakeModel(self.enc))


if __name__ == '__main__':
    print('device', DEV)
    unittest.main(verbosity=2)
