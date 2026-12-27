"""E033 cost: K tubelets chosen at the input; only the kept tubelets are embedded.

    python ssv2_input_cost.py gflops|latency --out x.json      (latency: run alone)

GFLOPs: fvcore, 1 MAC = 1 FLOP, eager attention. Latency: batch 8, fp16, random input on GPU, no decoding, 7 repeats
(configs interleaved, 2 s warm-up + 4 s timed each), median.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ssv2_input_select as ss  # noqa: E402
import ssv2_vmae_subsets as sv  # noqa: E402


class InputCut(torch.nn.Module):
    def __init__(self, vm, k, scorer=None):
        super().__init__()
        self.net, self.vm, self.k, self.scorer = vm.m, vm, k, scorer

    def tokens(self, x, idx):
        """x [B, 16, 3, H, W], idx [B, K] -> tokens of the kept tubelets only."""
        b, em = x.size(0), self.net.videomae.embeddings
        v = x.view(b, sv.T, 2, *x.shape[2:])[torch.arange(b, device=x.device)[:, None], idx]
        t = em.patch_embeddings.projection(v.flatten(1, 2).transpose(1, 2)).flatten(2).transpose(1, 2)
        pos = em.position_embeddings.to(t.device, t.dtype).view(sv.T, sv.P, -1)[idx]
        return t + pos.flatten(1, 2)

    def forward(self, x):
        b = x.size(0)
        if self.scorer is None:
            idx = torch.as_tensor(sv.unif_set(self.k), device=x.device)[None].expand(b, -1)
        else:                       # random input: x is treated as the 0-255 image the scorer expects
            small = torch.nn.functional.adaptive_avg_pool2d(x.flatten(0, 1), 56).view(b, 16, 3, 56, 56)
            idx = self.scorer(small).topk(self.k, 1).indices.sort(1).values
        return self.vm.head(self.vm.run(self.tokens(x, idx), 0, sv.N_BLOCKS))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['gflops', 'latency'])
    p.add_argument('--out', required=True)
    a = p.parse_args()
    vm, px = sv.VMAE(), ss.PixelScorer().to('cuda').eval()
    x = torch.randn(1, 16, 3, 224, 224, device='cuda')
    with torch.no_grad():
        i = torch.as_tensor(sv.unif_set(3), device='cuda')[None]
        d = float((InputCut(vm, 3).tokens(x, i) - sv.keep(vm.embed(x), sv.unif_set(3)[None])).abs().max())
        print('kept-only embedding vs slicing the full embedding: max abs diff', d)
        assert d < 1e-4
        if a.what == 'gflops':
            from fvcore.nn import FlopCountAnalysis
            vm.m.set_attn_implementation('eager')

            def g(m, v=x):
                f = FlopCountAnalysis(m.eval(), v)
                f.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
                return f.total() / 1e9
            inp = {k: round(g(InputCut(vm, k)), 3) for k in range(1, 9)}
            conv = 1568 * 768 * 3 * 2 * 16 * 16 / 1e9           # patch embedding of all 8 tubelets
            out = {'input': inp, 'scorer': {'px': round(g(px, x[..., :56, :56]), 4), 'emb': None, 'b4*': None},
                   'note': 'emb = patch embedding of the dropped tubelets (K-dependent, value for K = 2) + GTIM; b4* not a valid method (0)'}
            out['scorer'].update({'emb': round(conv * 6 / 8 + 0.002, 4), 'b4*': 0.0})
        else:
            x = x.expand(8, -1, -1, -1, -1).contiguous()
            cfg = {'full': InputCut(vm, 8)}
            for k in (2, 3, 4):
                cfg[f'unif_K{k}'], cfg[f'px_K{k}'] = InputCut(vm, k), InputCut(vm, k, px)

            def timed(m, sec):
                torch.cuda.synchronize()
                t, n = time.perf_counter(), 0
                while time.perf_counter() - t < sec:
                    with torch.autocast('cuda', dtype=torch.float16):
                        m(x)
                    torch.cuda.synchronize()
                    n += 1
                return 1000 * (time.perf_counter() - t) / n
            ms = {c: [] for c in cfg}
            for _ in range(7):
                for c, m in cfg.items():
                    timed(m, 2)
                    ms[c].append(round(timed(m, 4), 2))
            out = {c: {'latency_ms_b8': float(np.median(v)), 'repeats': v} for c, v in ms.items()}
            out['device'], out['protocol'] = torch.cuda.get_device_name(0), __doc__.split('Latency: ')[1].strip()
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
