"""E031 cost: GFLOPs (fvcore, 1 MAC = 1 FLOP) and latency of VideoMAE-B with K of 8 tubelets kept.

    python ssv2_vmae_cost.py gflops  --out gflops.json
    python ssv2_vmae_cost.py latency --out latency.json     # run alone: nothing else on the GPU / CPU

internal = cut before block --layer; input = cut before block 1. Latency: batch 1 and 8, fp16 autocast, random input
already on the GPU (no decoding), 5 repeats with configs interleaved; each repeat = 3 s warm-up + 4 s timed, median.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gtim as gt  # noqa: E402
import ssv2_vmae_subsets as sv  # noqa: E402


class Cut(torch.nn.Module):
    def __init__(self, vm, k, at, gtim=None):
        super().__init__()
        self.net, self.vm, self.k, self.at, self.gtim = vm.m, vm, k, at, gtim

    def forward(self, x):
        h = self.vm.run(self.vm.embed(x), 0, self.at)
        if self.gtim is not None:
            fr = h.float().view(h.size(0), sv.T, sv.P, -1)
            pad = torch.cat([fr[:, :1], fr], 1)
            s = self.gtim(torch.cat([fr.mean(2), (pad[:, 1:] - pad[:, :-1]).abs().mean(2)], -1))
            idx = s.topk(self.k, 1).indices.sort(1).values
            h = h.view(h.size(0), sv.T, sv.P, -1)[torch.arange(h.size(0), device=h.device)[:, None], idx].flatten(1, 2)
        elif self.k < sv.T:
            h = sv.keep(h, sv.unif_set(self.k)[None])
        return self.vm.head(self.vm.run(h, self.at, sv.N_BLOCKS))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['gflops', 'latency'])
    p.add_argument('--out', required=True)
    p.add_argument('--layer', type=int, default=4)
    a = p.parse_args()
    vm, L = sv.VMAE(), a.layer - 1
    x = torch.randn(1, 2 * sv.T, 3, 224, 224, device='cuda')
    scorer = gt.GTIM().to('cuda').eval()
    with torch.no_grad():
        if a.what == 'gflops':
            from fvcore.nn import FlopCountAnalysis
            from torch.nn.attention import SDPBackend, sdpa_kernel
            vm.m.set_attn_implementation('eager')       # fvcore does not count scaled_dot_product_attention

            def g(m):
                f = FlopCountAnalysis(m.eval(), x)
                f.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
                return round(f.total() / 1e9, 3)
            with sdpa_kernel(SDPBackend.MATH):
                out = {'internal': {k: g(Cut(vm, k, L)) for k in (2, 4, 8)},
                       'input': {k: g(Cut(vm, k, 0)) for k in range(1, 9)},
                       'internal_gtim': {k: g(Cut(vm, k, L, scorer)) for k in (2, 4)}}
            out['note'] = 'fvcore, 1 MAC = 1 FLOP, eager attention, 16 frames 224 px, 174-class head'
        else:
            cfg = {'full': Cut(vm, 8, L), **{f'input_unif_K{k}': Cut(vm, k, 0) for k in (4, 2)},
                   **{f'unif_K{k}': Cut(vm, k, L) for k in (4, 2)}, **{f'gtim_K{k}': Cut(vm, k, L, scorer) for k in (4, 2)}}

            def timed(m, xb, sec):
                torch.cuda.synchronize()
                t, n = time.perf_counter(), 0
                while time.perf_counter() - t < sec:
                    with torch.autocast('cuda', dtype=torch.float16):
                        m(xb)
                    torch.cuda.synchronize()
                    n += 1
                return 1000 * (time.perf_counter() - t) / n
            out = {}
            for bs in (1, 8):
                xb = x.expand(bs, -1, -1, -1, -1).contiguous()
                ms = {c: [] for c in cfg}
                for _ in range(5):
                    for c, m in cfg.items():
                        timed(m, xb, 3)
                        ms[c].append(timed(m, xb, 4))
                for c, v in ms.items():
                    out.setdefault(c, {})[f'latency_ms_b{bs}'] = round(float(np.median(v)), 2)
                    out[c][f'repeats_b{bs}'] = [round(q, 2) for q in v]
            out['protocol'] = __doc__.split('Latency: ')[1].strip()
            out['device'] = torch.cuda.get_device_name(0)
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
