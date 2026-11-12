"""E003: GFLOPs, params, throughput and peak memory of TC-CLIP and CLIP frame-mean (naver-ai/tc-clip @ 8728fe4).

Run from the patched tc-clip dir (patch_tcclip_kaggle.py applied):
    python tcclip_cost.py --out cost_tc_clip.json --trainer tc_clip --frames 4 6 8 12 16 --throughput-frames 16
    python tcclip_cost.py --out cost_tc_clip.json --trainer tc_clip --frames 4 6 8 12 16      # FLOPs only (E005 axis)

For every (trainer, T) two parts are measured on one view (1 x T x 3 x 224 x 224):
  vision: image_encoder only (TC-CLIP: TC blocks + context-token ToMe; CLIP: plain ViT, frame-wise).
  full:   whole model -> logits for the 101 UCF101 class names. TC-CLIP runs its text encoder once PER VIDEO
          (prompts conditioned on that video's context tokens, trainers/tc_clip.py:47-55); CLIP/ViFi-CLIP run it
          once per forward, so their per-view text cost depends on the batch size (reported, not hidden).
FLOPs (reproducibility.md §3): fvcore FlopCountAnalysis (1 MAC = 1 FLOP) is the main number; torch FlopCounterMode
(2 FLOPs per MAC) is divided by 2 and reported as an independent cross-check. Weights are CLIP ViT-B/16 (no TC-CLIP
checkpoint): FLOPs, throughput and memory do not depend on the weight values (shapes only, ToMe r is fixed).
Throughput (reproducibility.md §4): random input already on the GPU (no decoding), fp16 autocast, batch of B views,
W warm-up + I timed iterations with cuda synchronize, R repeats; reports view/s mean and std over repeats.
"""
import argparse
import json
import logging
import os
import sys
import time

import torch
from torch import nn

sys.path.insert(0, os.getcwd())  # run from the tc-clip dir


class Part(nn.Module):
    """Expose one part of a tc-clip model as module(x) -> tensor (needed by fvcore's jit tracer)."""

    def __init__(self, model, part, is_tc):
        super().__init__()
        self.m, self.part, self.is_tc = model, part, is_tc

    def forward(self, x):
        if self.part == 'full':
            return self.m(x)['logits']
        x = x.type(self.m.dtype)
        if self.is_tc:
            return self.m.image_encoder(x, return_layer_num=self.m.return_layer_num)[0]
        return self.m.image_encoder(x)[0]


def build(trainer, num_frames, class_names, logger):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from trainers.build_trainer import returnCLIP
    overrides = [f'trainer={trainer}', f'num_frames={num_frames}', 'opt_level=O0', 'output=/tmp/unused', 'wise_ft=0.0']
    if trainer == 'vanilla_clip':
        # configs/trainer/vanilla_clip.yaml has no ctx_init, but trainers/vifi_clip.py:82 reads it unconditionally
        # (OmegaConf 2.3 raises on missing keys); with zs_eval=true the value is unused (prompt = class name only).
        overrides.append('+ctx_init=null')
    with initialize_config_dir(config_dir=os.path.abspath('configs'), version_base=None):
        cfg = compose(config_name='zero_shot', overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    return returnCLIP(cfg, logger, class_names)


def sdpa_flop_jit(inputs, outputs):
    """fvcore handle for aten::scaled_dot_product_attention (MACs of QK^T + AV).

    fvcore 0.1.5 has no handle for it, and recent PyTorch routes nn.MultiheadAttention (CLIP ViT blocks, CLIP text
    encoder) through SDPA, so without this the CLIP attention matmuls would silently count as 0 while TC-CLIP's
    explicit matmuls are counted -> biased comparison.
    """
    from fvcore.nn.jit_handles import get_shape
    q, k, v = (get_shape(inputs[i]) for i in range(3))
    n = 1
    for s in q[:-2]:
        n *= s
    L, d, S, dv = q[-2], q[-1], k[-2], v[-1]
    return n * L * S * d + n * L * S * dv


def count_fvcore(module, x):
    from fvcore.nn import FlopCountAnalysis
    fa = FlopCountAnalysis(module, (x,))
    fa.set_op_handle('aten::scaled_dot_product_attention', sdpa_flop_jit)
    fa.unsupported_ops_warnings(False)
    fa.uncalled_modules_warnings(False)
    total = fa.total()
    return total / 1e9, {k: int(v) for k, v in fa.unsupported_ops().items()}, \
        {k: round(v / 1e9, 3) for k, v in sorted(fa.by_operator().items(), key=lambda kv: -kv[1])}


def count_flopcounter(module, x):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        module(x)
    return fc.get_total_flops() / 2 / 1e9  # FlopCounterMode counts 2 FLOPs per MAC


def throughput(module, T, batch, warmup, iters, repeats, device):
    x = torch.randn(batch, T, 3, 224, 224, device=device)
    runs, mems = [], []
    use_amp = device.type == 'cuda'
    for _ in range(repeats):
        if use_amp:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            for _ in range(warmup):
                module(x)
            if use_amp:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                module(x)
            if use_amp:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        runs.append(batch * iters / dt)
        mems.append(torch.cuda.max_memory_allocated() / 1e9 if use_amp else float('nan'))
    t = torch.tensor(runs)
    return {'throughput_view_per_s': round(t.mean().item(), 2),
            'throughput_std': round(t.std().item() if len(runs) > 1 else 0.0, 2),
            'throughput_runs': [round(r, 2) for r in runs],
            'peak_mem_gb': round(max(mems), 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True, help='json file (rows are appended to an existing file)')
    p.add_argument('--trainer', default='tc_clip', choices=['tc_clip', 'vanilla_clip', 'vifi_clip'])
    p.add_argument('--frames', type=int, nargs='+', default=[16])
    p.add_argument('--parts', nargs='+', default=['vision', 'full'], choices=['vision', 'full'])
    p.add_argument('--throughput-frames', type=int, nargs='*', default=[], help='T values that also get throughput')
    p.add_argument('--label-file', default='labels/ucf_101_labels.csv')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--iters', type=int, default=100)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()

    import pandas as pd
    logging.basicConfig(level=logging.WARNING, stream=sys.stdout)
    logger = logging.getLogger('E003')
    device = torch.device(a.device)
    class_names = pd.read_csv(a.label_file)['name'].tolist()
    rows = json.load(open(a.out)) if os.path.exists(a.out) else []

    for T in a.frames:
        model = build(a.trainer, T, class_names, logger).to(device).eval()
        is_tc = a.trainer == 'tc_clip'
        params_full = sum(p.numel() for p in model.parameters()) / 1e6
        params_vision = sum(p.numel() for p in model.image_encoder.parameters()) / 1e6
        for part in a.parts:
            mod = Part(model, part, is_tc).eval()
            x1 = torch.randn(1, T, 3, 224, 224, device=device)
            row = {'trainer': a.trainer, 'num_frames': T, 'part': part, 'num_classes': len(class_names),
                   'params_m': round(params_full if part == 'full' else params_vision, 2)}
            with torch.no_grad():
                try:
                    g, unsupported, by_op = count_fvcore(mod, x1)
                    row.update(gflops_fvcore=round(g, 2), fvcore_unsupported_ops=unsupported, fvcore_by_operator=by_op)
                except Exception as e:  # keep going: FlopCounterMode still gives a number
                    row.update(gflops_fvcore=None, fvcore_error=repr(e)[:500])
                row['gmac_flopcounter'] = round(count_flopcounter(mod, x1), 2)
            if T in a.throughput_frames:
                row.update(throughput(mod, T, a.batch, a.warmup, a.iters, a.repeats, device))
                row.update(batch=a.batch, warmup=a.warmup, iters=a.iters, repeats=a.repeats,
                           precision='fp16 autocast' if device.type == 'cuda' else 'fp32',
                           input='random tensor on device, no decoding')
            row.update(device=torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu', torch=torch.__version__)
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != 'fvcore_by_operator'}))
            json.dump(rows, open(a.out, 'w'), indent=1)  # save after every row (long runs can be interrupted)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
