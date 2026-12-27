"""E009 (+ GFLOPs axis of E006-E008/E010): fvcore GFLOPs and measured throughput of temporal-reduction configs.

Run from the patched tc-clip dir:
    python tcclip_reduce_cost.py --configs E006_grid.json --out cost_E006.json                  # GFLOPs only, all configs
    python tcclip_reduce_cost.py --configs E009_configs.json --out cost_E009.json --throughput   # + throughput

Same measurement code as E003 (tcclip_cost.py: Part, fvcore with the SDPA handle, FlopCounterMode/2 cross-check,
throughput = random input on GPU, no decoding, fp16 autocast, batch B views, W warm-up + I iterations, R repeats),
with temporal_reduce.Reducer installed. FLOPs: fvcore, 1 MAC = 1 FLOP, one view 1 x T x 3 x 224 x 224, 101 classes.
`vision` = image encoder only; `full` = + text encoder (TC-CLIP runs it once per video, 121.9 GFLOPs in E003).
Score computations (cosines, topk, merging loops) are tiny and partly invisible to fvcore (python loops, .tolist());
the reported GFLOPs therefore cover the transformer work, which is what the schedule changes.
Rows are appended to --out after every config (resumable).
E025: --batch takes several values (e.g. 8 1): with --throughput one row per (config, part, batch); batch 1 gives the
per-video latency (1000 / throughput ms). GFLOPs do not depend on the batch (one view) and are counted once per row.
Learned GTIM scorers (score 'gtim') load their checkpoint; the scorer's Linear/conv work is inside the fvcore count.
"""
import argparse
import json
import logging
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tcclip_cost as tc        # noqa: E402
import temporal_reduce as tr    # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--configs', required=True)
    p.add_argument('--only', nargs='*', default=None)
    p.add_argument('--out', required=True)
    p.add_argument('--num-frames', type=int, default=16)
    p.add_argument('--parts', nargs='+', default=['vision', 'full'], choices=['vision', 'full'])
    p.add_argument('--throughput', action='store_true')
    p.add_argument('--label-file', default='labels/ucf_101_labels.csv')
    p.add_argument('--batch', type=int, nargs='+', default=[8])
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--iters', type=int, default=100)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    import pandas as pd
    logging.basicConfig(level=logging.WARNING, stream=sys.stdout)
    logger = logging.getLogger('E009')
    device = torch.device(a.device)
    class_names = pd.read_csv(a.label_file)['name'].tolist()
    specs = [tr.Spec.from_dict(d) for d in json.load(open(a.configs))]
    if a.only:
        specs = [s for s in specs if s.name in set(a.only)]
    rows = json.load(open(a.out)) if os.path.exists(a.out) else []
    done = {(r['config'], r['part'], r.get('throughput_view_per_s') is not None, r.get('batch')) for r in rows}
    model = tc.build('tc_clip', a.num_frames, class_names, logger).to(device).eval()
    red = tr.Reducer(model)
    for s in specs:
        red.set(s)
        for part in a.parts:
            for bs in (a.batch if a.throughput else [None]):
                if (s.name, part, a.throughput, bs) in done:
                    continue
                mod = tc.Part(model, part, True).eval()
                x1 = torch.randn(1, a.num_frames, 3, 224, 224, device=device)
                row = {'config': s.name, 'spec': s.to_dict(), 'part': part, 'num_frames': a.num_frames,
                       'num_classes': len(class_names), 'frames_per_block': s.schedule(a.num_frames),
                       'vision_budget_analytic': round(tr.vision_budget(s, a.num_frames), 4)}
                with torch.no_grad():
                    try:
                        g, unsupported, _ = tc.count_fvcore(mod, x1)
                        row.update(gflops_fvcore=round(g, 2), fvcore_unsupported_ops=unsupported)
                    except Exception as e:
                        row.update(gflops_fvcore=None, fvcore_error=repr(e)[:500])
                    row['gmac_flopcounter'] = round(tc.count_flopcounter(mod, x1), 2)
                if a.throughput:
                    row.update(tc.throughput(mod, a.num_frames, bs, a.warmup, a.iters, a.repeats, device))
                    row.update(batch=bs, warmup=a.warmup, iters=a.iters, repeats=a.repeats,
                               latency_ms_per_view=round(1000.0 / row['throughput_view_per_s'], 2),
                               precision='fp16 autocast' if device.type == 'cuda' else 'fp32',
                               input='random tensor on device, no decoding', deterministic_mode=False)
                row.update(device=torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu', torch=torch.__version__)
                rows.append(row)
                print(json.dumps({k: v for k, v in row.items() if k not in ('spec', 'fvcore_unsupported_ops')}))
                json.dump(rows, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
