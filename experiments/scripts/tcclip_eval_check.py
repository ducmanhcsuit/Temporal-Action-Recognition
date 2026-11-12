"""Check that tcclip_eval.py feeds TC-CLIP exactly the clips of the official 1-view eval (CPU only, no model, no GPU).

Run from the patched tc-clip dir, with tcclip_eval.py next to this file:
    python tcclip_eval_check.py --ann datasets_splits/ucf_splits/val1.txt --root <ucf101_flat> --n 48 --out check.json

Why inputs and not logits: TC-CLIP's GPU forward is not bit-reproducible by default (scatter_reduce in
tome/merge.py:78 uses atomics; the iterative bipartite matching turns ~1e-6 differences into different context
tokens), so two official runs already disagree on some predictions. Comparing input tensors is exact.
  1. uniform, T=16: tcclip_eval.build_dataset == official build_val_dataloader (num_clip=1), bitwise, same videos.
  2. random: same seed -> bitwise identical on a second pass; seed 0 vs seed 1 and random vs uniform -> different.
  3. T=4 uniform: clip shape [4, 3, 224, 224] (model input after view).
"""
import argparse
import json
import logging
import os
import sys

import torch

sys.path.insert(0, os.getcwd())                                   # tc-clip modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))    # tcclip_eval.py
import tcclip_eval as te  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ann', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--label-file', default='labels/ucf_101_labels.csv')
    p.add_argument('--n', type=int, default=48)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    logger = logging.getLogger('check')
    te.init_single_process_group()
    torch.manual_seed(1024)
    res = {}

    # 1. official loader vs tcclip_eval dataset (uniform, 16 frames)
    from datasets.build import build_val_dataloader
    from omegaconf import OmegaConf
    cfg = te.compose_cfg(16, 'unused', '/tmp/unused', 8)
    data_cfg = OmegaConf.create({'dataset_name': 'ucf101_check', 'ann_file': a.ann, 'root': a.root, 'label_file': a.label_file})
    _, official_loader, _ = build_val_dataloader(logger, cfg, target_data_config=data_cfg)
    official = {}
    for batch in official_loader:
        for fid, img in zip(batch['file_id'].reshape(-1).tolist(), batch['imgs']):
            official[fid] = img
        if len(official) >= a.n:
            break
    _, ds_u, _ = te.build_dataset(cfg, a.ann, a.root, a.label_file, 'uniform', 0, logger)
    diffs = [float((ds_u[i]['imgs'] - official[i]).abs().max()) for i in sorted(official)]
    res['uniform_vs_official'] = {'n_videos': len(diffs), 'max_abs_diff': max(diffs),
                                  'shape': list(official[next(iter(official))].shape)}

    # 2. random sampling: reproducible, seed-dependent, different from uniform
    ids = sorted(official)[:a.n]
    _, ds_r0, _ = te.build_dataset(cfg, a.ann, a.root, a.label_file, 'random', 0, logger)
    _, ds_r1, _ = te.build_dataset(cfg, a.ann, a.root, a.label_file, 'random', 1, logger)
    r0 = {i: ds_r0[i]['imgs'] for i in ids}
    res['random_same_seed_max_abs_diff'] = max(float((ds_r0[i]['imgs'] - r0[i]).abs().max()) for i in ids)
    res['random_seed0_vs_seed1_frac_videos_different'] = sum(not torch.equal(r0[i], ds_r1[i]['imgs']) for i in ids) / len(ids)
    res['random_vs_uniform_frac_videos_different'] = sum(not torch.equal(r0[i], ds_u[i]['imgs']) for i in ids) / len(ids)

    # 3. fewer frames
    cfg4 = te.compose_cfg(4, 'unused', '/tmp/unused', 8)
    _, ds4, _ = te.build_dataset(cfg4, a.ann, a.root, a.label_file, 'uniform', 0, logger)
    res['uniform_T4_shape'] = list(ds4[ids[0]]['imgs'].shape)

    ok = (res['uniform_vs_official']['max_abs_diff'] == 0 and res['uniform_vs_official']['shape'][0] == 16
          and res['random_same_seed_max_abs_diff'] == 0 and res['random_seed0_vs_seed1_frac_videos_different'] > 0.5
          and res['random_vs_uniform_frac_videos_different'] > 0.5 and res['uniform_T4_shape'][0] == 4)
    res['pass'] = bool(ok)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1))
    assert ok, 'tcclip_eval.py input check FAILED'


if __name__ == '__main__':
    main()
