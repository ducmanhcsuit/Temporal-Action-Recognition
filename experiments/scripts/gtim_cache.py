"""E023 (GPU): training cache for the learned GTIM - descriptors seen by the scorer + per-frame logits of the full model.

Run from the patched tc-clip dir, like tcclip_eval.py:
    python gtim_cache.py --ckpt <zero_shot_k400_tc_clip.pth> --ann <train pool list> --root <ucf101_flat> \
        --layers 2 4 7 --out <dir>/ucf101_train_pool.npz [--limit 16]

One official TC-CLIP forward per video (same data path and settings as tcclip_eval.py / E005: tc-clip val dataset,
16 segment-centre frames, 1 view, 224 px, fp16 autocast with the model in fp32, wise_ft 0, deterministic GPU mode,
contiguous batch). Nothing is pruned here. Stored per video:
  desc_L{l}     [T, 1536] fp16  gtim.frame_descriptor of the INPUT of block l (= output of block l-1), i.e. exactly what
                               the scorer sees when frames are pruned before block l (no earlier block is changed)
  frame_logits  [T, C]    fp32  s * cos(final CLS_t, this video's text embeddings)  (gtim.FrameLogitProbe)
  video_logits  [C]       fp32  official logits (temporal mean of the final CLS)
  label                         from the list file; used ONLY by the diagnostic target 'sup' of gtim_train.py
The train pool must be disjoint from every evaluation set (the notebook builds it from UCF101 split-1 training groups
g08-g25 minus dev1000; test split 1 = groups g01-g07).
"""
import argparse
import json
import logging
import os
import sys
import time
from functools import partial

import numpy as np
import torch

sys.path.insert(0, os.getcwd())                                # tc-clip dir
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scripts dir
import tcclip_eval as te                                        # noqa: E402
import gtim as gt                                               # noqa: E402

N_TOK = 197


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--ckpt-sha256', default='')
    p.add_argument('--ann', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--label-file', default='labels/ucf_101_labels.csv')
    p.add_argument('--layers', type=int, nargs='+', default=[2, 4, 7], help='reduction blocks (2..12)')
    p.add_argument('--out', required=True, help='.npz file')
    p.add_argument('--num-frames', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--deterministic', type=int, default=1, choices=[0, 1])
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    assert all(2 <= l <= 12 for l in a.layers)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True

    from datasets.build import mmcv_collate
    from trainers.build_trainer import returnCLIP
    from utils.tools import load_checkpoint
    te.init_single_process_group()
    torch.manual_seed(1024); np.random.seed(1024)
    cfg = te.compose_cfg(a.num_frames, a.ckpt, os.path.dirname(os.path.abspath(a.out)), a.batch_size)
    logger = logging.getLogger('gtim_cache')
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    cap = te.Capture()
    logger.addHandler(cap)
    val_data, ds, class_names = te.build_dataset(cfg, a.ann, a.root, a.label_file, 'uniform', 0, logger)
    if a.limit:
        ds = torch.utils.data.Subset(ds, range(min(a.limit, len(ds))))
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                                         collate_fn=partial(mmcv_collate, samples_per_gpu=a.batch_size),
                                         drop_last=False, pin_memory=False)
    device = torch.device(a.device)
    model = returnCLIP(cfg, logger, class_names).to(device).eval()
    load_checkpoint(cfg, model, None, None, logger, model_only=True)
    key_msg = te.check_keys(cap.msgs)
    use_amp = device.type == 'cuda'
    T = a.num_frames

    grabbed = {}
    blocks = list(model.image_encoder.transformer.resblocks)

    def hook(l):
        def fn(mod, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            fr = x[:, :T * N_TOK].reshape(x.size(0), T, N_TOK, -1)
            grabbed[l] = gt.frame_descriptor(fr).half().cpu()
        return fn
    handles = [blocks[l - 2].register_forward_hook(hook(l)) for l in a.layers]   # output of block l-1 (0-based l-2)
    probe = gt.FrameLogitProbe(model)

    out = {f'desc_L{l}': [] for l in a.layers}
    out.update(frame_logits=[], video_logits=[], file_id=[], label=[])
    t0 = time.time()
    with torch.no_grad():
        for it, batch in enumerate(loader):
            imgs = batch['imgs']
            b = imgs.size(0)
            x = imgs.view(b, -1, T, *imgs.shape[-3:])[:, 0].contiguous().to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                lg = model(x)['logits'].float()
            out['frame_logits'].append(probe.frame_logits().cpu())
            out['video_logits'].append(lg.cpu())
            for l in a.layers:
                out[f'desc_L{l}'].append(grabbed.pop(l))
            out['file_id'].append(batch['file_id'].reshape(-1))
            out['label'].append(batch['label'].reshape(-1))
            if it % 50 == 0:
                print(f'[{it * a.batch_size}/{len(ds)}] {time.time() - t0:.0f}s', flush=True)
    wall = time.time() - t0
    for h in handles:
        h.remove()
    probe.remove()

    arr = {k: torch.cat(v).numpy() for k, v in out.items()}
    videos = [os.path.basename(val_data.video_infos[i]['filename']) for i in arr.pop('file_id')]
    assert len(videos) == len(set(videos))
    vl, fl, y = arr['video_logits'], arr['frame_logits'], arr['label'].astype(int)
    # self-check: the temporal mean of the per-frame CLS gives the official logits (same text embeddings)
    teacher_top1 = 100 * float((vl.argmax(1) == y).mean())
    meta = {'exp_id': 'E023', 'ann': a.ann, 'num_videos': len(videos), 'layers': a.layers, 'num_frames': T,
            'descriptor': 'gtim.frame_descriptor = [CLS, mean patch] of the input of block l (output of block l-1), fp16',
            'frame_logits': 'logit_scale.exp() * cos(final CLS_t, per-video text embeddings), fp32',
            'teacher_top1_on_pool': round(teacher_top1, 2),
            'mean_frame_top1_on_pool': round(100 * float((fl.argmax(2) == y[:, None]).mean()), 2),
            'sampling': 'uniform (segment centres), 1 view, 224 px', 'precision': 'fp16 autocast (model fp32)',
            'deterministic': bool(a.deterministic), 'ckpt_sha256': a.ckpt_sha256, 'checkpoint_keys': key_msg,
            'wall_time_s': round(wall, 1), 'device': torch.cuda.get_device_name(0) if use_amp else 'cpu',
            'torch': torch.__version__, 'command': 'python ' + ' '.join(sys.argv)}
    np.savez(a.out, videos=np.array(videos), class_names=np.array([n for _, n in val_data.classes]),
             meta=np.array(json.dumps(meta)), **arr)
    json.dump(meta, open(os.path.splitext(a.out)[0] + '_meta.json', 'w'), indent=1)
    print('RESULT', json.dumps({k: meta[k] for k in ('num_videos', 'teacher_top1_on_pool', 'mean_frame_top1_on_pool',
                                                    'wall_time_s')}))


if __name__ == '__main__':
    main()
