"""E008 (ViFi-CLIP part): the same frame-pruning schedules as TC-CLIP, applied to ViFi-CLIP (frame-wise CLIP encoder).

Run with the OFFICIAL ViFi-CLIP code (muzairkhattak/ViFi-CLIP @ c3a33eb, patch_vificlip_kaggle.py applied):
    python vificlip_reduce_eval.py --vifi-dir /kaggle/tmp/ViFi-CLIP --ckpt <vifi_clip_10_epochs_k400_full_finetuned.pth> \
        --dataset ucf101 --ann <split or dev list> --root <flat video folder> --configs E008_vifi.json --out <dir>

Why this is exact without changing the encoder: ViFi-CLIP's image encoder processes every frame independently and only
averages the final per-frame features (trainers/vificlip.py @ c3a33eb, lines 173-195). Pruning frame t before block l
therefore gives exactly the features of the kept frames; the only thing the schedule changes is WHICH frames are kept,
and the scores use the CLS token of the kept frames at the block-(l-1) output, read by forward hooks.
So one full forward per video serves every prune config. Supported: mode none / prune (scores rand, unif, red, dev,
absorb); not attn (ViFi-CLIP computes no seed attention), not merge / prune_ctx (they change the frames' content).
rand / unif use the same rules and seeds as temporal_reduce.py -> same kept frames as TC-CLIP for the same video index.
Input: T segment-centre frames (repo SampleFrames test_mode=True, default T=16 to match TC-CLIP), repo val_pipeline,
fp16 autocast. GFLOPs (vision) estimated as E_EMB*T + (17.583 - E_EMB)/12 * sum_l T_l with E_EMB = 0.1156 (conv1 MACs
per frame) and 17.583 GFLOPs/frame from E003 [Dien giai: frame-wise encoder, cost linear in frames per block].
"""
import argparse
import csv
import json
import logging
import math
import os
import pickle
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument('--vifi-dir', required=True)
ap.add_argument('--ckpt', required=True)
ap.add_argument('--ckpt-sha256', default='')
ap.add_argument('--dataset', required=True, choices=('ucf101', 'hmdb51'))
ap.add_argument('--ann', required=True)
ap.add_argument('--root', required=True)
ap.add_argument('--configs', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--num-frames', type=int, default=16)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--hmdb-fix', action='store_true')
ap.add_argument('--exp-id', default='E008')
ap.add_argument('--no-deterministic', action='store_true')
args = ap.parse_args()
if not args.no_deterministic:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, args.vifi_dir)
sys.path.insert(1, SCRIPTS)
os.chdir(args.vifi_dir)
from datasets.build import VideoDataset, img_norm_cfg  # noqa: E402
from trainers import vificlip  # noqa: E402
from utils.config import get_config  # noqa: E402
import temporal_reduce as tr  # noqa: E402  (Spec + schedule only; no TC-CLIP import needed)

CFG = {'ucf101': 'configs/zero_shot/eval/ucf/16_32_vifi_clip_zs_ucf101_split1.yaml',
       'hmdb51': 'configs/zero_shot/eval/hmdb/16_32_vifi_clip_zs_hmdb51_split1.yaml'}
ALLOWED_MISSING = {'prompt_learner.token_prefix', 'prompt_learner.token_suffix', 'prompt_learner.complete_text_embeddings'}
HMDB_LABEL_SWAP = {20: 21, 21: 20, 44: 45, 45: 44}
VIFI_GFLOPS_PER_FRAME, E_EMB = 17.583, 0.1156
log = logging.getLogger('vifi_reduce')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')


class Finish:
    def __call__(self, r):
        return {'imgs': torch.from_numpy(np.ascontiguousarray(r['imgs'])), 'label': int(r['label']),
                'video': os.path.basename(r['filename'])}


class Indexed(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        d = self.ds[i]
        d['idx'] = i
        return d


def collate(batch):
    return {'imgs': torch.stack([b['imgs'] for b in batch]), 'label': torch.tensor([b['label'] for b in batch]),
            'video': [b['video'] for b in batch], 'idx': [b['idx'] for b in batch]}


def select(spec, cls_layers, kept, sizes, vid_id, block_i):
    """Same rules as temporal_reduce.Reducer._select for one video. cls_layers[j] = CLS after block j+1, [T, D]."""
    t_cur = len(kept)
    t_new = max(1, math.ceil(spec.rho * t_cur))
    if spec.score == 'unif':
        loc = [int((j + 0.5) * t_cur / t_new) for j in range(t_new)]
    else:
        if spec.score == 'rand':
            s = np.random.default_rng((spec.seed * 1_000_003 + int(vid_id) * 7919 + block_i) % (2 ** 32)).random(t_cur)
            s = torch.from_numpy(s)
        else:
            c = cls_layers[block_i - 1][kept].float()                     # input of block block_i (0-based) = output of block_i-1
            if spec.score == 'red':
                cn = F.normalize(c, dim=-1)
                adj = (cn[:-1] * cn[1:]).sum(-1)
                left = torch.cat([adj.new_full((1,), -2), adj])
                right = torch.cat([adj, adj.new_full((1,), -2)])
                s = 1 - torch.maximum(left, right)
            elif spec.score == 'dev':
                mean = (c * sizes[:, None]).sum(0) / sizes.sum()
                s = 1 - (F.normalize(c, dim=-1) * F.normalize(mean, dim=0)).sum(-1)
            else:
                raise ValueError(f'score {spec.score} not available for ViFi-CLIP')
        loc = sorted(torch.topk(s, t_new, largest=True, sorted=False).indices.tolist())
    new_sizes = sizes[loc].clone()
    if spec.absorb:
        for t in range(t_cur):
            if t not in loc:
                j = int(np.argmin([abs(k - t) for k in loc]))
                new_sizes[j] += sizes[t]
    return [kept[k] for k in loc], new_sizes


def main():
    if not args.no_deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    specs = [tr.Spec.from_dict(d) for d in json.load(open(args.configs))]
    for s in specs:
        assert s.mode in ('none', 'prune'), f'{s.name}: ViFi-CLIP supports none / prune only'
    os.makedirs(args.out, exist_ok=True)
    ns = argparse.Namespace(config=CFG[args.dataset], opts=['DATA.ROOT', args.root, 'TRAIN.OPT_LEVEL', 'O0',
                                                            'DATA.NUM_FRAMES', str(args.num_frames)],
                            batch_size=None, pretrained=None, resume=args.ckpt, accumulation_steps=None,
                            output=args.out, only_test=True, local_rank=0)
    config = get_config(ns)
    class_names = [n for _, n in pd.read_csv(config.DATA.LABEL_LIST).values.tolist()]
    model = vificlip.returnCLIP(config, logger=log, class_names=class_names).cuda().eval()
    sd = torch.load(args.ckpt, map_location='cpu', weights_only=False)['model']
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    for k in ALLOWED_MISSING:
        sd.pop(k, None)
    msg = model.load_state_dict(sd, strict=False)
    assert set(msg.missing_keys) <= ALLOWED_MISSING and not msg.unexpected_keys, msg
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        text = model.text_encoder(model.prompt_learner(), model.tokenized_prompts).float()
    text = text / text.norm(dim=-1, keepdim=True)
    scale = float(model.logit_scale.exp())

    blocks = list(model.image_encoder.transformer.resblocks)
    cls_store = [None] * len(blocks)
    for j, blk in enumerate(blocks):
        blk.register_forward_hook(lambda m, i, o, j=j: cls_store.__setitem__(
            j, (o[0] if isinstance(o, tuple) else o)[0].detach()))                       # LND [197, BT, D] -> CLS [BT, D]

    pipeline = [dict(type='DecordInit'),
                dict(type='SampleFrames', clip_len=1, frame_interval=1, num_clips=args.num_frames, test_mode=True),
                dict(type='DecordDecode'), dict(type='Resize', scale=(-1, int(256 / 224 * config.DATA.INPUT_SIZE))),
                dict(type='CenterCrop', crop_size=config.DATA.INPUT_SIZE), dict(type='Normalize', **img_norm_cfg),
                dict(type='FormatShape', input_format='NCHW'), Finish()]
    ds = VideoDataset(ann_file=args.ann, data_prefix=args.root, labels_file=config.DATA.LABEL_LIST, pipeline=pipeline,
                      test_mode=True)
    data = Indexed(ds)
    if args.limit:
        data = torch.utils.data.Subset(data, range(min(args.limit, len(data))))
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                                         collate_fn=collate)
    T = args.num_frames
    out_logits = {s.name: [] for s in specs}
    videos, labels, identity = [], [], None
    t0 = time.time()
    with torch.no_grad():
        for it, b in enumerate(loader):
            x = b['imgs'].cuda(non_blocking=True)
            B = x.size(0)
            with torch.autocast('cuda', dtype=torch.float16):
                feats = model.image_encoder(x.reshape(-1, *x.shape[2:]).type(model.dtype))   # [B*T, 512]
                if it == 0:
                    official = model(x).float().cpu()                                        # repo forward, all frames
            feats = feats.view(B, T, -1).float()
            cls = [c.view(B, T, -1) for c in cls_store]
            for s in specs:
                rows = []
                for v in range(B):
                    kept, sizes = list(range(T)), torch.ones(T, device=x.device)
                    if s.mode == 'prune':
                        for l in sorted(s.layers):
                            if len(kept) > 1:
                                kept, sizes = select(s, [c[v] for c in cls], kept, sizes, b['idx'][v], l - 1)
                    f = (feats[v, kept] * sizes[:, None]).sum(0) / sizes.sum()
                    rows.append(f)
                f = torch.stack(rows)
                lg = (scale * F.normalize(f, dim=-1) @ text.t()).cpu()
                out_logits[s.name].append(lg[:, None])
                if it == 0 and s.mode == 'none':
                    identity = {'config': s.name, 'max_abs_logit_diff_vs_repo_forward': float((lg - official).abs().max()),
                                'same_argmax': bool((lg.argmax(1) == official.argmax(1)).all())}
            videos += b['video']
            labels.append(b['label'])
            if it % 50 == 0:
                log.info(f'[{it * args.batch}/{len(data)}] {time.time() - t0:.0f}s')
    y = torch.cat(labels).numpy()
    y_fixed = np.array([HMDB_LABEL_SWAP.get(int(c), int(c)) for c in y]) if args.hmdb_fix else None
    rows_csv = []
    for s in specs:
        lg = torch.cat(out_logits[s.name]).numpy()
        d = os.path.join(args.out, s.name)
        os.makedirs(d, exist_ok=True)
        pickle.dump({'video': videos, 'label': y, 'logits': lg, 'class_names': class_names, 'spec': s.to_dict(),
                     'num_frames': T, 'model': 'ViFi-CLIP'}, open(os.path.join(d, 'preds.pkl'), 'wb'))
        sched = s.schedule(T)
        g = E_EMB * T + (VIFI_GFLOPS_PER_FRAME - E_EMB) / 12 * sum(sched)
        m = {'exp_id': args.exp_id, 'model': 'ViFi-CLIP', 'config': s.name, 'spec': s.to_dict(),
             'top1': round(100 * float((lg[:, 0].argmax(1) == y).mean()), 2), 'num_videos': len(y), 'ann_file': args.ann,
             'frames_per_block': sched, 'vision_budget_analytic': round(sum(sched) / (12 * T), 4),
             'gflops_vision_est': round(g, 2), 'num_frames_input': T, 'views': '1x1',
             'precision': 'fp16 torch.autocast', 'ckpt_sha256': args.ckpt_sha256, 'resume_msg': str(msg),
             'deterministic': not args.no_deterministic}
        if y_fixed is not None:
            m['top1_labels_fixed'] = round(100 * float((lg[:, 0].argmax(1) == y_fixed).mean()), 2)
        json.dump(m, open(os.path.join(d, 'metrics.json'), 'w'), indent=1)
        rows_csv.append({k: m.get(k, '') for k in ('config', 'top1', 'top1_labels_fixed', 'vision_budget_analytic',
                                                    'gflops_vision_est', 'num_videos')})
        print('RESULT', s.name, m['top1'], m.get('top1_labels_fixed', ''))
    with open(os.path.join(args.out, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)
    json.dump({'identity_check': identity, 'wall_time_s': round(time.time() - t0, 1), 'command': ' '.join(sys.argv)},
              open(os.path.join(args.out, 'summary.json'), 'w'), indent=1)
    print('IDENTITY CHECK', identity)


if __name__ == '__main__':
    main()
