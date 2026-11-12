"""E004 / E005: 1-view TC-CLIP eval with a chosen frame count and sampling, optional layer-wise redundancy stats.

Run from the patched tc-clip dir (patch_tcclip_kaggle.py applied):
    python tcclip_eval.py --ckpt <zero_shot_k400_tc_clip.pth> --out <dir> --ann datasets_splits/ucf_splits/val1.txt \
        --root <ucf101_flat> --num-frames 8 --sampling random --seed 0 [--layer-stats]

Same model, preprocessing and scoring as the official eval (engine.validate) with num_clip=1, num_crop=1:
  - dataset + transforms come from tc-clip's own build_val_dataloader (DecordInit, SampleFrames, Resize 256,
    CenterCrop 224, Normalize) -- only the DataLoader around it is rebuilt (sequential order, N workers);
  - uniform  = SampleFrames test_mode=True  (centre of each of T TSN segments, deterministic) = official 1-view eval;
  - random   = SampleFrames test_mode=False (random offset inside each segment, _get_train_clips); numpy/random are
    reseeded per video from (seed, dataset index), so a run is reproducible regardless of worker count/order;
  - fp16 torch.autocast, model in fp32 (opt_level=O0), wise_ft=0, as in E002.
Bit-reproducibility (checked locally 11/2026, real checkpoint, 183 UCF101 split-1 videos, RTX 5050): the default GPU
forward of TC-CLIP is NOT reproducible -- scatter_reduce (tome/merge.py:78) uses atomics and the iterative bipartite
matching of the context tokens amplifies ~1e-6 differences; two identical runs disagreed on 16/183 predictions.
The same amplification makes the result depend on the memory layout of the input batch (num_workers=0 yields a
channels-last-strided batch, workers>0 a contiguous one). Hence: --deterministic 1 (default) and the batch is made
contiguous before the model -> identical logits across runs and worker counts. The official eval (main.py,
num_workers=0 for UCF101, nondeterministic) cannot be matched bit-for-bit; tcclip_eval_check.py compares inputs instead.
Outputs: preds.pkl (same format as E002: video, label, logits [N, 1, C], class_names), metrics.json and, with
--layer-stats, layer_stats.npz (E004). Layer index: 0 = embeddings after ln_pre, l = output of TC block l (1..12),
13 = final CLS after ln_post + proj (the embedding that is frame-averaged for classification; no patch tokens).
  cls_adj   [N, 14, T-1]  cos(CLS_t, CLS_t+1)
  patch_adj [N, 14, T-1]  mean over the 196 positions of cos(P_t[i], P_t+1[i])   (NaN at index 13)
  cls_dev   [N, 14, T]    cos(CLS_t, mean_t CLS_t)
  *_c       same, after subtracting per-layer reference means estimated on the first --calib-videos videos
            (CLS: [D] per layer, patches: [196, D] per layer); mu_cls [13, 768], mu_cls_proj [512] are saved.
"""
import argparse
import json
import logging
import os
import pickle
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())  # run from the tc-clip dir

N_TOK = 197  # CLS + 14x14 patches at 224px, ViT-B/16
ALLOWED_MISSING = {'prompt_learner.token_prefix', 'prompt_learner.token_suffix'}  # rebuilt from class names


class SeededDataset(torch.utils.data.Dataset):
    """Reseed numpy/random before each item so random frame offsets depend only on (seed, index)."""

    def __init__(self, ds, seed):
        self.ds, self.seed = ds, seed

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        s = (self.seed * 1_000_003 + i) % (2 ** 32)
        np.random.seed(s)
        random.seed(s)
        return self.ds[i]


class LayerStats:
    """Forward hooks on ln_pre, the 12 TC blocks and the image encoder output; per-video cosine statistics.

    Two variants per statistic: raw, and centred (`*_c`) = after subtracting a fixed per-layer reference mean
    (CLS: one vector per layer; patches: one vector per layer and position) estimated on the first calibration
    videos. Reason (seen locally): one residual-stream channel dominates the CLS norm and the input CLS is the same
    for every frame, so raw CLS cosines sit at 0.98-1.00 at every layer; positional embeddings likewise inflate raw
    same-position patch cosines. Centring removes the component shared by all frames/videos.
    """

    KEYS = ('cls_adj', 'patch_adj', 'cls_dev', 'cls_adj_c', 'patch_adj_c', 'cls_dev_c')

    def __init__(self, model, T):
        enc = model.image_encoder
        self.T, self.cur, self.out = T, {}, {k: [] for k in self.KEYS}
        mods = [enc.ln_pre] + list(enc.transformer.resblocks)
        self.handles = [m.register_forward_hook(self._hook(i)) for i, m in enumerate(mods)]
        self.handles.append(enc.register_forward_hook(self._hook_final(len(mods))))
        self.n_layers = len(mods) + 1
        self.calibrating, self.sums, self.mu = False, {}, {}

    @staticmethod
    def _cos_stats(cls, pat):
        c = F.normalize(cls, dim=-1)                                          # [B, T, D]
        cls_adj = (c[:, :-1] * c[:, 1:]).sum(-1)                              # [B, T-1]
        cls_dev = (c * F.normalize(cls.mean(1), dim=-1)[:, None]).sum(-1)     # [B, T]
        if pat is None:
            patch_adj = torch.full_like(cls_adj, float('nan'))
        else:
            q = F.normalize(pat, dim=-1)                                      # [B, T, 196, D]
            patch_adj = (q[:, :-1] * q[:, 1:]).sum(-1).mean(-1)               # [B, T-1]
        return cls_adj, patch_adj, cls_dev

    def _process(self, idx, cls, pat):
        cls = cls.float()
        pat = None if pat is None else pat.float()
        if self.calibrating:  # accumulate sums for the reference means
            s = self.sums.setdefault(idx, {'cls': 0, 'pat': 0, 'n': 0})
            s['cls'] = s['cls'] + cls.sum((0, 1))
            s['pat'] = s['pat'] + (0 if pat is None else pat.sum((0, 1)))
            s['n'] += cls.shape[0] * cls.shape[1]
            return
        raw = self._cos_stats(cls, pat)
        mu = self.mu[idx]
        cc = cls - mu['cls']
        cen = list(self._cos_stats(cc, None if pat is None else pat - mu['pat']))
        if (cc.norm(dim=-1) < 1e-3 * cls.norm(dim=-1)).all():  # layer 0: input CLS identical for all frames -> undefined
            cen[0], cen[2] = torch.full_like(cen[0], float('nan')), torch.full_like(cen[2], float('nan'))
        self.cur[idx] = tuple(t.cpu() for t in raw + tuple(cen))

    def _hook(self, idx):
        def fn(mod, inp, out):
            x = out[0] if isinstance(out, tuple) else out                    # [B, T*N (+k context), D]
            B, T = x.size(0), self.T
            f = x[:, :T * N_TOK].reshape(B, T, N_TOK, -1)
            self._process(idx, f[:, :, 0], f[:, :, 1:])
        return fn

    def _hook_final(self, idx):
        def fn(mod, inp, out):
            self._process(idx, out[0][:, -1], None)                          # cls_tokens [B, n_layer, T, 512]
        return fn

    def finish_calibration(self):
        self.mu = {i: {'cls': s['cls'] / s['n'], 'pat': s['pat'] / s['n']} for i, s in self.sums.items()}
        assert sorted(self.mu) == list(range(self.n_layers))
        self.calibrating, self.sums, self.cur = False, {}, {}
        return self.mu

    def flush(self):
        if self.calibrating:
            return
        assert sorted(self.cur) == list(range(self.n_layers)), sorted(self.cur)
        for j, k in enumerate(self.KEYS):
            self.out[k].append(torch.stack([self.cur[i][j] for i in range(self.n_layers)], dim=1))  # [B, L, *]
        self.cur = {}

    def arrays(self):
        arr = {k: torch.cat(v).numpy().astype(np.float32) for k, v in self.out.items()}
        arr['mu_cls'] = np.stack([self.mu[i]['cls'].cpu().numpy() for i in range(self.n_layers - 1)])  # [13, 768]
        arr['mu_cls_proj'] = self.mu[self.n_layers - 1]['cls'].cpu().numpy()                               # [512]
        return arr


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.msgs = []

    def emit(self, record):
        self.msgs.append(record.getMessage())


def check_keys(msgs):
    """tc-clip load_checkpoint uses strict=False: fail unless only the class-name buffers are missing."""
    line = [m for m in msgs if m.startswith('resume model:')]
    assert line, 'checkpoint was not loaded: ' + ' | '.join(msgs[-3:])
    import re
    missing = set(re.findall(r"'([^']+)'", line[-1].split('unexpected_keys')[0]))
    unexpected = set(re.findall(r"'([^']+)'", line[-1].split('unexpected_keys')[1]))
    assert missing <= ALLOWED_MISSING and not unexpected, f'missing={missing - ALLOWED_MISSING} unexpected={unexpected}'
    return line[-1]


def build_dataset(cfg, ann, root, label_file, sampling, seed, logger):
    """tc-clip's own val dataset/transforms (num_clip=1); random sampling = SampleFrames train-mode offsets."""
    from omegaconf import OmegaConf
    from datasets.build import build_val_dataloader
    data_cfg = OmegaConf.create({'dataset_name': 'ucf101_custom', 'ann_file': ann, 'root': root, 'label_file': label_file})
    val_data, _, class_names = build_val_dataloader(logger, cfg, target_data_config=data_cfg)
    sf = val_data.pipeline.transforms[1]
    assert type(sf).__name__ == 'SampleFrames' and sf.test_mode and sf.num_clips == cfg.num_frames, sf
    sf.test_mode = (sampling == 'uniform')
    return val_data, SeededDataset(val_data, seed), class_names


def init_single_process_group():
    import torch.distributed as dist
    if not dist.is_initialized():  # build_val_dataloader calls dist.get_rank(); file store = no TCP port needed
        import tempfile
        store = os.path.join(tempfile.mkdtemp(), 'pg_store').replace('\\', '/')
        dist.init_process_group('gloo', init_method=f'file:///{store.lstrip("/")}', rank=0, world_size=1)


def compose_cfg(num_frames, ckpt, out, batch_size):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=os.path.abspath('configs'), version_base=None):
        cfg = compose(config_name='zero_shot', overrides=[
            'trainer=tc_clip', f'num_frames={num_frames}', f'resume={ckpt}', f'output={out}', 'opt_level=O0',
            'wise_ft=0.0', 'multi_view_inference=false', f'test_batch_size={batch_size}', '+gather_filename=true'])
    OmegaConf.set_struct(cfg, False)
    cfg.num_clip, cfg.num_crop = 1, 1
    cfg.rank, cfg.world_size = 0, 1  # read by build_val_dataloader (worker_init_fn partial)
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--ckpt-sha256', default='', help='recorded in metrics.json (verified by the notebook)')
    p.add_argument('--out', required=True)
    p.add_argument('--ann', required=True, help='TC-CLIP split file: "<basename.avi> <class_id>" per line')
    p.add_argument('--root', required=True, help='folder holding the videos by basename')
    p.add_argument('--label-file', default='labels/ucf_101_labels.csv')
    p.add_argument('--num-frames', type=int, default=16)
    p.add_argument('--sampling', choices=['uniform', 'random'], default='uniform')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--limit', type=int, default=0, help='first N videos only (checks)')
    p.add_argument('--layer-stats', action='store_true')
    p.add_argument('--calib-videos', type=int, default=64, help='videos used for the centring means (layer stats)')
    p.add_argument('--exp-id', default='')
    p.add_argument('--deterministic', type=int, default=1, choices=[0, 1],
                   help='1: torch.use_deterministic_algorithms (TC-CLIP forward is otherwise not bit-reproducible on GPU)')
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.deterministic:  # must happen before the first cuBLAS call
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True

    from datasets.build import mmcv_collate
    from trainers.build_trainer import returnCLIP
    from utils.tools import load_checkpoint
    from functools import partial

    init_single_process_group()
    torch.manual_seed(1024); np.random.seed(1024); random.seed(1024)
    cfg = compose_cfg(a.num_frames, a.ckpt, a.out, a.batch_size)

    logger = logging.getLogger('tcclip_eval')
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    cap = Capture()
    logger.addHandler(cap)

    val_data, ds, class_names = build_dataset(cfg, a.ann, a.root, a.label_file, a.sampling, a.seed, logger)
    if a.limit:
        ds = torch.utils.data.Subset(ds, range(min(a.limit, len(ds))))
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                                         collate_fn=partial(mmcv_collate, samples_per_gpu=a.batch_size),
                                         drop_last=False, pin_memory=False)

    device = torch.device(a.device)
    model = returnCLIP(cfg, logger, class_names).to(device).eval()
    load_checkpoint(cfg, model, None, None, logger, model_only=True)
    key_msg = check_keys(cap.msgs)
    stats = LayerStats(model, a.num_frames) if a.layer_stats else None
    use_amp = device.type == 'cuda'

    if stats:  # calibration pass: reference means for the centred statistics (first calib videos, same sampling)
        stats.calibrating = True
        calib = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, range(min(a.calib_videos, len(ds)))),
                                            batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                                            collate_fn=partial(mmcv_collate, samples_per_gpu=a.batch_size))
        with torch.no_grad():
            for batch in calib:
                x = batch['imgs'].view(-1, a.num_frames, *batch['imgs'].shape[-3:]).contiguous().to(device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    model(x)
        stats.finish_calibration()

    dump = {'file_id': [], 'label': [], 'logits': []}
    t0, t_model = time.time(), 0.0
    with torch.no_grad():
        for it, batch in enumerate(loader):
            imgs = batch['imgs']                                              # [b, T, 3, 224, 224] (1 view)
            b = imgs.size(0)
            imgs = imgs.view(b, -1, a.num_frames, *imgs.shape[-3:])
            assert imgs.size(1) == 1, imgs.shape
            if use_amp:
                torch.cuda.synchronize()
            tm = time.time()
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(imgs[:, 0].contiguous().to(device))['logits'].float()  # layout fixed: see docstring
            if use_amp:
                torch.cuda.synchronize()
            t_model += time.time() - tm
            if stats:
                stats.flush()
            dump['file_id'].append(batch['file_id'].reshape(-1))
            dump['label'].append(batch['label'].reshape(-1))
            dump['logits'].append(logits.cpu()[:, None])
            if it % 50 == 0:
                print(f'[{it * a.batch_size}/{len(ds)}] {time.time() - t0:.0f}s', flush=True)
    wall = time.time() - t0

    fid = torch.cat(dump['file_id']).numpy()
    y = torch.cat(dump['label']).numpy()
    logits = torch.cat(dump['logits']).numpy()                               # [N, 1, C]
    infos = val_data.video_infos
    videos = [os.path.basename(infos[i]['filename']) for i in fid]
    assert len(videos) == len(set(videos)) == (min(a.limit, len(val_data)) if a.limit else len(val_data))
    with open(os.path.join(a.out, 'preds.pkl'), 'wb') as f:
        pickle.dump({'video': videos, 'label': y, 'logits': logits, 'class_names': [n for _, n in val_data.classes],
                     'num_frames': a.num_frames, 'sampling': a.sampling, 'seed': a.seed}, f)
    score = logits.sum(1)  # 1 view: argmax of logits == argmax of softmax
    top1 = 100 * float((score.argmax(1) == y).mean())
    top5 = 100 * float((np.argsort(-score, 1)[:, :5] == y[:, None]).any(1).mean())
    if stats:
        arr = stats.arrays()
        assert all(arr[k].shape[0] == len(videos) for k in LayerStats.KEYS)
        np.savez_compressed(os.path.join(a.out, 'layer_stats.npz'), video=np.array(videos), label=y, **arr)

    metrics = {
        'exp_id': a.exp_id, 'top1': round(top1, 2), 'top5': round(top5, 2), 'num_videos': len(videos),
        'ann_file': a.ann, 'num_frames': a.num_frames, 'views': '1x1', 'input_size': 224,
        'sampling': a.sampling, 'seed': a.seed if a.sampling == 'random' else None, 'wise_ft': 0.0,
        'precision': 'fp16 torch.autocast (model fp32, opt_level=O0)' if use_amp else 'fp32 cpu',
        'batch_size': a.batch_size, 'workers': a.workers, 'ckpt': a.ckpt, 'ckpt_sha256': a.ckpt_sha256,
        'checkpoint_keys': key_msg, 'layer_stats': bool(stats), 'calib_videos': a.calib_videos if stats else None, 'deterministic': bool(a.deterministic),
        'device': torch.cuda.get_device_name(0) if use_amp else 'cpu', 'torch': torch.__version__,
        'wall_time_s': round(wall, 1), 'model_time_s': round(t_model, 1),
        'wall_time_includes': 'video decoding (overlapped by workers) + 1-view inference; excludes model build/ckpt load',
        'command': 'python ' + ' '.join(sys.argv),
    }
    json.dump(metrics, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1)
    print('RESULT', json.dumps({k: metrics[k] for k in ('top1', 'top5', 'num_videos', 'num_frames', 'sampling', 'seed',
                                                        'wall_time_s')}))


if __name__ == '__main__':
    main()
