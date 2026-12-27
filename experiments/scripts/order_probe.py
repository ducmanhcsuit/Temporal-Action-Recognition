"""E027-E029 (GPU): temporal-order / state-transition probes of zero-shot CLIP video models, ONE decode per video.

    # TC-CLIP (run from the patched tc-clip dir, same data path and settings as tcclip_eval.py / E005)
    python order_probe.py tcclip --ckpt <zero_shot_k400_tc_clip.pth> --ann <list> --root <flat dir> \
        --label-file labels/hmdb_51_labels.csv --variants orig rev shuf_s0 static half1 half2 --out <dir>
    # X-CLIP through HF transformers (frames and preprocessing = X-CLIP repo val_pipeline, as E016)
    python order_probe.py xclip_hf --xclip-dir <VideoX/X-CLIP> --ann <list> --root <flat dir> \
        --label-file <VideoX/X-CLIP>/labels/hmdb_51_labels.csv --variants orig rev --out <dir>
    # E030 positive control: VideoMAE-B supervised on SSv2 (174 classes), on the E029 pair videos
    python order_probe.py videomae_hf --ann <E029 list> --root <flat dir> --label-file <ssv2_pairs_labels.csv> \
        --variants orig rev --out <dir>

Every batch is decoded once with the model's own test pipeline (TC-CLIP: 16 segment-centre frames; X-CLIP: 32), then
the frame axis is re-indexed for each variant (index i of the T decoded frames):
  orig    0..T-1                                  (= the official 1-view input)
  rev     T-1..0                                  (time reversed)
  shuf_sK random permutation, seeded by (K, crc32(video name)); never the identity
  static  T//2 repeated T times                   (one frame, no motion: appearance only)
  half1   0,0,1,1,..,T/2-1,T/2-1                  (first half only, each frame twice -> T frames, model shape unchanged)
  half2   T/2,T/2,..,T-1,T-1                      (second half only)
ViFi-CLIP is a frame-wise encoder + temporal mean: its variants are computed on CPU from the E017-style cache
(probe_analyze.py vifi-preds), rev/shuf are identical to orig by construction.
VideoMAE (E030, order-aware control: joint space-time attention over 2x16x16 tubelets): 16 segment-centre frames
(same rule as mmaction SampleFrames test_mode), each frame resized short side -> 224 (PIL bilinear) + centre crop 224,
/255, ImageNet mean/std = the model's preprocessor_config.json; 1 view (simpler than the paper's 2 clips x 3 crops).
The 174 SSv2 logits are kept in preds.pkl ('logits_full'); 'logits' holds the columns of the --label-file classes
(matched to config.id2label without brackets, case-insensitive) so probe_analyze.py pairs reads it like the CLIP runs.
metrics.json adds top1_174 (input gate: proposed >= 50 % on orig before reading D).
Determinism: TC-CLIP in deterministic GPU mode + contiguous batch (bit-reproducible, E004/E005); a 'orig' run equals
the plain 1-view eval. X-CLIP: deterministic algorithms with warn_only (recorded).
Outputs: <out>/<variant>/preds.pkl (video, label, logits [N,1,C] fp32, class_names, variant) + metrics.json;
<out>/summary.json. Variants whose metrics.json exists are skipped (resume).
"""
import argparse
import importlib
import importlib.util
import json
import logging
import os
import pickle
import sys
import time
import zlib
from functools import partial

import numpy as np

VARIANTS_DEFAULT = ('orig', 'rev', 'shuf_s0', 'static', 'half1', 'half2')


def variant_index(variant, T, video):
    """Frame indices [T] of a variant for one video."""
    if variant == 'orig':
        return np.arange(T)
    if variant == 'rev':
        return np.arange(T)[::-1].copy()
    if variant == 'static':
        return np.full(T, T // 2)
    if variant in ('half1', 'half2'):
        assert T % 2 == 0
        base = np.repeat(np.arange(T // 2), 2)
        return base if variant == 'half1' else base + T // 2
    if variant.startswith('shuf_s'):
        k = int(variant[len('shuf_s'):])
        rng = np.random.default_rng((k * 1_000_003 + zlib.crc32(video.encode('utf-8'))) % (2 ** 32))
        while True:
            p = rng.permutation(T)
            if (p != np.arange(T)).any():
                return p
    raise ValueError(variant)


def apply_variant(x, variant, videos):
    """x [B, T, 3, H, W] (torch) -> re-indexed contiguous copy."""
    import torch
    T = x.size(1)
    idx = torch.from_numpy(np.stack([variant_index(variant, T, v) for v in videos])).to(x.device)
    return x[torch.arange(x.size(0), device=x.device)[:, None], idx].contiguous()


def topk(logits, y, k):
    return 100 * float((np.argsort(-logits, 1, kind='stable')[:, :k] == y[:, None]).any(1).mean())


def save_variant(out, variant, videos, y, logits, class_names, extra, pkl_extra=None):
    d = os.path.join(out, variant)
    os.makedirs(d, exist_ok=True)
    pickle.dump({'video': videos, 'label': y, 'logits': logits, 'class_names': class_names, 'variant': variant,
                 **(pkl_extra or {})}, open(os.path.join(d, 'preds.pkl'), 'wb'))
    m = {'variant': variant, 'top1': round(topk(logits[:, 0], y, 1), 2), 'top5': round(topk(logits[:, 0], y, 5), 2),
         'num_videos': len(videos), **extra}
    json.dump(m, open(os.path.join(d, 'metrics.json'), 'w'), indent=1)
    print('RESULT', variant, m['top1'], m['num_videos'])
    return m


def run_tcclip(a):
    import torch
    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import tcclip_eval as te
    from datasets.build import mmcv_collate
    from trainers.build_trainer import returnCLIP
    from utils.tools import load_checkpoint
    te.init_single_process_group()
    torch.manual_seed(1024); np.random.seed(1024)
    cfg = te.compose_cfg(a.num_frames, a.ckpt, a.out, a.batch_size)
    logger = logging.getLogger('order_probe')
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    cap = te.Capture()
    logger.addHandler(cap)
    val_data, ds, class_names = te.build_dataset(cfg, a.ann, a.root, a.label_file, 'uniform', 0, logger)
    if a.limit:
        ds = torch.utils.data.Subset(ds, range(min(a.limit, len(ds))))
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                                         collate_fn=partial(mmcv_collate, samples_per_gpu=a.batch_size), drop_last=False)
    device = torch.device(a.device)
    model = returnCLIP(cfg, logger, class_names).to(device).eval()
    load_checkpoint(cfg, model, None, None, logger, model_only=True)
    key_msg = te.check_keys(cap.msgs)
    names = [n for _, n in val_data.classes]

    def batches():
        for batch in loader:
            imgs = batch['imgs']
            b = imgs.size(0)
            x = imgs.view(b, -1, a.num_frames, *imgs.shape[-3:])[:, 0].contiguous().to(device)
            vids = [os.path.basename(val_data.video_infos[i]['filename']) for i in batch['file_id'].reshape(-1).tolist()]
            yield x, vids, batch['label'].reshape(-1).numpy()

    def forward(x):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            return model(x)['logits'].float().cpu().numpy()
    extra = {'model': 'tc_clip', 'num_frames': a.num_frames, 'ckpt_sha256': a.ckpt_sha256, 'checkpoint_keys': key_msg,
             'pipeline': 'tc-clip val dataset: segment centres, Resize 256, CenterCrop 224, 1 view',
             'precision': 'fp16 autocast (model fp32)', 'deterministic': bool(a.deterministic)}
    return loop(a, batches, forward, names, extra)


def xclip_datasets_build(xclip_dir):
    """Import X-CLIP's datasets/build.py as `xclip_datasets.build` (HF also ships a top-level `datasets`), as E016."""
    if 'xclip_datasets' not in sys.modules:
        spec = importlib.util.spec_from_file_location('xclip_datasets', os.path.join(xclip_dir, 'datasets', '__init__.py'),
                                                      submodule_search_locations=[os.path.join(xclip_dir, 'datasets')])
        mod = importlib.util.module_from_spec(spec)
        sys.modules['xclip_datasets'] = mod
        spec.loader.exec_module(mod)
    return importlib.import_module('xclip_datasets.build')


def run_xclip_hf(a):
    import torch
    from transformers import AutoTokenizer, XCLIPModel
    sys.path.insert(0, a.xclip_dir)
    xb = xclip_datasets_build(a.xclip_dir)
    T, size = a.num_frames, 224
    pipe = [dict(type='DecordInit'), dict(type='SampleFrames', clip_len=1, frame_interval=1, num_clips=T, test_mode=True),
            dict(type='DecordDecode'), dict(type='Resize', scale=(-1, int(256 / 224 * size))),
            dict(type='CenterCrop', crop_size=size), dict(type='Normalize', **xb.img_norm_cfg),
            dict(type='FormatShape', input_format='NCHW'), dict(type='Collect', keys=['imgs', 'label'], meta_keys=[]),
            dict(type='ToTensor', keys=['imgs'])]
    ds = xb.VideoDataset(ann_file=a.ann, data_prefix=a.root, labels_file=a.label_file, pipeline=pipe)
    n_all = len(ds)
    order = list(range(n_all if not a.limit else min(a.limit, n_all)))
    sub = torch.utils.data.Subset(ds, order)
    loader = torch.utils.data.DataLoader(sub, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                                         collate_fn=partial(xb.mmcv_collate, samples_per_gpu=a.batch_size))
    tok = AutoTokenizer.from_pretrained(a.hf_repo, revision=a.hf_revision)
    model = XCLIPModel.from_pretrained(a.hf_repo, revision=a.hf_revision, use_safetensors=True).to(a.device).eval()
    names = [c for _, c in ds.classes]
    text = tok(names, padding=True, return_tensors='pt').to(a.device)
    all_vids = [os.path.basename(v['filename']) for v in ds.video_infos]

    def batches():
        pos = 0
        for batch in loader:
            x = batch['imgs'].to(a.device)
            b = x.size(0)
            assert x.shape[1:] == (T, 3, size, size), x.shape
            vids = [all_vids[i] for i in order[pos:pos + b]]
            pos += b
            yield x, vids, batch['label'].reshape(-1).numpy()

    def forward(x):
        with torch.autocast('cuda', dtype=torch.float16, enabled=str(a.device).startswith('cuda')):
            o = model(input_ids=text['input_ids'], attention_mask=text['attention_mask'], pixel_values=x)
        return o.logits_per_video.float().cpu().numpy()
    extra = {'model': 'xclip_hf', 'num_frames': T, 'hf': f'{a.hf_repo}@{a.hf_revision}',
             'pipeline': 'X-CLIP repo val_pipeline (segment centres, Resize 256, CenterCrop 224), 1 view',
             'precision': 'fp16 autocast', 'deterministic': f'{bool(a.deterministic)} (warn_only)'}
    return loop(a, batches, forward, names, extra)


VIDEOMAE_REPO = 'MCG-NJU/videomae-base-finetuned-ssv2'
VIDEOMAE_REVISION = 'e3f23b7a9bcc6f6b0bbf44da097c0f94548c6ec5'    # HF main on 2026-12-15 (last change 2023-04-22)
VIDEOMAE_BIN_SHA256 = 'b960dafd7b3051e8be4ce7ca1bcbc051012eee2a0767f22dd6b7ca77507b82fb'    # pytorch_model.bin (HF LFS oid)


def norm_name(s):
    """SSv2 template / label name -> key: drop square brackets, strip, lower case (as E029 and make_ssv2_subset.py)."""
    return s.replace('[', '').replace(']', '').strip().lower()


def segment_centres(n_frames, T):
    """mmaction SampleFrames(clip_len=1, num_clips=T, test_mode=True): int(i*L/T + L/(2T)); also used by TC-CLIP."""
    if n_frames <= 0:
        raise ValueError('empty video')
    avg = n_frames / float(T)
    return np.minimum((np.arange(T) * avg + avg / 2.0).astype(int), n_frames - 1)


def map_label_columns(names, id2label):
    """Indices into the model's logits of each --label-file class name; every name must exist."""
    key = {norm_name(v): int(k) for k, v in id2label.items()}
    missing = [n for n in names if norm_name(n) not in key]
    assert not missing, f'classes not in the model labels: {missing}'
    cols = np.array([key[norm_name(n)] for n in names])
    assert len(set(cols.tolist())) == len(cols), 'two classes map to the same model label'
    return cols


def preprocess_frame(frame, short=224, crop=224):
    """uint8 [H, W, 3] -> float32 [3, crop, crop] in [0, 1]: short side -> `short` (PIL bilinear, long side int(),
    as transformers get_resize_output_image_size), centre crop with top/left = (size - crop) // 2."""
    from PIL import Image
    h, w = frame.shape[:2]
    nh, nw = (short, int(short * w / h)) if h <= w else (int(short * h / w), short)
    im = np.asarray(Image.fromarray(frame).resize((nw, nh), Image.BILINEAR))
    t, l = (nh - crop) // 2, (nw - crop) // 2
    return im[t:t + crop, l:l + crop].transpose(2, 0, 1).astype(np.float32) / 255.0


class SegmentClips:
    """Map-style dataset (numpy out, default collate -> tensors): `<file> <label>` list -> [T, 3, S, S] normalised."""

    def __init__(self, ann, root, T, mean, std, size=224, reader=None):
        with open(ann) as fh:
            self.items = [(f, int(y)) for f, y in (line.split() for line in fh if line.strip())]
        self.root, self.T, self.size = root, T, size
        self.mean = np.asarray(mean, np.float32)[:, None, None]
        self.std = np.asarray(std, np.float32)[:, None, None]
        self.reader = reader or self.decord_frames

    @staticmethod
    def decord_frames(path, T):
        import decord
        vr = decord.VideoReader(path, num_threads=1)
        return vr.get_batch(segment_centres(len(vr), T).tolist()).asnumpy()

    def raw(self, i):
        return self.reader(os.path.join(self.root, self.items[i][0]), self.T)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        fr = self.raw(i)
        assert fr.shape[0] == self.T and fr.dtype == np.uint8, (fr.shape, fr.dtype)
        x = np.stack([(preprocess_frame(f, self.size, self.size) - self.mean) / self.std for f in fr])
        return x, self.items[i][1], i


def subset_reducer(cols, full_names):
    """loop() hook: keep the label-file columns as 'logits', the full logits in the pkl, and the full-label Top-1."""
    def reduce(full, y):
        top1_full = 100 * float((full[:, 0].argmax(1) == cols[y]).mean()) if len(y) else float('nan')
        return (np.ascontiguousarray(full[:, :, cols]), {f'top1_{full.shape[-1]}': round(top1_full, 2)},
                {'logits_full': full, 'full_class_names': full_names, 'label_full': cols[y]})
    return reduce


def run_videomae_hf(a):
    import torch
    from transformers import VideoMAEForVideoClassification
    from huggingface_hub import hf_hub_download
    T, size = a.num_frames, 224
    pp = json.load(open(hf_hub_download(a.videomae_repo, 'preprocessor_config.json', revision=a.videomae_revision)))
    assert pp.get('do_resize', True) and pp.get('do_center_crop', True) and pp.get('size', 224) in (224, {'shortest_edge': 224}) \
        and pp.get('resample', 2) == 2, f'preprocessor_config differs from the re-implementation: {pp}'
    model = VideoMAEForVideoClassification.from_pretrained(a.videomae_repo, revision=a.videomae_revision,
                                                           use_safetensors=False).to(a.device).eval()
    assert model.config.num_frames == T, (model.config.num_frames, T)
    import pandas as pd
    names = [str(n) for n in pd.read_csv(a.label_file)['name']]
    full_names = [model.config.id2label[i] for i in range(model.config.num_labels)]
    cols = map_label_columns(names, model.config.id2label)
    ds = SegmentClips(a.ann, a.root, T, pp['image_mean'], pp['image_std'], size)
    n = len(ds) if not a.limit else min(a.limit, len(ds))
    sub = torch.utils.data.Subset(ds, range(n))
    loader = torch.utils.data.DataLoader(sub, batch_size=a.batch_size, shuffle=False, num_workers=a.workers)
    check = 'not run'
    try:    # cross-check the re-implemented preprocessing against the transformers processor on video 0
        from transformers import AutoImageProcessor
        proc = AutoImageProcessor.from_pretrained(a.videomae_repo, revision=a.videomae_revision)
        ref = proc(list(ds.raw(0)), return_tensors='np')['pixel_values'][0]
        check = {'processor': type(proc).__name__, 'max_abs_diff': float(np.abs(ref - ds[0][0]).max())}
    except Exception as e:    # recorded, not fatal: the processor API differs across transformers versions
        check = f'failed: {e!r}'[:300]
    print('preprocessing check', check)

    def batches():
        for x, y, idx in loader:
            assert x.shape[1:] == (T, 3, size, size), x.shape
            yield x.to(a.device), [ds.items[i][0] for i in idx.tolist()], y.numpy()

    def forward(x):
        with torch.autocast('cuda', dtype=torch.float16, enabled=str(a.device).startswith('cuda')):
            return model(pixel_values=x).logits.float().cpu().numpy()
    extra = {'model': 'videomae_hf', 'num_frames': T, 'hf': f'{a.videomae_repo}@{a.videomae_revision}',
             'pipeline': 'decord, segment centres, short side 224 (PIL bilinear) + CenterCrop 224, ImageNet norm, 1 view',
             'preprocessor_config': pp, 'preprocessing_check': check, 'label_columns': cols.tolist(),
             'precision': 'fp16 autocast', 'deterministic': f'{bool(a.deterministic)} (warn_only)'}
    return loop(a, batches, forward, names, extra, reduce=subset_reducer(cols, full_names))


def loop(a, batches, forward, class_names, extra, reduce=None):
    import torch
    todo = [v for v in a.variants if not os.path.exists(os.path.join(a.out, v, 'metrics.json'))]
    print(f'{len(a.variants)} variants, {len(todo)} to run: {todo}')
    dump = {v: [] for v in todo}
    t_model = {v: 0.0 for v in todo}
    videos, labels = [], []
    t0 = time.time()
    with torch.no_grad():
        for it, (x, vids, y) in enumerate(batches() if todo else []):
            for v in todo:
                xv = apply_variant(x, v, vids)
                if x.is_cuda:
                    torch.cuda.synchronize()
                tm = time.time()
                lg = forward(xv)
                if x.is_cuda:
                    torch.cuda.synchronize()
                t_model[v] += time.time() - tm
                dump[v].append(lg[:, None])
            videos += vids
            labels.append(y)
            if it % 50 == 0:
                print(f'[{len(videos)}] {time.time() - t0:.0f}s', flush=True)
    wall = time.time() - t0
    y = np.concatenate(labels) if labels else np.zeros(0, int)
    assert len(videos) == len(set(videos))
    res = {}
    for v in todo:
        lg = np.concatenate(dump[v])
        lg, more, pkl_extra = reduce(lg, y) if reduce else (lg, {}, None)
        res[v] = save_variant(a.out, v, videos, y, lg, class_names,
                              {**extra, **more, 'ann': a.ann, 'model_time_s': round(t_model[v], 1),
                               'batch_size': a.batch_size,
                               'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                               'torch': torch.__version__}, pkl_extra)
    prev = json.load(open(os.path.join(a.out, 'summary.json'))) if os.path.exists(os.path.join(a.out, 'summary.json')) else {}
    top1 = {**prev.get('top1', {}), **{v: m['top1'] for v, m in res.items()}}
    json.dump({'exp_id': a.exp_id, 'model': extra['model'], 'ann': a.ann, 'num_videos': len(videos) or prev.get('num_videos'),
               'top1': top1, 'wall_time_s_last_run': round(wall, 1),
               'wall_time_includes': 'decoding (once) + every variant of this run; excludes model build',
               'command': 'python ' + ' '.join(sys.argv)}, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model', choices=['tcclip', 'xclip_hf', 'videomae_hf'])
    p.add_argument('--ann', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--label-file', required=True)
    p.add_argument('--variants', nargs='+', default=list(VARIANTS_DEFAULT))
    p.add_argument('--out', required=True)
    p.add_argument('--num-frames', type=int, default=None, help='default 16 (tcclip) / 32 (xclip_hf)')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--exp-id', default='')
    p.add_argument('--deterministic', type=int, default=1, choices=[0, 1])
    p.add_argument('--device', default='cuda')
    p.add_argument('--ckpt', help='tcclip')
    p.add_argument('--ckpt-sha256', default='')
    p.add_argument('--xclip-dir', help='xclip_hf: VideoX/X-CLIP checkout (datasets + pipeline)')
    p.add_argument('--hf-repo', default='microsoft/xclip-base-patch16-zero-shot')
    p.add_argument('--hf-revision', default='6746d6a5202bf24300cd9bf36f457f174483d41b')
    p.add_argument('--videomae-repo', default=VIDEOMAE_REPO)
    p.add_argument('--videomae-revision', default=VIDEOMAE_REVISION)
    a = p.parse_args()
    for v in a.variants:
        variant_index(v, 16, 'check')
    a.num_frames = a.num_frames or (32 if a.model == 'xclip_hf' else 16)
    os.makedirs(a.out, exist_ok=True)
    if a.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        import torch
        torch.use_deterministic_algorithms(True, warn_only=(a.model != 'tcclip'))
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    if a.model == 'tcclip':
        assert a.ckpt, '--ckpt required'
        run_tcclip(a)
    elif a.model == 'videomae_hf':
        run_videomae_hf(a)
    else:
        assert a.xclip_dir, '--xclip-dir required'
        run_xclip_hf(a)


if __name__ == '__main__':
    main()
