"""E017 - ViFi-CLIP per-frame feature cache for Huong 3 (research/07 section 5.2). Runs on GPU (Kaggle T4).

    python e017_vificlip_cache.py --vifi-dir /kaggle/tmp/ViFi-CLIP --ckpt <vifi_clip_10_epochs_k400_full_finetuned.pth> \
        --dataset hmdb51 --list <all_videos.txt> --data-root <flat folder of .avi> --out /kaggle/working/E017 \
        [--ckpt-sha256 <hex>] [--batch 4] [--workers 4] [--limit 20] [--no-deterministic]

Uses the OFFICIAL ViFi-CLIP code (muzairkhattak/ViFi-CLIP @ c3a33eb, patched by patch_vificlip_kaggle.py) for model,
checkpoint, class names, prompt and preprocessing. Only the frame sampler is replaced: one decode per video reads the
union of the segment-centre grids K in {32,16,8,4,2,1}, each grid computed by the repo's own
SampleFrames(clip_len=1, frame_interval=1, num_clips=K, test_mode=True). Grid K=32 is therefore exactly the official
32-frame test input; the others are the official input for K frames. Rest of the pipeline = repo val_pipeline
(DecordDecode, Resize short side 256, CenterCrop 224, Normalize img_norm_cfg, FormatShape NCHW).

Stored per frame: image_encoder output (after projection, before the temporal mean and before L2 normalisation),
fp16 as produced under torch.autocast fp16 (stands in for the authors' Apex O1, same as E002v / E014).
Text: text_encoder(prompt_learner(), tokenized_prompts) for 'a photo of a {class}.' with the repo CSV class names.
Layout of <out>/<dataset>/: see experiments/scripts/ee_common.py. Resumable: rows with done=True are skipped.
"""
import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument('--vifi-dir', required=True)
ap.add_argument('--ckpt', required=True)
ap.add_argument('--ckpt-sha256', default=None)
ap.add_argument('--dataset', required=True, choices=('ucf101', 'hmdb51'))
ap.add_argument('--list', required=True, help='`<video basename> <label>` per line, label in repo convention')
ap.add_argument('--data-root', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--grids', default='32,16,8,4,2,1')
ap.add_argument('--batch', type=int, default=4, help='videos per forward (x sum(grids) = 63 frames each)')
ap.add_argument('--workers', type=int, default=4)
ap.add_argument('--limit', type=int, default=None, help='smoke test: only the first N videos of the list')
ap.add_argument('--no-deterministic', action='store_true')
ap.add_argument('--flush-every', type=int, default=50, help='batches between flushes of done.npy')
args = ap.parse_args()
DETERMINISTIC = not args.no_deterministic
if DETERMINISTIC:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')   # must be set before CUDA initialises

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, args.vifi_dir)
os.chdir(args.vifi_dir)   # repo uses relative paths (labels/, configs/)
from datasets.build import VideoDataset, img_norm_cfg  # noqa: E402
from datasets.pipeline import SampleFrames  # noqa: E402
from trainers import vificlip  # noqa: E402
from utils.config import get_config  # noqa: E402

CFG = {'ucf101': 'configs/zero_shot/eval/ucf/16_32_vifi_clip_zs_ucf101_split1.yaml',
       'hmdb51': 'configs/zero_shot/eval/hmdb/16_32_vifi_clip_zs_hmdb51_split1.yaml'}
SPLIT_DIR = {'ucf101': 'datasets_splits/ucf_splits', 'hmdb51': 'datasets_splits/hmdb_splits'}
ALLOWED_MISSING = {'prompt_learner.token_prefix', 'prompt_learner.token_suffix', 'prompt_learner.complete_text_embeddings'}
GRIDS = [int(g) for g in args.grids.split(',')]
assert GRIDS[0] == 32, 'grid 32 must come first (it is the official 32-frame input and the nested lattice)'
OFFS = np.cumsum([0] + GRIDS)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
log = logging.getLogger('E017')


class UnionSampleFrames:
    """Frame indices of every grid, each from the repo's SampleFrames in test mode, concatenated (32 first)."""
    def __init__(self, grids):
        self.samplers = [SampleFrames(clip_len=1, frame_interval=1, num_clips=k, test_mode=True) for k in grids]

    def __call__(self, results):
        inds = []
        for s in self.samplers:
            r = s({'total_frames': results['total_frames'], 'start_index': results['start_index']})
            inds.append(np.asarray(r['frame_inds']).reshape(-1))
        results['frame_inds'] = np.concatenate(inds).astype(np.int64)
        results['clip_len'], results['frame_interval'], results['num_clips'] = 1, 1, len(results['frame_inds'])
        return results


class Finish:
    def __call__(self, results):
        return {'imgs': torch.from_numpy(np.ascontiguousarray(results['imgs'])), 'label': int(results['label']),
                'total_frames': int(results['total_frames']), 'frame_inds': results['frame_inds'],
                'video': os.path.basename(results['filename'])}


class Safe(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        try:
            return self.ds[i]
        except Exception as e:   # corrupt / unreadable video: record, do not crash the run
            return {'error': f'{e!r}'[:300], 'video': os.path.basename(self.ds.video_infos[i]['filename'])}


def collate(batch):
    ok = [b for b in batch if 'error' not in b]
    bad = [b for b in batch if 'error' in b]
    out = {'bad': bad}
    if ok:
        out.update(imgs=torch.stack([b['imgs'] for b in ok]), video=[b['video'] for b in ok],
                   label=[b['label'] for b in ok], total_frames=[b['total_frames'] for b in ok],
                   frame_inds=np.stack([b['frame_inds'] for b in ok]))
    return out


def main():
    t_start = time.time()
    torch.backends.cudnn.benchmark = False
    if DETERMINISTIC:
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    out = os.path.join(args.out, args.dataset)
    os.makedirs(os.path.join(out, 'splits'), exist_ok=True)

    # ---- config, class names, model (official code path)
    ns = argparse.Namespace(config=CFG[args.dataset], opts=['DATA.ROOT', args.data_root, 'TRAIN.OPT_LEVEL', 'O0'],
                            batch_size=None, pretrained=None, resume=args.ckpt, accumulation_steps=None,
                            output=out, only_test=True, local_rank=0)
    config = get_config(ns)
    class_names = [name for _, name in pd.read_csv(config.DATA.LABEL_LIST).values.tolist()]   # = VideoDataset.classes
    assert len(class_names) == config.DATA.NUM_CLASSES
    model = vificlip.returnCLIP(config, logger=log, class_names=class_names).cuda().eval()
    sd = torch.load(args.ckpt, map_location='cpu', weights_only=False)['model']
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    for k in ALLOWED_MISSING:          # tools.load_checkpoint deletes the same 3 buffers before loading
        sd.pop(k, None)
    msg = model.load_state_dict(sd, strict=False)
    resume_ok = set(msg.missing_keys) <= ALLOWED_MISSING and not msg.unexpected_keys
    log.info(f'load_state_dict: {msg} -> ok={resume_ok}')
    assert resume_ok, f'unexpected checkpoint keys: {msg}'

    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        text = model.text_encoder(model.prompt_learner(), model.tokenized_prompts).float().cpu().numpy()
    logit_scale_exp = float(model.logit_scale.exp().item())
    np.save(os.path.join(out, 'text_feats.npy'), text)
    json.dump(class_names, open(os.path.join(out, 'class_names.json'), 'w'), indent=0)
    for s in (1, 2, 3):
        shutil.copy(os.path.join(SPLIT_DIR[args.dataset], f'val{s}.txt'), os.path.join(out, 'splits', f'val{s}.txt'))
    shutil.copy(config.DATA.LABEL_LIST, os.path.join(out, 'labels.csv'))

    # ---- video list -> arrays (resumable)
    rows = [l.split() for l in open(args.list, encoding='utf-8') if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    videos, labels = [r[0] for r in rows], np.array([int(r[1]) for r in rows])
    V, Dm = len(videos), text.shape[1]
    vid_file = os.path.join(out, 'videos.txt')
    if os.path.exists(os.path.join(out, 'done.npy')):
        assert open(vid_file, encoding='utf-8').read().split() == videos, 'existing cache has another video list'
        mode = 'r+'
    else:
        open(vid_file, 'w', encoding='utf-8', newline='\n').write('\n'.join(videos) + '\n')
        np.save(os.path.join(out, 'labels.npy'), labels.astype(np.int16))
        np.save(os.path.join(out, 'done.npy'), np.zeros(V, bool))
        np.save(os.path.join(out, 'total_frames.npy'), np.zeros(V, np.int32))
        mode = 'w+'
    mm = np.lib.format.open_memmap
    feats = {k: mm(os.path.join(out, f'feats_u{k}.npy'), mode=mode, dtype=np.float16, shape=(V, k, Dm)) for k in GRIDS}
    inds = {k: mm(os.path.join(out, f'inds_u{k}.npy'), mode=mode, dtype=np.int32, shape=(V, k)) for k in GRIDS}
    done = np.load(os.path.join(out, 'done.npy'))
    total = np.load(os.path.join(out, 'total_frames.npy'))
    row_of = {v: i for i, v in enumerate(videos)}
    todo = [i for i in range(V) if not done[i]]
    log.info(f'{args.dataset}: {V} videos, {V - len(todo)} already done, {len(todo)} to extract')

    todo_list = os.path.join(out, '_todo.txt')
    open(todo_list, 'w', encoding='utf-8').write(''.join(f'{videos[i]} {labels[i]}\n' for i in todo))
    pipeline = [dict(type='DecordInit'), UnionSampleFrames(GRIDS), dict(type='DecordDecode'),
                dict(type='Resize', scale=(-1, int(256 / 224 * config.DATA.INPUT_SIZE))),
                dict(type='CenterCrop', crop_size=config.DATA.INPUT_SIZE),
                dict(type='Normalize', **img_norm_cfg), dict(type='FormatShape', input_format='NCHW'), Finish()]
    ds = VideoDataset(ann_file=todo_list, data_prefix=args.data_root, labels_file=config.DATA.LABEL_LIST,
                      pipeline=pipeline, test_mode=True)
    loader = torch.utils.data.DataLoader(Safe(ds), batch_size=args.batch, shuffle=False, num_workers=args.workers,
                                         pin_memory=True, collate_fn=collate)
    failed, n_frames, t0 = [], 0, time.time()
    with torch.no_grad():
        for b, batch in enumerate(loader):
            failed += [(x['video'], x['error']) for x in batch['bad']]
            if 'imgs' in batch:
                x = batch['imgs']
                B, F = x.shape[:2]
                assert F == OFFS[-1], (F, OFFS[-1])
                with torch.autocast('cuda', dtype=torch.float16):
                    f = model.image_encoder(x.reshape(-1, *x.shape[2:]).cuda(non_blocking=True).type(model.dtype))
                f = f.view(B, F, -1).half().cpu().numpy()
                for j, v in enumerate(batch['video']):
                    r = row_of[v]
                    assert labels[r] == batch['label'][j]
                    for gi, k in enumerate(GRIDS):
                        feats[k][r] = f[j, OFFS[gi]:OFFS[gi + 1]]
                        inds[k][r] = batch['frame_inds'][j, OFFS[gi]:OFFS[gi + 1]]
                    total[r], done[r] = batch['total_frames'][j], True
                n_frames += B * F
            if (b + 1) % args.flush_every == 0:
                for a in list(feats.values()) + list(inds.values()):
                    a.flush()
                np.save(os.path.join(out, 'done.npy'), done)
                np.save(os.path.join(out, 'total_frames.npy'), total)
                el = time.time() - t0
                log.info(f'{int(done.sum())}/{V} done | {n_frames / el:.1f} frames/s | {len(failed)} failed')
    for a in list(feats.values()) + list(inds.values()):
        a.flush()
    np.save(os.path.join(out, 'done.npy'), done)
    np.save(os.path.join(out, 'total_frames.npy'), total)
    os.remove(todo_list)
    wall = time.time() - t_start
    commit = subprocess.run(['git', '-C', args.vifi_dir, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    meta_path = os.path.join(out, 'meta.json')
    prev = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    meta = {
        'exp_id': 'E017', 'dataset': args.dataset, 'created': prev.get('created', time.strftime('%Y-%m-%d %H:%M:%S')),
        'updated': time.strftime('%Y-%m-%d %H:%M:%S'), 'vifi_commit': commit, 'ckpt': args.ckpt,
        'ckpt_sha256': args.ckpt_sha256, 'resume_msg': str(msg), 'resume_keys_ok': resume_ok,
        'config': CFG[args.dataset], 'label_csv': config.DATA.LABEL_LIST, 'num_classes': len(class_names),
        'prompt': f'{config.TRAINER.ViFi_CLIP.CTX_INIT} {{class}}.', 'logit_scale_exp': logit_scale_exp,
        'grids': GRIDS, 'feature_dim': int(Dm), 'feature_dtype': 'float16 (autocast output, before mean / L2 norm)',
        'sampler': 'repo SampleFrames(clip_len=1, frame_interval=1, num_clips=K, test_mode=True) per grid, one decode',
        'preprocess': 'repo val_pipeline: DecordDecode, Resize(-1, 256), CenterCrop 224, Normalize img_norm_cfg, NCHW',
        'precision': 'torch.autocast fp16 (stands in for Apex O1)', 'deterministic': DETERMINISTIC,
        'n_videos': V, 'n_done': int(done.sum()), 'failed': prev.get('failed', []) + failed,
        'limit': args.limit, 'batch_videos': args.batch, 'workers': args.workers,
        'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
        'wall_time_s_this_run': round(wall, 1), 'model_loop_s_this_run': round(time.time() - t0, 1),
        'wall_time_s_total': round(prev.get('wall_time_s_total', 0) + wall, 1),
        'frames_per_s_this_run': round(n_frames / max(time.time() - t0, 1e-9), 1),
    }
    json.dump(meta, open(meta_path, 'w'), indent=1)
    log.info(f'finished {args.dataset}: {meta["n_done"]}/{V} done, {len(failed)} failed, wall {wall:.0f}s')


if __name__ == '__main__':
    main()
