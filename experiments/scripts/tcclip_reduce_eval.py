"""E006 / E007 / E008 (TC-CLIP part) / E010: evaluate many temporal-reduction configs with ONE decode per video.

Run from the patched tc-clip dir (patch_tcclip_kaggle.py applied), like tcclip_eval.py:
    python tcclip_reduce_eval.py --ckpt <zero_shot_k400_tc_clip.pth> --configs E006_grid.json --out <dir> \
        --ann <tc-clip dir>/../ucf101_dev1000.txt --root <ucf101_flat> [--label-file labels/hmdb_51_labels.csv --hmdb-fix]

Same data path, model, preprocessing and settings as tcclip_eval.py (E004/E005): tc-clip's own val dataset
(SampleFrames test_mode=True = segment centres, 1 view, Resize 256, CenterCrop 224), fp16 autocast with the model in
fp32 (opt_level=O0), wise_ft=0, deterministic GPU mode, contiguous batch. Every batch is decoded once and passed through
every config (temporal_reduce.Reducer swaps the image-encoder forward; weights untouched).
Self-check: the first batch is also run through the UNPATCHED official forward; a config with mode 'none' must match
it bit-for-bit (identity_check in summary.json) -> the 'none' config then equals E005 test_uniform_T16 / dev uniform T16.
Configs (JSON list): {"name": ..., "mode": none|prune|merge|prune_ctx, "layers": [...], "rho": ..., "score": ...,
"sim": ..., "seed": ..., "absorb": ..., "gtim_ckpt": ..., "target": tch|gt}. Configs whose <out>/<name>/metrics.json
exists are skipped (resume).
E024 additions: prune configs with rho = 1 (every frame kept, e.g. GTIM overhead configs) must also match the official
forward bit-for-bit on the first batch (identity_rho1 in summary.json). score 'oracle' (diagnostic): one extra forward
per batch in mode 'none' with gtim.FrameLogitProbe gives per-frame logits z_t of the full model; utility
u_t = log softmax(z_t)[c] with c = the full model's prediction (target 'tch', label-free) or the true label (target
'gt', uses labels). If 'none' is also a config to run, its logits are taken from that same pass.
Outputs per config: <out>/<name>/preds.pkl (video, label, logits [N,1,C], class_names, spec) + metrics.json;
<out>/summary.csv and <out>/summary.json (all configs, identity check, run settings).
"""
import argparse
import csv
import json
import logging
import os
import pickle
import sys
import time
from functools import partial

import numpy as np
import torch

sys.path.insert(0, os.getcwd())                                # tc-clip dir
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scripts dir
import tcclip_eval as te                                        # noqa: E402
import temporal_reduce as tr                                    # noqa: E402
import gtim as gt                                               # noqa: E402

HMDB_LABEL_SWAP = {20: 21, 21: 20, 44: 45, 45: 44}             # project/dataset.md section 2


def topk_acc(logits, y, k):
    """Stable sort: on tied fp16 logits the lowest class index wins, i.e. top-1 == argmax (same as tcclip_eval.py /
    E005). The first E006-E010 run used the default (unstable) argsort: Top-1 in its metrics.json / summary.csv can
    differ from argmax by <= 0.3 pt on tied videos; analysis_*.csv always used argmax."""
    return 100 * float((np.argsort(-logits, 1, kind='stable')[:, :k] == y[:, None]).any(1).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--ckpt-sha256', default='')
    p.add_argument('--configs', required=True, help='JSON list of reduction specs')
    p.add_argument('--only', nargs='*', default=None, help='subset of config names')
    p.add_argument('--out', required=True)
    p.add_argument('--ann', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--label-file', default='labels/ucf_101_labels.csv')
    p.add_argument('--hmdb-fix', action='store_true', help='also report Top-1 with the HMDB51 label swap fixed')
    p.add_argument('--num-frames', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--exp-id', default='')
    p.add_argument('--deterministic', type=int, default=1, choices=[0, 1])
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True

    specs = [tr.Spec.from_dict(d) for d in json.load(open(a.configs))]
    assert len({s.name for s in specs}) == len(specs) and all(s.name for s in specs), 'config names must be unique'
    if a.only:
        specs = [s for s in specs if s.name in set(a.only)]
    todo = [s for s in specs if not os.path.exists(os.path.join(a.out, s.name, 'metrics.json'))]
    print(f'{len(specs)} configs, {len(specs) - len(todo)} already done, {len(todo)} to run')
    for s in todo:
        if s.score == 'gtim' and s.mode in ('prune', 'prune_ctx'):
            assert os.path.exists(s.extra.get('gtim_ckpt', '')), f'{s.name}: GTIM checkpoint not found: {s.extra.get("gtim_ckpt")}'
    need_oracle = any(s.mode == 'prune' and s.score == 'oracle' for s in todo)

    from datasets.build import mmcv_collate
    from trainers.build_trainer import returnCLIP
    from utils.tools import load_checkpoint
    te.init_single_process_group()
    torch.manual_seed(1024); np.random.seed(1024)
    cfg = te.compose_cfg(a.num_frames, a.ckpt, a.out, a.batch_size)
    logger = logging.getLogger('tcclip_reduce_eval')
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
    names_cls = [n for _, n in val_data.classes]

    dump = {s.name: [] for s in todo}
    t_model = {s.name: 0.0 for s in todo}
    file_ids, labels, identity, identity_rho1 = [], [], None, []
    reducer = None
    t0 = time.time()
    with torch.no_grad():
        for it, batch in enumerate(loader if todo else []):
            imgs = batch['imgs']
            b = imgs.size(0)
            x = imgs.view(b, -1, a.num_frames, *imgs.shape[-3:])[:, 0].contiguous().to(device)
            fid = batch['file_id'].reshape(-1)
            if it == 0:     # official forward on the first batch, before patching
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    ref = model(x)['logits'].float().cpu()
                reducer = tr.Reducer(model)
            util, none_lg, t_none = {}, None, 0.0
            if need_oracle:     # full-model per-frame utilities for the oracle score (diagnostic)
                reducer.set(tr.Spec(mode='none'))
                probe = gt.FrameLogitProbe(model)
                if use_amp:
                    torch.cuda.synchronize()
                tm = time.time()
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    out = model(x)['logits'].float()
                zf = probe.frame_logits()
                probe.remove()
                if use_amp:
                    torch.cuda.synchronize()
                t_none = time.time() - tm
                none_lg = out.cpu()
                util = {'tch': gt.utilities(zf, out.argmax(1)), 'gt': gt.utilities(zf, batch['label'].reshape(-1).to(device))}
            for s in todo:
                if s.mode == 'none' and none_lg is not None:
                    lg = none_lg
                    t_model[s.name] += t_none
                else:
                    reducer.set(s)
                    reducer.video_ids = fid.tolist()
                    reducer.frame_utility = util.get(s.extra.get('target', 'tch')) if s.score == 'oracle' else None
                    if use_amp:
                        torch.cuda.synchronize()
                    tm = time.time()
                    with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                        lg = model(x)['logits'].float().cpu()
                    if use_amp:
                        torch.cuda.synchronize()
                    t_model[s.name] += time.time() - tm
                dump[s.name].append(lg[:, None])
                if it == 0 and s.mode == 'none':
                    identity = {'config': s.name, 'bitwise_equal': bool(torch.equal(lg, ref)),
                                'max_abs_diff': float((lg - ref).abs().max())}
                if it == 0 and s.mode == 'prune' and s.layers and s.schedule(a.num_frames)[-1] == a.num_frames:
                    identity_rho1.append({'config': s.name, 'bitwise_equal': bool(torch.equal(lg, ref)),
                                          'max_abs_diff': float((lg - ref).abs().max())})
            file_ids.append(fid)
            labels.append(batch['label'].reshape(-1))
            if it % 50 == 0:
                print(f'[{it * a.batch_size}/{len(ds)}] {time.time() - t0:.0f}s', flush=True)
    wall = time.time() - t0
    fid = torch.cat(file_ids).numpy() if file_ids else np.zeros(0, int)
    y = torch.cat(labels).numpy() if labels else np.zeros(0, int)
    videos = [os.path.basename(val_data.video_infos[i]['filename']) for i in fid]
    assert len(videos) == len(set(videos))
    y_fixed = np.array([HMDB_LABEL_SWAP.get(int(c), int(c)) for c in y]) if a.hmdb_fix else None

    for s in todo:
        logits = torch.cat(dump[s.name]).numpy()                          # [N, 1, C]
        d = os.path.join(a.out, s.name)
        os.makedirs(d, exist_ok=True)
        pickle.dump({'video': videos, 'label': y, 'logits': logits, 'class_names': names_cls, 'spec': s.to_dict(),
                     'num_frames': a.num_frames, 'sampling': 'uniform'}, open(os.path.join(d, 'preds.pkl'), 'wb'))
        score = logits.sum(1)
        sched = s.schedule(a.num_frames)
        m = {'exp_id': a.exp_id, 'config': s.name, 'spec': s.to_dict(), 'top1': round(topk_acc(score, y, 1), 2),
             'top5': round(topk_acc(score, y, 5), 2), 'num_videos': len(videos), 'ann_file': a.ann,
             'frames_per_block': sched, 'final_frames': sched[-1],
             'vision_budget_analytic': round(tr.vision_budget(s, a.num_frames), 4),
             'num_frames_input': a.num_frames, 'views': '1x1', 'input_size': 224, 'sampling': 'uniform (segment centres)',
             'wise_ft': 0.0, 'precision': 'fp16 torch.autocast (model fp32, opt_level=O0)' if use_amp else 'fp32 cpu',
             'batch_size': a.batch_size, 'deterministic': bool(a.deterministic), 'ckpt_sha256': a.ckpt_sha256,
             'checkpoint_keys': key_msg, 'model_time_s': round(t_model[s.name], 1),
             'device': torch.cuda.get_device_name(0) if use_amp else 'cpu', 'torch': torch.__version__}
        if y_fixed is not None:
            m['top1_labels_fixed'] = round(topk_acc(score, y_fixed, 1), 2)
        json.dump(m, open(os.path.join(d, 'metrics.json'), 'w'), indent=1)
        print('RESULT', s.name, m['top1'], m.get('top1_labels_fixed', ''), 'budget', m['vision_budget_analytic'])

    rows = []
    for s in specs:
        mp = os.path.join(a.out, s.name, 'metrics.json')
        if os.path.exists(mp):
            m = json.load(open(mp))
            rows.append({'config': s.name, 'mode': s.mode, 'layers': '+'.join(map(str, s.layers)), 'rho': s.rho,
                         'score': s.score if s.mode in ('prune', 'prune_ctx') else '', 'sim': s.sim if s.mode == 'merge' else '',
                         'seed': s.seed if s.score == 'rand' else '', 'absorb': s.absorb, 'final_frames': m['final_frames'],
                         'vision_budget_analytic': m['vision_budget_analytic'], 'top1': m['top1'],
                         'top1_labels_fixed': m.get('top1_labels_fixed', ''), 'num_videos': m['num_videos'],
                         'model_time_s': m['model_time_s']})
    if rows:
        with open(os.path.join(a.out, 'summary.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    prev = json.load(open(os.path.join(a.out, 'summary.json'))) if os.path.exists(os.path.join(a.out, 'summary.json')) else {}
    json.dump({'exp_id': a.exp_id, 'configs_file': a.configs, 'ann': a.ann, 'num_videos': len(videos) or prev.get('num_videos'),
               'identity_check': identity or prev.get('identity_check'),
               'identity_rho1': identity_rho1 or prev.get('identity_rho1'), 'wall_time_s_last_run': round(wall, 1),
               'wall_time_includes': 'decoding (once) + all configs of this run; excludes model build / ckpt load',
               'command': 'python ' + ' '.join(sys.argv)},
              open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
    if identity:
        print('IDENTITY CHECK', identity)
        assert identity['bitwise_equal'], 'mode none differs from the official forward'
    if identity_rho1:
        print('IDENTITY CHECK rho=1', identity_rho1)
        assert all(r['bitwise_equal'] for r in identity_rho1), 'a rho=1 prune config differs from the official forward'


if __name__ == '__main__':
    main()
