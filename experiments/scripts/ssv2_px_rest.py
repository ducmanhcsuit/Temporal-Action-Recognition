"""E035 (GPU): the E033 px scorers and fixed subsets, unchanged, on other SSv2 classes. Criteria X0-X2: research/10.

    python ssv2_px_rest.py run --list <videos.txt: file label> --videos <dir> --e033 <E033 dir> --out <dir>
    python ssv2_px_rest.py run --rest data/ssv2_e035 --json <validation.json> --e033 <E033 dir> --out <dir>    (cap 60 per class)
    python ssv2_px_rest.py make-ref --e031 <E031>/table.npz --e033 <E033 dir> --out <dir>   reference predictions + video list
    python ssv2_px_rest.py check --ref <X0_ref.csv> --out <dir>                            X0 on the E033 test videos
    python ssv2_px_rest.py analyze --e033 <E033 dir> --out <dir>
"""
import argparse
import collections
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import order_probe as op  # noqa: E402
import ssv2_input_select as ss  # noqa: E402
import ssv2_vmae_subsets as sv  # noqa: E402
from make_ssv2_subset import SSV2_PAIRS, norm  # noqa: E402
from ssv2_select_analyze import ci  # noqa: E402

MEAN, STD, KS, CAP = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], (2, 3, 4), 60


def rest_list(a, id2label, path):
    key = {op.norm_name(v): int(k) for k, v in id2label.items()}
    seen = {norm(n) for p in SSV2_PAIRS for n in p.split('|')}
    have = {f[:-5] for f in os.listdir(os.path.join(a.rest, 'videos')) if f.endswith('.webm')}
    by = collections.defaultdict(list)
    for e in json.load(open(a.json, encoding='utf-8')):
        if norm(e['template']) not in seen and str(e['id']) in have:
            by[key[op.norm_name(e['template'])]].append(str(e['id']))
    with open(path, 'w') as f:
        for c in sorted(by):
            ids = sorted(by[c])
            random.Random(0).shuffle(ids)
            f.writelines(f'{i}.webm {c}\n' for i in ids[:CAP])
    print(len(by), 'classes, videos per class min/max', min(map(len, by.values())), min(CAP, max(map(len, by.values()))))


def run(a):
    os.makedirs(a.out, exist_ok=True)
    vm = sv.VMAE()
    lst = a.list
    if not lst:
        lst = os.path.join(a.out, 'videos.txt')
        rest_list(a, vm.m.config.id2label, lst)
    ds = op.SegmentClips(lst, a.videos or os.path.join(a.rest, 'videos'), 16, MEAN, STD)
    S = json.load(open(os.path.join(a.e033, 'select', 'summary.json')))
    fixed = {k: np.array(S['fixed'][str(k)]) for k in KS}
    sc = {}
    for k in KS:
        for sd in ss.SEEDS:
            m = ss.PixelScorer().to('cuda').eval()
            m.load_state_dict(torch.load(os.path.join(a.e033, 'select', f'px_k{k}_s{sd}.pt'), weights_only=True))
            sc[f'px_k{k}_s{sd}'] = (k, m)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=a.workers)
    mean, std = (torch.tensor(v, device='cuda').view(1, 3, 1, 1) for v in (MEAN, STD))
    rec, t0, n = collections.defaultdict(list), time.time(), 0

    def go(e, idx, k):
        b = e.size(0)
        h = e.view(b, sv.T, sv.P, -1)[torch.arange(b, device='cuda')[:, None], idx].reshape(b, k * sv.P, -1)
        with torch.autocast('cuda', dtype=torch.float16):
            return vm.head(vm.run(h, 0, sv.N_BLOCKS)).argmax(1).cpu().numpy()
    with torch.no_grad():
        for x, y, _ in loader:
            x, b = x.to('cuda'), len(y)
            small = torch.nn.functional.adaptive_avg_pool2d(x.flatten(0, 1), 56) * std + mean
            small = (small * 255).round().clamp(0, 255).byte().view(b, 16, 3, 56, 56)
            d = (x[:, 1:] - x[:, :-1]).abs().mean((2, 3, 4))
            motion = torch.cat([d[:, :1], d], 1).view(b, sv.T, 2).mean(2).cpu().numpy()
            with torch.autocast('cuda', dtype=torch.float16):
                e = vm.embed(x)
            rec['label'].append(y.numpy())
            sel = {'full_k8': (8, np.tile(np.arange(8), (b, 1))), 'unif_k5': (5, np.tile(sv.unif_set(5), (b, 1)))}
            top = lambda s, k: np.sort(np.argsort(-s, 1, kind='stable')[:, :k], 1)  # noqa: E731
            for k in KS:
                sel[f'unif_k{k}'], sel[f'fixed_k{k}'] = (k, np.tile(sv.unif_set(k), (b, 1))), (k, np.tile(fixed[k], (b, 1)))
                sel[f'motion_k{k}'] = (k, top(motion, k))
            for c, (k, m) in sc.items():
                sel[c] = (k, top(m(small.float()).cpu().numpy(), k))
            for c, (k, i) in sel.items():
                rec[c].append(go(e, torch.as_tensor(i, device='cuda'), k))
                if c.startswith('px'):
                    rec['sel_' + c].append(i)
            n += b
            if (n // b) % 50 == 0:
                print(f'[{n}/{len(ds)}] {time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(os.path.join(a.out, 'preds.npz'), video=np.array([f for f, _ in ds.items]), **{c: np.concatenate(v) for c, v in rec.items()})
    json.dump({'n': n, 'wall_time_s': round(time.time() - t0, 1), 'device': torch.cuda.get_device_name(0), 'precision': 'fp16', 'batch_size': 8,
               'command': ' '.join(sys.argv)}, open(os.path.join(a.out, 'run.json'), 'w'), indent=1)


def make_ref(a):
    """Predictions of every config on the 1440 test videos, read from the E031 / E033 tables."""
    r, z = np.load(a.e031), np.load(os.path.join(a.e033, 'table.npz'))
    te = np.where(r['is_test'])[0]
    fx = json.load(open(os.path.join(a.e033, 'select', 'summary.json')))['fixed']
    ref = {'full_k8': r['full_logits'][te].argmax(1), 'unif_k5': r['input_unif_pred'][te, 4]}
    for k in KS:
        lut = ss.lookup(z[f'sets_k{k}'])
        want = {f'unif_k{k}': lut[tuple(sv.unif_set(k).tolist())], f'fixed_k{k}': lut[tuple(fx[str(k)])], f'motion_k{k}': ss.top_sets(r['motion'][te], k, lut)}
        for sd in ss.SEEDS:
            want[f'px_k{k}_s{sd}'] = ss.top_sets(np.load(os.path.join(a.e033, 'select', f'px_k{k}_s{sd}_test_scores.npy')), k, lut)
        ref.update({c: z[f'pred_k{k}'][te, i] for c, i in want.items()})
    os.makedirs(a.out, exist_ok=True)
    vid, lab = r['video'][te].tolist(), r['label'][te].tolist()
    with open(os.path.join(a.out, 'X0_videos.txt'), 'w', newline='\n') as f:
        f.writelines(f'{v} {y}\n' for v, y in zip(vid, lab))
    with open(os.path.join(a.out, 'X0_ref.csv'), 'w', newline='\n') as f:
        f.write(','.join(['video', 'label', *ref]) + '\n')
        f.writelines(','.join(map(str, row)) + '\n' for row in zip(vid, lab, *(v.tolist() for v in ref.values())))


def check(a):
    """X0: agreement with the E031 / E033 predictions on the same videos."""
    rows = [ln.strip().split(',') for ln in open(a.ref)]
    q, col = np.load(os.path.join(a.out, 'preds.npz')), list(zip(*rows[1:]))
    n = len(q['label'])
    assert q['video'].tolist() == list(col[0][:n]) and q['label'].tolist() == [int(v) for v in col[1][:n]]
    out = {c: round(100 * float((q[c] == np.array(col[i][:n], int)).mean()), 2) for i, c in enumerate(rows[0]) if i > 1}
    ok = min(out.values()) >= 99
    json.dump({'n': n, 'pass': ok, 'agreement_pct': out}, open(os.path.join(a.out, 'X0_agreement.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1), '\nX0', 'PASS' if ok else 'FAIL', 'on', n, 'videos')
    assert ok, 'GATE X0 FAILED: predictions differ from E033, do not read E035'


def analyze(a):
    q, g = np.load(os.path.join(a.out, 'preds.npz')), json.load(open(os.path.join(a.e033, 'gflops.json')))
    y, c = q['label'], {int(k): v for k, v in g['input'].items()}
    ok = {n: (q[n] == y).astype(float) for n in q.files if n not in ('label', 'video') and not n.startswith('sel_')}
    ok['fixed_k5'] = ok['unif_k5']
    out = {'n': len(y), 'n_classes': len(np.unique(y)), 'full': round(100 * float(ok['full_k8'].mean()), 2)}
    for k in KS:
        P = np.mean([ok[f'px_k{k}_s{s}'] for s in ss.SEEDS], 0)
        w = g['scorer']['px'] / (c[k + 1] - c[k])
        refs = {'fixed': ok[f'fixed_k{k}'], 'fixed_eqG': (1 - w) * ok[f'fixed_k{k}'] + w * ok[f'fixed_k{k + 1}'],
                'unif': ok[f'unif_k{k}'], 'motion': ok[f'motion_k{k}'], 'full': ok['full_k8']}
        o = out[f'K{k}'] = {'px': round(100 * float(P.mean()), 2), **{n: round(100 * float(b.mean()), 2) for n, b in refs.items()}}
        for n, b in refs.items():
            d = P - b
            per = np.array([d[y == v].mean() for v in np.unique(y)])
            bb = per[np.random.default_rng(0).integers(0, len(per), (4000, len(per)))].mean(1)
            o[f'px-{n}'] = {'CI95': ci(d), 'CI97.5': ci(d, 97.5, n=10000), 'class_CI95': np.round(100 * np.percentile(bb, [2.5, 97.5]), 2).tolist(),
                            'classes_px_above': int((per > 0).sum()), 'classes_px_below': int((per < 0).sum())}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(a.out, 'analysis.json'), 'w'), indent=1)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['run', 'make-ref', 'check', 'analyze'])
    for q_ in ('--list', '--videos', '--rest', '--json', '--e031', '--e033', '--out'):
        p.add_argument(q_)
    p.add_argument('--ref', help='X0_ref.csv written by make-ref')
    p.add_argument('--workers', type=int, default=1)
    a_ = p.parse_args()
    {'run': run, 'make-ref': make_ref, 'check': check, 'analyze': analyze}[a_.what](a_)
