"""E031 (GPU): frozen VideoMAE-B SSv2, keep K of 8 tubelets before block L, EVERY subset evaluated for every video.

    python ssv2_vmae_subsets.py --data data/ssv2_e029 --test-list <E029_ssv2_pairs.txt> --out <dir> [--limit 64]

Each video is decoded once (same 16 segment-centre frames and preprocessing as E030, order_probe.SegmentClips). Blocks
1..L-1 run once on 8 tubelets x 196 tokens; blocks L..12 run for each subset. Stored per video and subset: prediction
and log-probability of the full-model prediction (tch) and of the true label (gt), so any selector is a table lookup.
Also stored: tubelet descriptors at the input of block L, pixel motion per tubelet, and the `unif` sets of K = 1..8
removed before block 1 (uniform-input). Chunked output, resumable. Pool = all videos not in --test-list.
"""
import argparse
import glob
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import order_probe as op  # noqa: E402

T, P, N_BLOCKS = 8, 196, 12
KS = (2, 4)


def subsets(k):
    return np.array(list(itertools.combinations(range(T), k)))


def unif_set(k):
    """Centres floor((j + 0.5) T / k), as temporal_reduce / gtim.unif_overlap."""
    return np.array(sorted({int((j + 0.5) * T / k) for j in range(k)}))


class VMAE:
    """Block-level access to the HF model; run(embed(x), 0, 12) must equal the official forward."""

    def __init__(self, device='cuda'):
        from transformers import VideoMAEForVideoClassification
        self.m = VideoMAEForVideoClassification.from_pretrained(
            op.VIDEOMAE_REPO, revision=op.VIDEOMAE_REVISION, use_safetensors=False).to(device).eval()
        self.layers = self.m.videomae.encoder.layer
        assert len(self.layers) == N_BLOCKS and self.m.config.use_mean_pooling and self.m.fc_norm is not None
        self.device = device

    def embed(self, x):
        h = self.m.videomae.embeddings(x, None)
        assert h.shape[1:] == (T * P, 768), h.shape
        return h

    def run(self, h, a, b):
        for blk in self.layers[a:b]:
            h = blk(h)
            h = h[0] if isinstance(h, tuple) else h
        return h

    def head(self, h):
        return self.m.classifier(self.m.fc_norm(h.mean(1))).float()


def keep(h, sets):
    """h [B, T*P, D], sets [S, K] -> [B*S, K*P, D] (time order and original positional embedding kept)."""
    b, _, d = h.shape
    g = h.view(b, T, P, d)[:, torch.as_tensor(sets, device=h.device)]
    return g.reshape(b * len(sets), sets.shape[1] * P, d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--test-list', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--layer', type=int, default=4, help='cut before this block (1-based)')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--sub-batch', type=int, default=64, help='videos x subsets per forward at K = 2 (scaled by 2 / K)')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, 'chunks'), exist_ok=True)
    vm = VMAE()
    id2label = vm.m.config.id2label
    key = {op.norm_name(v): int(k) for k, v in id2label.items()}
    man = json.load(open(os.path.join(a.data, 'subset_manifest.json'), encoding='utf-8'))
    cls = {op.norm_name(c) for c in man['per_class']}
    assert len(cls) == 24 and cls <= set(key)
    js = glob.glob(os.path.join(a.data, 'labels', '*validation*.json'))[0]
    items = sorted((v['id'] + '.webm', key[op.norm_name(v['template'])]) for v in json.load(open(js, encoding='utf-8'))
                   if op.norm_name(v['template']) in cls)
    assert len(items) == man['n_written']
    test = {line.split()[0] for line in open(a.test_list) if line.strip()}
    assert test <= {f for f, _ in items}
    items = sorted((x for x in items if x[0] in test)) + sorted((x for x in items if x[0] not in test))
    if a.limit:
        items = items[:a.limit]
    ann = os.path.join(a.out, 'videos.txt')
    open(ann, 'w').write(''.join(f'{f} {y}\n' for f, y in items))
    ds = op.SegmentClips(ann, os.path.join(a.data, 'videos'), 2 * T, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    done = {os.path.basename(f) for f in glob.glob(os.path.join(a.out, 'chunks', '*.npz'))}
    starts = [s for s in range(0, len(items), a.batch_size) if f'{s:06d}.npz' not in done]
    batches = [list(range(s, min(s + a.batch_size, len(items)))) for s in starts]
    loader = torch.utils.data.DataLoader(ds, batch_sampler=batches, num_workers=a.workers)
    sets = {k: subsets(k) for k in KS}
    L = a.layer - 1
    amp = lambda: torch.autocast('cuda', dtype=torch.float16)  # noqa: E731
    t0, n, parity = time.time(), 0, None
    with torch.no_grad():
        for s, (x, y, idx) in zip(starts, loader):
            x, y = x.to('cuda'), y.to('cuda')
            b = len(y)
            with amp():
                e = vm.embed(x)
                h = vm.run(e, 0, L)
                full = vm.head(vm.run(h, L, N_BLOCKS))
                if parity is None:
                    ref = vm.m(pixel_values=x).logits.float()
                    parity = float((ref - full).abs().max())
                    allk = vm.head(vm.run(keep(h, np.arange(T)[None]), L, N_BLOCKS))
                    print('PARITY max|official - split| %.2e, keep-all %.2e' % (parity, float((allk - full).abs().max())))
                    assert parity < 1e-3
            yh = full.argmax(1)
            fr = h.float().view(b, T, P, -1)
            pad = torch.cat([fr[:, :1], fr], 1)
            rec = {'idx': idx.numpy(), 'label': y.cpu().numpy(), 'full_logits': full.cpu().numpy(),
                   'desc': torch.cat([fr.mean(2), (pad[:, 1:] - pad[:, :-1]).abs().mean(2)], -1).half().cpu().numpy()}
            d = (x[:, 1:] - x[:, :-1]).abs().mean((2, 3, 4))                  # 15 frame differences
            d = torch.cat([d[:, :1], d], 1).view(b, T, 2)                     # difference to the previous frame
            rec['motion'] = d.mean(2).cpu().numpy()

            def score(z, S):
                lp = torch.log_softmax(z, -1).view(b, S, -1)
                g = lambda c: lp.gather(2, c[:, None, None].expand(-1, S, 1))[..., 0].cpu().numpy()  # noqa: E731
                return lp.argmax(2).cpu().numpy().astype(np.int16), g(yh), g(y)

            for k in KS:
                zs, sb = [], max(1, int(a.sub_batch * 2 / k) // b)
                for i in range(0, len(sets[k]), sb):
                    with amp():
                        zs.append(vm.head(vm.run(keep(h, sets[k][i:i + sb]), L, N_BLOCKS)).view(b, -1, full.size(1)))
                z = torch.cat(zs, 1)
                rec[f'pred_k{k}'], rec[f'tch_k{k}'], rec[f'gt_k{k}'] = score(z.reshape(-1, z.size(-1)), len(sets[k]))
            inp = []
            for k in range(1, T):
                with amp():
                    inp.append(vm.head(vm.run(keep(e, unif_set(k)[None]), 0, N_BLOCKS)))
            rec['input_unif_pred'] = torch.stack(inp, 1).argmax(2).cpu().numpy().astype(np.int16)   # K = 1..7
            tmp = os.path.join(a.out, 'chunks', f'{s:06d}.tmp.npz')
            np.savez(tmp, **rec)
            os.replace(tmp, os.path.join(a.out, 'chunks', f'{s:06d}.npz'))
            n += b
            if (n // b) % 25 == 0:
                print(f'[{n}/{sum(map(len, batches))}] {time.time() - t0:.0f}s', flush=True)
    wall = time.time() - t0
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(a.out, 'chunks', '[0-9]*[0-9].npz')))]
    z = {k: np.concatenate([q[k] for q in parts]) for k in parts[0].files}
    assert (z['idx'] == np.arange(len(items))).all()
    np.savez_compressed(os.path.join(a.out, 'table.npz'), video=np.array([f for f, _ in items]),
                        is_test=np.array([f in test for f, _ in items]), **{f'sets_k{k}': sets[k] for k in KS}, **z)
    te = np.array([f in test for f, _ in items])
    meta = {'exp_id': 'E031', 'model': f'{op.VIDEOMAE_REPO}@{op.VIDEOMAE_REVISION}', 'cut_before_block': a.layer,
            'n_videos': len(items), 'n_test': int(te.sum()), 'parity_max_abs': parity,
            'top1_174_test_full': round(100 * float((z['full_logits'].argmax(1) == z['label'])[te].mean()), 2),
            'wall_time_s_this_run': round(wall, 1), 'n_videos_this_run': n, 'batch_size': a.batch_size,
            'precision': 'fp16 autocast', 'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
            'peak_mem_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), 'command': ' '.join(sys.argv)}
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
