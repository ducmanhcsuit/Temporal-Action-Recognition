"""E033 (GPU): frozen VideoMAE-B SSv2, keep K of 8 tubelets BEFORE block 1, every subset of K = 2, 3, 4 for every video.

    python ssv2_input_subsets.py --e031 <E031 dir> --data data/ssv2_e029 --px data/ssv2_e033_px.npy --out <dir> [--limit 64]

Same videos, order, frames and preprocessing as E031 (its videos.txt / table.npz give the order, labels and the
full-model predictions used as the label-free target). Also stores the tubelet descriptor of the patch embedding and a
56 x 56 uint8 copy of the 16 frames (--px, under data/: SSv2 frames must not be committed). Resumable.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import order_probe as op  # noqa: E402
import ssv2_vmae_subsets as sv  # noqa: E402

KS = (2, 3, 4)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--e031', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--px', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--sub-batch', type=int, default=64, help='sequences per forward at K = 2 (scaled by 2 / K)')
    p.add_argument('--workers', type=int, default=1, help='each worker loads its own torch: ~GBs of host memory')
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, 'chunks'), exist_ok=True)
    ref = np.load(os.path.join(a.e031, 'table.npz'))
    yhat, label, iu = ref['full_logits'].argmax(1), ref['label'], ref['input_unif_pred']
    ds = op.SegmentClips(os.path.join(a.e031, 'videos.txt'), os.path.join(a.data, 'videos'), 2 * sv.T, MEAN, STD)
    assert [f for f, _ in ds.items] == ref['video'].tolist() and [y for _, y in ds.items] == label.tolist()
    n_all = min(a.limit or len(ds), len(ds))
    shape = (n_all, 2 * sv.T, 3, 56, 56)
    if os.path.exists(a.px):
        px = np.lib.format.open_memmap(a.px, mode='r+')
        assert px.shape == shape
    else:
        assert not glob.glob(os.path.join(a.out, 'chunks', '*.npz')), 'chunks exist but the pixel cache is gone'
        px = np.lib.format.open_memmap(a.px, mode='w+', dtype=np.uint8, shape=shape)
    vm, sets = sv.VMAE(), {k: sv.subsets(k) for k in KS}
    done = {os.path.basename(f) for f in glob.glob(os.path.join(a.out, 'chunks', '*.npz'))}
    starts = [s for s in range(0, n_all, a.batch_size) if f'{s:06d}.npz' not in done]
    batches = [list(range(s, min(s + a.batch_size, n_all))) for s in starts]
    loader = torch.utils.data.DataLoader(ds, batch_sampler=batches, num_workers=a.workers)
    mean, std = (torch.tensor(v, device='cuda').view(1, 3, 1, 1) for v in (MEAN, STD))
    t0, n = time.time(), 0
    with torch.no_grad():
        for s, (x, y, idx) in zip(starts, loader):
            x, b, i0 = x.to('cuda'), len(y), idx.numpy()
            small = torch.nn.functional.adaptive_avg_pool2d(x.flatten(0, 1), 56) * std + mean
            px[i0] = (small * 255).round().clamp(0, 255).byte().view(b, -1, 3, 56, 56).cpu().numpy()
            rec = {'idx': i0}
            with torch.autocast('cuda', dtype=torch.float16):
                e = vm.embed(x)
            fr = e.float().view(b, sv.T, sv.P, -1)
            pad = torch.cat([fr[:, :1], fr], 1)
            rec['desc_emb'] = torch.cat([fr.mean(2), (pad[:, 1:] - pad[:, :-1]).abs().mean(2)], -1).half().cpu().numpy()
            for k in KS:
                zs, sb = [], max(1, int(a.sub_batch * 2 / k) // b)
                for i in range(0, len(sets[k]), sb):
                    with torch.autocast('cuda', dtype=torch.float16):
                        zs.append(vm.head(vm.run(sv.keep(e, sets[k][i:i + sb]), 0, sv.N_BLOCKS)).view(b, -1, 174))
                lp = torch.log_softmax(torch.cat(zs, 1), -1)
                rec[f'pred_k{k}'] = lp.argmax(2).cpu().numpy().astype(np.int16)
                for name, c in (('tch', yhat[i0]), ('gt', label[i0])):
                    c = torch.as_tensor(c, device='cuda').long()[:, None, None].expand(-1, lp.size(1), 1)
                    rec[f'{name}_k{k}'] = lp.gather(2, c)[..., 0].cpu().numpy()
            px.flush()
            tmp = os.path.join(a.out, 'chunks', f'{s:06d}.tmp.npz')
            np.savez(tmp, **rec)
            os.replace(tmp, os.path.join(a.out, 'chunks', f'{s:06d}.npz'))
            n += b
            if (n // b) % 25 == 0:
                print(f'[{n}/{sum(map(len, batches))}] {time.time() - t0:.0f}s', flush=True)
    wall = time.time() - t0
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(a.out, 'chunks', '[0-9]*[0-9].npz')))]
    z = {k: np.concatenate([q[k] for q in parts]) for k in parts[0].files}
    assert (z['idx'] == np.arange(n_all)).all()
    agree = {}
    for k in KS:
        j = [tuple(r) for r in sets[k].tolist()].index(tuple(sv.unif_set(k).tolist()))
        agree[k] = round(100 * float((z[f'pred_k{k}'][:, j] == iu[:n_all, k - 1]).mean()), 2)
    meta = {'exp_id': 'E033', 'model': f'{op.VIDEOMAE_REPO}@{op.VIDEOMAE_REVISION}', 'cut_before_block': 1, 'n_videos': n_all,
            'W0_unif_pred_agreement_with_E031_pct': agree, 'wall_time_s_this_run': round(wall, 1), 'n_videos_this_run': n,
            'precision': 'fp16 autocast', 'batch_size': a.batch_size, 'device': torch.cuda.get_device_name(0),
            'torch': torch.__version__, 'peak_mem_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
            'command': ' '.join(sys.argv)}
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    print(json.dumps(meta, indent=1))
    assert min(agree.values()) >= 99, 'GATE W0 FAILED'
    np.savez_compressed(os.path.join(a.out, 'table.npz'), **{f'sets_k{k}': sets[k] for k in KS}, **z)


if __name__ == '__main__':
    main()
