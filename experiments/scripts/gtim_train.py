"""E023 (CPU or GPU, minutes): train the learned GTIM frame scorer on the gtim_cache.py cache, one model per layer x target.

    python gtim_train.py --cache ucf101_train_pool.npz --layer 4 --target tch --out gtim_L4_tch.pt [--epochs 40]

Frozen TC-CLIP, only GTIM is trained. Target (gtim.py docstring): u_t = log softmax(frame_logits_t)[c],
  tch  c = full-model prediction (label-free -> compatible with the zero-shot protocol: no UCF101 label is used)
  sup  c = true label (DIAGNOSTIC upper bound: uses labels of the UCF101 training groups, NOT zero-shot)
Loss: pairwise RankNet on u (gtim.ranknet_loss). Hyper-parameters are fixed before any evaluation (defaults below) and
are not tuned on dev or test. Model selection: the epoch with the best mean Top-K overlap with the target on a held-out
10% of the pool (K = 15, 12, 8, 4 = ceil(rho * 16) for rho = 0.9, 0.75, 0.5, 0.25).
Also reports, on the same held-out videos, the overlap reached by unif (segment centres), rand, gtim_tf and the
Spearman correlation -> a scorer that does not beat unif/rand here cannot be expected to help in the pruned model.
Outputs: <out> (state_dict + cfg + meta incl. 'layer', 'target') and <out stem>_log.json.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gtim as gt  # noqa: E402

RHOS = (0.9, 0.75, 0.5, 0.25)


def spearman(score, u):
    rs = score.argsort(1).argsort(1).float()
    ru = u.argsort(1).argsort(1).float()
    rs, ru = rs - rs.mean(1, keepdim=True), ru - ru.mean(1, keepdim=True)
    return float(((rs * ru).sum(1) / (rs.norm(dim=1) * ru.norm(dim=1) + 1e-9)).mean())


def evaluate(score, u, T, seed=0):
    ks = [max(1, math.ceil(r * T)) for r in RHOS]
    m = {f'overlap@{k}': gt.topk_overlap(score, u, k) for k in ks}
    m['overlap_mean'] = float(np.mean([m[f'overlap@{k}'] for k in ks]))
    m['spearman'] = spearman(score, u)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', required=True)
    p.add_argument('--layer', type=int, required=True)
    p.add_argument('--target', choices=gt.TARGETS, default='tch')
    p.add_argument('--out', required=True)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--hid', type=int, default=128)
    p.add_argument('--val-frac', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    z = np.load(a.cache)
    cache_meta = json.loads(str(z['meta']))
    desc = torch.from_numpy(z[f'desc_L{a.layer}'].astype(np.float32))          # [N, T, 1536]
    fl = torch.from_numpy(z['frame_logits'].astype(np.float32))                # [N, T, C]
    y = torch.from_numpy(z['label'].astype(np.int64))
    teacher = torch.from_numpy(z['video_logits']).argmax(1)
    tgt = teacher if a.target == 'tch' else y
    u = gt.utilities(fl, tgt)                                                  # [N, T]
    N, T = u.shape
    perm = rng.permutation(N)
    n_val = max(1, int(round(a.val_frac * N)))
    va, tr_ = torch.from_numpy(perm[:n_val]), torch.from_numpy(perm[n_val:])
    dev = torch.device(a.device)
    model = gt.GTIM(in_dim=desc.size(-1), hid=a.hid).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    d_va, u_va = desc[va].to(dev), u[va].to(dev)

    g_rand = torch.Generator().manual_seed(a.seed)
    base = {'unif': {f'overlap@{k}': gt.unif_overlap(u[va], k) for k in [max(1, math.ceil(r * T)) for r in RHOS]},
            'rand': evaluate(torch.rand(n_val, T, generator=g_rand), u[va], T),
            'gtim_tf': evaluate(gt.gtim_tf_score(desc[va]), u[va], T)}
    base['unif']['overlap_mean'] = float(np.mean(list(base['unif'].values())))

    log, best, best_state = [], -1.0, None
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        order = tr_[torch.randperm(len(tr_), generator=torch.Generator().manual_seed(a.seed * 1000 + ep))]
        tot, nb = 0.0, 0
        for i in range(0, len(order), a.batch):
            idx = order[i:i + a.batch]
            loss = gt.ranknet_loss(model(desc[idx].to(dev)), u[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + float(loss), nb + 1
        sched.step()
        model.eval()
        with torch.no_grad():
            m = evaluate(model(d_va).float().cpu(), u_va.cpu(), T)
            m['val_loss'] = float(gt.ranknet_loss(model(d_va), u_va))
        m.update(epoch=ep + 1, train_loss=tot / max(nb, 1))
        log.append(m)
        if m['overlap_mean'] > best:
            best, best_state = m['overlap_mean'], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}), flush=True)
    model.load_state_dict(best_state)
    model = model.cpu().eval()
    best_ep = max(log, key=lambda r: r['overlap_mean'])
    meta = {'exp_id': 'E023', 'layer': a.layer, 'target': a.target,
            'target_note': 'tch = full-model prediction (label-free)' if a.target == 'tch'
            else 'sup = true labels of the train pool (diagnostic, NOT zero-shot)',
            'cache': os.path.abspath(a.cache), 'cache_meta': cache_meta, 'n_train': len(tr_), 'n_val': n_val, 'T': T,
            'params': gt.n_params(model), 'hparams': {k: getattr(a, k) for k in ('epochs', 'batch', 'lr', 'wd', 'hid',
                                                                                  'val_frac', 'seed')},
            'loss': 'pairwise RankNet on z-scored utilities (gtim.ranknet_loss, min_gap 0.1)',
            'selection': 'best mean Top-K overlap on the held-out pool split', 'best_epoch': best_ep['epoch'],
            'val_best': best_ep, 'val_baselines': base, 'train_time_s': round(time.time() - t0, 1)}
    gt.save(a.out, model, meta)
    json.dump({**meta, 'log': log}, open(os.path.splitext(a.out)[0] + '_log.json', 'w'), indent=1)
    print('RESULT', json.dumps({'layer': a.layer, 'target': a.target, 'best_epoch': best_ep['epoch'],
                                'gtim_overlap_mean': round(best_ep['overlap_mean'], 4),
                                'unif': round(base['unif']['overlap_mean'], 4), 'rand': round(base['rand']['overlap_mean'], 4),
                                'gtim_tf': round(base['gtim_tf']['overlap_mean'], 4), 'params': meta['params']}))


if __name__ == '__main__':
    main()
