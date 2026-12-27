"""E033: train the input-level segment scorers and compare them with fixed / uniform selection at equal GFLOPs.

    python ssv2_input_select.py --table <E033>/table.npz --px <px.npy> --e031 <E031>/table.npz --cost <cost.json> --out <dir>

Criteria W0-W4: research/09_ssv2_chon_tu_dau_vao.md (written before the run). Scorers: px (primary, small CNN on 56 x 56
frames + frame differences), emb (GTIM on patch embeddings), b4* (diagnostic, GTIM on E031 block-4 descriptors). Loss
(ranknet / subset) and epoch are chosen on a held-out 10% of the pool; 3 seeds; test videos only in the final table.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gtim as gt  # noqa: E402
from ssv2_select_analyze import ci, lookup, marginal, top_sets  # noqa: E402

T, SEEDS, EPOCHS, BATCH, LR, WD = 8, (0, 1, 2), 40, 64, 1e-3, 1e-2
LOSSES = ('ranknet', 'subset')


class PixelScorer(nn.Module):
    """uint8 frames [B, 16, 3, 56, 56] -> scores [B, 8]. Per tubelet: 2 frames + 2 differences to the previous frame."""

    def __init__(self, c=32, hid=128):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(12, c, 5, 2, 2), nn.GroupNorm(8, c), nn.GELU(),
                                 nn.Conv2d(c, 2 * c, 3, 2, 1), nn.GroupNorm(8, 2 * c), nn.GELU(),
                                 nn.Conv2d(2 * c, hid, 3, 2, 1), nn.GroupNorm(8, hid), nn.GELU())
        self.pos = nn.Parameter(torch.zeros(1, T, 2 * hid))
        self.gtim = gt.GTIM(in_dim=2 * hid, hid=hid)

    def forward(self, x):
        b = x.size(0)
        x = x.float() / 127.5 - 1
        d = x - torch.cat([x[:, :1], x[:, :-1]], 1)
        h = self.cnn(torch.cat([x.reshape(b * T, 6, *x.shape[-2:]), 4 * d.reshape(b * T, 6, *x.shape[-2:])], 1))
        f = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1).view(b, T, -1)
        return self.gtim(f + self.pos)


def augment(x):
    """Random shift (<= 4 px) and horizontal flip per video: segment importance is assumed invariant to both."""
    b = x.size(0)
    x = F.pad(x.float().flatten(1, 2), (4, 4, 4, 4), mode='replicate')
    i, j, fl = (torch.randint(0, 9, (b,)).tolist(), torch.randint(0, 9, (b,)).tolist(), (torch.rand(b) < 0.5).tolist())
    x = torch.stack([(q.flip(-1) if f else q)[:, r:r + 56, c:c + 56] for q, r, c, f in zip(x, i, j, fl)])
    return x.view(b, 16, 3, 56, 56)


def scores(m, X, idx, dev):
    m.eval()
    with torch.no_grad():
        return np.concatenate([m(torch.as_tensor(X[idx[i:i + 128]], device=dev).float()).cpu().numpy()
                               for i in range(0, len(idx), 128)])


def train(kind, X, u, lp, sets, k, seed, loss_name, po, dev):
    lut, rng = lookup(sets), np.random.default_rng(seed)
    torch.manual_seed(seed)
    perm = po[rng.permutation(len(po))]
    nv = round(0.1 * len(po))
    va, tr = perm[:nv], perm[nv:]
    m = (PixelScorer() if kind == 'px' else gt.GTIM()).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    S = torch.as_tensor(sets, device=dev)
    best = None
    for ep in range(1, EPOCHS + 1):
        m.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), BATCH):
            j = order[i:i + BATCH]
            x = torch.as_tensor(X[j], device=dev)
            s = m(augment(x) if kind == 'px' else x.float())
            if loss_name == 'ranknet':
                loss = gt.ranknet_loss(s, torch.as_tensor(u[j], device=dev).float())
            else:                                      # maximise E[p(full prediction)] under softmax over subsets
                pi = s[:, S].sum(2).softmax(1)
                loss = -(pi * torch.as_tensor(lp[j], device=dev).float().exp()).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        v = float(lp[va, top_sets(scores(m, X, va, dev), k, lut)].mean())
        if best is None or v > best[0]:
            best = (v, ep, {a: b.detach().clone() for a, b in m.state_dict().items()})
    m.load_state_dict(best[2])
    return m, best[0], best[1]


def main():
    p = argparse.ArgumentParser()
    for q in ('--table', '--px', '--e031', '--cost', '--out'):
        p.add_argument(q, required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    z, r = dict(np.load(a.table)), np.load(a.e031)
    te, y, full = r['is_test'], r['label'], r['full_logits'].argmax(1)
    N = len(y)
    po, ti = np.where(~te)[0], np.where(te)[0]
    feats = {'px': np.load(a.px, mmap_mode='r'), 'emb': z['desc_emb'], 'b4*': r['desc']}
    cost = json.load(open(a.cost))
    g, sc = {int(k): v for k, v in cost['input'].items()}, cost['scorer']
    full_ok = (full == y).astype(float)
    curve = {k + 1: (r['input_unif_pred'][:, k] == y).astype(float) for k in range(7)}
    curve[8] = full_ok
    rows, S = [], {'n_test': int(te.sum()), 'fixed': {}, 'train': {}, 'loss_choice': {}, 'equal_gflops': {}}
    tabs = {}
    for k in (2, 3, 4):
        sets = z[f'sets_k{k}']
        lut, ok, tch = lookup(sets), (z[f'pred_k{k}'] == y[:, None]).astype(float), z[f'tch_k{k}']
        unif = tuple(sorted({int((j + 0.5) * T / k) for j in range(k)}))
        tabs[k] = (sets, lut, ok, tch, int(tch[po].mean(0).argmax()), lut[unif])
        curve[k] = ok[:, tabs[k][4]]                        # strongest cheap baseline at K = 2..4; uniform at K >= 5
        S['fixed'][k] = sets[tabs[k][4]].tolist()
    for k in (2, 3, 4):
        sets, lut, ok, tch, fx, un = tabs[k]
        at = lambda i: ok[np.arange(N), i]  # noqa: E731
        C = {'unif': ok[:, un], 'fixed': ok[:, fx], 'rand': ok.mean(1), 'motion': at(top_sets(r['motion'], k, lut)),
             'oracle_add*': at(top_sets(marginal(tch, sets), k, lut)), 'oracle_tch*': at(tch.argmax(1)),
             'oracle_gt*': at(z[f'gt_k{k}'].argmax(1))}
        G, shuf = {n: g[k] for n in C}, {}
        u = marginal(tch, sets)
        for kind, X in feats.items():
            val, runs = {}, {}
            for ln in LOSSES:
                out = [train(kind, X, u, tch, sets, k, sd, ln, po, dev) for sd in SEEDS]
                val[ln] = float(np.mean([o[1] for o in out]))
                runs[ln] = out
            ln = max(val, key=val.get)
            S['loss_choice'][f'{kind}_k{k}'] = {'picked': ln, 'val_logp': val}
            acc, sh = np.zeros(N), np.zeros(N)
            for sd, (m, v, ep) in zip(SEEDS, runs[ln]):
                s = np.zeros((N, T), np.float32)
                s[ti] = scores(m, X, ti, dev)
                i = top_sets(s, k, lut)
                acc += at(i) / len(SEEDS)
                rng = np.random.default_rng(100 + sd)
                for _ in range(100):
                    q = i.copy(); q[ti] = i[ti][rng.permutation(len(ti))]
                    sh += at(q) / (100 * len(SEEDS))
                stem = f'{kind.strip("*")}_k{k}_s{sd}'
                torch.save(m.state_dict(), os.path.join(a.out, stem + '.pt'))
                np.save(os.path.join(a.out, stem + '_test_scores.npy'), s[ti])
                S['train'][stem] = {'loss': ln, 'epoch': ep, 'val_logp': v, 'test_top1': round(100 * float(at(i)[ti].mean()), 2),
                                    'n_sets_used': int(len(set(i[ti].tolist())))}
            C[kind], shuf[kind], G[kind] = acc, sh, g[k] + sc.get(kind, 0.0)
        for n, c in C.items():
            row = {'K': k, 'selector': n, 'diagnostic': n.endswith('*'), 'gflops': round(G[n], 3), 'top1': round(100 * float(c[ti].mean()), 2)}
            refs = {'unif': C['unif'], 'fixed': C['fixed']}
            if G[n] > g[k]:
                w = (G[n] - g[k]) / (g[k + 1] - g[k])
                refs['fixed_eqG'] = (1 - w) * curve[k] + w * curve[k + 1]
                S['equal_gflops'][f'{n}_k{k}'] = f'{1 - w:.4f} x K{k} + {w:.4f} x K{k + 1}'
            if n in shuf:
                refs['shuffled'] = shuf[n]
            for q, b in refs.items():
                if q != n:
                    d = (c - b)[ti]
                    row[f'vs_{q}'], row[f'vs_{q}_lo95'], row[f'vs_{q}_hi95'] = ci(d)
                    _, row[f'vs_{q}_lo98.33'], row[f'vs_{q}_hi98.33'] = ci(d, 100 - 5 / 3, n=10000)
            d = (c - C['fixed'])[ti]
            if n != 'fixed':
                u_, per = np.unique(y[ti]), None
                per = np.array([d[y[ti] == q].mean() for q in u_])
                rb = np.random.default_rng(0)
                bb = per[rb.integers(0, len(per), (4000, len(per)))].mean(1)
                row['vs_fixed_class_lo95'], row['vs_fixed_class_hi95'] = (round(100 * float(q), 2) for q in np.percentile(bb, [2.5, 97.5]))
                row['classes_above_fixed'] = int((per > 0).sum())
            row['vs_full'] = ci((c - full_ok)[ti])[0]
            rows.append(row)
            print(k, f'{n:12s}', row['top1'], *[(q, row[f'vs_{q}'], row[f'vs_{q}_lo98.33'], row[f'vs_{q}_hi98.33'])
                                              for q in ('unif', 'fixed', 'fixed_eqG', 'shuffled') if f'vs_{q}' in row], flush=True)
    keys = list(dict.fromkeys(q for x in rows for q in x))
    with open(os.path.join(a.out, 'select_table.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    json.dump(S, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
    print(json.dumps({q: S[q] for q in ('fixed', 'loss_choice', 'equal_gflops')}, indent=1))


if __name__ == '__main__':
    main()
