"""E031 analysis + E032 learned GTIM, from the exhaustive subset table of ssv2_vmae_subsets.py (no backbone forward).

    python ssv2_select_analyze.py --table <E031>/table.npz --out <E032 dir> [--gflops gflops.json]

Criteria V0-V5: research/08_ssv2_chon_frame_theo_noi_dung.md (written before the run). GTIM architecture, loss and
hyper-parameters are those of E023 (gtim.GTIM, ranknet_loss, 40 epochs, batch 64, AdamW 1e-3 / 1e-4, cosine); 3 seeds; one model
per K. Target u_t = mean log p over the subsets that contain tubelet t minus the mean over those that do not, log p of
the full-model prediction (tch, label-free) or of the true label (sup, diagnostic). Epoch = best mean log p of the
selected subset on a held-out 10% of the pool. Test videos are only used for the final table.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gtim as gt  # noqa: E402

T = 8
SEEDS = (0, 1, 2)
EPOCHS, BATCH, LR, WD, VAL_FRAC = 40, 64, 1e-3, 1e-4, 0.1


def lookup(sets):
    return {tuple(s): i for i, s in enumerate(sets.tolist())}


def top_sets(score, k, lut):
    """score [N, T] -> subset index of its Top-K (stable: earlier tubelet wins ties)."""
    o = np.sort(np.argsort(-score, 1, kind='stable')[:, :k], 1)
    return np.array([lut[tuple(r)] for r in o.tolist()])


def marginal(lp, sets):
    """lp [N, S] -> u [N, T]: mean over subsets with t minus mean over subsets without t."""
    m = np.zeros((len(sets), T), np.float32)
    m[np.arange(len(sets))[:, None], sets] = 1
    return lp @ (m / m.sum(0) - (1 - m) / (1 - m).sum(0))


def train(desc, u, lp, sets, k, seed, dev):
    lut = lookup(sets)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    perm = rng.permutation(len(desc))
    nv = round(VAL_FRAC * len(desc))
    va, tr = perm[:nv], perm[nv:]
    X, U = torch.tensor(desc, device=dev).float(), torch.tensor(u, device=dev).float()
    m = gt.GTIM().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best, log = None, []
    for ep in range(1, EPOCHS + 1):
        m.train()
        order, tot = rng.permutation(tr), 0.0
        for i in range(0, len(order), BATCH):
            j = torch.tensor(order[i:i + BATCH], device=dev)
            loss = gt.ranknet_loss(m(X[j]), U[j])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(j)
        sched.step()
        m.eval()
        with torch.no_grad():
            s = m(X[torch.tensor(va, device=dev)]).cpu().numpy()
        v = float(lp[va, top_sets(s, k, lut)].mean())
        rho = float(np.mean([np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1] for a, b in zip(s, u[va])]))
        log.append({'epoch': ep, 'train_loss': tot / len(order), 'val_logp': v, 'val_spearman': rho})
        if best is None or v > best[0]:
            best = (v, ep, {a: b.detach().clone() for a, b in m.state_dict().items()}, rho)
    m.load_state_dict(best[2])
    m.eval()
    return m, {'best_epoch': best[1], 'val_logp': best[0], 'val_spearman': best[3], 'log': log}


def ci(d, level=95, n=2000, seed=0):
    r = np.random.default_rng(seed)
    b = np.array([d[r.integers(0, len(d), len(d))].mean() for _ in range(n)])
    q = (100 - level) / 2
    return [round(100 * float(v), 2) for v in (d.mean(), *np.percentile(b, [q, 100 - q]))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--table', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--gflops', help='json: {"internal": {K: GFLOPs}, "input": {K: GFLOPs}} (K = 8: full model)')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    z = dict(np.load(a.table))
    te, y = z['is_test'], z['label']
    po = ~te
    full = (z['full_logits'].argmax(1) == y).astype(float)
    inp = {k + 1: (z['input_unif_pred'][:, k] == y).astype(float) for k in range(T - 1)}
    inp[T] = full
    desc = z['desc'].astype(np.float32)
    tf = gt.gtim_tf_score(torch.tensor(desc)).numpy()
    gf = json.load(open(a.gflops)) if a.gflops else None
    rows, summary = [], {'n_test': int(te.sum()), 'n_pool': int(po.sum()), 'full_top1_test': round(100 * full[te].mean(), 2),
                         'full_top1_pool': round(100 * full[po].mean(), 2), 'fixed': {}, 'gtim': {}, 'freq': {},
                         'input_unif_top1_test': {k: round(100 * float(v[te].mean()), 2) for k, v in inp.items()}}
    for k in (2, 4):
        sets = z[f'sets_k{k}']
        lut, ok = lookup(sets), (z[f'pred_k{k}'] == y[:, None]).astype(float)
        tch, gl = z[f'tch_k{k}'], z[f'gt_k{k}']
        n = len(y)
        const = lambda s: np.full(n, lut[tuple(int(v) for v in s)])  # noqa: E731
        unif = sorted({int((j + 0.5) * T / k) for j in range(k)})
        sel = {'unif': const(unif), 'ends': const(np.round(np.linspace(0, T - 1, k)).astype(int)),
               'fixed': np.full(n, tch[po].mean(0).argmax()), 'fixed_acc*': np.full(n, ok[po].mean(0).argmax()),
               'motion': top_sets(z['motion'], k, lut), 'gtim_tf': top_sets(tf, k, lut),
               'oracle_add*': top_sets(marginal(tch, sets), k, lut), 'oracle_tch*': tch.argmax(1), 'oracle_gt*': gl.argmax(1)}
        summary['fixed'][k] = {s: sets[sel[s][0]].tolist() for s in ('unif', 'ends', 'fixed', 'fixed_acc*')}
        C = {s: ok[np.arange(n), i] for s, i in sel.items()}
        C['rand'] = ok.mean(1)
        for name, lp in (('gtim_tch', tch), ('gtim_sup*', gl)):
            u, runs = marginal(lp, sets), []
            for sd in SEEDS:
                m, log = train(desc[po], u[po], lp[po], sets, k, sd, dev)
                with torch.no_grad():
                    s = m(torch.tensor(desc, device=dev)).cpu().numpy()
                i = top_sets(s, k, lut)
                runs.append(ok[np.arange(n), i])
                stem = f'{name.strip("*")}_k{k}_s{sd}'
                gt.save(os.path.join(a.out, stem + '.pt'), m.cpu(), {'exp_id': 'E032', 'k': k, 'target': name, 'seed': sd})
                np.save(os.path.join(a.out, stem + '_scores.npy'), s)
                summary['gtim'][stem] = {**{q: v for q, v in log.items() if q != 'log'}, 'final_train_loss': log['log'][-1]['train_loss'],
                                         'test_top1': round(100 * float(runs[-1][te].mean()), 2),
                                         'n_distinct_sets_test': int(len(set(i[te].tolist()))),
                                         'most_common_set_share_test': round(float(np.bincount(i[te]).max() / te.sum()), 3)}
            C[name] = np.mean(runs, 0)                                # expected correctness over seeds
        if gf:
            g, ks = gf['internal'][str(k)], sorted(inp)
            gi = [gf['input'][str(q)] for q in ks]
            hi = int(np.searchsorted(gi, g)); w = (g - gi[hi - 1]) / (gi[hi] - gi[hi - 1])
            base = (1 - w) * inp[ks[hi - 1]] + w * inp[ks[hi]]
            summary.setdefault('uniform_input_mix', {})[k] = f'{1 - w:.2f} x K{ks[hi - 1]} + {w:.2f} x K{ks[hi]} at {g:.2f} GFLOPs'
            C['uniform_input'] = base
        for s, c in C.items():
            c = c[te]
            r = {'K': k, 'selector': s, 'diagnostic': s.endswith('*'), 'top1': round(100 * float(c.mean()), 2)}
            for ref in ('unif', 'fixed', 'rand', 'uniform_input'):
                if ref in C and ref != s:
                    r[f'vs_{ref}'], r[f'vs_{ref}_lo95'], r[f'vs_{ref}_hi95'] = ci(c - C[ref][te])
                    if ref in ('unif', 'fixed'):
                        _, r[f'vs_{ref}_lo97.5'], r[f'vs_{ref}_hi97.5'] = ci(c - C[ref][te], 97.5)
            r['vs_full'], r['vs_full_lo95'], r['vs_full_hi95'] = ci(c - full[te])
            rows.append(r)
            print(k, f'{s:14s}', r['top1'], '| unif', [r.get(q) for q in ('vs_unif', 'vs_unif_lo95', 'vs_unif_hi95')],
                  '| fixed', [r.get(q) for q in ('vs_fixed', 'vs_fixed_lo95', 'vs_fixed_hi95')], '| full', r['vs_full'])
        summary['freq'][k] = {s: np.bincount(sets[sel[s][te]].ravel(), minlength=T).tolist()
                              for s in ('motion', 'gtim_tf', 'oracle_add*', 'oracle_tch*')}
    keys = list(dict.fromkeys(q for r in rows for q in r))
    with open(os.path.join(a.out, 'select_table.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    json.dump(summary, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
