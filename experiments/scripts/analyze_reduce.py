"""Post-hoc analysis of E006-E008 / E010 (CPU): every reduction config vs uniform-input at the SAME vision GFLOPs (H2).

    python analyze_reduce.py --reduce <E006 test dir> [<E007 test dir> ...] --uniform <E005 dir> \
        --cost cost_E006.json [cost_E007.json ...] --out <dir> [--labels-fixed]

--uniform: folder holding test_uniform_T{4,6,8,12,16}/preds.pkl (E005 layout; for HMDB51 the E010 uniform runs).
Baseline at the config's GFLOPs g = random mixture of the two neighbouring uniform-input frame counts with mean cost g
(linear interpolation of per-video correctness; research/07 section 6.2 uses the same construction).
Vision GFLOPs: fvcore numbers from tcclip_reduce_cost.py (E009) when given, else uniform E003 numbers
(78.50 / 114.61 / 150.97 / 224.73 / 300.32 at 4 / 6 / 8 / 12 / 16 frames) and, for reduced configs, the analytic
estimate 300.32 x budget (flagged 'estimated').
Per config: Top-1, diff vs interpolated uniform (paired bootstrap CI95, 2000 resamples, seed 0; sign-flip p),
diff vs 'none' (16 frames, McNemar exact). H2 reads: diff_vs_uniform_pt >= 1 with CI95 above 0 (research/03).
Outputs: <out>/analysis.csv, <out>/top1_vs_gflops.png (if matplotlib is available).
"""
import argparse
import csv
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ee_common as ec  # noqa: E402

UNIFORM_GFLOPS = {4: 78.50, 6: 114.61, 8: 150.97, 12: 224.73, 16: 300.32}   # E003 / E005 vision, fvcore
HMDB_LABEL_SWAP = {20: 21, 21: 20, 44: 45, 45: 44}


def load_preds(path, fixed):
    p = pickle.load(open(path, 'rb'))
    o = np.argsort(p['video'])
    y = np.asarray(p['label'])[o].astype(int)
    if fixed:
        y = np.array([HMDB_LABEL_SWAP.get(int(c), int(c)) for c in y])
    pred = np.asarray(p['logits'])[o].sum(1).argmax(1)
    return np.array(p['video'])[o], y, pred == y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reduce', nargs='+', required=True)
    ap.add_argument('--uniform', required=True)
    ap.add_argument('--cost', nargs='*', default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--labels-fixed', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gfl = {}
    for c in a.cost:
        for r in json.load(open(c)):
            if r['part'] == 'vision' and r.get('gflops_fvcore'):
                gfl[r['config']] = r['gflops_fvcore']

    uni = []
    for T in sorted(UNIFORM_GFLOPS):
        p = os.path.join(a.uniform, f'test_uniform_T{T}', 'preds.pkl')
        if os.path.exists(p):
            v, y, ok = load_preds(p, a.labels_fixed)
            uni.append((UNIFORM_GFLOPS[T], ok, T, v))
    assert len(uni) >= 2, 'need at least two uniform-input runs'
    vids_ref = uni[0][3]
    assert all((u[3] == vids_ref).all() for u in uni), 'uniform runs cover different videos'
    points = [(g, ok) for g, ok, _, _ in uni]

    rows, plot = [], []
    for d in a.reduce:
        none_ok = None
        if os.path.exists(os.path.join(d, 'none', 'preds.pkl')):
            v, _, none_ok = load_preds(os.path.join(d, 'none', 'preds.pkl'), a.labels_fixed)
            assert (v == vids_ref).all()
        for name in sorted(os.listdir(d)):
            pp = os.path.join(d, name, 'preds.pkl')
            if not os.path.exists(pp) or name == 'none':
                continue
            m = json.load(open(os.path.join(d, name, 'metrics.json')))
            v, y, ok = load_preds(pp, a.labels_fixed)
            assert (v == vids_ref).all(), f'{name}: different videos than the uniform runs'
            if name in gfl:
                g, src = gfl[name], 'fvcore'
            elif 'gflops_vision_est' in m:
                g, src = m['gflops_vision_est'], 'estimated (ViFi-CLIP formula)'
            else:
                g, src = UNIFORM_GFLOPS[16] * m['vision_budget_analytic'], 'estimated (300.32 x budget)'
            w, lo, hi, b = ec.interp_baseline(points, g)
            d_u = ok.astype(float) - b
            pu, lu, hu = ec.bootstrap_mean_ci([d_u])
            row = {'run_dir': d, 'config': name, 'model': m.get('model', 'TC-CLIP'), 'top1': round(100 * ok.mean(), 2),
                   'gflops_vision': round(g, 2), 'gflops_source': src, 'budget_analytic': m.get('vision_budget_analytic'),
                   'uniform_interp_top1': round(100 * b.mean(), 2),
                   'uniform_mix': f'{1 - w:.2f}xT{uni[lo][2]}+{w:.2f}xT{uni[hi][2]}',
                   'diff_vs_uniform_pt': round(100 * pu, 2), 'ci95_lo': round(100 * lu, 2), 'ci95_hi': round(100 * hu, 2),
                   'signflip_p': round(ec.signflip_p([d_u], n_perm=5000), 4)}
            if none_ok is not None:
                lost, gained, pmc = ec.mcnemar_exact(none_ok, ok)
                row.update(diff_vs_none_pt=round(100 * (ok.mean() - none_ok.mean()), 2), mcnemar_vs_none_p=round(pmc, 4))
            rows.append(row)
            plot.append((g, 100 * ok.mean(), name))
    with open(os.path.join(a.out, 'analysis.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot([u[0] for u in uni], [100 * u[1].mean() for u in uni], 'k-o', label='uniform input (T frames)')
        for g, t, n in plot:
            mk = 'x' if '_rand_' in n else ('s' if n.startswith('B_') else ('^' if n.startswith('Aplus') else 'o'))
            ax.scatter(g, t, marker=mk, s=28, alpha=0.8)
        ax.set_xlabel('vision GFLOPs / view (fvcore, 1 MAC = 1 FLOP)')
        ax.set_ylabel('Top-1 (%)')
        ax.set_title('Temporal reduction vs uniform input  (o A, ^ A+, s B, x rand)')
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, 'top1_vs_gflops.png'), dpi=150)
    except ImportError:
        pass
    print(f'{len(rows)} configs -> {os.path.join(a.out, "analysis.csv")}')


if __name__ == '__main__':
    main()
