"""E024-E026 report table (CPU): GTIM vs Uniform Selection vs random vs TC-CLIP at every keep ratio, + cost.

    python gtim_analyze.py --run <E024 test dir> --out <dir> [--cost E025/cost.json] [--uniform-analysis analysis.csv]
                           [--labels-fixed]

Reads <run>/<config>/preds.pkl (configs of gtim_plan.py: G_L{L}_r{rho}_{score}[_s{seed}] + none). Per keep ratio:
  top1 of every score; rand = mean +- std over seeds;
  diff_vs_unif   = score - unif (paired bootstrap CI95 2000x seed 0, exact McNemar)       -> report baseline (2)
  diff_vs_rand   = score - mean over rand seeds of per-video correctness (bootstrap CI95, sign-flip p)
  diff_vs_none   = score - TC-CLIP 16 frames (McNemar)                                       -> report baseline (1)
  diff_vs_uniform_input (+ CI) copied from analyze_reduce.py's analysis.csv when given (same vision GFLOPs).
Cost (E025, tcclip_reduce_cost.py rows): vision / full GFLOPs (fvcore, 1 MAC = 1 FLOP), throughput (view/s) and
peak memory at batch 8, latency (ms / view) at batch 1; overhead of a scorer = its rho = 1.0 config vs none.
No hypothesis is decided here; the pre-registered criteria are in the notebook header.
Outputs: <out>/gtim_table.csv, <out>/gtim_cost.csv, <out>/gtim_summary.json, <out>/gtim_top1_vs_rho.png.
"""
import argparse
import csv
import json
import os
import pickle
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ee_common as ec  # noqa: E402

NAME = re.compile(r'^G_L(\d+)_r([\d.]+)_([a-z_]+?)(?:_s(\d+))?$')


def load(path, fixed):
    p = pickle.load(open(path, 'rb'))
    o = np.argsort(p['video'])
    y = np.asarray(p['label'])[o].astype(int)
    if fixed:
        y = np.array([ec.HMDB_LABEL_SWAP.get(int(c), int(c)) for c in y])
    pred = np.asarray(p['logits'])[o].sum(1).argmax(1)
    return np.array(p['video'])[o], pred == y


def paired(a_ok, b):
    """a_ok bool, b float (expected correctness) -> (diff pt, lo, hi, signflip p)."""
    d = a_ok.astype(float) - b
    pt, lo, hi = ec.bootstrap_mean_ci([d])
    return round(100 * pt, 2), round(100 * lo, 2), round(100 * hi, 2), round(ec.signflip_p([d], n_perm=5000), 4)


def cost_table(rows):
    out = {}
    for r in rows:
        c = out.setdefault(r['config'], {'config': r['config']})
        if r.get('gflops_fvcore') is not None:
            c[f"gflops_{r['part']}"] = r['gflops_fvcore']
        if r.get('throughput_view_per_s') is not None and r['part'] == 'vision':
            b = r.get('batch')
            c[f'throughput_b{b}'] = r['throughput_view_per_s']
            c[f'throughput_std_b{b}'] = r.get('throughput_std')
            c[f'latency_ms_b{b}'] = round(1000.0 / r['throughput_view_per_s'], 2)
            c[f'peak_mem_gb_b{b}'] = r.get('peak_mem_gb')
        if r.get('throughput_view_per_s') is not None and r['part'] == 'full':
            b = r.get('batch')
            c[f'full_throughput_b{b}'] = r['throughput_view_per_s']
            c[f'full_latency_ms_b{b}'] = round(1000.0 / r['throughput_view_per_s'], 2)
    none = out.get('none', {})
    for name, c in out.items():
        m = NAME.match(name)
        if m and float(m.group(2)) == 1.0:          # overhead of the scorer: rho = 1 keeps all frames
            for k in ('gflops_vision', 'latency_ms_b1', 'latency_ms_b8', 'peak_mem_gb_b8'):
                if k in c and k in none:
                    c[f'overhead_{k}'] = round(c[k] - none[k], 3)
                    c[f'overhead_{k}_pct'] = round(100 * (c[k] - none[k]) / none[k], 2) if none[k] else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cost', nargs='*', default=[])
    ap.add_argument('--uniform-analysis', default=None)
    ap.add_argument('--labels-fixed', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = {}
    for name in sorted(os.listdir(a.run)):
        pp = os.path.join(a.run, name, 'preds.pkl')
        if os.path.exists(pp):
            runs[name] = load(pp, a.labels_fixed)
    assert 'none' in runs, 'need the none config'
    vids = runs['none'][0]
    assert all((v == vids).all() for v, _ in runs.values()), 'configs cover different videos'
    none_ok = runs['none'][1]
    uni = {}
    if a.uniform_analysis and os.path.exists(a.uniform_analysis):
        for r in csv.DictReader(open(a.uniform_analysis)):
            uni[r['config']] = r
    cost_rows = [r for c in a.cost if os.path.exists(c) for r in json.load(open(c))]
    costs = cost_table(cost_rows)

    groups = {}
    for name, (_, ok) in runs.items():
        m = NAME.match(name)
        if m:
            layer, rho, score, seed = int(m.group(1)), float(m.group(2)), m.group(3), m.group(4)
            groups.setdefault((layer, rho), {}).setdefault(score, []).append((name, seed, ok))
    rows = []
    for (layer, rho), sc in sorted(groups.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        unif_ok = sc['unif'][0][2] if 'unif' in sc else None
        rand_mean = np.mean([ok.astype(float) for _, _, ok in sc['rand']], axis=0) if 'rand' in sc else None
        rand_top1 = [100 * ok.mean() for _, _, ok in sc.get('rand', [])]
        for score, lst in sorted(sc.items()):
            for name, seed, ok in lst:
                r = {'layer': layer, 'rho': rho, 'final_frames': int(np.ceil(rho * 16)), 'score': score,
                     'seed': seed if seed is not None else '', 'config': name, 'top1': round(100 * ok.mean(), 2),
                     'diagnostic': score.startswith('oracle') or score == 'gtim_sup'}
                if score == 'rand' and rand_top1:
                    r['rand_mean'] = round(float(np.mean(rand_top1)), 2)
                    r['rand_std'] = round(float(np.std(rand_top1, ddof=1)), 2) if len(rand_top1) > 1 else ''
                if unif_ok is not None and score != 'unif':
                    r['diff_vs_unif_pt'], r['unif_ci95_lo'], r['unif_ci95_hi'], _ = paired(ok, unif_ok.astype(float))
                    r['mcnemar_vs_unif_p'] = round(ec.mcnemar_exact(unif_ok, ok)[2], 4)
                if rand_mean is not None and score != 'rand':
                    (r['diff_vs_rand_pt'], r['rand_ci95_lo'], r['rand_ci95_hi'], r['rand_signflip_p']) = paired(ok, rand_mean)
                r['diff_vs_none_pt'] = round(100 * (ok.mean() - none_ok.mean()), 2)
                r['mcnemar_vs_none_p'] = round(ec.mcnemar_exact(none_ok, ok)[2], 4)
                if name in uni:
                    for k in ('gflops_vision', 'gflops_source', 'uniform_interp_top1', 'uniform_mix', 'diff_vs_uniform_pt',
                              'ci95_lo', 'ci95_hi'):
                        r[('uniform_input_' + k) if not k.startswith('gflops') else k] = uni[name].get(k)
                c = costs.get(name, {})
                for k in ('gflops_vision', 'gflops_full', 'throughput_b8', 'latency_ms_b1', 'peak_mem_gb_b8'):
                    if k in c:
                        r[k] = c[k]
                rows.append(r)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(a.out, 'gtim_table.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    if costs:
        ck = list(dict.fromkeys(k for c in costs.values() for k in c))
        with open(os.path.join(a.out, 'gtim_cost.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=ck)
            w.writeheader()
            w.writerows(costs.values())
    summary = {'run': a.run, 'num_videos': int(len(vids)), 'none_top1': round(100 * none_ok.mean(), 2),
               'labels_fixed': a.labels_fixed, 'n_configs': len(runs), 'cost_files': a.cost,
               'uniform_analysis': a.uniform_analysis, 'none_cost': costs.get('none')}
    json.dump(summary, open(os.path.join(a.out, 'gtim_summary.json'), 'w'), indent=1)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for score, mk in (('unif', 'k-o'), ('gtim_tf', 'b-s'), ('gtim_tch', 'r-^'), ('oracle_tch', 'g:v'), ('gtim_sup', 'm:d')):
            pts = sorted((r['rho'], r['top1']) for r in rows if r['score'] == score)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], mk, label=score)
        rp = {}
        for r in rows:
            if r['score'] == 'rand':
                rp.setdefault(r['rho'], []).append(r['top1'])
        if rp:
            xs = sorted(rp)
            ax.errorbar(xs, [np.mean(rp[x]) for x in xs], yerr=[np.std(rp[x]) for x in xs], fmt='x--', color='gray', label='rand')
        ax.axhline(100 * none_ok.mean(), color='k', ls=':', lw=1, label='TC-CLIP 16f (none)')
        ax.set_xlabel('keep ratio rho (frames kept before block L)')
        ax.set_ylabel('Top-1 (%)')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, 'gtim_top1_vs_rho.png'), dpi=150)
    except ImportError:
        pass
    print(f'{len(rows)} rows -> {os.path.join(a.out, "gtim_table.csv")}')


if __name__ == '__main__':
    main()
