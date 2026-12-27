"""E019 - Frame-level early exit for ViFi-CLIP, simulated on CPU from the E017 cache (research/07 sections 3, 7, 8).

Three steps; thresholds are chosen on dev ONLY and written to a lock file before any test number is computed:

  1. select    grid of thresholds on a dev list -> <out>/dev_grid_<ds>.csv + <out>/op_locked_<ds>.json
               python e019_early_exit.py select --cache <root> --dataset hmdb51 --dev <list> --labels fixed --out <dir>
  2. evaluate  apply the locked operating points to the test splits, compare with fixed-K baselines
               python e019_early_exit.py evaluate --cache <root> --dataset hmdb51 --ops <dir>/op_locked_hmdb51.json --out <dir>
  3. decide    go / no-go from the two evaluate outputs
               python e019_early_exit.py decide --ucf <dir>/test_eval_ucf101.json --hmdb <dir>/test_eval_hmdb51.json --out <dir>
  (curve)      descriptive accuracy-vs-GFLOPs curve over ALL thresholds on test; never used for any choice.

Policy: levels K = 1,2,4,8,16 with nested frames S_K(c) of the 32-frame lattice; stop at the first level whose
confidence reaches tau (margin p1 - p2 >= tau_m, or normalised entropy H/log C <= tau_H), else K = 16.
Operating points (pre-registered, research/07 section 7.2):
  OP-A  dev E[K] closest to --target-k (default 4)                      -> go criterion (a)
  OP-B  smallest dev E[K] with dev Top-1 >= Top-1(S_16) - --delta (0.5)  -> go criterion (b), (b')
Primary criterion: margin. Entropy is reported as secondary.
evaluate refuses to run when dev and test videos overlap (UCF101 dev1000 vs test splits 2-3, research/07 section 7.3)
unless --allow-overlap, which is then recorded in the output.
Independent of E018 (fixed-K baselines are recomputed here from the same cache) -> E018 and E019 can run in parallel.
"""
import argparse
import csv
import datetime
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ee_common as ec  # noqa: E402

CRITERIA = ('margin', 'entropy')


def native_tau(criterion, tau_conf):
    """Report thresholds in their own units: margin tau_m = conf, entropy tau_H = 1 - conf."""
    return round(float(tau_conf), 2) if criterion == 'margin' else round(1.0 - float(tau_conf), 2)


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sweep(conf, level_z, y, levels):
    """Per threshold: E[K], Top-1 (%), share of videos stopping at each level."""
    out = []
    for t in ec.tau_grid():
        first, k, pred = ec.apply_policy(conf, level_z, t, levels)
        out.append({'tau_conf': float(t), 'E_K': float(k.mean()), 'top1': 100 * float((pred == y).mean()),
                    **{f'stop_K{lv}_pct': 100 * float((first == i).mean()) for i, lv in enumerate(levels)}})
    return out


def choose_ops(grid, top1_s16, target_k, delta):
    a = min(grid, key=lambda r: (abs(r['E_K'] - target_k), -r['top1'], -r['tau_conf']))
    ok = [r for r in grid if r['top1'] >= top1_s16 - delta - 1e-9]
    b = min(ok, key=lambda r: (r['E_K'], -r['top1'], -r['tau_conf']))
    return a, b


# ------------------------------------------------------------------------------------------------ select
def cmd_select(args):
    lock = os.path.join(args.out, f'op_locked_{args.dataset}.json')
    if os.path.exists(lock) and not args.force:
        sys.exit(f'{lock} exists. Operating points are locked; re-selecting needs --force and a note in the decision log.')
    os.makedirs(args.out, exist_ok=True)
    cache = ec.Cache(os.path.join(args.cache, args.dataset))
    levels = tuple(args.levels)
    vids = ec.read_list(args.dev)
    idx = cache.rows(vids)
    y = cache.labels_for(idx, args.labels)
    lz = ec.level_logits(cache, idx, levels, args.c)
    top1_levels = {f'K{lv}': round(100 * float((lz[i].argmax(1) == y).mean()), 2) for i, lv in enumerate(levels)}
    top1_s16 = 100 * float((lz[-1].argmax(1) == y).mean())
    ops, grid_rows = {}, []
    for crit in CRITERIA:
        conf = ec.confidence(lz, crit)
        grid = sweep(conf, lz, y, levels)
        a, b = choose_ops(grid, top1_s16, args.target_k, args.delta)
        ops[crit] = {name: {'tau_conf': r['tau_conf'], 'tau': native_tau(crit, r['tau_conf']),
                            'dev_E_K': round(r['E_K'], 3), 'dev_top1': round(r['top1'], 2)}
                     for name, r in (('OP-A', a), ('OP-B', b))}
        grid_rows += [{'criterion': crit, 'tau': native_tau(crit, r['tau_conf']),
                       **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}} for r in grid]
    write_csv(os.path.join(args.out, f'dev_grid_{args.dataset}.csv'), grid_rows)
    record = {
        'exp_id': 'E019', 'step': 'select', 'dataset': args.dataset,
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'dev_list': args.dev, 'dev_list_sha256': ec.sha256_file(args.dev), 'dev_videos': vids,
        'labels': args.labels, 'levels': list(levels), 'c': args.c, 'primary_criterion': 'margin',
        'target_k': args.target_k, 'delta': args.delta, 'dev_top1_fixed_levels': top1_levels,
        'cache_meta': {k: cache.meta.get(k) for k in ('dataset', 'vifi_commit', 'ckpt_sha256', 'logit_scale_exp', 'created')},
        'ops': ops,
        'rule': 'OP-A: dev E[K] closest to target_k; OP-B: min dev E[K] s.t. dev Top-1 >= Top-1(S_16) - delta',
    }
    json.dump(record, open(lock, 'w'), indent=1)
    print(json.dumps({'dev_top1_fixed_levels': top1_levels, 'ops': ops}, indent=1))
    print('locked ->', lock)


# ------------------------------------------------------------------------------------------------ evaluate
def fixed_points(cache, idx_by_split, y_by_split, levels, c):
    """Per K: correct vectors per split for S_K(c) and U_K; the family with the higher mean Top-1 over splits is
    'best' (chosen on test, i.e. favours the baseline; research/07 section 6.1)."""
    pts = []
    for k in levels:
        fam_ok = {}
        for fam in ('S', 'U'):
            fam_ok[fam] = [ec.fixed_logits(cache, idx, fam, k, c).argmax(1) == y for idx, y in zip(idx_by_split, y_by_split)]
        acc = {fam: float(np.mean([o.mean() for o in v])) for fam, v in fam_ok.items()}
        best = max(acc, key=acc.get)
        pts.append({'K': k, 'gflops': float(ec.vifi_gflops(k)), 'best_family': best,
                    'top1_S': round(100 * acc['S'], 2), 'top1_U': round(100 * acc['U'], 2), 'ok': fam_ok[best],
                    'ok_S': fam_ok['S']})
    return pts


def cmd_evaluate(args):
    rec = json.load(open(args.ops, encoding='utf-8'))
    assert rec['step'] == 'select' and rec['dataset'] == args.dataset, 'ops file is for another dataset'
    os.makedirs(args.out, exist_ok=True)
    cache = ec.Cache(os.path.join(args.cache, args.dataset))
    levels, c = tuple(rec['levels']), rec['c']
    splits = args.splits or [s for s in (1, 2, 3) if os.path.exists(os.path.join(cache.folder, 'splits', f'val{s}.txt'))]
    dev = set(rec['dev_videos'])
    overlap = {s: len(dev & set(ec.split_list(cache, s))) for s in splits}
    if any(overlap.values()) and not args.allow_overlap:
        sys.exit(f'dev/test overlap {overlap}: thresholds would be tuned on test videos. Use a dev list disjoint from '
                 f'these splits (research/07 section 7.3), restrict --splits, or pass --allow-overlap (recorded).')
    variants = [rec['labels']] + (['official' if rec['labels'] == 'fixed' else 'fixed'] if args.dataset == 'hmdb51' else [])
    vids = {s: ec.split_list(cache, s) for s in splits}
    idx = {s: cache.rows(vids[s]) for s in splits}
    lz = {s: ec.level_logits(cache, idx[s], levels, c) for s in splits}
    result = {'exp_id': 'E019', 'step': 'evaluate', 'dataset': args.dataset, 'ops_file': args.ops,
              'created': datetime.datetime.now().isoformat(timespec='seconds'), 'splits': splits,
              'dev_test_overlap': overlap, 'allow_overlap': bool(args.allow_overlap), 'primary_labels': rec['labels'],
              'levels': list(levels), 'c': c, 'cost': 'vision GFLOPs, fvcore 1 MAC = 1 FLOP, E003 linear fit; '
              'text cached once per dataset (excluded, ~0 per video)', 'by_labels': {}}
    hist_rows, class_rows = [], []
    for var in variants:
        ys = [cache.labels_for(idx[s], var) for s in splits]
        pts = fixed_points(cache, [idx[s] for s in splits], ys, levels, c)
        res_var = {'fixed_K': [{k: v for k, v in p.items() if k not in ('ok', 'ok_S')} for p in pts], 'ops': {}}
        s16 = [p for p in pts if p['K'] == levels[-1]][0]['ok_S']           # nested S_16(c) per split
        for crit in CRITERIA:
            conf = {s: ec.confidence(lz[s], crit) for s in splits}
            for op_name, op in rec['ops'][crit].items():
                d_base, d_s16, per_split = [], [], []
                for j, s in enumerate(splits):
                    first, k_used, pred = ec.apply_policy(conf[s], lz[s], op['tau_conf'], levels)
                    ok = pred == ys[j]
                    g = float(ec.vifi_gflops(k_used).mean())
                    w, lo, hi, b = ec.interp_baseline([(p['gflops'], p['ok'][j]) for p in pts], g)
                    d_base.append(ok.astype(float) - b)
                    d_s16.append(ok.astype(float) - s16[j].astype(float))
                    lost, gained, p_mc = ec.mcnemar_exact(s16[j], ok)
                    per_split.append({'split': s, 'n': len(ok), 'top1': round(100 * float(ok.mean()), 2),
                                      'E_K': round(float(k_used.mean()), 3), 'E_gflops': round(g, 2),
                                      'baseline_top1_interp': round(100 * float(b.mean()), 2),
                                      'baseline_mix': f'{1 - w:.3f} x K{levels[lo]} + {w:.3f} x K{levels[hi]}',
                                      'top1_S16': round(100 * float(s16[j].mean()), 2),
                                      'mcnemar_vs_S16': {'lost': lost, 'gained': gained, 'p': round(p_mc, 4)}})
                    if var == rec['labels'] and crit == 'margin':
                        for i, lv in enumerate(levels):
                            m = first == i
                            hist_rows.append({'op': op_name, 'split': s, 'K': lv, 'n_stop': int(m.sum()),
                                              'pct': round(100 * float(m.mean()), 2),
                                              'top1_of_stoppers': round(100 * float(ok[m].mean()), 2) if m.any() else '',
                                              'top1_S16_same_videos': round(100 * float(s16[j][m].mean()), 2) if m.any() else ''})
                        for cl in range(len(cache.class_names)):
                            m = ys[j] == cl
                            if m.any():
                                class_rows.append({'op': op_name, 'split': s, 'class_id': cl, 'class': cache.class_names[cl],
                                                   'n': int(m.sum()), 'E_K': round(float(k_used[m].mean()), 3),
                                                   'top1': round(100 * float(ok[m].mean()), 2),
                                                   'top1_S16': round(100 * float(s16[j][m].mean()), 2)})
                pa, la, ha = ec.bootstrap_mean_ci(d_base)
                pb, lb, hb = ec.bootstrap_mean_ci(d_s16)
                e_k = float(np.mean([r['E_K'] for r in per_split]))
                res_var['ops'][f'{crit}/{op_name}'] = {
                    'tau': op['tau'], 'tau_conf': op['tau_conf'], 'per_split': per_split,
                    'mean_top1': round(float(np.mean([r['top1'] for r in per_split])), 2),
                    'mean_E_K': round(e_k, 3), 'frame_reduction_vs_16_pct': round(100 * (1 - e_k / levels[-1]), 1),
                    'mean_E_gflops': round(float(np.mean([r['E_gflops'] for r in per_split])), 2),
                    'vs_baseline_interp': {'diff_pt': round(100 * pa, 2), 'ci95': [round(100 * la, 2), round(100 * ha, 2)],
                                           'signflip_p': round(ec.signflip_p(d_base), 4),
                                           'all_splits_same_sign': bool(len({np.sign(d.mean()) for d in d_base}) == 1)},
                    'vs_S16': {'diff_pt': round(100 * pb, 2), 'ci95': [round(100 * lb, 2), round(100 * hb, 2)]},
                }
        result['by_labels'][var] = res_var
    json.dump(result, open(os.path.join(args.out, f'test_eval_{args.dataset}.json'), 'w'), indent=1)
    if hist_rows:
        write_csv(os.path.join(args.out, f'stop_hist_{args.dataset}.csv'), hist_rows)
        write_csv(os.path.join(args.out, f'per_class_{args.dataset}.csv'), class_rows)
    prim = result['by_labels'][rec['labels']]['ops']
    for name, r in prim.items():
        print(f"{args.dataset} {name}: Top-1 {r['mean_top1']} | E[K] {r['mean_E_K']} | vs baseline "
              f"{r['vs_baseline_interp']['diff_pt']} {r['vs_baseline_interp']['ci95']} | vs S16 {r['vs_S16']['diff_pt']}")


# ------------------------------------------------------------------------------------------------ decide
def cmd_decide(args):
    ucf, hmdb = (json.load(open(p, encoding='utf-8')) for p in (args.ucf, args.hmdb))

    def op(res, name):
        return res['by_labels'][res['primary_labels']]['ops'][f'margin/{name}']

    a = op(hmdb, 'OP-A')['vs_baseline_interp']
    crit_a = {'value_pt': a['diff_pt'], 'ci95': a['ci95'], 'threshold_pt': 1.0,
              'pass_point': a['diff_pt'] >= 1.0, 'pass_point_and_ci': a['diff_pt'] >= 1.0 and a['ci95'][0] > 0}
    crit_b, crit_bp = {}, {}
    for name, res in (('ucf101', ucf), ('hmdb51', hmdb)):
        b = op(res, 'OP-B')
        crit_b[name] = {'E_K': b['mean_E_K'], 'frame_reduction_pct': b['frame_reduction_vs_16_pct'],
                        'diff_vs_S16_pt': b['vs_S16']['diff_pt'], 'ci95': b['vs_S16']['ci95'],
                        'pass': b['frame_reduction_vs_16_pct'] >= 40.0 and b['vs_S16']['diff_pt'] >= -0.5}
        bp = b['vs_baseline_interp']
        crit_bp[name] = {'diff_vs_baseline_pt': bp['diff_pt'], 'ci95': bp['ci95'],
                         'pass': bp['diff_pt'] >= 0 and bp['ci95'][1] > 0}
    pass_a = crit_a['pass_point_and_ci'] if args.require_ci else crit_a['pass_point']
    pass_b = all(v['pass'] for v in crit_b.values()) and (all(v['pass'] for v in crit_bp.values()) if args.require_bprime else True)
    out = {'exp_id': 'E019', 'step': 'decide', 'created': datetime.datetime.now().isoformat(timespec='seconds'),
           'inputs': [args.ucf, args.hmdb], 'primary_criterion': 'margin',
           'criterion_a_hmdb51_OP-A': crit_a, 'criterion_b_OP-B': crit_b, 'criterion_bprime_OP-B': crit_bp,
           'rules_used': {'require_ci_for_a': args.require_ci, 'require_bprime': args.require_bprime,
                          'status': 'CI rule and (b\') are proposals in research/07 section 8.2, team to confirm'},
           'leakage': {'ucf101': ucf['dev_test_overlap'], 'hmdb51': hmdb['dev_test_overlap']},
           'GO': bool(pass_a or pass_b)}
    os.makedirs(args.out, exist_ok=True)
    json.dump(out, open(os.path.join(args.out, 'go_nogo.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------ curve
def cmd_curve(args):
    cache = ec.Cache(os.path.join(args.cache, args.dataset))
    levels = tuple(args.levels)
    rows = []
    for s in args.splits or (1, 2, 3):
        p = os.path.join(cache.folder, 'splits', f'val{s}.txt')
        if not os.path.exists(p):
            continue
        idx = cache.rows(ec.read_list(p))
        y = cache.labels_for(idx, args.labels)
        lz = ec.level_logits(cache, idx, levels, args.c)
        for crit in CRITERIA:
            for r in sweep(ec.confidence(lz, crit), lz, y, levels):
                rows.append({'descriptive_only': 'yes', 'split': s, 'criterion': crit,
                             'tau': native_tau(crit, r['tau_conf']), 'E_K': round(r['E_K'], 3),
                             'E_gflops': round(float(ec.vifi_gflops(r['E_K'])), 2), 'top1': round(r['top1'], 2)})
    os.makedirs(args.out, exist_ok=True)
    write_csv(os.path.join(args.out, f'curve_test_{args.dataset}_DESCRIPTIVE.csv'), rows)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('select')
    s.add_argument('--cache', required=True)
    s.add_argument('--dataset', required=True, choices=('ucf101', 'hmdb51'))
    s.add_argument('--dev', required=True)
    s.add_argument('--labels', choices=('official', 'fixed'), default=None)
    s.add_argument('--c', type=int, default=11)
    s.add_argument('--levels', type=int, nargs='+', default=list(ec.LEVELS))
    s.add_argument('--target-k', type=float, default=4.0)
    s.add_argument('--delta', type=float, default=0.5)
    s.add_argument('--out', required=True)
    s.add_argument('--force', action='store_true')
    e = sub.add_parser('evaluate')
    e.add_argument('--cache', required=True)
    e.add_argument('--dataset', required=True, choices=('ucf101', 'hmdb51'))
    e.add_argument('--ops', required=True)
    e.add_argument('--splits', type=int, nargs='+')
    e.add_argument('--allow-overlap', action='store_true')
    e.add_argument('--out', required=True)
    d = sub.add_parser('decide')
    d.add_argument('--ucf', required=True)
    d.add_argument('--hmdb', required=True)
    d.add_argument('--require-ci', action='store_true', help='(a) also needs CI95 lower bound > 0 (proposed)')
    d.add_argument('--require-bprime', action='store_true', help="(b) also needs (b') (proposed)")
    d.add_argument('--out', required=True)
    c = sub.add_parser('curve')
    c.add_argument('--cache', required=True)
    c.add_argument('--dataset', required=True, choices=('ucf101', 'hmdb51'))
    c.add_argument('--labels', choices=('official', 'fixed'), default='official')
    c.add_argument('--c', type=int, default=11)
    c.add_argument('--levels', type=int, nargs='+', default=list(ec.LEVELS))
    c.add_argument('--splits', type=int, nargs='+')
    c.add_argument('--out', required=True)
    args = ap.parse_args()
    if args.cmd == 'select':
        if args.labels is None:
            if args.dataset == 'hmdb51':
                sys.exit('HMDB51: choose --labels fixed or official explicitly (open question 3 in research/07)')
            args.labels = 'official'
        cmd_select(args)
    else:
        {'evaluate': cmd_evaluate, 'decide': cmd_decide, 'curve': cmd_curve}[args.cmd](args)


if __name__ == '__main__':
    main()
