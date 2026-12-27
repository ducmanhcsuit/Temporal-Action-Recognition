"""E027-E029 analysis (CPU): order sensitivity, static / half-clip predictions, reversible-pair direction probe.

    # ViFi-CLIP variants from the E017-style cache (frame-wise encoder + mean -> no GPU needed)
    python probe_analyze.py vifi-preds --cache <cache>/<dataset> --list <ann file> --out <dir>/vifi_clip_<dataset>
    # order / static / half tables (one --run per model x dataset; DIR holds <variant>/preds.pkl of order_probe.py)
    python probe_analyze.py order --run tc_clip:ucf101:DIR xclip_hf:ucf101:DIR vifi_clip:ucf101:DIR ... --out <dir>
    # reversible-pair probe (runs with variants orig + rev on the pair videos)
    python probe_analyze.py pairs --run tc_clip:hmdb51:DIR ... --pairs "sit|stand" "catch|throw" --out <dir>

order: for every variant vs orig (same videos): Top-1, diff (paired bootstrap CI95, 2000x seed 0), exact McNemar,
  % of videos whose prediction changes, mean KL(p_orig || p_variant) of the class softmax, mean |logit diff|.
  HMDB51 also with the label fix (kick/kick_ball, sword/sword_exercise; project/dataset.md section 2).
  Per class (class_<model>_<dataset>.csv): Top-1 of orig/static/half1/half2, static gap = orig - static, and
  half disagreement = % videos with pred(half1) != pred(half2) (start vs end of the clip predicted differently).
pairs (classes a|b whose videos are roughly time-reverses of each other): for a video of class a the 2-way margin
  m = z_a - z_b (true minus partner); fwd_acc2 = P(m_orig > 0); rev_to_partner = P(m_rev < 0) (reversed clip read as
  the partner class); flip_rate = P(sign changes); direction score D = mean(m_orig - m_rev) in logit units with
  bootstrap CI95. A model that ignores order has D = 0 (ViFi-CLIP exactly). D > 0 means reversal moves the decision
  towards the partner class. Also rev_top1_is_partner over all classes.
No hypothesis is decided here (thresholds are in the notebook header).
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

VIFI_VARIANTS = ('orig', 'rev', 'shuf_s0', 'static', 'half1', 'half2')


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def load(d, variant):
    p = pickle.load(open(os.path.join(d, variant, 'preds.pkl'), 'rb'))
    o = np.argsort(p['video'])
    return {'video': np.array(p['video'])[o], 'label': np.asarray(p['label'])[o].astype(int),
            'logits': np.asarray(p['logits'], dtype=np.float64)[o].sum(1), 'class_names': list(p['class_names'])}


def variants_in(d):
    return sorted(v for v in os.listdir(d) if os.path.exists(os.path.join(d, v, 'preds.pkl')))


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def cmd_vifi_preds(a):
    """Variants of order_probe.py computed from the ViFi-CLIP frame cache (grid u{T}, default T = 32)."""
    cache = ec.Cache(a.cache)
    vids = ec.read_list(a.list)
    idx = cache.rows(vids)
    f = np.asarray(cache.feats(a.grid)[idx], dtype=np.float64)           # [N, T, D]
    y = cache.labels[idx]
    T = f.shape[1]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import order_probe as op
    for v in VIFI_VARIANTS:
        fi = np.stack([f[i, op.variant_index(v, T, vids[i])] for i in range(len(vids))])
        lg = ec.logits_from_feats(fi, cache.text, cache.scale)[:, None]  # [N, 1, C]
        op.save_variant(a.out, v, list(vids), y, lg.astype(np.float32), cache.class_names,
                        {'model': 'vifi_clip', 'num_frames': T, 'source': f'cache {a.cache} feats_u{a.grid}',
                         'note': 'frame-wise encoder + temporal mean: rev/shuf equal orig by construction'})


def parse_runs(specs):
    out = []
    for s in specs:
        model, data, d = s.split(':', 2)
        out.append((model, data, d))
    return out


def cmd_order(a):
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for model, data, d in parse_runs(a.run):
        vs = variants_in(d)
        assert 'orig' in vs, f'{d}: no orig variant'
        ref = load(d, 'orig')
        fixes = [False, True] if data.startswith('hmdb') else [False]
        for fixed in fixes:
            y = np.array([ec.HMDB_LABEL_SWAP.get(int(c), int(c)) for c in ref['label']]) if fixed else ref['label']
            p_ref = ref['logits'].argmax(1)
            ok_ref = p_ref == y
            P = softmax(ref['logits'])
            for v in vs:
                cur = load(d, v)
                assert (cur['video'] == ref['video']).all(), f'{d}/{v}: different videos'
                pv = cur['logits'].argmax(1)
                ok = pv == y
                r = {'model': model, 'dataset': data, 'labels': 'fixed' if fixed else 'repo', 'variant': v,
                     'n': len(y), 'top1': round(100 * ok.mean(), 2)}
                if v != 'orig':
                    pt, lo, hi = ec.bootstrap_mean_ci([ok.astype(float) - ok_ref])
                    Q = softmax(cur['logits'])
                    r.update(diff_vs_orig_pt=round(100 * pt, 2), ci95_lo=round(100 * lo, 2), ci95_hi=round(100 * hi, 2),
                             mcnemar_p=round(ec.mcnemar_exact(ok_ref, ok)[2], 4),
                             pred_changed_pct=round(100 * float((pv != p_ref).mean()), 2),
                             mean_kl=round(float((P * (np.log(np.clip(P, 1e-30, None)) - np.log(np.clip(Q, 1e-30, None)))).sum(1).mean()), 5),
                             mean_abs_logit_diff=round(float(np.abs(cur['logits'] - ref['logits']).mean()), 5))
                rows.append(r)
        # per class (repo labels)
        need = [v for v in ('orig', 'static', 'half1', 'half2') if v in vs]
        L = {v: load(d, v) for v in need}
        y = ref['label']
        names = ref['class_names']
        crow = []
        for c in np.unique(y):
            m = y == c
            r = {'class_id': int(c), 'class': names[c], 'n': int(m.sum())}
            for v in need:
                r[f'top1_{v}'] = round(100 * float((L[v]['logits'][m].argmax(1) == c).mean()), 2)
            if 'static' in L:
                r['static_gap_pt'] = round(r['top1_orig'] - r['top1_static'], 2)
            if 'half1' in L and 'half2' in L:
                r['half_disagree_pct'] = round(100 * float((L['half1']['logits'][m].argmax(1) != L['half2']['logits'][m].argmax(1)).mean()), 2)
            crow.append(r)
        crow.sort(key=lambda r: -r.get('half_disagree_pct', 0))
        write_csv(os.path.join(a.out, f'class_{model}_{data}.csv'), crow)
    write_csv(os.path.join(a.out, 'order_table.csv'), rows)
    print(f'{len(rows)} rows -> {os.path.join(a.out, "order_table.csv")}')


def cmd_pairs(a):
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for model, data, d in parse_runs(a.run):
        fwd, rev = load(d, 'orig'), load(d, 'rev')
        assert (fwd['video'] == rev['video']).all()
        names = [n.strip().lower() for n in fwd['class_names']]
        for pair in a.pairs:
            na, nb = [s.strip().lower() for s in pair.split('|')]
            if na not in names or nb not in names:
                rows.append({'model': model, 'dataset': data, 'pair': pair, 'missing_class': True})
                continue
            ia, ib = names.index(na), names.index(nb)
            for cls_set, tag in (((ia, ib), 'both'), ((ia,), na), ((ib,), nb)):
                m = np.isin(fwd['label'], cls_set)
                if not m.any():
                    continue
                y = fwd['label'][m]
                part = np.where(y == ia, ib, ia)
                zf, zr = fwd['logits'][m], rev['logits'][m]
                mf = zf[np.arange(len(y)), y] - zf[np.arange(len(y)), part]
                mr = zr[np.arange(len(y)), y] - zr[np.arange(len(y)), part]
                pt, lo, hi = ec.bootstrap_mean_ci([mf - mr])
                rows.append({'model': model, 'dataset': data, 'pair': pair, 'subset': tag, 'n': int(m.sum()),
                             'fwd_acc2': round(100 * float((mf > 0).mean()), 2),
                             'rev_acc2_true': round(100 * float((mr > 0).mean()), 2),
                             'rev_to_partner': round(100 * float((mr < 0).mean()), 2),
                             'flip_rate': round(100 * float((np.sign(mf) != np.sign(mr)).mean()), 2),
                             'direction_score': round(pt, 4), 'ds_ci95_lo': round(lo, 4), 'ds_ci95_hi': round(hi, 4),
                             'signflip_p': round(ec.signflip_p([mf - mr], n_perm=5000), 4),
                             'fwd_top1_all': round(100 * float((zf.argmax(1) == y).mean()), 2),
                             'rev_top1_is_partner': round(100 * float((zr.argmax(1) == part).mean()), 2),
                             'mean_margin_fwd': round(float(mf.mean()), 4), 'mean_margin_rev': round(float(mr.mean()), 4)})
    write_csv(os.path.join(a.out, 'pairs_table.csv'), rows)
    print(f'{len(rows)} rows -> {os.path.join(a.out, "pairs_table.csv")}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('vifi-preds')
    v.add_argument('--cache', required=True)
    v.add_argument('--list', required=True)
    v.add_argument('--grid', type=int, default=32)
    v.add_argument('--out', required=True)
    o = sub.add_parser('order')
    o.add_argument('--run', nargs='+', required=True)
    o.add_argument('--out', required=True)
    q = sub.add_parser('pairs')
    q.add_argument('--run', nargs='+', required=True)
    q.add_argument('--pairs', nargs='+', required=True)
    q.add_argument('--out', required=True)
    a = ap.parse_args()
    {'vifi-preds': cmd_vifi_preds, 'order': cmd_order, 'pairs': cmd_pairs}[a.cmd](a)


if __name__ == '__main__':
    main()
