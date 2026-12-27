"""E018 - Fixed-K baselines of ViFi-CLIP from the E017 feature cache (CPU, no GPU).

    python experiments/scripts/e018_fixed_k.py --cache <E017 cache root> --out experiments/results/E018 \
        [--dev ucf101=experiments/configs/ucf101_dev1000.txt --dev hmdb51=<hmdb dev list>] \
        [--ref ucf101:1=<E002v preds.pkl> --ref hmdb51:1=<E014 split_1 preds.pkl> ...]

For every dataset found in the cache, evaluation set (test val1-3 + each --dev list) and label variant
(HMDB51: official + fixed), computes Top-1 of
  S_c11 / S_c20 : nested lattice subsets S_K(c), K in {1,2,4,8,16} (+ K=32 = full lattice)
  U             : segment-centre sampling with K frames (= official SampleFrames(num_clips=K, test_mode=True))
GFLOPs column = vision only, E003 linear fit (ee_common.vifi_gflops); text is cached once per dataset.

Self-check (research/07 section 5.2): --ref compares the cache at K=32 (official 32f protocol) with the official
run's preds.pkl on the common videos: Top-1 difference and % same prediction. Pre-set pass rule (to be confirmed by
the team): |dTop-1| <= 0.3 pt and agreement >= 95%.

Independent of E019 (both only read the cache) -> the two scripts can run in parallel.
Outputs: <out>/fixedK.csv, <out>/selfcheck.json, <out>/preds/<dataset>_<set>.npz (pred per config, labels, videos).
"""
import argparse
import csv
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ee_common as ec  # noqa: E402

KS = (1, 2, 4, 8, 16, 32)
SELF_CHECK_MAX_DTOP1, SELF_CHECK_MIN_AGREE = 0.3, 95.0


def kv(items):
    out = {}
    for it in items or []:
        k, v = it.split('=', 1)
        out[k] = v
    return out


def eval_sets(cache, devs):
    sets = {}
    for s in (1, 2, 3):
        p = os.path.join(cache.folder, 'splits', f'val{s}.txt')
        if os.path.exists(p):
            sets[f'val{s}'] = ec.read_list(p)
    if cache.dataset in devs:
        name = os.path.splitext(os.path.basename(devs[cache.dataset]))[0]
        sets[f'dev:{name}'] = ec.read_list(devs[cache.dataset])
    return sets


def self_check(cache, ref_path, split):
    ref = pickle.load(open(ref_path, 'rb'))
    vids = [os.path.basename(v) for v in ref['video']]
    common = [v for v in vids if v in cache.index and cache.done[cache.index[v]]]
    pos = {v: i for i, v in enumerate(vids)}
    r = np.asarray(ref['logits'])[[pos[v] for v in common]]
    r = r.reshape(len(common), -1, r.shape[-1]).mean(1)       # [N, views, C] -> [N, C] (single view for ViFi-CLIP)
    y_ref = np.asarray(ref['label'])[[pos[v] for v in common]].astype(int)
    idx = cache.rows(common)
    assert (cache.labels[idx] == y_ref).all(), 'cache labels differ from the reference run'
    z = ec.fixed_logits(cache, idx, 'U', 32)
    t_cache, t_ref = 100 * (z.argmax(1) == y_ref).mean(), 100 * (r.argmax(1) == y_ref).mean()
    agree = 100 * (z.argmax(1) == r.argmax(1)).mean()
    d = t_cache - t_ref
    return {'dataset': cache.dataset, 'split': split, 'ref_preds': ref_path, 'n_ref': len(vids), 'n_common': len(common),
            'top1_cache_u32': round(t_cache, 2), 'top1_ref': round(t_ref, 2), 'dtop1': round(d, 2),
            'agreement_pct': round(agree, 2),
            'max_abs_logit_diff': round(float(np.abs(z - r).max()), 4),
            'pass': bool(abs(d) <= SELF_CHECK_MAX_DTOP1 and agree >= SELF_CHECK_MIN_AGREE),
            'rule': f'|dTop-1| <= {SELF_CHECK_MAX_DTOP1} and agreement >= {SELF_CHECK_MIN_AGREE}% (proposed, team to confirm)'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True, help='E017 cache root (holds ucf101/ and/or hmdb51/)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--dev', action='append', help='dataset=path of a dev list (one per dataset)')
    ap.add_argument('--ref', action='append', help='dataset:split=path of an official preds.pkl (self-check)')
    args = ap.parse_args()
    devs, refs = kv(args.dev), kv(args.ref)
    os.makedirs(os.path.join(args.out, 'preds'), exist_ok=True)
    t0 = time.time()
    rows, checks = [], []
    for ds in ('ucf101', 'hmdb51'):
        folder = os.path.join(args.cache, ds)
        if not os.path.exists(os.path.join(folder, 'meta.json')):
            continue
        cache = ec.Cache(folder)
        for key, path in refs.items():
            d, s = key.split(':')
            if d == ds:
                checks.append(self_check(cache, path, int(s)))
        variants = ('official', 'fixed') if ds == 'hmdb51' else ('official',)
        for set_name, vids in eval_sets(cache, devs).items():
            idx = cache.rows(vids)
            preds = {}
            for fam, c in (('S', 11), ('S', 20), ('U', 11)):
                for k in KS:
                    if fam == 'S' and k == 32:
                        continue                       # S_32 = full lattice = U_K32 for every c
                    fam_name = f'S_c{c}' if fam == 'S' else 'U'
                    preds[f'{fam_name}_K{k}'] = ec.fixed_logits(cache, idx, fam, k, c).argmax(1).astype(np.int16)
            for var in variants:
                y = cache.labels_for(idx, var)
                for name, p in preds.items():
                    fam_name, k = name.rsplit('_K', 1)
                    rows.append({'dataset': ds, 'eval_set': set_name, 'labels': var, 'sampling': fam_name, 'K': int(k),
                                 'n_videos': len(idx), 'top1': round(100 * float((p == y).mean()), 2),
                                 'gflops_vision': round(float(ec.vifi_gflops(int(k))), 2)})
            np.savez_compressed(os.path.join(args.out, 'preds', f'{ds}_{set_name.replace(":", "_")}.npz'),
                                videos=np.array(vids), labels=cache.labels[idx], **preds)
    with open(os.path.join(args.out, 'fixedK.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump({'checks': checks, 'all_pass': all(c['pass'] for c in checks) if checks else None,
               'wall_time_s': round(time.time() - t0, 1)}, open(os.path.join(args.out, 'selfcheck.json'), 'w'), indent=1)
    for c in checks:
        print('self-check', c['dataset'], 'split', c['split'], '| cache', c['top1_cache_u32'], 'ref', c['top1_ref'],
              '| agree', c['agreement_pct'], '| pass', c['pass'])
    print(f'{len(rows)} rows -> {os.path.join(args.out, "fixedK.csv")}')


if __name__ == '__main__':
    main()
