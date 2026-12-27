"""Candidate dev lists for Huong 3 threshold selection (research/07 section 7.3). CPU, reads the E017 cache only.

    python experiments/scripts/make_dev_lists.py --cache <E017 cache root> --out experiments/configs [--per-class 10]

Writes (format `<video> <label>`, label in repo convention, same as val*.txt):
  ucf101_devG22-25.txt   option U-2: every video of groups g22-g25 (never a test video in any official split)
  hmdb51_dev_HB.txt      option H-B: --per-class videos per class from TRAIN of split 1 (seed 0); may be test in split 2/3
  hmdb51_dev_HC.txt      option H-C: videos that are never test (flag 2) in any official split; all of them, or
                         --per-class per class (seed 0) when --hc-per-class is given
  dev_lists_summary.json counts per option, smallest class count, overlap with each test split
Nothing is chosen here: the team picks one option per dataset (open questions 1-2 in research/07).
"""
import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ee_common as ec  # noqa: E402

UCF_GROUP = re.compile(r'_g(\d+)_c\d+\.avi$')


def write(path, rows):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.writelines(f'{v} {c}\n' for v, c in rows)


def stratified(rows, per_class, seed):
    by = defaultdict(list)
    for v, c in rows:
        by[c].append(v)
    rng = random.Random(seed)
    out = []
    for c in sorted(by):
        vs = sorted(by[c])
        out += [(v, c) for v in (rng.sample(vs, per_class) if len(vs) > per_class else vs)]
    return out


def describe(rows, tests, num_classes):
    by = defaultdict(int)
    for _, c in rows:
        by[c] += 1
    vids = {v for v, _ in rows}
    return {'n_videos': len(rows), 'n_classes_covered': len(by), 'num_classes': num_classes,
            'min_per_class': min(by.values()) if by else 0, 'max_per_class': max(by.values()) if by else 0,
            'overlap_with_test': {f'val{s}': len(vids & t) for s, t in tests.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-class', type=int, default=10, help='H-B videos per class')
    ap.add_argument('--hc-per-class', type=int, default=None, help='cap H-C per class (default: keep all)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = {}

    ucf_dir = os.path.join(args.cache, 'ucf101')
    if os.path.exists(os.path.join(ucf_dir, 'meta.json')):
        cache = ec.Cache(ucf_dir)
        tests = {s: set(ec.split_list(cache, s)) for s in (1, 2, 3)}
        rows = [(v, int(cache.labels[i])) for i, v in enumerate(cache.videos)
                if UCF_GROUP.search(v) and 22 <= int(UCF_GROUP.search(v).group(1)) <= 25]
        write(os.path.join(args.out, 'ucf101_devG22-25.txt'), rows)
        summary['ucf101_devG22-25'] = describe(rows, tests, len(cache.class_names))

    hmdb_dir = os.path.join(args.cache, 'hmdb51')
    flags_path = os.path.join(hmdb_dir, 'hmdb51_split_flags.json')
    if os.path.exists(flags_path):
        cache = ec.Cache(hmdb_dir)
        flags = json.load(open(flags_path, encoding='utf-8'))      # video -> [flag split1, split2, split3], 0/1/2
        tests = {s: set(ec.split_list(cache, s)) for s in (1, 2, 3)}
        for s in (1, 2, 3):                                        # official flags must reproduce the repo test lists
            from_flags = {v for v, f in flags.items() if f[s - 1] == 2}
            assert from_flags == tests[s], f'split {s}: official test flags differ from val{s}.txt'
        lab = {v: int(cache.labels[cache.index[v]]) for v in flags if v in cache.index}
        hb = stratified([(v, lab[v]) for v, f in flags.items() if v in lab and f[0] == 1], args.per_class, args.seed)
        hc_all = [(v, lab[v]) for v, f in flags.items() if v in lab and 2 not in f]
        hc = stratified(hc_all, args.hc_per_class, args.seed) if args.hc_per_class else sorted(hc_all)
        write(os.path.join(args.out, 'hmdb51_dev_HB.txt'), hb)
        write(os.path.join(args.out, 'hmdb51_dev_HC.txt'), hc)
        summary['hmdb51_dev_HB'] = describe(hb, tests, len(cache.class_names))
        summary['hmdb51_dev_HC'] = describe(hc, tests, len(cache.class_names))
        summary['hmdb51_flags'] = {'videos_with_flags': len(flags), 'videos_in_cache': len(cache.videos),
                                   'in_cache_without_flags': len(set(cache.videos) - set(flags))}
    summary['params'] = vars(args)
    json.dump(summary, open(os.path.join(args.out, 'dev_lists_summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
