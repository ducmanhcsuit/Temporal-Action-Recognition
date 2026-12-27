"""Config grids and pre-registered selection rules for E006-E010 (CPU, no GPU).

    python reduce_plan.py grid --exp E006 --out experiments/configs/E006_grid.json
    python reduce_plan.py grid --exp E007 --out experiments/configs/E007_grid.json
    python reduce_plan.py pick --exp E006 --grid E006_grid.json --dev-summary <E006 dev>/summary.csv --out E006_test.json
    python reduce_plan.py pick --exp E007 --grid E007_grid.json --dev-summary <E007 dev>/summary.csv --out E007_test.json
    python reduce_plan.py e008 --e006-test E006_test.json --out-tc E008_tc.json --out-vifi E008_vifi.json
    python reduce_plan.py e010 --test-summaries <E006 test>/summary.csv <E007 test>/summary.csv <E008 test>/summary.csv \
        --grids E006_test.json E007_test.json E008_tc.json --top 3 --out E010_configs.json

Schedules (research/05 Candidate A/B; restricted to LOW budgets after E005: uniform-input 6-8 frames already matches
16 frames on UCF101, the only headroom is near the 4-frame budget = 26% of vision GFLOPs, E005 conclusion):
frames entering blocks 1..12 for T = 16, analytic budget = sum_l T_l / 192.
Selection rules (fixed BEFORE any test run; all choices use dev only):
  E006 pick: per schedule, the non-random score (unif / red / dev / attn) with the highest dev Top-1 (ties -> unif,
             then red, dev, attn); the test run also contains unif and rand seeds 0-2 at that schedule, and 'none'.
  E007 pick: per schedule, the similarity (cls / pos) with the highest dev Top-1 (ties -> cls); + 'none'.
  E008     : per schedule of E006, A (prune, E006-picked score) vs A+ (prune_ctx, same score), + 'none';
             ViFi-CLIP gets the same prune configs (attn is TC-CLIP only -> replaced by red, flagged).
  E010     : the --top configs by UCF101 test Top-1 among all reduced configs (transfer check on HMDB51), + 'none'.
"""
import argparse
import csv
import json
import math

SCHEDULES = [((2,), 0.1875), ((2,), 0.25), ((3,), 0.25), ((2, 6), 0.5), ((4,), 0.25), ((3, 7), 0.5)]
SCORES = ('unif', 'red', 'dev', 'attn')
RAND_SEEDS = (0, 1, 2)
TIE_ORDER = {'unif': 0, 'red': 1, 'dev': 2, 'attn': 3, 'cls': 0, 'pos': 1}


def sched_key(layers, rho):
    return f"L{'+'.join(map(str, layers))}_r{rho:g}"


def frames_per_block(layers, rho, T=16):
    out, t = [], T
    for l in range(1, 13):
        if l in layers and t > 1:
            t = max(1, math.ceil(rho * t))
        out.append(t)
    return out


def none_cfg():
    return {'name': 'none', 'mode': 'none'}


def prune_cfg(layers, rho, score, seed=0, mode='prune'):
    tag = {'prune': 'A', 'prune_ctx': 'Aplus'}[mode]
    name = f'{tag}_{sched_key(layers, rho)}_{score}' + (f'_s{seed}' if score == 'rand' else '')
    return {'name': name, 'mode': mode, 'layers': list(layers), 'rho': rho, 'score': score, 'seed': seed}


def merge_cfg(layers, rho, sim):
    return {'name': f'B_{sched_key(layers, rho)}_{sim}', 'mode': 'merge', 'layers': list(layers), 'rho': rho, 'sim': sim}


def annotate(cfgs):
    for c in cfgs:
        if c['mode'] != 'none':
            fpb = frames_per_block(c['layers'], c['rho'])
            c['frames_per_block'], c['budget_analytic'] = fpb, round(sum(fpb) / 192, 4)
    return cfgs


def grid(exp):
    cfgs = [none_cfg()]
    for layers, rho in SCHEDULES:
        if exp == 'E006':
            cfgs += [prune_cfg(layers, rho, s) for s in SCORES]
            cfgs += [prune_cfg(layers, rho, 'rand', seed) for seed in RAND_SEEDS]
        elif exp == 'E007':
            cfgs += [merge_cfg(layers, rho, sim) for sim in ('cls', 'pos')]
        else:
            raise ValueError(exp)
    return annotate(cfgs)


def read_summary(path):
    return {r['config']: r for r in csv.DictReader(open(path, encoding='utf-8'))}


def pick(exp, grid_cfgs, dev):
    by_name = {c['name']: c for c in grid_cfgs}
    out, log = [none_cfg()], []
    for layers, rho in SCHEDULES:
        key = sched_key(layers, rho)
        if exp == 'E006':
            cand = [prune_cfg(layers, rho, s)['name'] for s in SCORES]
            attr = 'score'
        else:
            cand = [merge_cfg(layers, rho, s)['name'] for s in ('cls', 'pos')]
            attr = 'sim'
        cand = [n for n in cand if n in dev]
        if not cand:
            log.append({'schedule': key, 'status': 'no dev result'})
            continue
        best = max(cand, key=lambda n: (float(dev[n]['top1']), -TIE_ORDER[by_name[n][attr]]))
        chosen = [best]
        if exp == 'E006':
            chosen += [prune_cfg(layers, rho, 'unif')['name']] + [prune_cfg(layers, rho, 'rand', s)['name'] for s in RAND_SEEDS]
        for n in dict.fromkeys(chosen):
            out.append(by_name[n])
        log.append({'schedule': key, 'picked': best, 'dev_top1': {n: float(dev[n]['top1']) for n in cand}})
    return annotate([dict(c) for c in out]), log


def e008(e006_test):
    """Picked score per schedule = the non-unif, non-rand score of the E006 test list, else unif (unif was picked)."""
    by_sched = {}
    for c in e006_test:
        if c['mode'] == 'prune' and c['score'] != 'rand':
            by_sched.setdefault((tuple(c['layers']), c['rho']), []).append(c['score'])
    tc, vifi, flags = [none_cfg()], [none_cfg()], []
    for (layers, rho), scores in by_sched.items():
        picked = next((s for s in scores if s != 'unif'), 'unif')
        tc += [prune_cfg(layers, rho, picked), prune_cfg(layers, rho, picked, mode='prune_ctx')]
        score_v = 'red' if picked == 'attn' else picked
        if score_v != picked:
            flags.append(f'{sched_key(layers, rho)}: attn not available for ViFi-CLIP -> red')
        vifi += [prune_cfg(layers, rho, score_v), prune_cfg(layers, rho, 'unif')]
    dedup = lambda xs: list({x['name']: x for x in xs}.values())  # noqa: E731
    return annotate(dedup(tc)), annotate(dedup(vifi)), flags


def e010(summaries, grids, top):
    specs = {}
    for g in grids:
        for c in json.load(open(g)):
            specs[c['name']] = c
    rows = []
    for s in summaries:
        rows += [r for r in csv.DictReader(open(s, encoding='utf-8')) if r['config'] != 'none']
    rows.sort(key=lambda r: -float(r['top1']))
    chosen, seen = [none_cfg()], set()
    for r in rows:
        if r['config'] in seen or r['config'] not in specs:
            continue
        chosen.append(specs[r['config']])
        seen.add(r['config'])
        if len(chosen) == top + 1:
            break
    return annotate([dict(c) for c in chosen]), [{'config': r['config'], 'ucf_test_top1': r['top1']} for r in rows[:top]]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('grid'); g.add_argument('--exp', required=True); g.add_argument('--out', required=True)
    p = sub.add_parser('pick'); p.add_argument('--exp', required=True); p.add_argument('--grid', required=True)
    p.add_argument('--dev-summary', required=True); p.add_argument('--out', required=True)
    e = sub.add_parser('e008'); e.add_argument('--e006-test', required=True)
    e.add_argument('--out-tc', required=True); e.add_argument('--out-vifi', required=True)
    t = sub.add_parser('e010'); t.add_argument('--test-summaries', nargs='+', required=True)
    t.add_argument('--grids', nargs='+', required=True); t.add_argument('--top', type=int, default=3)
    t.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd == 'grid':
        cfgs = grid(a.exp)
        json.dump(cfgs, open(a.out, 'w'), indent=1)
        print(f'{len(cfgs)} configs -> {a.out}')
        for layers, rho in SCHEDULES:
            fpb = frames_per_block(layers, rho)
            print(f'  {sched_key(layers, rho):12s} frames/block {fpb}  budget {sum(fpb) / 192:.3f}')
    elif a.cmd == 'pick':
        cfgs, log = pick(a.exp, json.load(open(a.grid)), read_summary(a.dev_summary))
        json.dump(cfgs, open(a.out, 'w'), indent=1)
        json.dump({'rule': __doc__.split('Selection rules')[1].strip(), 'picks': log},
                  open(a.out.replace('.json', '_pick_log.json'), 'w'), indent=1)
        print(json.dumps(log, indent=1))
    elif a.cmd == 'e008':
        tc, vifi, flags = e008(json.load(open(a.e006_test)))
        json.dump(tc, open(a.out_tc, 'w'), indent=1)
        json.dump(vifi, open(a.out_vifi, 'w'), indent=1)
        print(f'TC-CLIP {len(tc)} configs, ViFi-CLIP {len(vifi)} configs', flags)
    else:
        cfgs, log = e010(a.test_summaries, a.grids, a.top)
        json.dump(cfgs, open(a.out, 'w'), indent=1)
        print(json.dumps(log, indent=1))


if __name__ == '__main__':
    main()
