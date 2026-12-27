"""E024-E026 config lists for GTIM + Top-K frame selection (pre-registered; written before any dev/test result).

    python gtim_plan.py dev-a  --ckpt-dir D --out E024_dev_a.json                    # layer sweep (dev1000)
    python gtim_plan.py pick-layer --dev-summary <dev_a>/summary.csv --out E024_layer_pick.json
    python gtim_plan.py dev-b  --layer L --ckpt-dir D --out E024_dev_b.json          # full score set at L (dev1000)
    python gtim_plan.py test   --layer L --ckpt-dir D --out E024_test.json           # UCF101 split 1 test
    python gtim_plan.py hmdb   --layer L --ckpt-dir D --out E026_hmdb.json           # HMDB51 split 1 (transfer)
    python gtim_plan.py cost   --layer L --ckpt-dir D --out E025_cost.json           # GFLOPs / latency / memory

Single reduction step before block L (report: "Top-K before the later Transformer blocks"), keep ratio rho of the 16
frames: ceil(rho * 16) = 15 / 12 / 8 / 4 frames for rho = 0.9 / 0.75 / 0.5 / 0.25; rho = 1.0 keeps every frame and only
measures the scorer overhead (must be bit-identical to 'none'). Names: G_L{L}_r{rho}_{score}[_s{seed}].
Scores: unif (Uniform Selection inside the network = the report's baseline 2), rand (seeded), gtim_tf (training-free
GTIM), gtim_tch (learned GTIM, label-free target), gtim_sup (learned, label target, diagnostic), oracle_tch /
oracle_gt (diagnostic upper bounds: per-frame utility of the full model; need the full forward, not a method;
run on dev only).
Layer rule (pick-layer, fixed in advance): L* = layer with the highest mean dev Top-1 of gtim_tch over rho in
{0.75, 0.5, 0.25}; ties -> the earlier layer (cheaper).
"""
import argparse
import csv
import json
import os

DEV_A_LAYERS = (2, 4, 7)
DEV_A_RHOS = (0.75, 0.5, 0.25)
RHOS = (0.9, 0.75, 0.5, 0.25)
HMDB_RHOS = (0.5, 0.25)
COST_RHOS = (1.0, 0.9, 0.75, 0.5, 0.25)
RAND_SEEDS_LOW = (0, 1, 2)      # rho <= 0.5 (where a difference to random is plausible)
RAND_SEEDS_HIGH = (0,)          # rho > 0.5


def rho_tag(r):
    return f'r{r:g}' if r != 1 else 'r1.0'


def cfg(layer, rho, score, ckpt_dir=None, seed=None):
    name = f'G_L{layer}_{rho_tag(rho)}_{score}' + (f'_s{seed}' if seed is not None else '')
    c = {'name': name, 'mode': 'prune', 'layers': [layer], 'rho': rho}
    if score in ('gtim_tch', 'gtim_sup'):
        c.update(score='gtim', gtim_ckpt=os.path.join(ckpt_dir, f'gtim_L{layer}_{score.split("_")[1]}.pt'))
    elif score in ('oracle_tch', 'oracle_gt'):
        c.update(score='oracle', target=score.split('_')[1])
    elif score == 'rand':
        c.update(score='rand', seed=seed)
    else:
        c.update(score=score)
    return c


NONE = {'name': 'none', 'mode': 'none'}


def dev_a(ckpt_dir):
    return [NONE] + [cfg(l, r, s, ckpt_dir) for l in DEV_A_LAYERS for r in DEV_A_RHOS for s in ('unif', 'gtim_tch')]


def dev_b(layer, ckpt_dir):
    out = [NONE]
    for r in RHOS:
        scores = ['rand', 'gtim_tf', 'gtim_sup', 'oracle_tch', 'oracle_gt']
        if r not in DEV_A_RHOS or layer not in DEV_A_LAYERS:
            scores = ['unif', 'gtim_tch'] + scores
        for s in scores:
            out.append(cfg(layer, r, s, ckpt_dir, seed=0 if s == 'rand' else None))
    return out


def test(layer, ckpt_dir, with_sup=False):
    out = [NONE]
    for r in RHOS:
        for s in ['unif', 'gtim_tf', 'gtim_tch'] + (['gtim_sup'] if with_sup else []):   # oracles: dev only (GPU budget)
            out.append(cfg(layer, r, s, ckpt_dir))
        for sd in (RAND_SEEDS_LOW if r <= 0.5 else RAND_SEEDS_HIGH):
            out.append(cfg(layer, r, 'rand', ckpt_dir, seed=sd))
    return out


def hmdb(layer, ckpt_dir):
    return [NONE] + [cfg(layer, r, s, ckpt_dir, seed=0 if s == 'rand' else None)
                     for r in HMDB_RHOS for s in ('unif', 'rand', 'gtim_tf', 'gtim_tch')]


def cost(layer, ckpt_dir):
    """none + unif / gtim_tch at every rho (rho = 1.0: scorer overhead) + gtim_tf at rho = 1.0 (its overhead)."""
    out = [NONE]
    for r in COST_RHOS:
        for s in ('unif', 'gtim_tch'):
            out.append(cfg(layer, r, s, ckpt_dir))
    out.append(cfg(layer, 1.0, 'gtim_tf', ckpt_dir))
    return out


def pick_layer(dev_rows):
    """dev_rows: {config name: row with 'top1'}. Returns (layer, log)."""
    means = {}
    for l in DEV_A_LAYERS:
        vals = [float(dev_rows[f'G_L{l}_{rho_tag(r)}_gtim_tch']['top1']) for r in DEV_A_RHOS]
        means[l] = sum(vals) / len(vals)
    best = max(means.values())
    layer = min(l for l, v in means.items() if v == best)
    unif = {l: sum(float(dev_rows[f'G_L{l}_{rho_tag(r)}_unif']['top1']) for r in DEV_A_RHOS) / len(DEV_A_RHOS)
            for l in DEV_A_LAYERS}
    return layer, {'rule': 'argmax_L mean dev Top-1 of gtim_tch over rho in ' + str(list(DEV_A_RHOS)) + ', ties -> earlier L',
                   'mean_dev_top1_gtim_tch': means, 'mean_dev_top1_unif (not used for the pick)': unif, 'picked_layer': layer}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['dev-a', 'pick-layer', 'dev-b', 'test', 'hmdb', 'cost'])
    ap.add_argument('--ckpt-dir', default='.')
    ap.add_argument('--layer', type=int)
    ap.add_argument('--dev-summary')
    ap.add_argument('--with-sup', action='store_true', help='test: also run gtim_sup (diagnostic)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd == 'pick-layer':
        rows = {r['config']: r for r in csv.DictReader(open(a.dev_summary))}
        layer, log = pick_layer(rows)
        json.dump(log, open(a.out, 'w'), indent=1)
        print(json.dumps(log))
        return
    if a.cmd == 'dev-a':
        c = dev_a(a.ckpt_dir)
    else:
        assert a.layer, '--layer required'
        c = {'dev-b': lambda: dev_b(a.layer, a.ckpt_dir), 'test': lambda: test(a.layer, a.ckpt_dir, a.with_sup),
             'hmdb': lambda: hmdb(a.layer, a.ckpt_dir), 'cost': lambda: cost(a.layer, a.ckpt_dir)}[a.cmd]()
    assert len({x['name'] for x in c}) == len(c)
    json.dump(c, open(a.out, 'w'), indent=1)
    print(f'{a.cmd}: {len(c)} configs -> {a.out}')


if __name__ == '__main__':
    main()
