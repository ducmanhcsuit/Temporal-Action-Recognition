"""Shared CPU code for Huong 3 (frame-level early exit, research/07_huong3_dung_som_theo_frame.md).

Used by e018_fixed_k.py and e019_early_exit.py. Reads the ViFi-CLIP feature cache written by E017
(experiments/scripts/e017_vificlip_cache.py). NumPy only, no GPU.

Cache layout, one folder per dataset (<cache>/<dataset>/):
  videos.txt              one basename per line; row i of every array below is video i
  labels.npy              int, repo label convention (= label column of datasets_splits/*/val*.txt)
  total_frames.npy        int, frames decord reports
  feats_u{K}.npy          float16 [V, K, D], K in {32,16,8,4,2,1}: CLIP visual output (after proj, NOT L2-normalised)
                          of the K segment-centre frames floor((i+0.5)N/K) = official ViFi-CLIP test sampling
  inds_u{K}.npy           int32 [V, K], decoded frame indices
  done.npy                bool [V], rows actually written
  text_feats.npy          float32 [C, D], text encoder output for 'a photo of a {class}.' (NOT normalised)
  class_names.json, meta.json (logit_scale_exp, ...), splits/val{1,2,3}.txt

ViFi-CLIP forward (trainers/vificlip.py @ c3a33eb, lines 173-195): mean over frames of the unnormalised image
features -> L2 normalise video and text -> logit_scale.exp() * cosine. logits_from_feats() reproduces this.
"""
import json
import os
from math import comb

import numpy as np

# ---- cost model (E003, experiments/results/results_E003/results/E003/summary.json; fvcore, 1 MAC = 1 FLOP, per view)
VIFI_GFLOPS_PER_FRAME = 17.583      # linear_fit_vision.vanilla_clip.gflops_per_frame (CLIP frame-mean = ViFi-CLIP)
VIFI_GFLOPS_INTERCEPT = -0.003      # linear_fit_vision.vanilla_clip.intercept, R2 1.0, fit on T in {4,6,8,12,16}
CLIP_TEXT_GFLOPS_101 = 115.71       # cost_table.csv vanilla_clip full 397.03 - vision 281.32 at 16f, 101 classes
HMDB_LABEL_SWAP = {20: 21, 21: 20, 44: 45, 45: 44}   # project/dataset.md section 2 (kick/kick_ball, sword/sword_exercise)
GRIDS = (32, 16, 8, 4, 2, 1)
LEVELS = (1, 2, 4, 8, 16)


def vifi_gflops(k):
    """Vision GFLOPs of k frames (linear fit of E003; k = 1, 2 extrapolated below the fitted range 4-16)."""
    return VIFI_GFLOPS_PER_FRAME * np.asarray(k, dtype=float) + VIFI_GFLOPS_INTERCEPT


def text_gflops_assumed(num_classes):
    """[Gia thuyet] CLIP text cost scaled linearly from the measured 101-class value. Paid once per dataset (cached)."""
    return CLIP_TEXT_GFLOPS_101 * num_classes / 101.0


# ---- nested index sets on the 32-frame lattice (research/07 section 3.3)
def nested_set(k, c=11, lattice=32):
    """S_K(c) = {(c + i*lattice/K) mod lattice : i < K}, sorted. S_K is a subset of S_2K for every c."""
    assert lattice % k == 0, (k, lattice)
    step = lattice // k
    return np.sort((c + step * np.arange(k)) % lattice)


# ---- cache
class Cache:
    def __init__(self, folder):
        self.folder = folder
        self.videos = [l.strip() for l in open(os.path.join(folder, 'videos.txt'), encoding='utf-8') if l.strip()]
        self.index = {v: i for i, v in enumerate(self.videos)}
        self.labels = np.load(os.path.join(folder, 'labels.npy')).astype(int)
        self.done = np.load(os.path.join(folder, 'done.npy'))
        self.meta = json.load(open(os.path.join(folder, 'meta.json'), encoding='utf-8'))
        self.class_names = json.load(open(os.path.join(folder, 'class_names.json'), encoding='utf-8'))
        self.dataset = self.meta['dataset']
        self.scale = float(self.meta['logit_scale_exp'])
        t = np.load(os.path.join(folder, 'text_feats.npy')).astype(np.float64)
        self.text = t / np.linalg.norm(t, axis=1, keepdims=True)
        self._feats = {}
        assert len(self.videos) == len(self.labels) == len(self.done)

    def feats(self, k):
        if k not in self._feats:
            self._feats[k] = np.load(os.path.join(self.folder, f'feats_u{k}.npy'), mmap_mode='r')
        return self._feats[k]

    def rows(self, videos):
        """Row indices of `videos`; raises if a video is missing or was not extracted."""
        missing = [v for v in videos if v not in self.index]
        assert not missing, f'{len(missing)} videos not in cache, e.g. {missing[:3]}'
        idx = np.array([self.index[v] for v in videos])
        assert self.done[idx].all(), f'{int((~self.done[idx]).sum())} videos not extracted yet'
        return idx

    def labels_for(self, idx, variant='official'):
        y = self.labels[idx]
        if variant == 'fixed':
            assert self.dataset == 'hmdb51', 'label fix only exists for HMDB51'
            y = np.array([HMDB_LABEL_SWAP.get(int(c), int(c)) for c in y])
        else:
            assert variant == 'official', variant
        return y


def read_list(path):
    """Video basenames from a split/dev file (`<video> [label]` per line)."""
    return [os.path.basename(l.split()[0]) for l in open(path, encoding='utf-8') if l.strip()]


def split_list(cache, split):
    return read_list(os.path.join(cache.folder, 'splits', f'val{split}.txt'))


# ---- logits / confidence
def logits_from_feats(f, text, scale):
    """f: [N, K, D] frame features -> [N, C] logits exactly as ViFi-CLIP (mean, L2 norm, scale * cosine)."""
    v = np.asarray(f, dtype=np.float64).mean(axis=1)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return scale * v @ text.T


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def margin(p):
    top2 = np.sort(p, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0]


def norm_entropy(p):
    return -(p * np.log(np.clip(p, 1e-30, None))).sum(axis=1) / np.log(p.shape[1])


def fixed_logits(cache, idx, family, k, c=11):
    """Logits of a fixed-K baseline. family: 'S' (nested S_K(c) on the u32 lattice) or 'U' (segment centres, own grid)."""
    if family == 'S':
        f = cache.feats(32)[idx][:, nested_set(k, c)]
    elif family == 'U':
        f = cache.feats(k)[idx]
    else:
        raise ValueError(family)
    return logits_from_feats(f, cache.text, cache.scale)


def level_logits(cache, idx, levels=LEVELS, c=11):
    """[L, N, C] logits at every early-exit level, frames S_K(c) of the u32 lattice (nested)."""
    f32 = np.asarray(cache.feats(32)[idx], dtype=np.float64)
    return np.stack([logits_from_feats(f32[:, nested_set(k, c)], cache.text, cache.scale) for k in levels])


# ---- early-exit policy (research/07 section 3.4)
def confidence(level_z, criterion):
    """[L, N] confidence score where larger = more confident (margin, or 1 - normalised entropy)."""
    out = []
    for z in level_z:
        p = softmax(z)
        out.append(margin(p) if criterion == 'margin' else 1.0 - norm_entropy(p))
    return np.stack(out)


def apply_policy(conf, level_z, tau, levels=LEVELS):
    """Stop at the first level with conf >= tau, else the last one.
    For entropy, conf = 1 - H~ so 'H~ <= tau_H' is 'conf >= 1 - tau_H' (callers convert).
    Returns (stop_level_index [N], k_used [N], pred [N])."""
    L, N = conf.shape
    ok = conf >= tau
    first = np.where(ok.any(axis=0), ok.argmax(axis=0), L - 1)
    preds = level_z.argmax(axis=2)               # [L, N]
    pred = preds[first, np.arange(N)]
    return first, np.asarray(levels)[first], pred


def tau_grid():
    """Margin thresholds 0.00..1.00 (step 0.01) plus 1.01 (never stop early). Entropy uses conf = 1 - H~, same grid."""
    return np.round(np.append(np.arange(0, 101) / 100.0, 1.01), 2)


# ---- statistics (paired, per video)
def mcnemar_exact(ref_ok, ok):
    """Same as experiments/scripts/analyze_e005_paired.py."""
    lost, gained = int((ref_ok & ~ok).sum()), int((~ref_ok & ok).sum())
    n, k = lost + gained, min(lost, gained)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return lost, gained, p


def bootstrap_mean_ci(d_per_split, n_boot=2000, seed=0):
    """d_per_split: list of 1-D arrays of per-video differences (one per split). Resample videos within each split,
    average the per-split means. Returns (point, lo, hi) in the units of d (multiply by 100 for points)."""
    rng = np.random.default_rng(seed)
    point = float(np.mean([d.mean() for d in d_per_split]))
    boots = np.zeros(n_boot)
    for b in range(n_boot):
        boots[b] = np.mean([d[rng.integers(0, len(d), len(d))].mean() for d in d_per_split])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def signflip_p(d_per_split, n_perm=10000, seed=0):
    """Two-sided paired sign-flip permutation p-value of the mean over splits of the per-split mean difference."""
    rng = np.random.default_rng(seed)
    obs = abs(np.mean([d.mean() for d in d_per_split]))
    count = 0
    for _ in range(n_perm):
        stat = np.mean([(d * rng.choice((-1.0, 1.0), len(d))).mean() for d in d_per_split])
        count += abs(stat) >= obs - 1e-12
    return (count + 1) / (n_perm + 1)


def interp_baseline(points, g):
    """points: sorted list of (gflops, correct_vector) for fixed K. Returns (w, lo, hi, expected-correct vector)
    of the random mixture of the two neighbouring K with mean cost g (research/07 section 6.2). Clamped at the ends."""
    gs = [p[0] for p in points]
    if g <= gs[0]:
        return 0.0, 0, 0, points[0][1].astype(float)
    if g >= gs[-1]:
        return 1.0, len(gs) - 1, len(gs) - 1, points[-1][1].astype(float)
    hi = int(np.searchsorted(gs, g))
    lo = hi - 1
    w = (g - gs[lo]) / (gs[hi] - gs[lo])
    return float(w), lo, hi, (1 - w) * points[lo][1] + w * points[hi][1]


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
