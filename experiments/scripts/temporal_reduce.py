"""Training-free progressive temporal reduction inside the TC-CLIP image encoder (naver-ai/tc-clip @ 8728fe4).

Candidates of research/05_methodology.md, shared by E006-E010:
  prune      Candidate A   : before block l in S keep ceil(rho * T_cur) frames ranked by a score; later blocks (and the
                             context tokens they build) only see the kept frames.
  merge      Candidate B   : before block l in S merge temporally ADJACENT frames (position-wise size-weighted average of
                             all 197 tokens) until ceil(rho * T_cur) frames remain; sim = CLS cosine or mean same-position
                             token cosine.
  prune_ctx  Candidate A+  : as prune, but the seed tokens of every pruned frame (indices chosen by the previous block's
                             CLS attention, values = previous block output) are kept in a frozen memory and join the seed
                             pool of every later block's context-token summarisation (bipartite soft matching).
  none                     : identity; must reproduce the official forward bit-for-bit (self-check in the eval script).
Scores (prune / prune_ctx): rand (per-video seeded), unif (segment centres of the current frames), red
(1 - max cos to the adjacent frames' CLS), dev (1 - cos(CLS_t, mean CLS)), attn (sum of the previous block's
head-averaged CLS->patch attention over that frame's seed tokens; TC-CLIP computes it anyway, Eq. 5),
gtim_tf (training-free Global-Temporal Importance, gtim.py), gtim (learned GTIM, checkpoint in spec key 'gtim_ckpt',
trained for the reduction layer), oracle (diagnostic, E024: per-frame utility of the full model, set by the caller in
Reducer.frame_utility [B, T]; only for a single reduction step on the full T frames).
Video feature = size-weighted mean of the remaining frames' final CLS (sizes: 1 per frame; merge adds sizes; prune with
absorb=True gives a pruned frame's size to the nearest kept frame in time). No proportional attention (blocks unchanged).

Usage:
    from temporal_reduce import Reducer, Spec
    red = Reducer(model)                       # model = TCCLIP from trainers.build_trainer.returnCLIP
    red.set(Spec(mode='prune', layers=(4,), rho=0.25, score='red'))
    red.video_ids = file_ids                   # per-video seeds for score='rand' (optional)
    logits = model(x)['logits']                # red.last_schedule = frames per block, e.g. [16, 16, 16, 4, ...]
    red.remove()                               # restore the official forward
Layer convention: l = 1..12 is the TC block index; reducing "at l" changes the input of block l (block l-1 output).
"""
import math
import types
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
import torch.nn.functional as F

N_PATCH = 196
N_TOK = 1 + N_PATCH
SCORES = ('rand', 'unif', 'red', 'dev', 'attn', 'gtim_tf', 'gtim', 'oracle')


@dataclass
class Spec:
    mode: str = 'none'                 # none | prune | merge | prune_ctx
    layers: tuple = ()                 # blocks (1-based) whose INPUT is reduced
    rho: float = 1.0                   # keep ratio per reduction step
    score: str = 'unif'                # prune / prune_ctx: rand | unif | red | dev | attn | gtim_tf | gtim | oracle
    sim: str = 'cls'                   # merge: cls | pos
    seed: int = 0                      # rand
    absorb: bool = False               # prune: give pruned sizes to the nearest kept frame
    name: str = ''
    extra: dict = field(default_factory=dict)

    @staticmethod
    def from_dict(d):
        d = dict(d)
        d['layers'] = tuple(d.get('layers', ()))
        known = {k: d.pop(k) for k in list(d) if k in Spec.__dataclass_fields__}
        return Spec(**known, extra=d)

    def to_dict(self):
        out = asdict(self)
        out['layers'] = list(self.layers)
        return out

    def schedule(self, T, n_blocks=12):
        """Frames entering each block (analytic, the same for every video)."""
        sched, t = [], T
        for l in range(1, n_blocks + 1):
            if self.mode != 'none' and l in self.layers and t > 1:
                t = max(1, math.ceil(self.rho * t))
            sched.append(t)
        return sched


def _keep_count(rho, t):
    return max(1, math.ceil(rho * t))


class Reducer:
    def __init__(self, model):
        self.model = model
        self.enc = model.image_encoder
        assert type(self.enc).__name__ == 'TCVisionTransformer', type(self.enc).__name__
        self.blocks = list(self.enc.transformer.resblocks)
        self.T0 = self.enc.transformer.T
        self.spec = Spec()
        self.video_ids = None
        self.frame_utility = None          # [B, T] for score='oracle' (set by the caller before each forward)
        self.last_schedule = None
        self._gtim = {}                    # checkpoint path -> (module, meta)
        self._stash = {}
        self._orig_forward = self.enc.forward
        self._orig_seed = [b.attn.get_seed_index for b in self.blocks]
        for i, b in enumerate(self.blocks):
            b.attn.get_seed_index = types.MethodType(self._make_seed_fn(i), b.attn)
        self.enc.forward = types.MethodType(self._make_forward(), self.enc)

    def set(self, spec):
        assert spec.mode in ('none', 'prune', 'merge', 'prune_ctx'), spec.mode
        if spec.mode in ('prune', 'prune_ctx'):
            assert spec.score in SCORES, spec.score
            if spec.score == 'gtim':
                assert spec.extra.get('gtim_ckpt'), 'score gtim needs "gtim_ckpt" in the config'
                assert len(spec.layers) == 1, 'score gtim: one reduce step only (the scorer is trained for one block)'
                # load now, never inside a forward: jit.trace (fvcore) cannot record load_state_dict
                self._gtim_module(spec.extra['gtim_ckpt'], spec.layers[0], next(self.enc.parameters()).device)
            if spec.score == 'oracle':
                assert len(spec.layers) == 1 and spec.mode == 'prune', 'oracle: one prune step only'
        if spec.mode == 'merge':
            assert spec.sim in ('cls', 'pos'), spec.sim
        assert all(2 <= l <= len(self.blocks) for l in spec.layers), 'reduce at blocks 2..12 (block 1 input CLS are identical)'
        self.spec = spec

    def remove(self):
        self.enc.forward = self._orig_forward
        for b, f in zip(self.blocks, self._orig_seed):
            b.attn.get_seed_index = f
        for b in self.blocks:
            b.T = b.attn.T = self.T0

    # ---- stash seed index + per-frame CLS attention mass of every block (same computation as the official one)
    def _make_seed_fn(self, i):
        stash = self._stash

        def get_seed_index(attn_mod, attn):
            B, T = attn.size(0) // attn_mod.T, attn_mod.T
            cls_attn = attn[:, :, 0, 1:1 + attn_mod.num_patches]
            cls_attn = cls_attn.reshape(B, T, attn_mod.num_heads, attn_mod.num_patches).mean(dim=2)
            val, idx = torch.topk(cls_attn, attn_mod.top_s, dim=2, largest=True, sorted=True)
            stash[i] = {'idx': idx, 'attn_mass': val.float().sum(-1)}            # [B, T, s], [B, T]
            return idx
        return get_seed_index

    # ---- replacement for TCVisionTransformer.forward
    def _make_forward(self):
        red = self
        from einops import rearrange
        from tome.utils import parse_r

        def forward(enc, x, return_layer_num=None, return_attention=False, return_source=False):
            assert not return_attention and not return_source, 'not supported with temporal reduction'
            B, T, C, H, W = x.size()
            x = x.reshape(-1, C, H, W)
            x = enc.conv1(x)
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            x = torch.cat([enc.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1],
                                                                         dtype=x.dtype, device=x.device), x], dim=1)
            x = enc.add_positional_embedding(x, B, T)
            x = rearrange(x, '(B T) N D -> B (T N) D', B=B, T=T)
            x = enc.ln_pre(x)
            enc._tome_info["r"] = parse_r(enc.num_layers, (enc.tome_r, enc.tome_d))
            enc._tome_info["size"] = None
            enc._tome_info["source"] = None
            enc._tome_info["trace_source"] = False
            out = red._run_blocks(x, B, T, enc._tome_info, list(return_layer_num))
            feats_by_layer, sizes = out
            # ln_post + proj exactly as the official code: per returned layer, [cls(T_l) | context] -> LN -> proj
            cls_out, ctx_out = [], []
            same_T = len({f.size(1) - c for f, c in feats_by_layer}) == 1
            if same_T:
                feats = torch.stack([f for f, _ in feats_by_layer], dim=1)       # [B, n_layer, T_l + k, D]
                feats = enc.ln_post(feats)
                if enc.proj is not None:
                    feats = feats @ enc.proj
                t_last = feats_by_layer[-1][0].size(1) - feats_by_layer[-1][1]
                cls_tokens, context_tokens = feats[:, :, :t_last, :], feats[:, :, t_last:, :]
            else:   # different frame counts between returned layers: process layer by layer
                for f, k in feats_by_layer:
                    g = enc.ln_post(f)
                    g = g @ enc.proj if enc.proj is not None else g
                    cls_out.append(g[:, :g.size(1) - k]), ctx_out.append(g[:, g.size(1) - k:])
                cls_tokens = cls_out[-1][:, None]
                context_tokens = torch.stack(ctx_out, dim=1)
            if red.spec.mode != 'none' and not torch.all(sizes == 1):
                # size-weighted temporal mean via the official unweighted mean: scale CLS_t by T_l * m_t / sum(m)
                w = sizes / sizes.sum(dim=1, keepdim=True) * sizes.size(1)
                cls_tokens = cls_tokens * w[:, None, :, None].to(cls_tokens.dtype)
            return cls_tokens, context_tokens, None, []
        return forward

    def _run_blocks(self, x, B, T, tome_info, layer_list):
        spec = self.spec
        t_cur = T
        sizes = torch.ones(B, T, device=x.device, dtype=torch.float32)
        memory = None
        feats, sched = [], []
        self._stash.clear()
        for i, block in enumerate(self.blocks):
            l = i + 1
            if spec.mode != 'none' and l in spec.layers and t_cur > 1:
                x, t_cur, sizes, memory = self._reduce(x, B, t_cur, sizes, memory, i)
            block.T = block.attn.T = t_cur
            if memory is None:
                x, _ = block(x, tome_info=tome_info, return_attention=False)
            else:
                x = self._block_with_memory(block, x, t_cur, tome_info, memory)
            sched.append(t_cur)
            if i in layer_list:
                N = N_TOK
                frames, ctx = x[:, :t_cur * N, :], x[:, t_cur * N:, :]
                cls = frames.reshape(B, t_cur, N, -1)[:, :, 0, :]
                feats.append((torch.cat([cls, ctx], dim=1), ctx.size(1)))
        for b in self.blocks:
            b.T = b.attn.T = self.T0
        self.last_schedule = sched
        return feats, sizes

    # ---- one reduction step on the input of block i (= output of block i-1)
    def _reduce(self, x, B, t_cur, sizes, memory, i):
        spec = self.spec
        N = N_TOK
        frames, ctx = x[:, :t_cur * N, :], x[:, t_cur * N:, :]
        D = x.size(-1)
        fr = frames.reshape(B, t_cur, N, D)
        t_new = _keep_count(spec.rho, t_cur)
        if spec.mode == 'merge':
            fr, sizes = self._merge_adjacent(fr, sizes, t_new)
        else:
            keep = self._select(fr, sizes, t_cur, t_new, i)                          # [B, t_new] sorted
            if spec.absorb:
                sizes = self._absorb(sizes, keep)
            else:
                sizes = sizes.gather(1, keep)
            if spec.mode == 'prune_ctx':
                memory = self._extend_memory(fr, keep, t_cur, i, memory)
            fr = fr.gather(1, keep[:, :, None, None].expand(-1, -1, N, D))
        t_new = fr.size(1)
        x = torch.cat([fr.reshape(B, t_new * N, D), ctx], dim=1)
        return x, t_new, sizes, memory

    def _select(self, fr, sizes, t_cur, t_new, i):
        spec, B, dev = self.spec, fr.size(0), fr.device
        if spec.score == 'unif':
            idx = torch.tensor([int((j + 0.5) * t_cur / t_new) for j in range(t_new)], device=dev)
            return idx[None].expand(B, -1).contiguous()
        if spec.score == 'rand':
            ids = self.video_ids if self.video_ids is not None else list(range(B))
            s = torch.stack([torch.from_numpy(np.random.default_rng(
                (spec.seed * 1_000_003 + int(v) * 7919 + i) % (2 ** 32)).random(t_cur)) for v in ids]).to(dev)
        elif spec.score in ('gtim_tf', 'gtim'):
            import gtim as gt
            desc = gt.frame_descriptor(fr)
            if spec.score == 'gtim_tf':
                s = gt.gtim_tf_score(desc, alpha=float(spec.extra.get('alpha', 0.5)))
            else:
                s = self._gtim_module(spec.extra['gtim_ckpt'], i + 1, dev)(desc).float()
        elif spec.score == 'oracle':
            u = self.frame_utility
            assert u is not None and u.shape == (B, t_cur) and t_cur == self.T0, 'oracle needs frame_utility [B, T0]'
            s = u.to(dev).float()
        else:
            c = fr[:, :, 0, :].float()                                                # CLS [B, T, D]
            if spec.score == 'red':
                cn = F.normalize(c, dim=-1)
                adj = (cn[:, :-1] * cn[:, 1:]).sum(-1)                                # [B, T-1]
                left = torch.cat([torch.full_like(adj[:, :1], -2), adj], 1)
                right = torch.cat([adj, torch.full_like(adj[:, :1], -2)], 1)
                s = 1 - torch.maximum(left, right)
            elif spec.score == 'dev':
                mean = (c * sizes[:, :, None]).sum(1) / sizes.sum(1, keepdim=True)
                s = 1 - (F.normalize(c, dim=-1) * F.normalize(mean, dim=-1)[:, None]).sum(-1)
            else:   # attn: previous block's CLS attention mass on its seed tokens
                st = self._stash[i - 1]
                assert st['attn_mass'].size(1) == t_cur
                s = st['attn_mass']
        keep = torch.topk(s, t_new, dim=1, largest=True, sorted=False).indices
        return keep.sort(dim=1).values

    def _gtim_module(self, path, layer, dev):
        if path not in self._gtim:
            import gtim as gt
            m, meta = gt.load(path, dev)
            m.eval().requires_grad_(False)     # inference only; jit.trace needs grad-free constants (not in the encoder tree)
            assert int(meta['layer']) == layer, f'{path} was trained for block {meta["layer"]}, used at block {layer}'
            self._gtim[path] = (m, meta)
        return self._gtim[path][0]

    @staticmethod
    def _absorb(sizes, keep):
        B, T = sizes.shape
        new = sizes.gather(1, keep).clone()
        pos = torch.arange(T, device=sizes.device)
        for b in range(B):
            kept = keep[b]
            dropped = [t for t in range(T) if t not in set(kept.tolist())]
            for t in dropped:
                j = int(torch.argmin((kept - t).abs()))          # nearest kept frame (earlier one on ties)
                new[b, j] += sizes[b, t]
        return new

    def _extend_memory(self, fr, keep, t_cur, i, memory):
        """Seed tokens (previous block's seed indices) of the frames pruned now -> frozen memory [B, M, D]."""
        st = self._stash[i - 1]
        idx = st['idx']                                                               # [B, t_cur, s]
        assert idx.size(1) == t_cur
        B, _, N, D = fr.shape
        mem = []
        for b in range(B):
            kept = set(keep[b].tolist())
            dropped = [t for t in range(t_cur) if t not in kept]
            if dropped:
                d = torch.tensor(dropped, device=fr.device)
                patches = fr[b, d, 1:, :]                                             # [n_drop, 196, D]
                tok = patches.gather(1, idx[b, d][:, :, None].expand(-1, -1, D))      # [n_drop, s, D]
                mem.append(tok.reshape(-1, D))
            else:
                mem.append(fr.new_zeros(0, D))
        m = max(t.size(0) for t in mem)
        assert all(t.size(0) == m for t in mem), 'same number of pruned frames for every video'
        new = torch.stack(mem)
        return new if memory is None else torch.cat([memory, new], dim=1)

    def _block_with_memory(self, block, x, T, tome_info, memory):
        """TCAttentionBlock.forward with the memory tokens added to the seed pool of the context summarisation."""
        N, TN = N_TOK, T * N_TOK
        x_attn, seed_index, _ = block.attn(block.ln_1(x), return_attention=False)
        x = x[:, :TN, :] + x_attn
        context_tokens = self._summarize_with_memory(block, x, seed_index, tome_info, memory)
        x = torch.cat([x, context_tokens], dim=1)
        return x + block.mlp(block.ln_2(x))

    @staticmethod
    def _summarize_with_memory(block, x, index, tome_info, memory):
        """Copy of TCAttentionBlock.summarize_context_tokens (tc-clip 8728fe4) + memory tokens in the seed pool."""
        from einops import rearrange
        from tome.merge import bipartite_soft_matching, merge_wavg
        from tome.utils import schedule_r_constant
        B, T, D = x.size(0), block.T, x.size(-1)
        N = x.size(1) // T
        patch_tokens = rearrange(x, 'B (T N) D -> B T N D', T=T, N=N)[:, :, 1:1 + block.num_patches, :]
        Np, Ns = patch_tokens.size(2), index.size(2)
        index_expand = torch.arange(T, device=x.device).unsqueeze(0).unsqueeze(2).repeat(B, 1, Ns) * Np
        index_flatten = (index + index_expand).reshape(B, -1)
        patch_tokens = rearrange(patch_tokens, 'B T Np D -> B (T Np) D')
        seed_tokens = patch_tokens.gather(dim=1, index=index_flatten.unsqueeze(-1).expand(-1, -1, D))
        seed_tokens = torch.cat([seed_tokens, memory.to(seed_tokens.dtype)], dim=1)
        default_r = tome_info["r"].pop(0)
        r_schedule, _ = schedule_r_constant(start_number=seed_tokens.size(1), final_number=block.num_context_token,
                                            r=default_r)
        tome_info['source'] = None
        tome_info['size'] = None
        for r in r_schedule:
            merge, _ = bipartite_soft_matching(seed_tokens.clone(), r, tome_info["class_token"], tome_info["distill_token"])
            seed_tokens, tome_info['size'] = merge_wavg(merge, seed_tokens, tome_info["size"])
        return seed_tokens

    def _merge_adjacent(self, fr, sizes, t_new):
        """Merge temporally adjacent frames (rounds of disjoint pairs, best similarity first) until t_new remain."""
        B, T, N, D = fr.shape
        spec_sim = self.spec.sim
        out_f, out_m = [], []
        for b in range(B):
            f, m = fr[b], sizes[b].clone()
            frames = [f[t] for t in range(T)]
            ms = [m[t] for t in range(T)]
            while len(frames) > t_new:
                n = len(frames)
                sims = []
                for t in range(n - 1):
                    if spec_sim == 'cls':
                        s = F.cosine_similarity(frames[t][0].float(), frames[t + 1][0].float(), dim=0)
                    else:
                        s = F.cosine_similarity(frames[t].float(), frames[t + 1].float(), dim=-1).mean()
                    sims.append(float(s))
                need = n - t_new
                order = sorted(range(n - 1), key=lambda t: -sims[t])
                used, chosen = set(), []
                for t in order:                         # disjoint pairs, at most floor(n/2) per round
                    if t in used or t + 1 in used:
                        continue
                    chosen.append(t)
                    used.update((t, t + 1))
                    if len(chosen) == need:
                        break
                chosen = set(chosen)
                nf, nm, t = [], [], 0
                while t < n:
                    if t in chosen:
                        w = ms[t] + ms[t + 1]
                        nf.append(((ms[t] * frames[t].float() + ms[t + 1] * frames[t + 1].float()) / w).to(fr.dtype))
                        nm.append(w)
                        t += 2
                    else:
                        nf.append(frames[t])
                        nm.append(ms[t])
                        t += 1
                frames, ms = nf, nm
            out_f.append(torch.stack(frames))
            out_m.append(torch.stack(ms))
        return torch.stack(out_f), torch.stack(out_m)


def vision_budget(spec, T=16, n_blocks=12):
    """Analytic share of the 12 TC blocks' frame-tokens kept: sum_l T_l / (12 T). Exact GFLOPs: tcclip_reduce_cost.py."""
    return sum(spec.schedule(T, n_blocks)) / (n_blocks * T)
