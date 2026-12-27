"""GTIM - Global-Temporal Importance Module: frame scorer for Top-K frame selection inside TC-CLIP (E023-E026).

Idea (reports/Report_Group-Contextualization-for-Video-Recognition.docx, section 4): Group Contextualization (GC)
recalibrates feature channels with a GLOBAL context branch (ECal-G) and a LOCAL TEMPORAL branch (ECal-L, 1-D temporal
conv). GC itself never removes frames. GTIM reuses the two branches to SCORE frames; temporal_reduce.Reducer keeps the
Top-K frames before block l, so every later block really processes fewer tokens.

Two scorers, both on a per-frame descriptor d_t = [CLS_t, mean of the 196 patch tokens of frame t] taken from the
input of the reduction block (= output of block l-1, 2 x 768 dims):
  gtim_tf  training-free analogue: global = ||d_t - mean_t d_t|| (distance to the video context, ECal-G analogue),
           local = ||d_t - (d_{t-1} + d_{t+1}) / 2|| (fixed 1-D temporal conv [-1/2, 1, -1/2], ECal-L analogue),
           both z-scored within the video, score = alpha * z(global) + (1 - alpha) * z(local).
  GTIM     learned (~0.27 M params): LN -> Linear(1536 -> H); ECal-G gate = sigmoid(MLP(mean_t h)); ECal-L gate =
           sigmoid(pointwise(depthwise temporal conv k=3 (h))); head MLP on [h * g_G, h * g_L, h - mean_t h] -> score.
Training target (label-free, gtim_train.py): the frozen full 16-frame TC-CLIP gives per-frame logits
z_t = s * cos(CLS^final_t, text_c); utility u_t = log softmax(z_t)[y_hat] with y_hat = teacher prediction ('tch') or the
true label ('sup', diagnostic only: uses target labels, NOT zero-shot). Loss: pairwise RankNet on u (top-K selection
needs the whole ranking, not only the best frame).

FrameLogitProbe (used by gtim_cache.py and by the 'oracle' score of tcclip_reduce_eval.py) reads per-frame logits of
the official TC-CLIP forward through forward hooks; it does not change the computation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

DESC_DIM = 2 * 768
TARGETS = ('tch', 'sup')


def frame_descriptor(fr):
    """fr [B, T, 197, D] frame tokens (CLS first) -> [B, T, 2D] float32 = [CLS, mean of patch tokens]."""
    return torch.cat([fr[:, :, 0, :].float(), fr[:, :, 1:, :].float().mean(2)], dim=-1)


def _split_ln(desc):
    """Per-frame LayerNorm of the CLS half and of the patch-mean half separately (removes the dominant-channel scale
    of the raw CLS seen in E004, keeps the two halves comparable)."""
    h = desc.size(-1) // 2
    c, p = desc[..., :h], desc[..., h:]
    return torch.cat([F.layer_norm(c, c.shape[-1:]), F.layer_norm(p, p.shape[-1:])], dim=-1)


def _z(s):
    return (s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True) + 1e-6)


def gtim_tf_score(desc, alpha=0.5):
    """Training-free GTIM score [B, T] from descriptors [B, T, 2D] (T >= 2)."""
    d = _split_ln(desc.float())
    g = (d - d.mean(1, keepdim=True)).norm(dim=-1)
    pad = torch.cat([d[:, :1], d, d[:, -1:]], dim=1)                 # replicate padding at both ends
    loc = (d - 0.5 * (pad[:, :-2] + pad[:, 2:])).norm(dim=-1)
    return alpha * _z(g) + (1 - alpha) * _z(loc)


class GTIM(nn.Module):
    def __init__(self, in_dim=DESC_DIM, hid=128, k_local=3, dropout=0.1):
        super().__init__()
        self.cfg = {'in_dim': in_dim, 'hid': hid, 'k_local': k_local, 'dropout': dropout}
        self.ln_c, self.ln_p = nn.LayerNorm(in_dim // 2), nn.LayerNorm(in_dim // 2)
        self.inp = nn.Linear(in_dim, hid)
        self.g_mlp = nn.Sequential(nn.Linear(hid, max(hid // 4, 1)), nn.ReLU(), nn.Linear(max(hid // 4, 1), hid))
        self.l_dw = nn.Conv1d(hid, hid, k_local, padding=k_local // 2, groups=hid, padding_mode='replicate')
        self.l_pw = nn.Conv1d(hid, hid, 1)
        self.head = nn.Sequential(nn.Linear(3 * hid, hid), nn.GELU(), nn.Dropout(dropout), nn.Linear(hid, 1))

    def forward(self, desc):
        """desc [B, T, in_dim] -> scores [B, T] (higher = keep)."""
        h2 = desc.size(-1) // 2
        x = torch.cat([self.ln_c(desc[..., :h2]), self.ln_p(desc[..., h2:])], dim=-1)
        h = self.inp(x)                                               # [B, T, H]
        g = h.mean(1, keepdim=True)                                   # global context [B, 1, H]
        a_g = torch.sigmoid(self.g_mlp(g))                            # ECal-G channel gate
        a_l = torch.sigmoid(self.l_pw(F.relu(self.l_dw(h.transpose(1, 2)))).transpose(1, 2))   # ECal-L gate [B, T, H]
        return self.head(torch.cat([h * a_g, h * a_l, h - g], dim=-1)).squeeze(-1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def save(path, model, meta):
    torch.save({'state_dict': model.state_dict(), 'cfg': model.cfg, 'meta': meta}, path)


def load(path, device='cpu'):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = GTIM(**ck['cfg'])
    m.load_state_dict(ck['state_dict'])
    return m.to(device).eval(), ck['meta']


# ---- targets and losses (gtim_train.py)
def utilities(frame_logits, target_cls):
    """frame_logits [N, T, C], target_cls [N] -> u [N, T] = log softmax over classes of each frame, at target_cls."""
    lp = torch.log_softmax(frame_logits.float(), dim=-1)
    return lp.gather(-1, target_cls.view(-1, 1, 1).expand(-1, lp.size(1), 1)).squeeze(-1)


def ranknet_loss(score, u, min_gap=0.1):
    """Pairwise logistic loss over frame pairs (i, j) with z(u)_i - z(u)_j > min_gap (ties skipped)."""
    zu = _z(u)
    diff_u = zu[:, :, None] - zu[:, None, :]                          # [B, T, T]
    diff_s = score[:, :, None] - score[:, None, :]
    mask = (diff_u > min_gap).float()
    return (F.softplus(-diff_s) * mask).sum() / mask.sum().clamp_min(1.0)


def topk_overlap(score, u, k):
    """Mean |TopK(score) & TopK(u)| / k over videos."""
    a = torch.topk(score, k, dim=1).indices
    b = torch.topk(u, k, dim=1).indices
    hit = (a[:, :, None] == b[:, None, :]).any(-1).float().sum(1)
    return float((hit / k).mean())


def unif_overlap(u, k):
    """Overlap of the exact 'unif' selection (segment centres floor((j + 0.5) T / k)) with TopK(u)."""
    t = u.size(1)
    idx = torch.tensor(sorted({int((j + 0.5) * t / k) for j in range(k)}), device=u.device)
    b = torch.topk(u, k, dim=1).indices
    hit = (idx[None, :, None] == b[:, None, :]).any(-1).float().sum(1)
    return float((hit / k).mean())


class FrameLogitProbe:
    """Per-frame logits of a TC-CLIP forward (official or Reducer-patched): z[b, t, c] = s * cos(CLS^final_{b,t}, text_{b,c}).

    Hooks: image_encoder output[0] = cls_tokens [B, n_layer, T, 512] (last entry = layer 12 after ln_post + proj, the
    tokens TCCLIP.forward averages); text_encoder is called once per video and returns that video's class embeddings.
    Usage: probe = FrameLogitProbe(model); out = model(x); z = probe.frame_logits(); probe.remove().
    """

    def __init__(self, model):
        self.model = model
        self._cls, self._text = None, []
        self.h = [model.image_encoder.register_forward_hook(self._img), model.text_encoder.register_forward_hook(self._txt)]

    def _img(self, mod, inp, out):
        self._cls = out[0][:, -1].detach()
        self._text = []

    def _txt(self, mod, inp, out):
        self._text.append(out.detach())

    def frame_logits(self):
        assert self._cls is not None and len(self._text) == self._cls.size(0), 'run one forward first'
        cls = F.normalize(self._cls.float(), dim=-1)                     # [B, T, 512]
        txt = F.normalize(torch.stack(self._text).float(), dim=-1)      # [B, C, 512]
        z = self.model.logit_scale.exp().float() * cls @ txt.transpose(1, 2)
        self._cls, self._text = None, []
        return z                                                        # [B, T, C]

    def remove(self):
        for h in self.h:
            h.remove()
