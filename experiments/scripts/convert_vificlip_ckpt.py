"""Check an original ViFi-CLIP checkpoint (muzairkhattak/ViFi-CLIP) against TC-CLIP's `trainer=vifi_clip` and re-save it.

Run from the patched tc-clip dir:  python convert_vificlip_ckpt.py <src.pth> <dst.pth> <report.json>
tc-clip load_checkpoint() uses strict=False, so a key mismatch would silently evaluate plain CLIP weights.
This script fails unless every model key except the class-name buffers comes from the checkpoint, and the
weights differ from plain CLIP. Weights are copied unchanged; only the class-name buffers and non-model
entries (optimizer, pickled yacs config) are dropped.
"""
import json
import logging
import os
import sys

import torch
from hydra import compose, initialize_config_dir

# Rebuilt from the current class names at eval time (same keys tc-clip load_checkpoint deletes)
CLASS_BUFFERS = {'prompt_learner.token_prefix', 'prompt_learner.token_suffix', 'prompt_learner.complete_text_embeddings'}


def compare(ckpt_sd, model_sd):
    """Return (missing, unexpected, shape_mismatch) between checkpoint and model state dicts, ignoring class buffers."""
    ckpt_keys, model_keys = set(ckpt_sd) - CLASS_BUFFERS, set(model_sd) - CLASS_BUFFERS
    shapes = [f'{k}: {tuple(ckpt_sd[k].shape)} vs {tuple(model_sd[k].shape)}'
              for k in sorted(ckpt_keys & model_keys) if ckpt_sd[k].shape != model_sd[k].shape]
    return sorted(model_keys - ckpt_keys), sorted(ckpt_keys - model_keys), shapes


def main(src, dst, report):
    sys.path.insert(0, os.getcwd())  # run from the tc-clip dir
    from trainers.build_trainer import returnCLIP

    ckpt = torch.load(src, map_location='cpu', weights_only=False)  # needs yacs: the checkpoint pickles its config
    sd = {k.removeprefix('module.'): v for k, v in ckpt['model'].items()}

    with initialize_config_dir(config_dir=os.path.abspath('configs'), version_base=None):
        cfg = compose(config_name='zero_shot', overrides=['trainer=vifi_clip', 'output=unused', 'opt_level=O0'])
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
    model_sd = returnCLIP(cfg, logging.getLogger('convert'), ['placeholder']).state_dict()

    missing, unexpected, shapes = compare(sd, model_sd)
    assert not (missing or unexpected or shapes), f'missing={missing}\nunexpected={unexpected}\nshape={shapes}'

    keys = sorted(set(sd) - CLASS_BUFFERS)
    changed = sum(not torch.allclose(sd[k].float(), model_sd[k].float()) for k in keys)
    assert changed > 0, 'checkpoint weights equal plain CLIP'

    torch.save({'model': {'module.' + k: sd[k] for k in keys},
                'epoch': ckpt.get('epoch', -1), 'max_accuracy': ckpt.get('max_accuracy', 0.0)}, dst)
    res = {'src': src, 'num_keys': len(keys), 'keys_differing_from_clip': changed,
           'dropped_class_buffers': sorted(set(sd) & CLASS_BUFFERS),
           'epoch': ckpt.get('epoch'), 'max_accuracy': ckpt.get('max_accuracy')}
    json.dump(res, open(report, 'w'), indent=1)
    print('CONVERT OK', res)


if __name__ == '__main__':
    main(*sys.argv[1:4])
