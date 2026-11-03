"""Minimal patches so naver-ai/tc-clip @ 8728fe4 runs eval on 1 Kaggle GPU (Python 3.11, PyTorch 2.x, no Apex).

Run on a pristine checkout (`git -C tc-clip checkout -- .` first):  python patch_tcclip_kaggle.py /path/to/tc-clip
Every replacement asserts its exact match count, so a changed upstream fails loudly instead of silently.
Model, preprocessing and metric code are NOT changed; only:
  1. Apex import removed (eval runs with opt_level=O0 + torch.autocast fp16 instead of Apex O1).
  2. np.int -> int (alias removed in NumPy >= 1.24).
  3. torch.load(..., weights_only=False) for the TC-CLIP checkpoint (it pickles an OmegaConf config;
     PyTorch >= 2.6 defaults to weights_only=True).
  4. engine.validate: optional fp16 autocast (+amp_fp16=true) and dump of per-view logits to
     <output>/preds.pkl (+dump_preds=true, needs +gather_filename=true).
"""
import os
import sys

VALIDATE_OLD = '''    header = 'Val:'
'''
VALIDATE_NEW = '''    header = 'Val:'
    dump = {'file_id': [], 'label': [], 'logits': []}  # [NCKH patch]
'''
LOOP_OLD = '''        tot_similarity = torch.zeros((b, num_classes)).cuda()
'''
LOOP_NEW = '''        tot_similarity = torch.zeros((b, num_classes)).cuda()
        view_logits = []  # [NCKH patch]
'''
FWD_OLD = '''            output = model(image_input)
            logits = output["logits"]
            similarity = logits.view(b, -1).softmax(dim=-1)
'''
FWD_NEW = '''            with torch.autocast('cuda', dtype=torch.float16, enabled=bool(config.get('amp_fp16', False))):  # [NCKH patch]
                output = model(image_input)
            logits = output["logits"].float()  # [NCKH patch]
            view_logits.append(logits.view(b, -1).cpu())  # [NCKH patch]
            similarity = logits.view(b, -1).softmax(dim=-1)
'''
ACC_OLD = '''        acc1, acc5, indices_1, _ = accuracy_top1_top5(tot_similarity, label_id)
'''
ACC_NEW = '''        acc1, acc5, indices_1, _ = accuracy_top1_top5(tot_similarity, label_id)
        if config.get('dump_preds', False):  # [NCKH patch]
            dump['file_id'].append(batch_data['file_id'].reshape(-1).cpu())
            dump['label'].append(label_id.cpu())
            dump['logits'].append(torch.stack(view_logits, dim=1))  # [b, n_views, n_cls]
'''
SYNC_OLD = '''    metric_logger.synchronize_between_processes()
    logger.info(f' * Acc@1'''
SYNC_NEW = '''    if config.get('dump_preds', False):  # [NCKH patch]
        import pickle
        fid = torch.cat(dump['file_id']).numpy()
        infos = val_loader.dataset.video_infos
        with open(os.path.join(config.output, 'preds.pkl'), 'wb') as f:
            pickle.dump({'video': [os.path.basename(infos[i]['filename']) for i in fid],
                         'label': torch.cat(dump['label']).numpy(),
                         'logits': torch.cat(dump['logits']).numpy(),  # raw logits per view, fp32
                         'class_names': [n for _, n in val_loader.dataset.classes]}, f)
    metric_logger.synchronize_between_processes()
    logger.info(f' * Acc@1'''

PATCHES = [
    ("main.py", "from apex import amp\n", "amp = None  # [NCKH patch] Apex removed; use opt_level=O0\n", 1),
    ("engine.py", "from apex import amp\n", "import os\namp = None  # [NCKH patch] Apex removed; use opt_level=O0\n", 1),
    ("engine.py", VALIDATE_OLD, VALIDATE_NEW, 1),
    ("engine.py", LOOP_OLD, LOOP_NEW, 1),
    ("engine.py", FWD_OLD, FWD_NEW, 1),
    ("engine.py", ACC_OLD, ACC_NEW, 1),
    ("engine.py", SYNC_OLD, SYNC_NEW, 1),
    ("datasets/pipeline.py", "np.int)", "int)", 4),
    ("utils/tools.py", "torch.load(config.resume, map_location='cpu')",
     "torch.load(config.resume, map_location='cpu', weights_only=False)", 1),
]


def main(root):
    for rel, old, new, count in PATCHES:
        path = os.path.join(root, rel)
        src = open(path, encoding="utf-8").read()
        n = src.count(old)
        assert n == count, f"{rel}: expected {count} match(es) of {old!r}, found {n}"
        open(path, "w", encoding="utf-8").write(src.replace(old, new))
        print(f"[patched x{n}] {rel}: {old.strip().splitlines()[0][:60]}")


if __name__ == "__main__":
    main(sys.argv[1])
