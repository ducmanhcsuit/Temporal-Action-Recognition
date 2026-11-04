"""Minimal patches so the OFFICIAL ViFi-CLIP (muzairkhattak/ViFi-CLIP @ c3a33eb) runs zero-shot eval on 1 Kaggle GPU
(Python 3.13, PyTorch 2.x, NumPy >= 1.24, no Apex, mmcv 1.7.2 lite).

Run on a pristine checkout (`git -C ViFi-CLIP checkout -- .` first):  python patch_vificlip_kaggle.py /path/to/ViFi-CLIP
Every replacement asserts its exact match count, so a changed upstream fails loudly instead of silently.
Model, preprocessing, sampling and metric code are NOT changed; only:
  1. `from apex import amp` removed. Eval runs with TRAIN.OPT_LEVEL O0 (amp.initialize skipped, as in the repo when O0)
     + torch.autocast fp16 around the forward, standing in for the authors' Apex O1.
  2. --local_rank defaults to $LOCAL_RANK (set by torchrun); the repo expects torch.distributed.launch --local_rank.
  3. np.int -> int (alias removed in NumPy >= 1.24), 4 places in datasets/pipeline.py.
  4. torch.load(..., weights_only=False): the checkpoint pickles a yacs CfgNode; PyTorch >= 2.6 defaults to weights_only=True.
  5. DataLoader num_workers 16 -> 4 (Kaggle has 4 vCPUs). Single-view test sampling is deterministic, so this does not
     change which frames are read.
  6. validate(): also collect per-view logits and dump <OUTPUT>/preds.pkl. Video names come from the order the val
     SubsetRandomSampler actually produced (recorded in sampler.order; same torch.randperm call, same RNG use).
     The pipeline and mmcv_collate are untouched (mmcv_collate would split strings into characters).
     Metric computation untouched.
"""
import os
import sys

R = sys.argv[1]


def patch(rel, old, new, count=1):
    p = os.path.join(R, rel)
    s = open(p, encoding='utf-8', newline='').read()   # keep each file's own line endings (utils/tools.py is CRLF)
    if '\r\n' in s:
        old, new = old.replace('\n', '\r\n'), new.replace('\n', '\r\n')
    n = s.count(old)
    assert n == count, f'{rel}: expected {count} match(es), found {n}: {old!r}'
    open(p, 'w', encoding='utf-8', newline='').write(s.replace(old, new))


# 1. Apex
patch('main.py', 'from apex import amp\n',
      'amp = None  # [NCKH patch] Apex not installed; eval uses OPT_LEVEL O0 + torch.autocast fp16\nimport pickle  # [NCKH patch]\n')
# 2. torchrun -> LOCAL_RANK env
patch('main.py', 'parser.add_argument("--local_rank", type=int, default=-1,',
      'parser.add_argument("--local_rank", type=int, default=int(os.environ.get("LOCAL_RANK", -1)),  # [NCKH patch]\n                        ')
# 6 + 1. validate: autocast + dump
patch('main.py', '''    acc1_meter, acc5_meter = AverageMeter(), AverageMeter()
    with torch.no_grad():''', '''    acc1_meter, acc5_meter = AverageMeter(), AverageMeter()
    dump = {'video': [], 'label': [], 'logits': []}  # [NCKH patch]
    with torch.no_grad():''')
patch('main.py', '''            tot_similarity = torch.zeros((b, config.DATA.NUM_CLASSES)).cuda()
            for i in range(n):''', '''            tot_similarity = torch.zeros((b, config.DATA.NUM_CLASSES)).cuda()
            view_logits = []  # [NCKH patch]
            for i in range(n):''')
patch('main.py', '''                output = model(image_input)

                similarity''', '''                with torch.autocast('cuda', dtype=torch.float16):  # [NCKH patch] stands in for Apex O1
                    output = model(image_input)
                view_logits.append(output.view(b, -1).float().cpu())  # [NCKH patch]

                similarity''')
patch('main.py', '''            values_1, indices_1 = tot_similarity.topk(1, dim=-1)''', '''            dump['label'].append(label_id.cpu())
            dump['logits'].append(torch.stack(view_logits, 1))
            values_1, indices_1 = tot_similarity.topk(1, dim=-1)''')
patch('main.py', '''    logger.info(f' * Acc@1 {acc1_meter.avg:.3f} Acc@5 {acc5_meter.avg:.3f}')
    return acc1_meter.avg''', '''    logger.info(f' * Acc@1 {acc1_meter.avg:.3f} Acc@5 {acc5_meter.avg:.3f}')
    if dump['logits']:  # [NCKH patch] single process only (1 GPU); drop_last=True -> only the first n videos ran
        n_done = sum(len(l) for l in dump['label'])
        videos = [os.path.basename(val_loader.dataset.video_infos[i]['filename']) for i in val_loader.sampler.order[:n_done]]
        pickle.dump({'video': videos, 'label': torch.cat(dump['label']).numpy(),
                     'logits': torch.cat(dump['logits']).numpy()}, open(os.path.join(config.OUTPUT, 'preds.pkl'), 'wb'))
    return acc1_meter.avg''')
# 3. NumPy alias
patch('datasets/pipeline.py', 'np.int)', 'int)', count=4)
# 4. torch.load
patch('utils/tools.py', "torch.load(config.MODEL.RESUME, map_location='cpu')",
      "torch.load(config.MODEL.RESUME, map_location='cpu', weights_only=False)  # [NCKH patch]")
# 5 + 6. loaders
patch('datasets/build.py', 'num_workers=16,', 'num_workers=4,  # [NCKH patch] Kaggle 4 vCPU', count=2)
patch('datasets/build.py', '''        return (self.indices[i] for i in torch.randperm(len(self.indices)))''',
      '''        self.order = [self.indices[i] for i in torch.randperm(len(self.indices))]  # [NCKH patch] record order
        return iter(self.order)''')
print('ViFi-CLIP patched OK')
