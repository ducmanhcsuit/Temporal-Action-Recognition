"""Generate experiments/notebooks/E035_px_150_lop_ssv2_kaggle.ipynb + results_E035/e035_bundle.zip (scorer weights, X0 reference).

    python experiments/scripts/build_notebook_e035.py .     # run from the repo root after editing any script
"""
import hashlib
import json
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nb_common as nc  # noqa: E402

REPO = sys.argv[1]
S = os.path.join(REPO, 'experiments', 'scripts')
B = os.path.join(REPO, 'experiments', 'results', 'results_E035', 'kaggle_bundle')
files = sorted(os.path.relpath(os.path.join(d, f), B).replace(os.sep, '/') for d, _, fs in os.walk(B) for f in fs)
assert len(files) == 13, files
sha = {f: hashlib.sha256(open(os.path.join(B, f), 'rb').read()).hexdigest() for f in files}
with zipfile.ZipFile(os.path.join(os.path.dirname(B), 'e035_bundle.zip'), 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in files:
        zf.write(os.path.join(B, f), f)
VAL_SHA = hashlib.sha256(open(os.path.join(REPO, 'data/ssv2_labels/labels/validation.json'), 'rb').read()).hexdigest()
c = nc.Cells()
c.md(r'''
# E035 – Bộ chấm điểm `px` trên 150 lớp SSv2 chưa thấy (Kaggle)

`px` và tổ hợp cố định của E033 được giữ **nguyên, không huấn luyện lại**, rồi đánh giá trên 150 lớp SSv2 ngoài 24 lớp đã dùng. Backbone: VideoMAE-B học SSv2 **có giám sát**, đóng băng. Không so với số zero-shot của TC-CLIP.

Kế hoạch: `research/10_ssv2_px_tren_lop_moi.md`. Tiêu chí (đề xuất, ghi trước khi chạy):

| ID | "Đạt" khi |
|---|---|
| X0 | Trên 1.440 video của E033: dự đoán trùng ≥ 99 % ở mọi cấu hình. **Không đạt thì notebook dừng** |
| X1 (chính) | `px` − `fixed` cùng GFLOPs có CI97,5 > 0 theo video **và** CI95 > 0 theo lớp, ở K = 2 hoặc K = 3 |
| X2 | `px` − `motion` có CI95 > 0 ở cùng K đó |

X1 không đạt ở cả hai K → chỉ khẳng định cho 24 lớp cũ, không fine-tune backbone.

## Cài đặt trước khi Run All
1. *Accelerator*: **GPU T4 ×2** (dùng 1). *Internet*: **On** (tải VideoMAE từ Hugging Face).
2. *Add Input* → tìm dataset SSv2 có hai file `20bn-something-something-v2-00`, `-01` và `validation.json`. Bản `deekshith18/my-something-something-v2-data` có đúng cấu trúc này. Bản có sẵn video rời `<id>.webm` cũng dùng được.
3. Tải `e035_bundle.zip` lên thành dataset **Private** rồi *Add Input* (chỉ có trọng số `px` và nhãn/dự đoán tham chiếu, không có video).
4. *Save Version → Save & Run All*.

SSv2 chỉ dùng cho nghiên cứu: notebook để **Private**, output không chứa video hay frame.

Ước lượng **[Giả thuyết]**: cắt video 10–20 phút + X0 ≈ 6 phút + 150 lớp (≤ 9.000 video) ≈ 40 phút → **≈ 1–1,2 giờ T4**.
''')
c.code(r'''
import os, sys, json, time, glob, shutil, hashlib, subprocess, pathlib
WORK = pathlib.Path('/kaggle/working'); RES = WORK / 'results_E035'; RES.mkdir(parents=True, exist_ok=True)
TMP = pathlib.Path('/kaggle/tmp'); TMP.mkdir(parents=True, exist_ok=True)
SCR = TMP / 'scripts'; SCR.mkdir(exist_ok=True)
INPUT, DATA, BUNDLE = pathlib.Path('/kaggle/input'), TMP / 'ssv2_e035', TMP / 'bundle'
WORKERS = 2
VAL_SHA256 = '@VAL@'
BUNDLE_SHA256 = @BUNDLE@
VIDEOMAE_REPO, VIDEOMAE_REVISION = 'MCG-NJU/videomae-base-finetuned-ssv2', 'e3f23b7a9bcc6f6b0bbf44da097c0f94548c6ec5'
VIDEOMAE_BIN_SHA256 = 'b960dafd7b3051e8be4ce7ca1bcbc051012eee2a0767f22dd6b7ca77507b82fb'

def sh(cmd):
    print('$', cmd, flush=True)
    subprocess.run(['bash', '-c', 'set -eo pipefail; ' + cmd], check=True)

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()
'''.replace('@VAL@', VAL_SHA).replace('@BUNDLE@', json.dumps(sha, indent=1)))
c.md('## 1. Tìm input (dừng ngay nếu thiếu, trước khi tốn giờ GPU)')
c.code(r'''
found = {}
for p in sorted(INPUT.rglob('*')):
    if p.is_file() and (p.name in {f.split('/')[-1] for f in BUNDLE_SHA256} or p.name.endswith('validation.json')
                        or p.name.startswith('20bn-something-something-v2-')):
        found.setdefault(p.name, []).append(p)
for f, h in BUNDLE_SHA256.items():
    ok = [p for p in found.get(f.split('/')[-1], []) if sha256(p) == h]
    assert ok, f'bundle file missing or different: {f} -> attach e035_bundle.zip as a Kaggle dataset'
    (BUNDLE / f).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ok[0], BUNDLE / f)
js = [p for n, ps in found.items() if n.endswith('validation.json') for p in ps if sha256(p) == VAL_SHA256]
assert js, 'official SSv2 validation.json not found in the inputs'
JSON = js[0]
parts = {p.name: p for n, ps in found.items() if n.startswith('20bn-something-something-v2-') for p in ps if p.suffix == ''}
print('validation json', JSON, '\narchive parts', {n: p.stat().st_size for n, p in sorted(parts.items())})
''')
c.md('## 2. Môi trường và script (bản sao của `experiments/scripts/*.py`)')
c.code(r'''
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
sh(f'{sys.executable} -m pip install -q decord==0.6.0')
try:
    import transformers
except ImportError:
    sh(f'{sys.executable} -m pip install -q transformers')
import torch, transformers, numpy, decord
assert torch.cuda.is_available(), 'No GPU: set Accelerator = GPU T4 x2'
versions = {'torch': torch.__version__, 'transformers': transformers.__version__, 'numpy': numpy.__version__,
            'decord': decord.__version__, 'gpu': torch.cuda.get_device_name(0), 'python': sys.version.split()[0]}
json.dump(versions, open(RES / 'versions.json', 'w'), indent=1); print(versions)
from huggingface_hub import hf_hub_download
for f in ('config.json', 'preprocessor_config.json'):
    hf_hub_download(VIDEOMAE_REPO, f, revision=VIDEOMAE_REVISION)
assert sha256(hf_hub_download(VIDEOMAE_REPO, 'pytorch_model.bin', revision=VIDEOMAE_REVISION)) == VIDEOMAE_BIN_SHA256
''')
for name in ('order_probe.py', 'gtim.py', 'ssv2_vmae_subsets.py', 'ssv2_select_analyze.py', 'ssv2_input_select.py',
             'make_ssv2_subset.py', 'make_ssv2_rest.py', 'ssv2_px_rest.py'):
    c.writefile(f'/kaggle/tmp/scripts/{name}', os.path.join(S, name))
c.md('## 3. Cắt video: validation của 150 lớp + 1.440 video của E033 (cho X0)')
c.code(r'''
t0 = time.time()
(DATA / 'videos').mkdir(parents=True, exist_ok=True)
if len(parts) >= 2:
    link = TMP / 'parts'; link.mkdir(exist_ok=True)
    for n, p in parts.items():
        if not (link / n).exists():
            (link / n).symlink_to(p)
    sh(f'python {SCR}/make_ssv2_rest.py --json "{JSON}" --parts "{link}/20bn-something-something-v2-??" '
       f'--out {DATA} --also {BUNDLE}/X0_videos.txt')
else:                                        # already extracted <id>.webm files
    ids = {str(e['id']) for e in json.load(open(JSON, encoding='utf-8'))}
    n = 0
    for d, _, fs in os.walk(INPUT):
        for f in fs:
            if f.endswith('.webm') and f[:-5] in ids and not (DATA / 'videos' / f).exists():
                os.symlink(os.path.join(d, f), DATA / 'videos' / f); n += 1
    print('linked', n, 'webm files'); assert n > 20000, 'SSv2 validation videos (.webm) not found'
if (DATA / 'manifest.json').exists():
    shutil.copyfile(DATA / 'manifest.json', RES / 'manifest.json')
    assert json.load(open(RES / 'manifest.json'))['n_extra_written'] == 1440
print('extract_s', round(time.time() - t0))
''')
c.md('## 4. X0 – đúng pipeline? (1.440 video của E033)')
c.code(r'''
sh(f'export CUDA_VISIBLE_DEVICES=0; python {SCR}/ssv2_px_rest.py run --list {BUNDLE}/X0_videos.txt --videos {DATA}/videos '
   f'--e033 {BUNDLE} --out {RES}/X0 --workers {WORKERS}')
sh(f'python {SCR}/ssv2_px_rest.py check --ref {BUNDLE}/X0_ref.csv --out {RES}/X0')
''')
c.md('## 5. E035 – 150 lớp chưa thấy, tối đa 60 video mỗi lớp')
c.code(r'''
sh(f'export CUDA_VISIBLE_DEVICES=0; python {SCR}/ssv2_px_rest.py run --rest {DATA} --json "{JSON}" --e033 {BUNDLE} '
   f'--out {RES}/unseen --workers {WORKERS}')
sh(f'python {SCR}/ssv2_px_rest.py analyze --e033 {BUNDLE} --out {RES}/unseen')
''')
c.code(r'''
import pandas as pd
A = json.load(open(RES / 'unseen' / 'analysis.json'))
print(A['n'], 'videos,', A['n_classes'], 'classes, full model', A['full'])
print(pd.DataFrame({k: {n: A[k][n] for n in ('unif', 'motion', 'fixed', 'px')} for k in ('K2', 'K3', 'K4')}).to_string())
hit = []
for k in ('K2', 'K3', 'K4'):
    d, m = A[k]['px-fixed_eqG'], A[k]['px-motion']
    x1, x2 = d['CI97.5'][1] > 0 and d['class_CI95'][0] > 0, m['CI95'][1] > 0
    print(k, 'px-fixed cung GFLOPs CI97.5', d['CI97.5'], 'class CI95', d['class_CI95'], '-> X1', x1, '| px-motion CI95', m['CI95'], '-> X2', x2)
    hit += [k] if x1 and k != 'K4' else []
print('X1', 'DAT o ' + ', '.join(hit) if hit else 'KHONG DAT')
sh(f'cd {WORK} && rm -f results_E035.zip && zip -qr results_E035.zip results_E035 && ls -la results_E035.zip')
''')
c.md('Tải `results_E035.zip`, giải nén vào `experiments/results/` (chứa dự đoán và số liệu, không có video).')
out = os.path.join(REPO, 'experiments', 'notebooks', 'E035_px_150_lop_ssv2_kaggle.ipynb')
nc.write_notebook(c.cells, out)
print(out, len(c.cells), 'cells', round(os.path.getsize(out) / 1024), 'KB; bundle', round(os.path.getsize(os.path.join(os.path.dirname(B), 'e035_bundle.zip')) / 2**20, 2), 'MiB')
