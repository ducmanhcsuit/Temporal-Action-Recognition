"""Generate experiments/notebooks/E006_E010_temporal_reduce_kaggle.ipynb from the repo scripts (%%writefile copies).

    python experiments/scripts/build_notebook_e006_e010.py .     # run from the repo root after editing any script
"""
import json
import os
import sys

REPO = sys.argv[1]
S = os.path.join(REPO, 'experiments', 'scripts')
cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n').splitlines(True)})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                  'source': s.strip('\n').splitlines(True)})


def writefile(dst, src):
    body = open(src, encoding='utf-8').read()
    code(f'%%writefile {dst}\n' + body)


md(r'''
# E006–E010 – Giảm temporal token tiến trình trong TC-CLIP (training-free) + kiểm chứng (Kaggle)

| Exp | RQ / giả thuyết | Việc | Tập dữ liệu |
|---|---|---|---|
| **E006** | RQ2–RQ4 · H2, H3, H4 | Candidate A (cắt frame, `prune`): 6 lịch × hàm điểm `unif / red / dev / attn` + `rand` 3 seed. Chọn trên **dev1000**, chỉ cấu hình đã chọn mới chạy test | dev1000 → UCF101 split 1 test |
| **E007** | RQ4 · H5 | Candidate B (gộp frame liền kề, `merge`): 6 lịch × sim `cls / pos` | dev1000 → split 1 test |
| **E008** | RQ6 · H6 | A (cắt) vs A+ (`prune_ctx`, giữ seed token của frame bị cắt trong bể context) cùng lịch; cùng lịch trên **ViFi-CLIP** | split 1 test |
| **E009** | RQ5 | GFLOPs (fvcore) mọi cấu hình + throughput đo thật cho các cấu hình tốt nhất | input giả |
| **E010** | RQ7 · H7 | Cấu hình tốt nhất (theo UCF101 test) + đường uniform-input trên **HMDB51** | HMDB51 split 1 test |

**Phương pháp** (`research/05_methodology.md`): trước block $l \in \mathcal S$ của image encoder TC-CLIP, giữ $\lceil \rho T_{l-1} \rceil$ frame (A, A+) hoặc gộp frame liền kề (B). Không train, không đổi trọng số: `experiments/scripts/temporal_reduce.py` thay hàm forward của image encoder. Chế độ `none` phải trùng **từng bit** với forward gốc (kiểm tra ở mục Smoke và ở batch đầu của mọi lần chạy).

**Lịch** (frame vào block 1..12, $T=16$; ngân sách = $\sum_l T_l / 192$). Sau E005, chỉ quét ngân sách thấp vì ở ≥ 6 frame uniform-input đã ngang 16 frame trên UCF101 (E005 conclusion):

| Lịch | Frame / block | Ngân sách |
|---|---|---|
| `L2_r0.1875` | 16, 3×11 | 0,255 |
| `L2_r0.25` | 16, 4×11 | 0,312 |
| `L3_r0.25` | 16, 16, 4×10 | 0,375 |
| `L2+6_r0.5` | 16, 8×4, 4×7 | 0,396 |
| `L4_r0.25` | 16×3, 4×9 | 0,438 |
| `L3+7_r0.5` | 16×2, 8×4, 4×6 | 0,458 |

**Quy tắc chọn (đặt trước, chỉ dùng dev)** – `reduce_plan.py`: E006: mỗi lịch lấy hàm điểm không ngẫu nhiên có Top-1 dev cao nhất; test chạy cấu hình đó + `unif` + `rand` 3 seed + `none`. E007: mỗi lịch lấy sim tốt nhất trên dev. E008: A vs A+ với hàm điểm E006 đã chọn. E010: `E010_TOP` cấu hình có Top-1 UCF101 test cao nhất.

**Cố định:** checkpoint `zero_shot_k400` (sha256), 16 frame giữa đoạn, 1×1 view, 224 px, `wise_ft=0`, fp16 autocast (model fp32), batch 8, **chế độ tất định** + batch contiguous (như E004/E005). FLOPs: fvcore, 1 MAC = 1 FLOP. Throughput: T4, batch 8 view, fp16, input ngẫu nhiên trên GPU (**không** tính giải mã), 20 warm-up + 100 vòng × 3 lần.

**So sánh chính (H2):** mỗi cấu hình so với **uniform-input cùng GFLOPs phần ảnh** = hỗn hợp ngẫu nhiên của 2 mức frame kề nhau (`analyze_reduce.py`, bootstrap ghép cặp + sign-flip). Đường uniform-input UCF101 lấy từ E005 (gắn `results_E004_E005` làm Input, hoặc notebook chạy lại 5 lần uniform – tất định nên trùng từng bit với E005).

## Cài đặt Kaggle trước khi Run All
1. *Accelerator*: **GPU T4 ×2** (dùng 1). *Internet*: **On**.
2. *Add Input*: UCF101 `.avi` (như E001). Nên gắn thêm: thư mục kết quả E005 (`results_E004_E005`), `zero_shot_k400_tc_clip.pth`, `ViT-B-16.pt`.
3. E008 phần ViFi-CLIP: gắn `vifi_clip_10_epochs_k400_full_finetuned.pth` (notebook thử OneDrive nếu thiếu; không có thì bỏ qua phần ViFi và ghi lại).
4. Chọn giai đoạn ở `STAGES`. Chạy được nhiều session: *Save Version* → gắn output làm Input → đặt `PREV_RESULTS`; cấu hình đã có `metrics.json` tự bỏ qua.

## Ước lượng giờ GPU (T4) – toàn bộ **[Giả thuyết]**
Cơ sở: E005 chế độ tất định, thời gian model 222 s (4 frame) và 606 s (16 frame) cho 3.783 video → ≈ 0,025 + 0,0085 × $\bar T$ s/video, $\bar T = 16 \times$ ngân sách.

| Giai đoạn | Ước lượng |
|---|---|
| Cài đặt + checkpoint + dữ liệu | 0,3–0,6 h |
| Chạy lại đường uniform E005 (nếu không gắn Input) | ≈ 0,55 h |
| E006 dev (43 cấu hình × 1.000 video) | ≈ 1,0 h |
| E006 test (≈ 31 cấu hình × 3.783) – giảm bằng `E006_TEST_SCHEDULES` | ≈ 2,5 h |
| E007 dev + test | ≈ 1,0 h |
| E008 (≈ 13 cấu hình TC-CLIP + ViFi-CLIP 1 lượt) | ≈ 1,3 h |
| E009 | ≈ 0,3 h |
| E010 (HMDB51, tải 2,1 GB + 4 uniform + 4 cấu hình) | ≈ 0,6 h |
| **Tổng** | **≈ 7,5–8,5 h** → nên chia 2 session (A: E006; B: E007–E010) |

## Sau khi chạy xong
Tải `results_E006_E010.zip`, giải nén vào `experiments/results/`. Điền các dòng E006–E010 trong `experiment_log.csv` từ `summary.csv` / `analysis_*/analysis.csv` / `E009/*.json`; ghi giờ GPU thật (tổng `wall_time_s_last_run`) vào `project/compute_budget.md` §3. **Notebook không tự kết luận giả thuyết.**
''')

md(r'''
## 0. Cấu hình
''')
code(r'''
import os, sys, json, time, glob, re, shlex, shutil, hashlib, subprocess, pathlib, tarfile, urllib.request

STAGES = ['E006_dev', 'E006_test', 'E007_dev', 'E007_test', 'E008', 'E009', 'E010']   # bỏ bớt để chạy từng phần
RUN_SMOKE = True               # 16 video, mọi chế độ, kiểm tra 'none' == forward gốc (bitwise) + fvcore chạy được
E006_TEST_SCHEDULES = None     # vd ['L2_r0.25', 'L3_r0.25'] để chỉ chạy test vài lịch (tiết kiệm GPU)
E009_THROUGHPUT_TOP = 4        # số cấu hình (Top-1 UCF101 test cao nhất) được đo throughput, + 'none'
E010_TOP = 3
E010_UNIFORM_T = [4, 6, 8, 16]
RUN_VIFI_E008 = True
BATCH_SIZE, WORKERS = 8, 2
PREV_RESULTS = None            # '/kaggle/input/<output version trước>/results'

WORK = pathlib.Path('/kaggle/working'); RES = WORK / 'results'; RES.mkdir(parents=True, exist_ok=True)
TMP = pathlib.Path('/kaggle/tmp'); TMP.mkdir(parents=True, exist_ok=True)
SCR = TMP / 'scripts'; SCR.mkdir(exist_ok=True)
CFG = RES / 'configs'; CFG.mkdir(exist_ok=True)
INPUT = pathlib.Path('/kaggle/input')
PIP = f'{sys.executable} -m pip'

TCCLIP_DIR, TCCLIP_COMMIT = TMP / 'tc-clip', '8728fe4ca2b27f00e7235ed8f81f59cb933c8ed9'
VIFI_DIR, VIFI_COMMIT = TMP / 'ViFi-CLIP', 'c3a33eb3b9e30be451bcfb5ad44f42385e8faae0'
HF_REVISION = 'b6dba44770bf01c4814a7e602a971fa623eb30ad'
CKPT_URL = f'https://huggingface.co/byminji/TC-CLIP/resolve/{HF_REVISION}/zero_shot_k400/zero_shot_k400_tc_clip.pth'
CKPT_SHA256 = '5890a58aa020886690a7ed4976ea8d6d43de0644e25bc91739995261d70c5e5a'
CKPT = TMP / 'ckpt' / 'zero_shot_k400_tc_clip.pth'
CLIP_SHA256 = '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
VIFI_CKPT_NAME = 'vifi_clip_10_epochs_k400_full_finetuned.pth'
VIFI_CKPT_BYTES = 1618346029
VIFI_SHARE_URL = 'https://mbzuaiac-my.sharepoint.com/:f:/g/personal/uzair_khattak_alumni_mbzuai_ac_ae/IgCY5m-Y-Er4Sa0_1D0HbfamAf5A5veuT4lVlJN8xBJQ50U?e=xyY8CC'
VIFI_DL_URL = ('https://mbzuaiac-my.sharepoint.com/personal/uzair_khattak_alumni_mbzuai_ac_ae/_layouts/15/download.aspx'
               '?SourceUrl=/personal/uzair_khattak_alumni_mbzuai_ac_ae/Documents/vifi_clip_weights/zero_shot_weights/' + VIFI_CKPT_NAME)
VIFI_CKPT = TMP / 'ckpt' / VIFI_CKPT_NAME
MMCV_SDIST_URL = 'https://files.pythonhosted.org/packages/source/m/mmcv/mmcv-1.7.2.tar.gz'
MMCV_SDIST_SHA256 = '2116a1609f9d3f59824074774366fd8b9410437bc95a24d535669b35d55352be'
FVCORE = 'fvcore==0.1.5.post20221221'
UCF_RAR_URL, UCF_RAR_BYTES = 'https://www.crcv.ucf.edu/data/UCF101/UCF101.rar', 6932971618
UCF_FLAT = TMP / 'ucf101_flat'
DEV_SHA256 = 'fbf0c80acc8bd2f7e4470e8c1724d6a419c2c3dc5746078efa5ee68d0e0a5a95'   # experiments/configs/ucf101_dev1000.txt
HF_HMDB_REVISION = '1f1e6df3fccdfe34a230e60c00a799b82905b35f'
HMDB_RAR_URL = f'https://huggingface.co/datasets/Serrelab/hmdb51/resolve/{HF_HMDB_REVISION}/hmdb51_org.rar'
HMDB_RAR_BYTES = 2124008126
HMDB_RAR_SHA256 = '9e714a0d8b76104d76e932764a7ca636f929fff66279cda3f2e326fa912a328e'
HMDB_FLAT = TMP / 'hmdb51_flat'

def sh(cmd):
    print('$', cmd)
    subprocess.run(['bash', '-c', 'set -eo pipefail; ' + cmd], check=True)

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()

def find_input(name, sha=None, size=None):
    for p in sorted(INPUT.rglob(name)) if INPUT.exists() else []:
        if (size is None or p.stat().st_size == size) and (sha is None or sha256(p) == sha):
            return p
        print(f'[input] {p}: sha256/size mismatch, ignored')
    return None

if PREV_RESULTS:
    shutil.copytree(PREV_RESULTS, RES, dirs_exist_ok=True)
    print('copied previous results:', len(list(RES.rglob('metrics.json'))), 'metrics.json')
print('STAGES', STAGES)
''')
code(r'''
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
!df -h /kaggle/working /kaggle/tmp | cat
!python --version
''')

md(r'''
## 1. Môi trường
Giống E004/E005 (mmcv 1.7.2 lite, vá `setup.py` cho Python ≥ 3.13; fvcore cho FLOPs) + `yacs` cho ViFi-CLIP.
''')
code(r'''
sh(f'{PIP} install -q decord==0.6.0 hydra-core==1.3.2 yacs==0.1.8 ftfy einops termcolor {FVCORE}')
sdist = TMP / 'mmcv-1.7.2.tar.gz'
urllib.request.urlretrieve(MMCV_SDIST_URL, sdist)
assert sha256(sdist) == MMCV_SDIST_SHA256, 'mmcv sdist sha256 mismatch'
with tarfile.open(sdist) as t:
    t.extractall(TMP, filter='data')
setup_py = TMP / 'mmcv-1.7.2' / 'setup.py'
s = setup_py.read_text()
assert s.count("return locals()['__version__']") == 1
setup_py.write_text(s.replace("return locals()['__version__']", "return '1.7.2'  # [NCKH patch] PEP 667"))
(TMP / 'build_constraint.txt').write_text('setuptools<70\n')
sh(f'export PIP_CONSTRAINT={TMP}/build_constraint.txt PIP_BUILD_CONSTRAINT={TMP}/build_constraint.txt; '
   f'{PIP} install -q {TMP}/mmcv-1.7.2')
''')
code(r'''
import importlib, torch
versions = {m: getattr(importlib.import_module(m), '__version__', '?') for m in
            ['torch', 'torchvision', 'numpy', 'decord', 'mmcv', 'timm', 'hydra', 'omegaconf', 'yacs', 'pandas', 'einops', 'fvcore']}
assert torch.cuda.is_available(), 'No GPU: set Accelerator = GPU T4 x2'
versions.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), python=sys.version.split()[0])
(RES / 'setup').mkdir(exist_ok=True)
json.dump(versions, open(RES / 'setup' / 'versions.json', 'w'), indent=1)
print(json.dumps(versions, indent=1))
!pip freeze > {RES}/setup/pip_freeze.txt
''')

md(r'''
### Code + script
Các cell `%%writefile` là **bản sao** của file trong repo (`experiments/scripts/*.py`, `experiments/configs/ucf101_dev1000.txt`). Sửa ở file gốc rồi chép lại (notebook được sinh tự động từ các file đó).
''')
code(r'''
need_vifi = RUN_VIFI_E008 and 'E008' in STAGES
repos = [(TCCLIP_DIR, 'https://github.com/naver-ai/tc-clip.git', TCCLIP_COMMIT)]
if need_vifi:
    repos.append((VIFI_DIR, 'https://github.com/muzairkhattak/ViFi-CLIP.git', VIFI_COMMIT))
for d, url, c in repos:
    if not (d / '.git').exists():
        sh(f'git clone -q {url} {d}')
    sh(f'git -C {d} checkout -q {c} && git -C {d} checkout -- . && git -C {d} rev-parse HEAD')
''')
for name in ('patch_tcclip_kaggle.py', 'patch_vificlip_kaggle.py', 'tcclip_eval.py', 'tcclip_cost.py', 'temporal_reduce.py',
             'tcclip_reduce_eval.py', 'tcclip_reduce_cost.py', 'vificlip_reduce_eval.py', 'reduce_plan.py',
             'analyze_reduce.py', 'ee_common.py'):
    writefile(f'/kaggle/tmp/scripts/{name}', os.path.join(S, name))
writefile('/kaggle/tmp/scripts/ucf101_dev1000.txt', os.path.join(REPO, 'experiments', 'configs', 'ucf101_dev1000.txt'))
code(r'''
sh(f'python {SCR}/patch_tcclip_kaggle.py {TCCLIP_DIR} && git -C {TCCLIP_DIR} diff --stat')
if need_vifi:
    sh(f'python {SCR}/patch_vificlip_kaggle.py {VIFI_DIR} && git -C {VIFI_DIR} diff --stat')
''')

md(r'''
### Checkpoint
TC-CLIP và CLIP ViT-B/16 như E004/E005 (sha256). ViFi-CLIP như E014: Kaggle Input (kiểm tra kích thước) hoặc OneDrive; không có thì `VIFI_OK = False` và phần ViFi của E008 bị bỏ qua (ghi vào `E008/vifi_skipped.json`).
''')
code(r'''
inputs = {}
src = find_input(CKPT.name, CKPT_SHA256)
if src:
    CKPT, inputs['tcclip_ckpt'] = src, f'Kaggle input {src}'
else:
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    if not CKPT.exists():
        urllib.request.urlretrieve(CKPT_URL, CKPT)
    assert sha256(CKPT) == CKPT_SHA256, 'checkpoint sha256 mismatch'
    inputs['tcclip_ckpt'] = CKPT_URL
clip_cache = pathlib.Path.home() / '.cache' / 'clip' / 'ViT-B-16.pt'
src = find_input(clip_cache.name, CLIP_SHA256)
if src and not clip_cache.exists():
    clip_cache.parent.mkdir(parents=True, exist_ok=True)
    clip_cache.symlink_to(src)
inputs['clip_vit_b16'] = f'Kaggle input {src}' if src else 'downloaded by the repos (OpenAI URL, sha256 checked by clip.py)'
VIFI_OK, VIFI_SHA = False, ''
if need_vifi:
    src = find_input(VIFI_CKPT_NAME, size=VIFI_CKPT_BYTES)
    try:
        if src:
            VIFI_CKPT = src
        elif not (VIFI_CKPT.exists() and VIFI_CKPT.stat().st_size == VIFI_CKPT_BYTES):
            VIFI_CKPT.parent.mkdir(parents=True, exist_ok=True)
            cj = TMP / 'sp_cookies.txt'
            sh(f'curl -sSL -c {cj} -o /dev/null "{VIFI_SHARE_URL}"')
            sh(f'curl -fSL --retry 3 -b {cj} -o {VIFI_CKPT} "{VIFI_DL_URL}"')
        assert VIFI_CKPT.stat().st_size == VIFI_CKPT_BYTES
        VIFI_OK, VIFI_SHA = True, sha256(VIFI_CKPT)
        inputs['vifi_ckpt'], inputs['vifi_ckpt_sha256'] = str(VIFI_CKPT), VIFI_SHA
    except Exception as e:
        inputs['vifi_ckpt'] = f'NOT AVAILABLE: {e!r}'
        print('!!! ViFi-CLIP checkpoint not available -> ViFi part of E008 skipped')
json.dump(inputs, open(RES / 'setup' / 'inputs.json', 'w'), indent=1)
print(json.dumps(inputs, indent=1))
''')

md(r'''
## 2. Dữ liệu
UCF101 như E004/E005 (thư mục phẳng symlink). dev1000 = bản sao trong repo (kiểm tra sha256). HMDB51 chỉ khi có `E010` (bản Serre Lab trên Hugging Face, như E011/E013).
''')
code(r'''
def index_by_name(paths):
    by_name = {}
    for p in sorted(paths):
        by_name.setdefault(os.path.basename(p), p)
    return by_name

def unrar(rar, dest):
    sh('command -v unrar >/dev/null || command -v unar >/dev/null || '
       '(apt-get -qq update && (apt-get -qq install -y unrar >/dev/null || apt-get -qq install -y unar >/dev/null))')
    r, d = shlex.quote(str(rar)), shlex.quote(str(dest))
    sh(f'if command -v unrar >/dev/null; then unrar x -idq -o+ {r} {d}/; else unar -q -f -o {d} {r}; fi')

by_name = index_by_name(glob.glob(f'{INPUT}/**/*.avi', recursive=True))
ucf = {k: v for k, v in by_name.items() if k.startswith('v_')}
if len(ucf) != 13320:
    print(f'/kaggle/input has {len(ucf)} UCF101 videos (need 13320) -> downloading the official archive')
    rar = TMP / 'UCF101.rar'
    if not (TMP / 'UCF-101').exists():
        sh(f'wget -q -c --no-check-certificate -O {rar} {UCF_RAR_URL}')
        assert rar.stat().st_size == UCF_RAR_BYTES
        unrar(rar, TMP); rar.unlink()
    ucf = index_by_name(glob.glob(f'{TMP}/UCF-101/**/*.avi', recursive=True))
    inputs['ucf101'] = UCF_RAR_URL
else:
    inputs['ucf101'] = f'Kaggle input {os.path.commonpath(list(ucf.values()))}'
UCF_FLAT.mkdir(exist_ok=True)
for b, p in ucf.items():
    if not (UCF_FLAT / b).is_symlink():
        (UCF_FLAT / b).symlink_to(p)
UCF_VAL1 = TCCLIP_DIR / 'datasets_splits/ucf_splits/val1.txt'
DEV = SCR / 'ucf101_dev1000.txt'
assert sha256(DEV) == DEV_SHA256, 'dev1000 copy differs from the repo file'
val1 = [l.split()[0] for l in open(UCF_VAL1) if l.strip()]
dev = [l.split()[0] for l in open(DEV) if l.strip()]
assert len(val1) == 3783 and len(dev) == 1000 and all(v in ucf for v in val1 + dev) and not set(val1) & set(dev)

HMDB_VAL1 = TCCLIP_DIR / 'datasets_splits/hmdb_splits/val1.txt'
if 'E010' in STAGES:
    root, rar, done = TMP / 'hmdb51', TMP / 'hmdb51_org.rar', TMP / 'hmdb51.done'
    hm = index_by_name([p for p in glob.glob(f'{INPUT}/**/*.avi', recursive=True) if not os.path.basename(p).startswith('v_')])
    need = [l.split()[0] for l in open(HMDB_VAL1) if l.strip()]
    if not all(v in hm for v in need):
        if not done.exists():
            sh(f'wget -q -c -O {rar} {HMDB_RAR_URL}')
            assert rar.stat().st_size == HMDB_RAR_BYTES and sha256(rar) == HMDB_RAR_SHA256
            root.mkdir(exist_ok=True); unrar(rar, root); rar.unlink()
            for r in sorted(root.rglob('*.rar')):
                unrar(r, root); r.unlink()
            done.touch()
        hm = index_by_name(glob.glob(f'{root}/**/*.avi', recursive=True))
        inputs['hmdb51'] = f'{HMDB_RAR_URL} (sha256 {HMDB_RAR_SHA256})'
    else:
        inputs['hmdb51'] = 'Kaggle input'
    HMDB_FLAT.mkdir(exist_ok=True)
    for v in need:
        if not (HMDB_FLAT / v).is_symlink():
            (HMDB_FLAT / v).symlink_to(hm[v])
    assert len(need) == 1530, len(need)
json.dump(inputs, open(RES / 'setup' / 'inputs.json', 'w'), indent=1)
print({k: v for k, v in inputs.items() if k in ('ucf101', 'hmdb51')})
''')

md(r'''
## 3. Đường uniform-input tham chiếu (E005)
Dùng `test_uniform_T{4,6,8,12,16}` của E005 nếu đã gắn làm Input; nếu không thì chạy lại bằng `tcclip_eval.py` (cùng cài đặt, tất định → trùng từng bit với E005).
''')
code(r'''
E005_REF = None
for p in sorted(INPUT.rglob('test_uniform_T16/preds.pkl')) if INPUT.exists() else []:
    d = p.parent.parent
    if all((d / f'test_uniform_T{T}' / 'preds.pkl').exists() for T in (4, 6, 8, 12, 16)):
        E005_REF = d; break

def run_uniform(out_root, ann, root, T, label_file='labels/ucf_101_labels.csv', exp='E005'):
    out = out_root / f'test_uniform_T{T}'
    if (out / 'metrics.json').exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    sh(f'export CUDA_VISIBLE_DEVICES=0; cd {TCCLIP_DIR} && python {SCR}/tcclip_eval.py --ckpt {CKPT} --ckpt-sha256 {CKPT_SHA256} '
       f'--out {out} --ann {ann} --root {root} --label-file {label_file} --num-frames {T} --sampling uniform '
       f'--batch-size {BATCH_SIZE} --workers {WORKERS} --exp-id {exp} 2>&1 | grep -v Warning | tee {out}/console.log | grep -E "RESULT|Error" || true')
    assert (out / 'metrics.json').exists(), f'uniform T={T} failed'

if E005_REF is None:
    E005_REF = RES / 'E005_ref'
    for T in (16, 4, 6, 8, 12):
        run_uniform(E005_REF, UCF_VAL1, UCF_FLAT, T)
print('E005 uniform reference:', E005_REF)
for T in (4, 6, 8, 12, 16):
    print(T, json.load(open(E005_REF / f'test_uniform_T{T}' / 'metrics.json'))['top1'])
''')

md(r'''
## 4. Lưới cấu hình + Smoke test
`reduce_plan.py grid` sinh lưới E006/E007. Smoke: 16 video dev, 1 cấu hình mỗi chế độ → điều kiện đạt: `none` trùng **từng bit** forward gốc (`identity_check`), mọi chế độ chạy được; fvcore đếm được GFLOPs cho 3 cấu hình.
''')
code(r'''
for e in ('E006', 'E007'):
    if not (CFG / f'{e}_grid.json').exists():
        sh(f'python {SCR}/reduce_plan.py grid --exp {e} --out {CFG}/{e}_grid.json')

def reduce_run(exp, configs, ann, out, root=UCF_FLAT, extra=''):
    out.mkdir(parents=True, exist_ok=True)
    sh(f'export CUDA_VISIBLE_DEVICES=0; cd {TCCLIP_DIR} && python {SCR}/tcclip_reduce_eval.py --ckpt {CKPT} --ckpt-sha256 {CKPT_SHA256} '
       f'--configs {configs} --out {out} --ann {ann} --root {root} --batch-size {BATCH_SIZE} --workers {WORKERS} '
       f'--exp-id {exp} {extra} 2>&1 | grep -v Warning | tee -a {out}/console.log | grep -E "RESULT|IDENTITY|Error|configs" || true')
    s = json.load(open(out / 'summary.json'))
    assert s.get('identity_check') is None or s['identity_check']['bitwise_equal'], s['identity_check']
    return s

if RUN_SMOKE:
    smoke_cfg = [{'name': 'none', 'mode': 'none'},
                 {'name': 'A_red', 'mode': 'prune', 'layers': [2], 'rho': 0.25, 'score': 'red'},
                 {'name': 'A_attn', 'mode': 'prune', 'layers': [3, 7], 'rho': 0.5, 'score': 'attn'},
                 {'name': 'A_rand', 'mode': 'prune', 'layers': [2], 'rho': 0.25, 'score': 'rand', 'seed': 0},
                 {'name': 'B_pos', 'mode': 'merge', 'layers': [2], 'rho': 0.1875, 'sim': 'pos'},
                 {'name': 'Aplus_attn', 'mode': 'prune_ctx', 'layers': [3, 7], 'rho': 0.5, 'score': 'attn'}]
    json.dump(smoke_cfg, open(TMP / 'smoke.json', 'w'))
    shutil.rmtree(TMP / 'smoke', ignore_errors=True)
    s = reduce_run('smoke', TMP / 'smoke.json', DEV, TMP / 'smoke', extra='--limit 16')
    print('identity:', s['identity_check'])
    sh(f'cd {TCCLIP_DIR} && python {SCR}/tcclip_reduce_cost.py --configs {TMP}/smoke.json --only none A_red B_pos '
       f'--parts vision --out {TMP}/smoke_cost.json 2>&1 | grep -v Warning | tail -4')
''')

md(r'''
## 5. E006 – Candidate A (cắt frame)
**dev:** toàn lưới trên dev1000. **pick:** quy tắc đặt trước (`reduce_plan.py pick`), ghi `configs/E006_test_pick_log.json`. **test:** chỉ cấu hình đã chọn.
''')
code(r'''
if 'E006_dev' in STAGES:
    s = reduce_run('E006', CFG / 'E006_grid.json', DEV, RES / 'E006' / 'dev')
    import pandas as pd
    print(pd.read_csv(RES / 'E006' / 'dev' / 'summary.csv').sort_values(['vision_budget_analytic', 'top1'])
          [['config', 'vision_budget_analytic', 'top1', 'model_time_s']].to_string(index=False))
''')
code(r'''
if 'E006_test' in STAGES:
    sh(f'python {SCR}/reduce_plan.py pick --exp E006 --grid {CFG}/E006_grid.json '
       f'--dev-summary {RES}/E006/dev/summary.csv --out {CFG}/E006_test.json')
    test_cfg = CFG / 'E006_test.json'
    if E006_TEST_SCHEDULES:
        keep = [c for c in json.load(open(test_cfg)) if c['mode'] == 'none' or any(f'_{k}_' in c['name'] for k in E006_TEST_SCHEDULES)]
        test_cfg = CFG / 'E006_test_subset.json'; json.dump(keep, open(test_cfg, 'w'), indent=1)
    reduce_run('E006', test_cfg, UCF_VAL1, RES / 'E006' / 'test')
    none_top1 = json.load(open(RES / 'E006' / 'test' / 'none' / 'metrics.json'))['top1']
    ref = json.load(open(E005_REF / 'test_uniform_T16' / 'metrics.json'))['top1']
    print(f"'none' on test = {none_top1} | E005 test_uniform_T16 = {ref} (must be equal)")
''')

md(r'''
## 6. E007 – Candidate B (gộp frame liền kề)
''')
code(r'''
if 'E007_dev' in STAGES:
    reduce_run('E007', CFG / 'E007_grid.json', DEV, RES / 'E007' / 'dev')
if 'E007_test' in STAGES:
    sh(f'python {SCR}/reduce_plan.py pick --exp E007 --grid {CFG}/E007_grid.json '
       f'--dev-summary {RES}/E007/dev/summary.csv --out {CFG}/E007_test.json')
    reduce_run('E007', CFG / 'E007_test.json', UCF_VAL1, RES / 'E007' / 'test')
''')

md(r'''
## 7. E008 – A vs A+ (TC-CLIP) và cùng lịch trên ViFi-CLIP
Cấu hình lấy từ lựa chọn trên dev của E006 (không chọn thêm). ViFi-CLIP: 16 frame giữa đoạn, cắt frame chính xác bằng hook (encoder xử lý từng frame độc lập, xem docstring `vificlip_reduce_eval.py`); `attn` không có ở ViFi-CLIP → thay bằng `red` (ghi trong output).
''')
code(r'''
if 'E008' in STAGES:
    sh(f'python {SCR}/reduce_plan.py e008 --e006-test {CFG}/E006_test.json --out-tc {CFG}/E008_tc.json --out-vifi {CFG}/E008_vifi.json')
    reduce_run('E008', CFG / 'E008_tc.json', UCF_VAL1, RES / 'E008' / 'tc_clip')
    out = RES / 'E008' / 'vifi_clip'; out.mkdir(parents=True, exist_ok=True)
    if VIFI_OK:
        vifi_cmd = (f'export CUDA_VISIBLE_DEVICES=0; python {SCR}/vificlip_reduce_eval.py --vifi-dir {VIFI_DIR} --ckpt {VIFI_CKPT} '
                    f'--ckpt-sha256 {VIFI_SHA} --dataset ucf101 --ann {UCF_VAL1} --root {UCF_FLAT} --configs {CFG}/E008_vifi.json '
                    f'--num-frames 16 --batch {BATCH_SIZE} --workers {WORKERS}')
        if RUN_SMOKE:   # 8 videos first: catches setup errors before the full pass
            sh(f'{vifi_cmd} --out {TMP}/vifi_smoke --limit 8 2>&1 | grep -v Warning | grep -E "RESULT|IDENTITY|Error" || true')
            assert (TMP / 'vifi_smoke' / 'summary.json').exists(), 'ViFi-CLIP smoke run failed'
        if not (out / 'summary.json').exists():
            sh(f'export CUDA_VISIBLE_DEVICES=0; python {SCR}/vificlip_reduce_eval.py --vifi-dir {VIFI_DIR} --ckpt {VIFI_CKPT} '
               f'--ckpt-sha256 {VIFI_SHA} --dataset ucf101 --ann {UCF_VAL1} --root {UCF_FLAT} --configs {CFG}/E008_vifi.json '
               f'--out {out} --num-frames 16 --batch {BATCH_SIZE} --workers {WORKERS} 2>&1 | grep -v Warning | tee {out}/console.log '
               f'| grep -E "RESULT|IDENTITY|Error" || true')
        print(open(out / 'summary.csv').read())
    else:
        json.dump({'skipped': inputs.get('vifi_ckpt')}, open(out / 'vifi_skipped.json', 'w'), indent=1)
''')

md(r'''
## 8. E009 – GFLOPs mọi cấu hình + throughput đo thật
GFLOPs (fvcore, phần ảnh và cả model) cho mọi cấu hình của E006/E007/E008. Throughput cho `E009_THROUGHPUT_TOP` cấu hình có Top-1 UCF101 test cao nhất + `none` (thuật toán GPU mặc định, như E003).
''')
code(r'''
if 'E009' in STAGES:
    (RES / 'E009').mkdir(exist_ok=True)
    allcfg = {}
    for f in ('E006_grid.json', 'E007_grid.json', 'E008_tc.json'):
        if (CFG / f).exists():
            for c in json.load(open(CFG / f)):
                allcfg[c['name']] = c
    json.dump(list(allcfg.values()), open(CFG / 'E009_all.json', 'w'), indent=1)
    sh(f'cd {TCCLIP_DIR} && python {SCR}/tcclip_reduce_cost.py --configs {CFG}/E009_all.json --out {RES}/E009/gflops.json '
       f'2>&1 | grep -v Warning | tail -3')
    summ = [RES / e / 'summary.csv' for e in ('E006/test', 'E007/test', 'E008/tc_clip') if (RES / e / 'summary.csv').exists()]
    grids = [CFG / f for f in ('E006_test.json', 'E007_test.json', 'E008_tc.json') if (CFG / f).exists()]
    sh(f'python {SCR}/reduce_plan.py e010 --test-summaries {" ".join(map(str, summ))} --grids {" ".join(map(str, grids))} '
       f'--top {E009_THROUGHPUT_TOP} --out {CFG}/E009_throughput.json')
    sh(f'cd {TCCLIP_DIR} && python {SCR}/tcclip_reduce_cost.py --configs {CFG}/E009_throughput.json --parts vision full '
       f'--throughput --out {RES}/E009/throughput.json 2>&1 | grep -v Warning | tail -12')
''')

md(r'''
## 9. E010 – HMDB51 (tổng quát hoá)
Đường uniform-input $T \in$ `E010_UNIFORM_T` + `E010_TOP` cấu hình tốt nhất theo UCF101 test + `none`, HMDB51 split 1 test (1.530 video). Báo cả `top1` (nhãn của repo) và `top1_labels_fixed` (đổi 2 cặp lớp bị lệch, `project/dataset.md` §2).
''')
code(r'''
if 'E010' in STAGES:
    summ = [RES / e / 'summary.csv' for e in ('E006/test', 'E007/test', 'E008/tc_clip') if (RES / e / 'summary.csv').exists()]
    grids = [CFG / f for f in ('E006_test.json', 'E007_test.json', 'E008_tc.json') if (CFG / f).exists()]
    sh(f'python {SCR}/reduce_plan.py e010 --test-summaries {" ".join(map(str, summ))} --grids {" ".join(map(str, grids))} '
       f'--top {E010_TOP} --out {CFG}/E010_configs.json')
    for T in E010_UNIFORM_T:
        run_uniform(RES / 'E010' / 'uniform', HMDB_VAL1, HMDB_FLAT, T, label_file='labels/hmdb_51_labels.csv', exp='E010')
    reduce_run('E010', CFG / 'E010_configs.json', HMDB_VAL1, RES / 'E010' / 'reduce', root=HMDB_FLAT,
               extra='--label-file labels/hmdb_51_labels.csv --hmdb-fix')
''')

md(r'''
## 10. Phân tích: mỗi cấu hình so với uniform-input cùng GFLOPs
`analyze_reduce.py` (CPU). Cột chính: `diff_vs_uniform_pt` và `ci95_lo/hi` (H2: ≥ 1 điểm, CI95 trên 0), `diff_vs_none_pt` (so với 16 frame đầy đủ). GFLOPs lấy từ E009 nếu có, nếu không thì ước lượng (ghi ở cột `gflops_source`). Notebook **không** tự kết luận giả thuyết.
''')
code(r'''
import pandas as pd
cost = f'--cost {RES}/E009/gflops.json' if (RES / 'E009' / 'gflops.json').exists() else ''
red_dirs = [RES / e for e in ('E006/test', 'E007/test', 'E008/tc_clip') if (RES / e / 'summary.csv').exists()]
if red_dirs:
    sh(f'python {SCR}/analyze_reduce.py --reduce {" ".join(map(str, red_dirs))} --uniform {E005_REF} {cost} --out {RES}/analysis_ucf101')
    print(pd.read_csv(RES / 'analysis_ucf101' / 'analysis.csv')[['config', 'gflops_vision', 'top1', 'uniform_interp_top1',
          'diff_vs_uniform_pt', 'ci95_lo', 'ci95_hi', 'diff_vs_none_pt']].sort_values('gflops_vision').to_string(index=False))
if (RES / 'E010' / 'reduce' / 'summary.csv').exists():
    for fx in ('', '--labels-fixed'):
        o = RES / ('analysis_hmdb51' + ('_labels_fixed' if fx else ''))
        sh(f'python {SCR}/analyze_reduce.py --reduce {RES}/E010/reduce --uniform {RES}/E010/uniform {cost} --out {o} {fx}')
        print(o.name); print(pd.read_csv(o / 'analysis.csv')[['config', 'gflops_vision', 'top1', 'diff_vs_uniform_pt',
              'ci95_lo', 'ci95_hi']].to_string(index=False))
''')

md(r'''
## 11. Đóng gói kết quả
''')
code(r'''
sh(f'cd {WORK} && rm -f results_E006_E010.zip && zip -qr results_E006_E010.zip results && ls -la results_E006_E010.zip')
sh(f'find {RES} -name summary.csv -o -name analysis.csv -o -name "*.json" -path "*E009*" | sort')
''')

nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                   'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
out = os.path.join(REPO, 'experiments', 'notebooks', 'E006_E010_temporal_reduce_kaggle.ipynb')
json.dump(nb, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(out, len(cells), 'cells')
