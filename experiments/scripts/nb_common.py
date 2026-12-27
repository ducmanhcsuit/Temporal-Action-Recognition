"""Shared Kaggle setup cells for the notebook builders of E023-E026 and E027-E029 (same setup as E006-E010 / E013-E016).

Each function returns the source of one code cell. Pinned commits, checkpoint hashes and dataset URLs are copied from
build_notebook_e006_e010.py and the E013-E016 notebook (already used successfully on Kaggle).
"""

CONSTANTS = r'''
WORK = pathlib.Path('/kaggle/working'); RES = WORK / 'results'; RES.mkdir(parents=True, exist_ok=True)
TMP = pathlib.Path('/kaggle/tmp'); TMP.mkdir(parents=True, exist_ok=True)
SCR = TMP / 'scripts'; SCR.mkdir(exist_ok=True)
CFG = RES / 'configs'; CFG.mkdir(exist_ok=True)
SETUP = RES / 'setup'; SETUP.mkdir(exist_ok=True)
INPUT = pathlib.Path('/kaggle/input')
PIP = f'{sys.executable} -m pip'

TCCLIP_DIR, TCCLIP_COMMIT = TMP / 'tc-clip', '8728fe4ca2b27f00e7235ed8f81f59cb933c8ed9'
VIFI_DIR, VIFI_COMMIT = TMP / 'ViFi-CLIP', 'c3a33eb3b9e30be451bcfb5ad44f42385e8faae0'
VIDEOX_DIR, VIDEOX_COMMIT = TMP / 'VideoX', '1744b2159c3d11694f94dab4fcde8660c685e79a'
XCLIP_DIR = VIDEOX_DIR / 'X-CLIP'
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
HF_XCLIP_REPO = 'microsoft/xclip-base-patch16-zero-shot'
HF_XCLIP_REVISION = '6746d6a5202bf24300cd9bf36f457f174483d41b'
HF_XCLIP_SAFETENSORS_SHA256 = '0057077dd2bb6a5852fc9150f6e08f866448f4928f0acd7b267007f22a6adaf7'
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
inputs = json.load(open(SETUP / 'inputs.json')) if (SETUP / 'inputs.json').exists() else {}
'''

GPU_INFO = r'''
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
!df -h /kaggle/working /kaggle/tmp | cat
!python --version
'''

ENV = r'''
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
if NEED_TRANSFORMERS:
    try:
        import transformers
    except ImportError:
        sh(f'{PIP} install -q transformers safetensors')
'''

VERSIONS = r'''
import importlib, torch
versions = {}
for m in ['torch', 'torchvision', 'numpy', 'decord', 'mmcv', 'timm', 'hydra', 'omegaconf', 'yacs', 'pandas', 'einops',
          'fvcore', 'transformers', 'safetensors']:
    try:
        versions[m] = getattr(importlib.import_module(m), '__version__', '?')
    except ImportError as e:
        versions[m] = f'MISSING ({e})'
assert torch.cuda.is_available(), 'No GPU: set Accelerator = GPU T4 x2'
versions.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), python=sys.version.split()[0])
json.dump(versions, open(SETUP / 'versions.json', 'w'), indent=1)
print(json.dumps(versions, indent=1))
!pip freeze > {SETUP}/pip_freeze.txt
'''

REPOS = r'''
repos = [(TCCLIP_DIR, 'https://github.com/naver-ai/tc-clip.git', TCCLIP_COMMIT, 'patch_tcclip_kaggle.py')]
if NEED_VIFI:
    repos.append((VIFI_DIR, 'https://github.com/muzairkhattak/ViFi-CLIP.git', VIFI_COMMIT, 'patch_vificlip_kaggle.py'))
if NEED_TRANSFORMERS:
    repos.append((VIDEOX_DIR, 'https://github.com/microsoft/VideoX.git', VIDEOX_COMMIT, 'patch_xclip_kaggle.py'))
for d, url, c, patch in repos:
    if not (d / '.git').exists():
        sh(f'git clone -q {url} {d}')
    sh(f'git -C {d} checkout -q {c} && git -C {d} checkout -- . && git -C {d} rev-parse HEAD')
    target = XCLIP_DIR if d == VIDEOX_DIR else d
    sh(f'python {SCR}/{patch} {target} && git -C {d} diff --stat')
    sh(f'git -C {d} diff > {SETUP}/{d.name}_patch.diff')
'''

CKPTS = r'''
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
if NEED_VIFI:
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
        print('!!! ViFi-CLIP checkpoint not available -> ViFi-CLIP parts are skipped (attach the .pth as Kaggle Input)')
if NEED_TRANSFORMERS:
    from huggingface_hub import hf_hub_download
    st = hf_hub_download(HF_XCLIP_REPO, 'model.safetensors', revision=HF_XCLIP_REVISION)
    assert sha256(st) == HF_XCLIP_SAFETENSORS_SHA256, 'HF X-CLIP model.safetensors sha256 mismatch'
    inputs['xclip_hf'] = {'repo': HF_XCLIP_REPO, 'revision': HF_XCLIP_REVISION, 'safetensors_sha256': HF_XCLIP_SAFETENSORS_SHA256}
json.dump(inputs, open(SETUP / 'inputs.json', 'w'), indent=1)
print(json.dumps(inputs, indent=1))
'''

DATA = r'''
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

ALL_AVI = glob.glob(f'{INPUT}/**/*.avi', recursive=True)
UCF_VAL1 = TCCLIP_DIR / 'datasets_splits/ucf_splits/val1.txt'
HMDB_VAL = {s: TCCLIP_DIR / f'datasets_splits/hmdb_splits/val{s}.txt' for s in (1, 2, 3)}
if NEED_UCF:
    ucf = {k: v for k, v in index_by_name(ALL_AVI).items() if k.startswith('v_')}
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
    assert len(ucf) == 13320, len(ucf)
    UCF_FLAT.mkdir(exist_ok=True)
    for b, p in ucf.items():
        if not (UCF_FLAT / b).is_symlink():
            (UCF_FLAT / b).symlink_to(p)
    val1 = [l.split()[0] for l in open(UCF_VAL1) if l.strip()]
    assert len(val1) == 3783 and all(v in ucf for v in val1)
if NEED_HMDB:
    root, rar, done = TMP / 'hmdb51', TMP / 'hmdb51_org.rar', TMP / 'hmdb51.done'
    hm = index_by_name([p for p in ALL_AVI if not os.path.basename(p).startswith('v_')])
    need_h = sorted({l.split()[0] for s in (1, 2, 3) for l in open(HMDB_VAL[s]) if l.strip()})
    if not all(v in hm for v in need_h):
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
    for v in need_h:
        if not (HMDB_FLAT / v).is_symlink():
            (HMDB_FLAT / v).symlink_to(hm[v])
    assert all(len([l for l in open(HMDB_VAL[s]) if l.strip()]) == 1530 for s in (1, 2, 3))
json.dump(inputs, open(SETUP / 'inputs.json', 'w'), indent=1)
print({k: v for k, v in inputs.items() if k in ('ucf101', 'hmdb51')})
'''


def write_notebook(cells, path):
    import json
    nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                       'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


class Cells:
    def __init__(self):
        self.cells = []

    def md(self, s):
        self.cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n').splitlines(True)})

    def code(self, s):
        self.cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                           'source': s.strip('\n').splitlines(True)})

    def writefile(self, dst, src):
        body = open(src, encoding='utf-8').read()
        self.code(f'%%writefile {dst}\n' + body)
