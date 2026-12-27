"""Generate experiments/notebooks/E023_E026_gtim_topk_tcclip_kaggle.ipynb from the repo scripts (%%writefile copies).

    python experiments/scripts/build_notebook_e023_e026.py .     # run from the repo root after editing any script
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nb_common as nc  # noqa: E402

REPO = sys.argv[1]
S = os.path.join(REPO, 'experiments', 'scripts')
c = nc.Cells()

c.md(r'''
# E023–E026 – GTIM (Global-Temporal Importance Module) + chọn Top-K frame cho TC-CLIP (Kaggle)

Triển khai thí nghiệm của báo cáo `reports/Report_Group-Contextualization-for-Video-Recognition.docx` (mục 4–6, người thực hiện: Mạnh).

| Exp | Việc | Dữ liệu | Giả thuyết |
|---|---|---|---|
| **E023** | Cache đặc trưng + train GTIM (TC-CLIP đóng băng, chỉ train bộ chấm điểm ≈ 0,27 M tham số) cho 3 vị trí chèn $L \in \{2,4,7\}$ × 2 mục tiêu (`tch` không nhãn, `sup` có nhãn – chỉ để chẩn đoán) | **pool train** = 3.030 video nhóm g08–g25 của UCF101 (không thuộc test split 1, không thuộc dev1000) | G1 (phần offline) |
| **E024** | Chọn trên **dev1000** (lớp chèn $L^\*$ + đủ bộ điểm), rồi đánh giá **UCF101 split 1 test**: TC-CLIP gốc / Uniform Selection / random / GTIM-TF / GTIM ở tỉ lệ giữ 90 / 75 / 50 / 25 % | dev1000 → split 1 test (3.783) | G1, G2, G4, G5 |
| **E025** | GFLOPs (fvcore), throughput batch 8, latency batch 1, bộ nhớ GPU đỉnh, overhead của bộ chấm điểm ở tỉ lệ 100 % | input giả | G3 |
| **E026** | Chuyển sang **HMDB51** split 1 (GTIM train trên UCF101, không dùng dữ liệu HMDB51) | HMDB51 split 1 test (1.530) | G2, G4 (tổng quát hoá) |

## Phương pháp (đã cài trong `experiments/scripts/`)
- **Điểm chèn**: một bước cắt frame trước block $L$ của image encoder TC-CLIP (`temporal_reduce.Reducer`, đã kiểm tra trùng từng bit với forward gốc ở E006). Từ block $L$ trở đi mọi tầng, kể cả context token, chỉ xử lý $K=\lceil\rho\cdot16\rceil$ frame giữ lại (15 / 12 / 8 / 4 frame với $\rho$ = 0,9 / 0,75 / 0,5 / 0,25), giữ đúng thứ tự thời gian. $\rho=1$ giữ mọi frame → chỉ đo overhead, phải trùng từng bit với TC-CLIP gốc (kiểm tra tự động).
- **Frame descriptor** $d_t$ = [CLS, trung bình 196 patch] của frame $t$ ở đầu vào block $L$ (`gtim.frame_descriptor`).
- **GTIM-TF** (training-free, `gtim_tf`): nhánh Global = $\lVert d_t-\bar d\rVert$ (tương tự ECal-G), nhánh Local Temporal = $\lVert d_t-\tfrac12(d_{t-1}+d_{t+1})\rVert$ (tích chập 1D cố định, tương tự ECal-L), chuẩn hoá z trong video, trộn 0,5/0,5.
- **GTIM** (học, `gtim_tch`): LN → Linear(1536→128); cổng ECal-G = sigmoid(MLP(trung bình theo thời gian)); cổng ECal-L = sigmoid(conv1D depthwise k=3 + pointwise); đầu MLP trên [h·g_G, h·g_L, h−h̄] → điểm mỗi frame → Top-K.
- **Mục tiêu train (không nhãn)**: TC-CLIP đầy đủ 16 frame cho logit từng frame $z_t$; độ hữu ích $u_t=\log\mathrm{softmax}(z_t)[\hat y]$ với $\hat y$ = dự đoán của chính mô hình (`tch`) → không dùng nhãn UCF101, giữ đúng giao thức zero-shot. `sup` dùng nhãn thật của pool train → **chỉ là chẩn đoán**, không phải phương pháp zero-shot. Loss RankNet theo cặp frame. Siêu tham số cố định trước (`gtim_train.py`), không tinh chỉnh trên dev/test.
- **Oracle** (`oracle_tch`, `oracle_gt`, chỉ chạy trên dev): chọn frame theo chính $u_t$ của mô hình đầy đủ → cận trên của việc "dự đoán $u_t$", cho biết mục tiêu train có đáng học không. Không phải phương pháp (cần forward đầy đủ trước).

**Baseline** (đúng 3 cấu hình của báo cáo + đối chứng của dự án): (1) TC-CLIP gốc 16 frame (`none`); (2) **Uniform Selection** trong mạng ở cùng $L,\rho$ (`unif`, cùng GFLOPs); (3) GTIM. Thêm `rand` (3 seed khi $\rho\le0,5$) và **uniform-input** (đưa ít frame ngay từ đầu, E005) ở **cùng GFLOPs phần ảnh** – baseline bắt buộc của dự án vì E005/E006 cho thấy 6–8 frame đều đã ngang 16 frame trên UCF101.

## Tiêu chí đặt trước – **đề xuất, nhóm chốt trước khi chạy E024 test** [Giả thuyết]
| ID | Giả thuyết trong báo cáo | Đọc là "ủng hộ" khi (UCF101 split 1 test) |
|---|---|---|
| G1 | H1: ngữ cảnh toàn cục + biến thiên thời gian cục bộ cho tín hiệu độ quan trọng frame | `gtim_tch` hoặc `gtim_tf` − `rand` (TB 3 seed) ≥ +0,5 điểm, CI95 > 0 ở ít nhất một $\rho\in\{0,5;0,25\}$; và ở E023 overlap@K của GTIM > `unif` và `rand` |
| G2 | H2: GTIM hơn / bổ sung cho Uniform Selection | `gtim_tch` − `unif` ≥ +0,5 điểm, CI95 > 0 ở ít nhất một $\rho\le0,5$ |
| G3 | H3: giảm frame trước các tầng sau → giảm FLOPs / bộ nhớ / latency | Đo được giảm GFLOPs, latency (batch 1) và bộ nhớ đỉnh ở mọi $\rho<1$; overhead ở $\rho=1$: GFLOPs ≤ +0,1 %, latency batch 1 ≤ +3 % |
| G4 | H4: giữ được độ chính xác ở một số tỉ lệ | ∃ $\rho$: `gtim_tch` ≥ `none` − 0,5 điểm **và** so với uniform-input cùng GFLOPs thì CI95 không nằm hẳn dưới 0 |
| G5 | H5: lợi ích phụ thuộc vị trí chèn, tỉ lệ giữ, overhead | Mô tả: bảng dev $L\times\rho$ (E024 dev-a) + bảng overhead E025 |

Thống kê: bootstrap ghép cặp theo video (2.000 lần, seed 0) + McNemar chính xác (`gtim_analyze.py`, `analyze_reduce.py`). So sánh bội chưa hiệu chỉnh – ghi rõ khi báo cáo. **Notebook không tự kết luận giả thuyết**; kết quả âm tính vẫn ghi vào `experiment_log.csv` (CLAUDE.md quy tắc 4).

## Cài đặt Kaggle trước khi Run All
1. *Accelerator*: **GPU T4 ×2** (dùng 1). *Internet*: **On**.
2. *Add Input*: UCF101 `.avi` (như E001). Nên gắn thêm: `results_E004_E005` (đường uniform-input E005, nếu không notebook chạy lại ≈ 0,55 h), `results_E006_E010` (uniform-input HMDB51 của E010), `zero_shot_k400_tc_clip.pth`, `ViT-B-16.pt`.
3. Chọn giai đoạn ở `STAGES`. **Nên chia 2 session**: A = `['E023', 'E024_dev', 'E025']`, B = `['E024_test', 'E026']`. Nối session: *Save Version* → gắn output làm Input → đặt `PREV_RESULTS` (checkpoint GTIM ở `results/E023/ckpt` và lựa chọn $L^\*$ ở `results/configs/E024_layer_pick.json` đi theo).

## Ước lượng giờ GPU (T4) – toàn bộ **[Giả thuyết]**
Cơ sở: E005 chế độ tất định, thời gian model ≈ 0,025 + 0,0085 × $\bar T$ s/video ($\bar T$ = số frame trung bình qua 12 block). Với $L=4$: 0,155 / 0,136 / 0,110 / 0,085 s/video ở $\rho$ = 0,9 / 0,75 / 0,5 / 0,25; 16 frame 0,161 s.

| Giai đoạn | Ước lượng |
|---|---|
| Cài đặt + checkpoint + dữ liệu (mỗi session) | 0,3–0,5 h |
| Đường uniform-input E005 (nếu không gắn Input) | ≈ 0,55 h |
| E023 cache 3.030 video + train 6 GTIM | ≈ 0,25 h |
| E024 dev-a (19 cấu hình × 1.000) + dev-b (≈ 23 cấu hình × 1.000, có oracle) | ≈ 0,6 + 0,8 h |
| E024 test (21 cấu hình × 3.783) | ≈ 2,6 h |
| E025 (12 cấu hình: GFLOPs + throughput b8, b1) | ≈ 0,45 h |
| E026 (9 cấu hình × 1.530 + uniform-input HMDB51 nếu không gắn E010) | ≈ 0,4 + 0,2 h |
| **Tổng** | **≈ 6,5–7 h** (session A ≈ 2,9 h, session B ≈ 3,6 h) |

## Sau khi chạy xong
Tải `results_E023_E026.zip`, giải nén vào `experiments/results/`. Điền các dòng E023–E026 (đang `planned`) trong `experiment_log.csv` từ `E023/train_summary.json`, `E024/test_analysis/gtim_table.csv`, `E024/analysis_ucf101/analysis.csv`, `E025/cost.json`, `E026/*`; ghi giờ GPU thật vào `project/compute_budget.md` §3.
''')

c.md('## 0. Cấu hình')
c.code(r'''
import os, sys, json, time, glob, re, shlex, shutil, hashlib, subprocess, pathlib, tarfile, urllib.request, random
from collections import defaultdict

STAGES = ['E023', 'E024_dev', 'E024_test', 'E025', 'E026']   # session A: E023, E024_dev, E025 | session B: E024_test, E026
RUN_SMOKE = True               # 16 video: cache + train nhanh + mọi loại điểm; rho = 1 phải trùng từng bit với 'none'
GTIM_LAYERS = [2, 4, 7]        # vị trí chèn được quét trên dev (E024 dev-a)
TRAIN_PER_CLASS = 30           # pool train GTIM: 30 video / lớp từ nhóm g08-g25 (trừ dev1000) -> 3.030 video
E024_LAYER = None              # None = chọn tự động theo quy tắc đặt trước (gtim_plan.py pick-layer); số nguyên = ép L
TEST_RATIOS = None             # vd [0.5, 0.25] để chỉ chạy test vài tỉ lệ (tiết kiệm GPU)
TEST_WITH_SUP = False          # True: chạy thêm gtim_sup (chẩn đoán, dùng nhãn) trên test
COST_WARMUP, COST_ITERS, COST_REPEATS = 10, 50, 3
E026_UNIFORM_T = [4, 6, 8, 16]
BATCH_SIZE, WORKERS = 8, 2
PREV_RESULTS = None            # '/kaggle/input/<output version trước>/results'
NEED_VIFI, NEED_TRANSFORMERS = False, False
NEED_UCF, NEED_HMDB = True, 'E026' in STAGES
''' + nc.CONSTANTS + r'''
print('STAGES', STAGES)
''')
c.code(nc.GPU_INFO)

c.md(r'''
## 1. Môi trường
Giống E006–E010 (mmcv 1.7.2 lite vá `setup.py`, fvcore cho FLOPs).
''')
c.code(nc.ENV)
c.code(nc.VERSIONS)

c.md(r'''
### Script (bản sao của `experiments/scripts/*.py`, sinh tự động bởi `build_notebook_e023_e026.py`) + code TC-CLIP
''')
for name in ('patch_tcclip_kaggle.py', 'tcclip_eval.py', 'tcclip_cost.py', 'temporal_reduce.py', 'tcclip_reduce_eval.py',
             'tcclip_reduce_cost.py', 'analyze_reduce.py', 'ee_common.py', 'gtim.py', 'gtim_cache.py', 'gtim_train.py',
             'gtim_plan.py', 'gtim_analyze.py'):
    c.writefile(f'/kaggle/tmp/scripts/{name}', os.path.join(S, name))
c.writefile('/kaggle/tmp/scripts/ucf101_dev1000.txt', os.path.join(REPO, 'experiments', 'configs', 'ucf101_dev1000.txt'))
c.code(nc.REPOS)

c.md('### Checkpoint (TC-CLIP sha256 đã ghim, như E004–E010)')
c.code(nc.CKPTS)

c.md(r'''
## 2. Dữ liệu
UCF101 đủ 13.320 video (pool train cần các nhóm g08–g25). HMDB51 chỉ khi có `E026`.

**Pool train GTIM** (sinh tất định, ghi lại kèm sha256): video UCF101 thuộc nhóm g08–g25 (= train của split 1; test split 1 là g01–g07), bỏ dev1000; mỗi lớp lấy `TRAIN_PER_CLASS` video, `random.Random(0)` trên danh sách đã sắp xếp. Nhãn lấy theo tên lớp trong tên file (ánh xạ học từ `val1.txt`). Nhãn chỉ dùng cho mục tiêu chẩn đoán `sup`.
''')
c.code(nc.DATA)
c.code(r'''
DEV = SCR / 'ucf101_dev1000.txt'
assert sha256(DEV) == DEV_SHA256, 'dev1000 copy differs from the repo file'
dev = [l.split()[0] for l in open(DEV) if l.strip()]
assert len(dev) == 1000 and all(v in ucf for v in dev) and not set(val1) & set(dev)

def cls_tok(v):      # v_ApplyEyeMakeup_g08_c01.avi -> ApplyEyeMakeup
    return v[2:].rsplit('_g', 1)[0]
def group(v):
    return int(re.search(r'_g(\d+)_c\d+', v).group(1))
tok2id = {}
for l in open(UCF_VAL1):
    if l.strip():
        v, y = l.split(); tok2id.setdefault(cls_tok(v), int(y))
assert len(tok2id) == 101
by_cls = defaultdict(list)
dev_set, val_set = set(dev), set(val1)
for v in sorted(ucf):
    if group(v) >= 8 and v not in dev_set:
        by_cls[tok2id[cls_tok(v)]].append(v)
rng = random.Random(0)
pool = []
for y in sorted(by_cls):
    vs = sorted(by_cls[y]); rng.shuffle(vs)
    pool += [(v, y) for v in vs[:TRAIN_PER_CLASS]]
TRAIN_POOL = CFG / 'ucf101_gtim_train_pool.txt'
TRAIN_POOL.write_text(''.join(f'{v} {y}\n' for v, y in pool))
assert not {v for v, _ in pool} & (val_set | dev_set) and all(group(v) >= 8 for v, _ in pool)
inputs['gtim_train_pool'] = {'file': str(TRAIN_POOL), 'n': len(pool), 'sha256': sha256(TRAIN_POOL),
                             'rule': f'UCF101 groups g08-g25 minus dev1000, {TRAIN_PER_CLASS}/class, random.Random(0) on sorted names'}
json.dump(inputs, open(SETUP / 'inputs.json', 'w'), indent=1)
print(inputs['gtim_train_pool'])
''')

c.md(r'''
## 3. Đường uniform-input tham chiếu (E005 cho UCF101; E010 cho HMDB51)
Dùng kết quả cũ nếu đã gắn làm Input; nếu không thì chạy lại bằng `tcclip_eval.py` (cùng cài đặt, tất định → trùng từng bit).
''')
c.code(r'''
def find_uniform(Ts, must_contain):
    for p in sorted(INPUT.rglob('test_uniform_T16/preds.pkl')) if INPUT.exists() else []:
        d = p.parent.parent
        if must_contain in str(d) and all((d / f'test_uniform_T{T}' / 'preds.pkl').exists() for T in Ts):
            return d
    return None

def run_uniform(out_root, ann, root, T, label_file='labels/ucf_101_labels.csv', exp='E005'):
    out = out_root / f'test_uniform_T{T}'
    if (out / 'metrics.json').exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    sh(f'export CUDA_VISIBLE_DEVICES=0; cd {TCCLIP_DIR} && python {SCR}/tcclip_eval.py --ckpt {CKPT} --ckpt-sha256 {CKPT_SHA256} '
       f'--out {out} --ann {ann} --root {root} --label-file {label_file} --num-frames {T} --sampling uniform '
       f'--batch-size {BATCH_SIZE} --workers {WORKERS} --exp-id {exp} 2>&1 | grep -v Warning | tee {out}/console.log | grep -E "RESULT|Error" || true')
    assert (out / 'metrics.json').exists(), f'uniform T={T} failed'

E005_REF = None
if {'E024_test'} & set(STAGES):
    E005_REF = find_uniform((4, 6, 8, 12, 16), 'E005')
    if E005_REF is None:
        E005_REF = RES / 'E005_ref'
        for T in (16, 4, 6, 8, 12):
            run_uniform(E005_REF, UCF_VAL1, UCF_FLAT, T)
    print('E005 uniform reference:', E005_REF, {T: json.load(open(E005_REF / f'test_uniform_T{T}' / 'metrics.json'))['top1']
                                                for T in (4, 6, 8, 12, 16)})
E010_REF = None
if 'E026' in STAGES:
    E010_REF = find_uniform(E026_UNIFORM_T, 'E010')
    if E010_REF is None:
        E010_REF = RES / 'E026' / 'uniform'
        for T in E026_UNIFORM_T:
            run_uniform(E010_REF, HMDB_VAL[1], HMDB_FLAT, T, label_file='labels/hmdb_51_labels.csv', exp='E026')
    print('HMDB51 uniform reference:', E010_REF)
''')

c.md(r'''
## 4. Smoke test (16 video dev)
Cache + train 2 epoch (L = 4) → chạy mọi loại điểm. Điều kiện đạt: `none` và mọi cấu hình $\rho=1$ trùng **từng bit** forward gốc; mọi cấu hình chạy; fvcore đếm được GFLOPs khi có GTIM.
''')
c.code(r'''
def reduce_run(exp, configs, ann, out, root=UCF_FLAT, extra=''):
    out.mkdir(parents=True, exist_ok=True)
    sh(f'export CUDA_VISIBLE_DEVICES=0; cd {TCCLIP_DIR} && python {SCR}/tcclip_reduce_eval.py --ckpt {CKPT} --ckpt-sha256 {CKPT_SHA256} '
       f'--configs {configs} --out {out} --ann {ann} --root {root} --batch-size {BATCH_SIZE} --workers {WORKERS} '
       f'--exp-id {exp} {extra} 2>&1 | grep -v Warning | tee -a {out}/console.log | grep -E "RESULT|IDENTITY|Error|configs" || true')
    s = json.load(open(out / 'summary.json'))
    assert s.get('identity_check') is None or s['identity_check']['bitwise_equal'], s['identity_check']
    assert all(r['bitwise_equal'] for r in (s.get('identity_rho1') or [])), s['identity_rho1']
    return s

def gtim_cache(ann, out, extra=''):
    if not out.exists():
        sh(f'export CUDA_VISIBLE_DEVICES=0; cd {TCCLIP_DIR} && python {SCR}/gtim_cache.py --ckpt {CKPT} --ckpt-sha256 {CKPT_SHA256} '
           f'--ann {ann} --root {UCF_FLAT} --layers {" ".join(map(str, GTIM_LAYERS))} --out {out} --batch-size {BATCH_SIZE} '
           f'--workers {WORKERS} {extra} 2>&1 | grep -v Warning | grep -E "RESULT|Error|\\[" || true')
    assert out.exists(), 'gtim_cache failed'

def gtim_train(cache, layer, target, out, extra=''):
    if not out.exists():
        sh(f'python {SCR}/gtim_train.py --cache {cache} --layer {layer} --target {target} --out {out} {extra} | tail -2')
    assert out.exists()

if RUN_SMOKE:
    sm = TMP / 'smoke'; shutil.rmtree(sm, ignore_errors=True); (sm / 'ckpt').mkdir(parents=True)
    gtim_cache(DEV, sm / 'cache.npz', '--limit 16')
    for tg in ('tch', 'sup'):
        gtim_train(sm / 'cache.npz', 4, tg, sm / 'ckpt' / f'gtim_L4_{tg}.pt', '--epochs 2 --val-frac 0.25')
    sys.path.insert(0, str(SCR)); import gtim_plan as gp
    smoke_cfg = [gp.NONE] + [gp.cfg(4, r, s, str(sm / 'ckpt')) for r, s in
                 [(1.0, 'gtim_tch'), (1.0, 'gtim_tf'), (1.0, 'unif'), (0.25, 'unif'), (0.25, 'gtim_tf'), (0.25, 'gtim_tch'),
                  (0.25, 'gtim_sup'), (0.25, 'oracle_tch'), (0.25, 'oracle_gt')]] + [gp.cfg(4, 0.25, 'rand', seed=0)]
    json.dump(smoke_cfg, open(sm / 'smoke.json', 'w'), indent=1)
    s = reduce_run('smoke', sm / 'smoke.json', DEV, sm / 'run', extra='--limit 16')
    print('identity:', s['identity_check'], s['identity_rho1'])
    sh(f'cd {TCCLIP_DIR} && python {SCR}/tcclip_reduce_cost.py --configs {sm}/smoke.json --only none G_L4_r0.25_gtim_tch G_L4_r1.0_gtim_tch '
       f'--parts vision --out {sm}/cost.json 2>&1 | grep -v Warning | tail -3')
''')

c.md(r'''
## 5. E023 – Cache pool train + train GTIM
Một forward TC-CLIP đầy đủ mỗi video (không cắt): lưu descriptor đầu vào block $L\in$ `GTIM_LAYERS` + logit từng frame. Train 6 GTIM (3 lớp × `tch`/`sup`). Bảng in ra: overlap@K trên 10 % pool giữ lại so với `unif`, `rand`, `gtim_tf` – phần offline của G1.
''')
c.code(r'''
if 'E023' in STAGES:
    E023 = RES / 'E023'; (E023 / 'ckpt').mkdir(parents=True, exist_ok=True)
    gtim_cache(TRAIN_POOL, E023 / 'ucf101_train_pool.npz')
    rows = []
    for l in GTIM_LAYERS:
        for tg in ('tch', 'sup'):
            ck = E023 / 'ckpt' / f'gtim_L{l}_{tg}.pt'
            gtim_train(E023 / 'ucf101_train_pool.npz', l, tg, ck)
            m = json.load(open(str(ck)[:-3] + '_log.json'))
            rows.append({'layer': l, 'target': tg, 'best_epoch': m['best_epoch'], 'gtim': round(m['val_best']['overlap_mean'], 4),
                         'gtim_spearman': round(m['val_best']['spearman'], 4), 'unif': round(m['val_baselines']['unif']['overlap_mean'], 4),
                         'rand': round(m['val_baselines']['rand']['overlap_mean'], 4),
                         'gtim_tf': round(m['val_baselines']['gtim_tf']['overlap_mean'], 4), 'params': m['params'],
                         **{k: round(v, 4) for k, v in m['val_best'].items() if k.startswith('overlap@')}})
    cache_meta = json.load(open(E023 / 'ucf101_train_pool_meta.json'))
    json.dump({'cache_meta': cache_meta, 'models': rows}, open(E023 / 'train_summary.json', 'w'), indent=1)
    import pandas as pd
    print('teacher top1 on pool:', cache_meta['teacher_top1_on_pool'], '| wall', cache_meta['wall_time_s'], 's')
    print(pd.DataFrame(rows).to_string(index=False))
''')

c.md(r'''
## 6. E024 – Chọn trên dev1000, đánh giá UCF101 split 1 test
**dev-a**: `unif` và `gtim_tch` × $L\in\{2,4,7\}$ × $\rho\in\{0,75;0,5;0,25\}$ → quy tắc đặt trước chọn $L^\*$ (`gtim_plan.py pick-layer`, ghi `configs/E024_layer_pick.json`). **dev-b**: đủ bộ điểm ở $L^\*$ (rand, gtim_tf, gtim_sup, oracle_tch, oracle_gt; thêm unif/gtim_tch ở 0,9). Bảng dev chỉ để mô tả G5 và chẩn đoán – **không** chọn thêm gì khác.
''')
c.code(r'''
CK = RES / 'E023' / 'ckpt'
import pandas as pd
if 'E024_dev' in STAGES:
    D = RES / 'E024' / 'dev'
    sh(f'python {SCR}/gtim_plan.py dev-a --ckpt-dir {CK} --out {CFG}/E024_dev_a.json')
    reduce_run('E024', CFG / 'E024_dev_a.json', DEV, D)
    sh(f'python {SCR}/gtim_plan.py pick-layer --dev-summary {D}/summary.csv --out {CFG}/E024_layer_pick.json')
    L = E024_LAYER or json.load(open(CFG / 'E024_layer_pick.json'))['picked_layer']
    sh(f'python {SCR}/gtim_plan.py dev-b --layer {L} --ckpt-dir {CK} --out {CFG}/E024_dev_b.json')
    reduce_run('E024', CFG / 'E024_dev_b.json', DEV, D)
    sh(f'python {SCR}/gtim_analyze.py --run {D} --out {RES}/E024/dev_analysis')
    t = pd.read_csv(RES / 'E024' / 'dev_analysis' / 'gtim_table.csv')
    print(t[['layer', 'rho', 'score', 'seed', 'top1', 'diff_vs_unif_pt', 'unif_ci95_lo', 'unif_ci95_hi', 'diff_vs_none_pt']].to_string(index=False))
''')
c.code(r'''
if 'E024_test' in STAGES:
    L = E024_LAYER or json.load(open(CFG / 'E024_layer_pick.json'))['picked_layer']
    print('L* =', L)
    sh(f'python {SCR}/gtim_plan.py test --layer {L} --ckpt-dir {CK} --out {CFG}/E024_test.json' + (' --with-sup' if TEST_WITH_SUP else ''))
    test_cfg = CFG / 'E024_test.json'
    if TEST_RATIOS:
        keep = [x for x in json.load(open(test_cfg)) if x['mode'] == 'none' or x['rho'] in TEST_RATIOS]
        test_cfg = CFG / 'E024_test_subset.json'; json.dump(keep, open(test_cfg, 'w'), indent=1)
    reduce_run('E024', test_cfg, UCF_VAL1, RES / 'E024' / 'test')
    none_top1 = json.load(open(RES / 'E024' / 'test' / 'none' / 'metrics.json'))['top1']
    ref = json.load(open(E005_REF / 'test_uniform_T16' / 'metrics.json'))['top1']
    print(f"'none' on test = {none_top1} | E005 test_uniform_T16 = {ref} (must be equal)")
''')

c.md(r'''
## 7. E025 – GFLOPs, throughput, latency, bộ nhớ, overhead
`tcclip_reduce_cost.py` (như E003/E009): fvcore (1 MAC = 1 FLOP) phần ảnh + cả model; throughput phần ảnh ở batch 8 và batch 1 (latency = 1000 / throughput ms/view), T4, fp16 autocast, input ngẫu nhiên trên GPU (**không** tính giải mã), `COST_WARMUP` warm-up + `COST_ITERS` vòng × `COST_REPEATS`, thuật toán GPU mặc định (không tất định). Bộ nhớ = `max_memory_allocated` trong vòng đo. Overhead = cấu hình $\rho=1$ trừ `none`.
''')
c.code(r'''
if 'E025' in STAGES:
    L = E024_LAYER or json.load(open(CFG / 'E024_layer_pick.json'))['picked_layer']
    (RES / 'E025').mkdir(exist_ok=True)
    sh(f'python {SCR}/gtim_plan.py cost --layer {L} --ckpt-dir {CK} --out {CFG}/E025_cost.json')
    base = f'cd {TCCLIP_DIR} && python {SCR}/tcclip_reduce_cost.py --configs {CFG}/E025_cost.json --out {RES}/E025/cost.json '
    sh(base + '--parts vision full 2>&1 | grep -v Warning | tail -2')
    sh(base + f'--parts vision --throughput --batch 8 1 --warmup {COST_WARMUP} --iters {COST_ITERS} --repeats {COST_REPEATS} '
       '2>&1 | grep -v Warning | tail -2')
    sys.path.insert(0, str(SCR)); import gtim_analyze as ga
    ct = ga.cost_table(json.load(open(RES / 'E025' / 'cost.json')))
    print(pd.DataFrame(list(ct.values())).to_string(index=False))
''')

c.md(r'''
## 8. E026 – HMDB51 split 1 (chuyển miền, GTIM train trên UCF101)
`none` + $\rho\in\{0,5;0,25\}$ × {unif, rand s0, gtim_tf, gtim_tch} ở $L^\*$. Báo cả nhãn của repo và nhãn đã sửa (kick/kick_ball, sword/sword_exercise; `project/dataset.md` §2).
''')
c.code(r'''
if 'E026' in STAGES:
    L = E024_LAYER or json.load(open(CFG / 'E024_layer_pick.json'))['picked_layer']
    sh(f'python {SCR}/gtim_plan.py hmdb --layer {L} --ckpt-dir {CK} --out {CFG}/E026_hmdb.json')
    reduce_run('E026', CFG / 'E026_hmdb.json', HMDB_VAL[1], RES / 'E026' / 'reduce', root=HMDB_FLAT,
               extra='--label-file labels/hmdb_51_labels.csv --hmdb-fix')
''')

c.md(r'''
## 9. Phân tích
- `analyze_reduce.py`: mỗi cấu hình so với **uniform-input cùng GFLOPs phần ảnh** (GFLOPs fvcore từ E025 nếu có; nếu không thì ước lượng 300,32 × ngân sách, ghi ở cột `gflops_source`).
- `gtim_analyze.py`: bảng theo $\rho$ – Top-1, chênh với `unif` / `rand` / `none` (CI95, McNemar), chi phí, overhead → `gtim_table.csv`, `gtim_cost.csv`, hình `gtim_top1_vs_rho.png`.
''')
c.code(r'''
cost = f'--cost {RES}/E025/cost.json' if (RES / 'E025' / 'cost.json').exists() else ''
T_DIR = RES / 'E024' / 'test'
if (T_DIR / 'summary.json').exists() and E005_REF is not None:
    sh(f'python {SCR}/analyze_reduce.py --reduce {T_DIR} --uniform {E005_REF} {cost} --out {RES}/E024/analysis_ucf101')
    sh(f'python {SCR}/gtim_analyze.py --run {T_DIR} --out {RES}/E024/test_analysis {cost} '
       f'--uniform-analysis {RES}/E024/analysis_ucf101/analysis.csv')
    t = pd.read_csv(RES / 'E024' / 'test_analysis' / 'gtim_table.csv')
    cols = [k for k in ['rho', 'score', 'seed', 'top1', 'rand_mean', 'diff_vs_unif_pt', 'unif_ci95_lo', 'unif_ci95_hi', 'diff_vs_rand_pt',
                        'rand_ci95_lo', 'diff_vs_none_pt', 'uniform_input_diff_vs_uniform_pt', 'uniform_input_ci95_lo',
                        'uniform_input_ci95_hi', 'gflops_vision', 'latency_ms_b1', 'peak_mem_gb_b8'] if k in t.columns]
    print(t[cols].to_string(index=False))
H_DIR = RES / 'E026' / 'reduce'
if (H_DIR / 'summary.json').exists() and E010_REF is not None:
    for fx, tag in (('', ''), ('--labels-fixed', '_labels_fixed')):
        sh(f'python {SCR}/analyze_reduce.py --reduce {H_DIR} --uniform {E010_REF} {cost} --out {RES}/E026/analysis_hmdb51{tag} {fx}')
        sh(f'python {SCR}/gtim_analyze.py --run {H_DIR} --out {RES}/E026/gtim_analysis{tag} {cost} {fx} '
           f'--uniform-analysis {RES}/E026/analysis_hmdb51{tag}/analysis.csv')
        print(tag or 'repo labels'); print(pd.read_csv(RES / 'E026' / f'gtim_analysis{tag}' / 'gtim_table.csv')
              [['rho', 'score', 'top1', 'diff_vs_unif_pt', 'unif_ci95_lo', 'unif_ci95_hi', 'diff_vs_none_pt']].to_string(index=False))
''')

c.md('## 10. Đóng gói kết quả')
c.code(r'''
sh(f'cd {WORK} && rm -f results_E023_E026.zip && zip -qr results_E023_E026.zip results -x "results/E023/*.npz" && ls -la results_E023_E026.zip')
sh(f'find {RES} -name summary.json -o -name gtim_table.csv -o -name analysis.csv -o -name cost.json | sort')
''')

out = os.path.join(REPO, 'experiments', 'notebooks', 'E023_E026_gtim_topk_tcclip_kaggle.ipynb')
nc.write_notebook(c.cells, out)
print(out, len(c.cells), 'cells')
