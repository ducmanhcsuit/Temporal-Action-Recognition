"""Generate experiments/notebooks/E027_E029_order_state_probe_kaggle.ipynb from the repo scripts (%%writefile copies).

    python experiments/scripts/build_notebook_e027_e029.py .     # run from the repo root after editing any script
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nb_common as nc  # noqa: E402

REPO = sys.argv[1]
S = os.path.join(REPO, 'experiments', 'scripts')
c = nc.Cells()

c.md(r'''
# E027–E029 – Thí nghiệm thăm dò: thứ tự thời gian, trạng thái đầu/cuối và chiều chuyển đổi trạng thái (Kaggle)

Triển khai phần "thí nghiệm thăm dò về temporal order, object interaction và state transition" của báo cáo `reports/Report_Context-Aware-Temporal-Embedding-of-Objects.docx` (mục 6, người thực hiện: Trâm), dùng lại các baseline đã tái lập (TC-CLIP E002/E013, ViFi-CLIP E002v/E014, X-CLIP HF E016). Mục đích: **đo khoảng trống** trước khi đề xuất phương pháp Interaction-Aware Object State Transition – chưa phải đánh giá phương pháp mới.

| Exp | Câu hỏi | Dữ liệu | Model |
|---|---|---|---|
| **E027** | Mô hình zero-shot có dùng **thứ tự frame** không? Bao nhiêu độ chính xác đến từ **một frame tĩnh**? Nửa đầu và nửa cuối video (trạng thái đầu / cuối) cho dự đoán khác nhau ở lớp nào? | UCF101 split 1 test (3.783), HMDB51 split 1 test (1.530) | TC-CLIP, ViFi-CLIP, X-CLIP |
| **E028** | Với cặp hành động **ngược chiều nhau** (cùng người, cùng đồ vật, chỉ khác chiều chuyển đổi), đảo ngược video có làm mô hình đổi sang lớp đối ứng không? | HMDB51: `sit`↔`stand` (chính), `catch`↔`throw` (phụ, chỉ gần ngược chiều) – mọi video của 4 lớp này trong test split 1–3 | như trên |
| **E029** *(tuỳ chọn)* | Như E028 trên các cặp mẫu câu ngược chiều của **Something-Something V2** (Opening/Closing, Folding/Unfolding, Putting into/Taking out of, …) | SSv2 validation – **chỉ chạy khi gắn SSv2 làm Kaggle Input** | TC-CLIP, X-CLIP |
| **E030** *(đối chứng dương, chạy cùng ô E029)* | Phép thăm dò có phát hiện được hiệu ứng chiều ở một mô hình **chắc chắn dùng thứ tự** không? | đúng các video của E029 | VideoMAE-B fine-tune SSv2 (`videomae_hf`, HF `MCG-NJU/videomae-base-finetuned-ssv2`) |

## Biến thể đầu vào (`order_probe.py`, cùng frame đã giải mã, chỉ đổi chỉ số frame)
`orig` (đầu vào chính thức 1 view) · `rev` (đảo thời gian) · `shuf_s0` (hoán vị ngẫu nhiên, seed theo tên video) · `static` (frame giữa lặp lại T lần: chỉ còn hình dạng, không còn chuyển động) · `half1` / `half2` (chỉ nửa đầu / nửa cuối, mỗi frame lặp 2 lần để giữ T).

## Cơ sở từ code (đã đọc, [Code]) và điều được kỳ vọng [Diễn giải]
- **ViFi-CLIP**: mã hoá từng frame rồi lấy trung bình (`trainers/vificlip.py` @ c3a33eb) → `rev`/`shuf` **bằng hệt** `orig` theo cấu trúc. Biến thể ViFi-CLIP được tính trên CPU từ cache đặc trưng frame (`e017_vificlip_cache.py`, lưới 32 frame chính thức).
- **TC-CLIP**: positional embedding chỉ theo không gian (`positional_embedding_type: space`, `configs/trainer/tc_clip.yaml`); context token gộp bằng bipartite matching, trung bình CLS theo thời gian → gần như bất biến với thứ tự; khác biệt (nếu có) chỉ đến từ cách chia token trong ToMe.
- **X-CLIP**: Multi-frame Integration Transformer có **temporal position embedding** (`XCLIPMultiframeIntegrationTransformer.position_embedding`, HF transformers) → về nguyên tắc nhạy với thứ tự; dùng làm mô hình đối chứng "có thể dùng thứ tự".

## Chỉ số (`probe_analyze.py`)
- E027 `order_table.csv`: Top-1 mỗi biến thể; chênh với `orig` (bootstrap ghép cặp CI95, McNemar); % video đổi dự đoán; KL trung bình giữa phân phối lớp. `class_<model>_<dataset>.csv`: Top-1 theo lớp ở `orig/static/half1/half2`, `static_gap_pt`, `half_disagree_pct` (tỉ lệ video có dự đoán nửa đầu ≠ nửa cuối – ứng viên lớp có thay đổi trạng thái).
- E028/E029 `pairs_table.csv`: với video lớp $a$ trong cặp $(a,b)$, margin 2 lớp $m=z_a-z_b$. `fwd_acc2` = P($m_{orig}>0$); `rev_to_partner` = P($m_{rev}<0$) (video đảo được đọc thành lớp đối ứng); `flip_rate`; **điểm chiều** $D=\overline{m_{orig}-m_{rev}}$ (đơn vị logit, CI95 bootstrap, p đảo dấu). Mô hình bỏ qua thứ tự có $D=0$.

## Tiêu chí đọc kết quả – **đề xuất, nhóm chốt trước khi chạy** [Giả thuyết]
| ID | Giả thuyết trong báo cáo | Đọc là "ủng hộ" khi |
|---|---|---|
| S1 | H1: mô hình CLIP-based VAR hiện tại chưa khai thác đầy đủ chuyển đổi trạng thái | Ở E028 (và E029 nếu có), với TC-CLIP và ViFi-CLIP: CI95 của $D$ chứa 0 **hoặc** `rev_to_partner` ≤ 50 %; đồng thời ở E027 $\lvert$Top-1(`rev`) − Top-1(`orig`)$\rvert$ ≤ 0,5 điểm |
| S1-ref | Mô hình có cơ chế thứ tự (X-CLIP) dùng được chiều thời gian | $D>0$ với CI95 > 0 trên `sit|stand` |
| S1-ref′ (E030) | Phép thăm dò SSv2 nhạy với chiều thời gian (đối chứng dương VideoMAE) | Gate: `top1_174` của VideoMAE trên `orig` ≥ 50 % (thấp hơn → nghi tiền xử lý, chưa đọc $D$). Sau đó $D>0$ với CI95 > 0 ở `Opening|Closing` **và** ở ≥ 8/12 cặp. VideoMAE cũng $D\approx0$ → nghi lỗi đường ống, không kết luận về CLIP |
| S2, S3 | H2, H3: tương tác người–vật / chuyển đổi trạng thái giúp phân biệt hành động cùng đồ vật | **Không kiểm chứng được bằng thăm dò** – E027–E029 chỉ đo khoảng trống: `fwd_acc2` gần 50 % và $D\approx0$ là động lực; `static_gap_pt` nhỏ = độ chính xác chủ yếu đến từ hình dạng tĩnh |
| S4 | H4: tổng quát hoá | Ngoài phạm vi notebook này |

Lưu ý giới hạn [Diễn giải]: cặp HMDB51 ít video (≈ 60–90 mỗi lớp sau khi gộp 3 split) và `catch`/`throw` không phải ngược chiều thật sự; UCF101/HMDB51 có thiên lệch tĩnh mạnh (rủi ro đã ghi trong `research/07` §9). SSv2 là nơi phù hợp hơn cho câu hỏi chiều thời gian. **Notebook không tự kết luận giả thuyết.**

## Cài đặt Kaggle trước khi Run All
1. *Accelerator*: **GPU T4 ×2** (dùng 1). *Internet*: **On**.
2. *Add Input*: UCF101 `.avi` (như E001). Nên gắn: `zero_shot_k400_tc_clip.pth`, `ViT-B-16.pt`, `vifi_clip_10_epochs_k400_full_finetuned.pth` (thiếu → notebook thử OneDrive; vẫn thiếu thì bỏ phần ViFi-CLIP và ghi lại).
3. *(E029)* Gắn một bản SSv2 có file `*validation*.json` (danh sách video với trường `template`) và các file `<id>.webm`. Không gắn → E029 tự bỏ qua (ghi `E029/skipped.json`). Chỉ chạy E029 + E030: `STAGES = ['E029']`, `MODELS = ['tc_clip', 'xclip_hf', 'videomae_hf']` (không cần UCF101 / HMDB51 / ckpt ViFi-CLIP).
4. Chạy nhiều session: *Save Version* → gắn output làm Input → `PREV_RESULTS`; biến thể đã có `metrics.json` tự bỏ qua.

## Ước lượng giờ GPU (T4) – toàn bộ **[Giả thuyết]**
Cơ sở: TC-CLIP 16 frame chế độ tất định ≈ 0,16 s/video/biến thể (E005); X-CLIP HF 32 frame ≈ 0,08 s/video/biến thể (suy từ E016, 0,53 h cho 15.939 video kể cả giải mã); ViFi-CLIP cache 32 frame ≈ 0,15 s/video (CLIP ≈ 294 frame/s, E003, + giải mã).

| Phần | Ước lượng |
|---|---|
| Cài đặt + 3 checkpoint + dữ liệu | 0,5 h |
| E027 TC-CLIP (6 biến thể × 5.313 video) | ≈ 1,4 h |
| E027 X-CLIP HF (6 biến thể × 5.313) | ≈ 0,7 h |
| E027 ViFi-CLIP cache (5.313 video) | ≈ 0,25 h |
| E028 (≈ 300 video × 2 biến thể × 2 model + cache ViFi) | ≈ 0,1 h |
| E029 (tuỳ chọn; ≈ 24 lớp × 60 video × 2 biến thể × 2 model) | ≈ 0,3 h + thời gian quét/giải mã SSv2 |
| E030 VideoMAE-B (≤ 1.440 video × 2 biến thể, 16 frame) | ≈ 0,05–0,1 h |
| **Tổng** | **≈ 3,0–3,3 h** (giảm ≈ 1 h nếu đặt `UCF_PER_CLASS = 10`) |

## Sau khi chạy xong
Tải `results_E027_E029.zip`, giải nén vào `experiments/results/`. Điền các dòng E027–E029 (đang `planned`) trong `experiment_log.csv` từ `E027/analysis/order_table.csv`, `E028/analysis/pairs_table.csv`, `E029/analysis/pairs_table.csv`; ghi giờ GPU thật vào `project/compute_budget.md` §3.
''')

c.md('## 0. Cấu hình')
c.code(r'''
import os, sys, json, time, glob, re, shlex, shutil, hashlib, subprocess, pathlib, tarfile, urllib.request, random

STAGES = ['E027', 'E028', 'E029']
MODELS = ['tc_clip', 'xclip_hf', 'vifi_clip']   # + 'videomae_hf' = E030 (chỉ chạy trong ô E029, SSv2)
VARIANTS = ['orig', 'rev', 'shuf_s0', 'static', 'half1', 'half2']
UCF_PER_CLASS = None           # None = cả split 1 (3.783 video); 10 = 1.010 video (tiết kiệm ≈ 1 h, không so được với E005/E016)
HMDB_PAIRS = ['sit|stand', 'catch|throw']
# SSv2 pairs: tên đúng như labels/ssv2_labels.csv của tc-clip @ 8728fe4 (đã đối chiếu file); ghép cặp = [Diễn giải] của nhóm
SSV2_PAIRS = ['Opening something|Closing something',
              'Folding something|Unfolding something',
              'Covering something with something|Uncovering something',
              'Putting something into something|Taking something out of something',
              'Moving something up|Moving something down',
              'Pushing something from left to right|Pushing something from right to left',
              'Pulling something from left to right|Pulling something from right to left',
              'Moving something closer to something|Moving something away from something',
              'Moving something and something closer to each other|Moving something and something away from each other',
              'Approaching something with your camera|Moving away from something with your camera',
              'Turning the camera left while filming something|Turning the camera right while filming something',
              'Turning the camera upwards while filming something|Turning the camera downwards while filming something']
SSV2_PER_CLASS = 60
SSV2_JSON = None               # None = tự tìm '*validation*.json' trong /kaggle/input
BATCH_SIZE, WORKERS = 8, 2
PREV_RESULTS = None
NEED_VIFI, NEED_TRANSFORMERS = 'vifi_clip' in MODELS, 'xclip_hf' in MODELS
NEED_VIDEOMAE = 'videomae_hf' in MODELS
VIDEOMAE_REPO = 'MCG-NJU/videomae-base-finetuned-ssv2'
VIDEOMAE_REVISION = 'e3f23b7a9bcc6f6b0bbf44da097c0f94548c6ec5'   # = order_probe.py VIDEOMAE_REVISION
VIDEOMAE_BIN_SHA256 = 'b960dafd7b3051e8be4ce7ca1bcbc051012eee2a0767f22dd6b7ca77507b82fb'
NEED_UCF, NEED_HMDB = 'E027' in STAGES, bool({'E027', 'E028'} & set(STAGES))
''' + nc.CONSTANTS + r'''
print('STAGES', STAGES, 'MODELS', MODELS)
''')
c.code(nc.GPU_INFO)

c.md(r'''
## 1. Môi trường
Như E013–E016 (mmcv 1.7.2 lite, `yacs` cho ViFi-CLIP / X-CLIP, `transformers` cho X-CLIP HF).
''')
c.code(nc.ENV)
c.code(nc.VERSIONS)

c.md('### Script (bản sao của `experiments/scripts/*.py`, sinh tự động bởi `build_notebook_e027_e029.py`) + code 3 repo')
for name in ('patch_tcclip_kaggle.py', 'patch_vificlip_kaggle.py', 'patch_xclip_kaggle.py', 'tcclip_eval.py', 'order_probe.py',
             'probe_analyze.py', 'ee_common.py', 'e017_vificlip_cache.py'):
    c.writefile(f'/kaggle/tmp/scripts/{name}', os.path.join(S, name))
c.code(nc.REPOS)

c.md('### Checkpoint (TC-CLIP sha256; ViFi-CLIP kích thước + ghi sha256; HF X-CLIP sha256 safetensors)')
c.code(nc.CKPTS)
c.code(r'''
if NEED_VIDEOMAE:    # E030: VideoMAE-B SSv2 (HF ships only pytorch_model.bin -> needs torch >= 2.6 for transformers to load it)
    try:
        import transformers
    except ImportError:
        sh(f'{PIP} install -q transformers')
    from huggingface_hub import hf_hub_download
    for f in ('config.json', 'preprocessor_config.json'):
        hf_hub_download(VIDEOMAE_REPO, f, revision=VIDEOMAE_REVISION)
    b = hf_hub_download(VIDEOMAE_REPO, 'pytorch_model.bin', revision=VIDEOMAE_REVISION)
    assert sha256(b) == VIDEOMAE_BIN_SHA256, 'HF VideoMAE pytorch_model.bin sha256 mismatch'
    inputs['videomae_hf'] = {'repo': VIDEOMAE_REPO, 'revision': VIDEOMAE_REVISION, 'bin_sha256': VIDEOMAE_BIN_SHA256}
    json.dump(inputs, open(SETUP / 'inputs.json', 'w'), indent=1)
    print('VideoMAE ok', inputs['videomae_hf'])
''')

c.md('## 2. Dữ liệu')
c.code(nc.DATA)

c.md(r'''
## 3. Hàm chạy chung
`run_probe` gọi `order_probe.py` (TC-CLIP trong thư mục tc-clip; X-CLIP HF với pipeline của repo X-CLIP). `run_vifi` tạo cache đặc trưng 32 frame của ViFi-CLIP (`e017_vificlip_cache.py --grids 32`) rồi tính mọi biến thể trên CPU (`probe_analyze.py vifi-preds`).
''')
c.code(r'''
LABEL_CSV = {'ucf101': 'labels/ucf_101_labels.csv', 'hmdb51': 'labels/hmdb_51_labels.csv'}
EFFECTIVE = [m for m in MODELS if m != 'vifi_clip' or VIFI_OK]
if 'vifi_clip' in MODELS and not VIFI_OK:
    print('!!! ViFi-CLIP skipped (no checkpoint)')

def run_probe(model, ann, root, label_csv, out, variants, exp):
    """label_csv: path relative to the repo ('labels/...') or absolute."""
    out.mkdir(parents=True, exist_ok=True)
    if model == 'tc_clip':
        cmd = (f'cd {TCCLIP_DIR} && python {SCR}/order_probe.py tcclip --ckpt {CKPT} --ckpt-sha256 {CKPT_SHA256} '
               f'--label-file {label_csv} ')    # relative paths resolve inside the tc-clip dir
    elif model == 'videomae_hf':
        cmd = (f'python {SCR}/order_probe.py videomae_hf --label-file {label_csv} '
               f'--videomae-repo {VIDEOMAE_REPO} --videomae-revision {VIDEOMAE_REVISION} ')
    else:
        lf = label_csv if os.path.isabs(str(label_csv)) else XCLIP_DIR / label_csv
        cmd = (f'python {SCR}/order_probe.py xclip_hf --xclip-dir {XCLIP_DIR} --label-file {lf} '
               f'--hf-repo {HF_XCLIP_REPO} --hf-revision {HF_XCLIP_REVISION} ')
    sh(f'export CUDA_VISIBLE_DEVICES=0; {cmd} --ann {ann} --root {root} --variants {" ".join(variants)} --out {out} '
       f'--batch-size {BATCH_SIZE} --workers {WORKERS} --exp-id {exp} 2>&1 | grep -v Warning | tee -a {out}/console.log '
       f'| grep -E "RESULT|Error|variants|preprocessing check" || true')
    assert all((out / v / 'metrics.json').exists() for v in variants), f'{model}: probe failed, see {out}/console.log'

def run_vifi(dataset, ann, root, cache_root, out):
    if (out / 'orig' / 'metrics.json').exists():    # done (the zip drops the cache .npy, so do not rebuild it)
        return
    if not (cache_root / dataset / 'done.npy').exists() or not __import__('numpy').load(cache_root / dataset / 'done.npy').all():
        sh(f'export CUDA_VISIBLE_DEVICES=0; python {SCR}/e017_vificlip_cache.py --vifi-dir {VIFI_DIR} --ckpt {VIFI_CKPT} '
           f'--ckpt-sha256 {VIFI_SHA} --dataset {dataset} --list {ann} --data-root {root} --out {cache_root} --grids 32 '
           f'--batch 4 --workers 4 2>&1 | grep -v Warning | tail -3')
    meta = json.load(open(cache_root / dataset / 'meta.json'))
    assert meta['resume_keys_ok'] and meta['n_done'] == meta['n_videos'], {k: meta[k] for k in ('n_done', 'n_videos', 'failed')}
    sh(f'python {SCR}/probe_analyze.py vifi-preds --cache {cache_root}/{dataset} --list {ann} --out {out}')

def top1(d, v='orig'):
    return json.load(open(d / v / 'metrics.json'))['top1']
''')

c.md(r'''
## 4. E027 – Độ nhạy thứ tự, frame tĩnh, nửa đầu / nửa cuối (UCF101 + HMDB51 split 1)
Kiểm tra tính đúng của pipeline (in ra, không assert vì batch / chế độ khác nhau): `orig` phải trùng hoặc rất sát số đã ghi trong `experiment_log.csv` – TC-CLIP 16f 1 view: UCF101 **80,70** (E005, tất định → kỳ vọng trùng đúng), HMDB51 **51,76** (E010); X-CLIP HF: **74,04** / **47,78** (E016 split 1); ViFi-CLIP 32f: **77,53** (E002v, bỏ 1 video do drop_last) / **51,37** (E014).
''')
c.code(r'''
REF_LOG = {('tc_clip', 'ucf101'): 80.70, ('tc_clip', 'hmdb51'): 51.76, ('xclip_hf', 'ucf101'): 74.04,
           ('xclip_hf', 'hmdb51'): 47.78, ('vifi_clip', 'ucf101'): 77.53, ('vifi_clip', 'hmdb51'): 51.37}
if 'E027' in STAGES:
    E = RES / 'E027'
    lists = {}
    ucf_lines = [l for l in open(UCF_VAL1) if l.strip()]
    if UCF_PER_CLASS:
        by = {}
        for l in ucf_lines:
            by.setdefault(l.split()[1], []).append(l)
        rng = random.Random(0)
        ucf_lines = []
        for k in sorted(by, key=int):
            ls = sorted(by[k]); rng.shuffle(ls); ucf_lines += sorted(ls[:UCF_PER_CLASS])
    lists['ucf101'] = CFG / 'E027_ucf101_list.txt'; lists['ucf101'].write_text(''.join(ucf_lines))
    lists['hmdb51'] = HMDB_VAL[1]
    roots = {'ucf101': UCF_FLAT, 'hmdb51': HMDB_FLAT}
    runs = []
    for ds in ('hmdb51', 'ucf101'):           # HMDB51 first: smaller, earlier feedback
        for m in [x for x in EFFECTIVE if x != 'videomae_hf']:    # VideoMAE: SSv2 classifier, E030 only
            out = E / f'{m}_{ds}'
            if m == 'vifi_clip':
                run_vifi(ds, lists[ds], roots[ds], E / 'vifi_cache', out)
            else:
                run_probe(m, lists[ds], roots[ds], LABEL_CSV[ds], out, VARIANTS, 'E027')
            runs.append(f'{m}:{ds}:{out}')
            ref = REF_LOG.get((m, ds))
            print(f'[check] {m} {ds}: orig top1 {top1(out)} | experiment_log {ref}' + (' (subset, not comparable)' if UCF_PER_CLASS and ds == 'ucf101' else ''))
    sh(f'python {SCR}/probe_analyze.py order --run {" ".join(runs)} --out {E}/analysis')
    import pandas as pd
    t = pd.read_csv(E / 'analysis' / 'order_table.csv')
    print(t[t.labels == 'repo'][['model', 'dataset', 'variant', 'top1', 'diff_vs_orig_pt', 'ci95_lo', 'ci95_hi',
                                 'pred_changed_pct', 'mean_kl']].to_string(index=False))
    for r in runs:
        m, ds, _ = r.split(':', 2)
        cl = pd.read_csv(E / 'analysis' / f'class_{m}_{ds}.csv')
        print(f'\n{m} {ds}: 8 lớp có half_disagree cao nhất'); print(cl.head(8).to_string(index=False))
''')

c.md(r'''
## 5. E028 – Cặp hành động ngược chiều trên HMDB51
Video = mọi video của các lớp trong `HMDB_PAIRS` thuộc file test split 1, 2 hoặc 3 (bỏ trùng). Model zero-shot không train trên HMDB51 nên dùng được video của cả 3 split cho thăm dò [Diễn giải]. Nhãn và tên lớp theo CSV 51 lớp của repo (4 lớp này không dính lỗi lệch nhãn kick/sword).
''')
c.code(r'''
if 'E028' in STAGES:
    import pandas as pd
    E = RES / 'E028'; E.mkdir(parents=True, exist_ok=True)
    names = pd.read_csv(TCCLIP_DIR / LABEL_CSV['hmdb51'])
    want = {n.strip() for p in HMDB_PAIRS for n in p.split('|')}
    ids = {int(i) for i, n in names.values.tolist() if n.strip() in want}
    assert len(ids) == len(want), (want, names)
    seen = {}
    for s in (1, 2, 3):
        for l in open(HMDB_VAL[s]):
            if l.strip():
                v, y = l.split()
                if int(y) in ids:
                    assert seen.get(v, y) == y
                    seen[v] = y
    pair_list = CFG / 'E028_hmdb51_pairs.txt'
    pair_list.write_text(''.join(f'{v} {seen[v]}\n' for v in sorted(seen)))
    print(len(seen), 'videos', pd.Series([names.set_index('id').loc[int(y), 'name'] for y in seen.values()]).value_counts().to_dict())
    runs = []
    for m in [x for x in EFFECTIVE if x != 'videomae_hf']:
        out = E / f'{m}_hmdb51_pairs'
        if m == 'vifi_clip':
            run_vifi('hmdb51', pair_list, HMDB_FLAT, E / 'vifi_cache', out)
        else:
            run_probe(m, pair_list, HMDB_FLAT, LABEL_CSV['hmdb51'], out, ['orig', 'rev'], 'E028')
        runs.append(f'{m}:hmdb51:{out}')
    sh(f'python {SCR}/probe_analyze.py pairs --run {" ".join(runs)} --pairs ' + ' '.join(shlex.quote(p) for p in HMDB_PAIRS)
       + f' --out {E}/analysis')
    print(pd.read_csv(E / 'analysis' / 'pairs_table.csv').to_string(index=False))
''')

c.md(r'''
## 6. E029 – Cặp mẫu câu ngược chiều trên SSv2 (tuỳ chọn)
Chỉ chạy khi tìm thấy file `*validation*.json` của SSv2 (mỗi phần tử có `id`, `template`) và các file `<id>.webm` trong `/kaggle/input`. Lớp = các mẫu câu trong `SSV2_PAIRS` (bỏ ngoặc vuông của `template`); mỗi lớp lấy tối đa `SSV2_PER_CLASS` video (`random.Random(0)` trên id đã sắp xếp), bỏ video không giải mã được. Text chỉ gồm các lớp của cặp (logit mỗi lớp không phụ thuộc tập lớp, nên phép so 2 lớp không đổi) [Diễn giải]. ViFi-CLIP không chạy: bất biến thứ tự theo cấu trúc nên $D=0$.

**E030** (khi `'videomae_hf' in MODELS`): VideoMAE-B fine-tune SSv2 chạy trên **đúng** danh sách video này (`E029_ssv2_pairs.txt`), 16 frame tâm segment, 1 view; giữ 24 cột logit của các lớp cặp (cùng `ssv2_pairs_labels.csv`) để `pairs` đọc như mô hình CLIP, logit 174 lớp lưu trong `preds.pkl` (`logits_full`). In ra gate `top1_174` và kết quả so tiền xử lý tự viết với processor của transformers.
''')
c.code(r'''
if 'E029' in STAGES:
    import pandas as pd, decord
    E = RES / 'E029'; E.mkdir(parents=True, exist_ok=True)
    js = pathlib.Path(SSV2_JSON) if SSV2_JSON else None
    if js is None:
        for p in sorted(INPUT.rglob('*validation*.json')) if INPUT.exists() else []:
            try:
                d0 = json.load(open(p))
                if isinstance(d0, list) and d0 and 'template' in d0[0] and 'id' in d0[0]:
                    js = p; break
            except Exception:
                pass
    if js is None:
        json.dump({'skipped': 'no SSv2 validation json with "template" found under /kaggle/input'}, open(E / 'skipped.json', 'w'))
        print('E029 skipped: SSv2 not attached')
    else:
        entries = json.load(open(js))
        cls_names = list(dict.fromkeys(n for p in SSV2_PAIRS for n in p.split('|')))
        key = {n.lower(): i for i, n in enumerate(cls_names)}
        by = {}
        for e in entries:
            t = e['template'].replace('[', '').replace(']', '').strip().lower()
            if t in key:
                by.setdefault(key[t], []).append(str(e['id']))
        missing = [cls_names[i] for i in range(len(cls_names)) if i not in by]
        print('classes found', len(by), '/', len(cls_names), '| missing:', missing)
        webm = {p.stem: p for p in js.parent.parent.rglob('*.webm')} or {p.stem: p for p in INPUT.rglob('*.webm')}
        flat = TMP / 'ssv2_flat'; flat.mkdir(exist_ok=True)
        rng, lines, bad = random.Random(0), [], []
        for i in sorted(by):
            ids_ = sorted(v for v in by[i] if v in webm); rng.shuffle(ids_)
            n = 0
            for v in ids_:
                if n >= SSV2_PER_CLASS:
                    break
                try:
                    vr = decord.VideoReader(str(webm[v]), num_threads=1); vr.get_batch([0, len(vr) - 1])
                except Exception as ex:
                    bad.append((v, repr(ex)[:100])); continue
                if not (flat / f'{v}.webm').is_symlink():
                    (flat / f'{v}.webm').symlink_to(webm[v])
                lines.append(f'{v}.webm {i}\n'); n += 1
        lab = E / 'ssv2_pairs_labels.csv'
        pd.DataFrame({'id': range(len(cls_names)), 'name': cls_names}).to_csv(lab, index=False)
        lst = CFG / 'E029_ssv2_pairs.txt'; lst.write_text(''.join(lines))
        json.dump({'json': str(js), 'n_videos': len(lines), 'per_class': SSV2_PER_CLASS, 'missing_classes': missing,
                   'decode_failed': bad, 'n_webm_indexed': len(webm)}, open(E / 'data.json', 'w'), indent=1)
        print(len(lines), 'videos,', len(bad), 'failed to decode')
        runs = []
        for m in [x for x in EFFECTIVE if x != 'vifi_clip']:
            out = E / f'{m}_ssv2_pairs'
            run_probe(m, lst, flat, lab, out, ['orig', 'rev'], 'E030' if m == 'videomae_hf' else 'E029')
            runs.append(f'{m}:ssv2:{out}')
            if m == 'videomae_hf':    # E030 input gate (proposed): Top-1 over 174 SSv2 classes on orig >= 50 %
                mt = json.load(open(out / 'orig' / 'metrics.json'))
                print(f"[E030 gate] top1_174 orig = {mt['top1_174']} % ->", 'PASS' if mt['top1_174'] >= 50 else
                      'FAIL: suspect preprocessing, do not read D', '| preprocessing check:', mt['preprocessing_check'])
        sh(f'python {SCR}/probe_analyze.py pairs --run {" ".join(runs)} --pairs ' + ' '.join(shlex.quote(p) for p in SSV2_PAIRS)
           + f' --out {E}/analysis')
        t = pd.read_csv(E / 'analysis' / 'pairs_table.csv')
        print(t[t.subset == 'both'][['model', 'pair', 'n', 'fwd_acc2', 'rev_to_partner', 'flip_rate', 'direction_score',
                                     'ds_ci95_lo', 'ds_ci95_hi']].to_string(index=False))
''')

c.md('## 7. Đóng gói kết quả (bỏ cache đặc trưng ViFi-CLIP cho nhẹ; giữ `meta.json`)')
c.code(r'''
sh(f'cd {WORK} && rm -f results_E027_E029.zip && zip -qr results_E027_E029.zip results -x "*/vifi_cache/*.npy" && ls -la results_E027_E029.zip')
sh(f'find {RES} -name "*_table.csv" -o -name summary.json | sort')
''')

out = os.path.join(REPO, 'experiments', 'notebooks', 'E027_E029_order_state_probe_kaggle.ipynb')
nc.write_notebook(c.cells, out)
print(out, len(c.cells), 'cells')
