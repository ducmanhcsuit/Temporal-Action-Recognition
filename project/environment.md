# Môi trường

## 1. Môi trường chính thức của TC-CLIP [repo `naver-ai/tc-clip`]
| Thành phần | Phiên bản |
|---|---|
| Python | 3.8.13 |
| PyTorch / torchvision | 1.13.0 / 0.14.0 (repo khuyến nghị Docker NGC 22.07) |
| mmcv-full | 1.7.0 |
| decord | 0.6.0 |
| timm | 0.4.12 |
| hydra-core | 1.3.2 |
| wandb | 0.16.2 (tắt khi chạy: `use_wandb=false`) |
| khác | einops, ftfy, Apex (AMP O1, có patch `scripts/apex_custom_cached_cast.py`) |

## 2. Rủi ro khi dựng trên Kaggle/Colab [Diễn giải]
- Kaggle/Colab dùng Python/PyTorch mới hơn → `mmcv-full 1.7.0` có thể phải build từ source (chậm, dễ lỗi). Phương án: (1) thử `pip install mmcv-full==1.7.0` với wheel đúng CUDA; (2) nếu chỉ dùng mmcv cho pipeline dữ liệu, thay bằng decord + torchvision transforms; (3) thay Apex AMP bằng `torch.cuda.amp`.
- Code viết cho distributed 4 GPU → chạy `torchrun --nproc_per_node=1`, giảm `batch_size`, tăng gradient accumulation.

## 3. Môi trường thực tế đã dựng (điền ở E001)
| Mục | Giá trị |
|---|---|
| Nền tảng / GPU / driver / CUDA | Kaggle, GPU T4 ×2 (dùng 1); driver/CUDA: chờ chạy (`results/E001/E001_pip_freeze.txt` + output cell import) |
| Python / PyTorch / mmcv / decord | PyTorch, torchvision, timm, numpy, pandas: bản có sẵn của Kaggle (chờ chạy) · `mmcv==1.7.2` (lite, pure-python) · `decord==0.6.0` (wheel `py3-none-manylinux2010`) · `hydra-core==1.3.2` |
| Lệnh cài đặt (**chưa chạy trọn trên Kaggle**) | `pip install decord==0.6.0 hydra-core==1.3.2 ftfy einops termcolor` ; mmcv 1.7.2: tải sdist PyPI (sha256 `2116a160…5352be`), sửa `setup.py` `return locals()['__version__']` → `return '1.7.2'` (build gốc lỗi `KeyError: '__version__'` trên Python ≥ 3.13 do PEP 667; Kaggle chạy 03/11/2026 là Python 3.13 → `No module named 'mmcv'`), rồi `PIP_CONSTRAINT=PIP_BUILD_CONSTRAINT=<file "setuptools<70"> pip install ./mmcv-1.7.2` · đã kiểm tra local trên Python 3.13 + torch 2.15 CPU (import `mmcv.parallel.collate`, `mmcv.fileio`, `mmcv.utils.Registry` OK) · không cài Apex, không cài mmcv-full |
| Commit TC-CLIP đã dùng | `8728fe4ca2b27f00e7235ed8f81f59cb933c8ed9` (25/02/2025) · checkpoint HF `byminji/TC-CLIP` @ `b6dba44770bf01c4814a7e602a971fa623eb30ad`, `zero_shot_k400/zero_shot_k400_tc_clip.pth`, 531.363.279 byte, sha256 `5890a58a…0c5e5a` |
| Các sửa đổi so với repo gốc | `experiments/scripts/patch_tcclip_kaggle.py` (diff đầy đủ lưu ở `results/E001/tcclip_patch.diff` khi chạy): (1) bỏ `from apex import amp` (`main.py:16`, `engine.py:6`), eval chạy `opt_level=O0` + `torch.autocast` fp16 thay cho Apex O1; (2) `np.int` → `int` (`datasets/pipeline.py`, 4 chỗ); (3) `torch.load(..., weights_only=False)` cho checkpoint (`utils/tools.py:181`); (4) `engine.validate`: tuỳ chọn autocast (`+amp_fp16`) và lưu logit từng view vào `preds.pkl` (`+dump_preds`, `+gather_filename`). Thêm data config `configs/data/e002_ucf101_val1.yaml` (= `experiments/configs/E002_data_ucf101_val1.yaml`), chỉ chứa UCF101 split 1. Không đổi model, tiền xử lý, metric. |

Lưu `pip freeze > experiments/results/E001_pip_freeze.txt`.
