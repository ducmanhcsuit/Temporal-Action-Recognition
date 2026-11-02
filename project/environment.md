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
| Nền tảng / GPU / driver / CUDA | |
| Python / PyTorch / mmcv / decord | |
| Lệnh cài đặt (đã chạy thành công) | |
| Commit TC-CLIP đã dùng | |
| Các sửa đổi so với repo gốc | |

Lưu `pip freeze > experiments/results/E001_pip_freeze.txt`.
