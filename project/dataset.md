# Dataset

## 1. UCF101 (chính) [nguồn: [arXiv 1212.0402](https://arxiv.org/abs/1212.0402), [trang chính thức](https://www.crcv.ucf.edu/data/UCF101.php), file split chính thức]

| Mục | Giá trị |
|---|---|
| Quy mô | 13.320 clip, 101 lớp, 25 nhóm (group)/lớp, 4–7 clip/nhóm, ≈ 27 giờ, TB 7,21 s/clip |
| Định dạng | 320×240, 25 fps |
| File tải | `UCF101.rar` – 6.932.971.618 byte (≈ 6,9 GB); split: `UCF101TrainTestSplits-RecognitionTask.zip` |
| Split chính thức | split 1: test nhóm g01–g07 → **3.783 test / 9.537 train**; split 2: g08–g14 → 3.734 / 9.586; split 3: g15–g21 → 3.696 / 9.624 |
| Quy ước báo cáo | Zero-shot / supervised: TB 3 split. Few-shot / base-to-novel (giao thức ViFi-CLIP/TC-CLIP): chỉ split 1 |
| Lưu ý | Trang chính thức lỗi SSL → `wget --no-check-certificate` (xem `../docs/huong-1-chon-frame.md` §5) |

**Định dạng TC-CLIP cần** ([repo docs/DATASETS.md](https://github.com/naver-ai/tc-clip)): giữ nguyên cấu trúc giải nén; annotation mỗi dòng `<video> <class_id>`; split ở `datasets_splits/ucf_splits/` (`val1/2/3.txt`, `train1_few_shot_{K}.txt`), nhãn `labels/ucf_101_labels.csv`. Repo **không có** file train split đầy đủ cho supervised → nếu cần, tự tạo từ `trainlist0X.txt` chính thức.

**Dev set cho chọn siêu tham số** (vì giao thức zero-shot không dùng train split): 1.000 video lấy phân tầng theo lớp từ train split 1, seed 0 → lưu `experiments/configs/ucf101_dev1000.txt`. Không bao giờ chọn cấu hình trên test.

## 2. HMDB51 (tổng quát hoá – RQ7)
Kuehne et al., ICCV 2011, DOI 10.1109/ICCV.2011.6126543. 51 lớp, 3 split chính thức. Số clip: 6.766 (theo UCF101/Kinetics paper) hoặc 6.849 (theo Open-VCLIP/FROSTER) – **[chưa xác minh]** trang chính thức (đã chuyển sang serre.lab.brown.edu). Dùng cùng checkpoint zero-shot K400 của TC-CLIP (paper báo 54,2 zero-shot).

**Nguồn tải:** URL trong `docs/DATASETS.md` của TC-CLIP (`serre-lab.clps.brown.edu/.../hmdb51_org.rar`) đã chết, chuyển hướng về trang chủ (kiểm tra 04/11/2026). Dùng bản do Serre Lab phát hành trên Hugging Face: [`Serrelab/hmdb51`](https://huggingface.co/datasets/Serrelab/hmdb51) @ `1f1e6df`, `hmdb51_org.rar`, 2.124.008.126 byte, sha256 `9e714a0d…912a328e` (CC-BY-4.0). File này là rar lồng rar (51 file `<lớp>.rar`). Số `.avi` thật ghi ở `results/E011/integrity_hmdb51.json` sau khi chạy notebook `experiments/notebooks/E011_E012_hmdb51_vificlip_kaggle.ipynb`.

**Đã kiểm tra local (04/11/2026)** `datasets_splits/hmdb_splits/val{1,2,3}.txt` của TC-CLIP @ `8728fe4` với `test_train_splits.rar` chính thức (sha256 `229c94f8…`, id = 2 là test):
- Cả 3 split: 1.530 video, tập video trùng khớp; 51 lớp × 30 video (split 1).
- **Nhãn của repo bị lệch ở 2 cặp lớp:** `val*.txt` đặt `kick`=20, `kick_ball`=21, `sword`=44, `sword_exercise`=45, nhưng `labels/hmdb_51_labels.csv` ghi `20=kick ball`, `21=kick`, `44=sword exercise`, `45=sword`. Do đó 120/1.530 video mỗi split (7,84%) bị so với tên lớp sai. File CSV của ViFi-CLIP cũng giống hệt (kiểm tra 04/11/2026), nên các số HMDB51 đã công bố nhiều khả năng cũng chịu lỗi này **[Diễn giải]**.
- Quy ước của nhóm: báo cáo `top1` theo nhãn gốc của repo (để so với số đã công bố) **kèm** `top1_labels_fixed` (nhãn đã sửa, tính lại từ `preds.pkl`).

## 3. Kinetics-400 (chỉ là dữ liệu tiền huấn luyện của checkpoint)
Kay et al. 2017, arXiv 1705.06950: 400 lớp, 306.245 video. **Không tải** – chỉ dùng checkpoint đã train.

## 4. Kiểm tra toàn vẹn (điền ở E001)
| Kiểm tra | Kỳ vọng | Thực tế | Ngày |
|---|---|---|---|
| Số file `.avi` | 13.320 | | |
| Số lớp | 101 | | |
| Dòng `val1.txt` của TC-CLIP | 3.783 | 3.783 (file repo @ `8728fe4`) | 03/11/2026 |
| Mọi video trong `val1.txt` tồn tại và decode được bằng decord | 100% | | |
| Nguồn tải (chính thức / mirror – ghi URL) | chính thức `https://www.crcv.ucf.edu/data/UCF101/UCF101.rar` (HEAD 03/11/2026: 6.932.971.618 byte) hoặc Kaggle mirror có đủ 13.320 file | | |

Các ô trống do notebook `experiments/notebooks/E001_E002_tcclip_zeroshot_kaggle.ipynb` điền, kết quả ở `results/E001/integrity.json`.

Đã kiểm tra local (03/11/2026) bằng `experiments/scripts/make_ucf101_dev1000.py` trên `UCF101TrainTestSplits-RecognitionTask.zip` chính thức (sha256 `5c0d1a53…24bd27`):
- `trainlist01.txt` có 9.537 dòng, `testlist01.txt` có 3.783 dòng.
- Tập video trong `val1.txt` của TC-CLIP trùng đúng với `testlist01.txt`.
- Nhãn của TC-CLIP = id trong `classInd.txt` − 1. Đã đối chiếu trên cả 3.783 video, không có video nào lệch.
- Kết quả ghi ra `experiments/configs/ucf101_dev1000.txt`: 1.000 dòng, 101 lớp (91 lớp có 10 video, 10 lớp có 9 video), seed 0, không trùng testlist01, sha256 `fbf0c80a…0a5a95`.
