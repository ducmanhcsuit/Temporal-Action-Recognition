# Hướng dẫn: chạy E029 trên SSv2 và chọn đối chứng dương nhạy thứ tự

> **Trạng thái 15/12/2026:** E029 và E030 đã chạy xong. Kết quả nằm ở `experiments/results/results_E027_E029/E027_E029_ket_qua.md` §3–§4 và các dòng E029/E030 trong `experiment_log.csv`. Output được giải nén vào `results_E027_E029/` (không phải `results_E029/` như hướng dẫn A3.5), nên `setup/` của lần 14/12 đã bị ghi đè.

Bối cảnh: E027–E028 cho thấy TC-CLIP, ViFi-CLIP và X-CLIP gần như không dùng thứ tự frame. Tuy vậy, thăm dò trên HMDB51 có độ nhạy thấp và **không có đối chứng dương** (S1-ref thất bại), xem `experiments/results/results_E027_E029/E027_E029_ket_qua.md`. Tài liệu này gồm 2 việc: (A) chạy E029 trên các cặp mẫu câu ngược chiều của SSv2; (B) thêm một mô hình chắc chắn dùng chiều thời gian để kiểm tra rằng phép thăm dò phát hiện được hiệu ứng chiều.

---

## A. Chạy E029 trên SSv2

### A1. Lấy dữ liệu SSv2 (máy cá nhân)
- Chưa tìm thấy bản SSv2 nào trên Kaggle [chưa xác minh: chỉ tìm qua web, chưa tìm trong giao diện Kaggle].
- **Nên dùng bản chính thức của Qualcomm** ([trang dataset](https://www.qualcomm.com/developer/software/something-something-v-2-dataset)): đăng nhập, chấp nhận license (chỉ dùng cho nghiên cứu), tải **các phần của archive video** và **file nhãn** (trong đó có `something-something-v2-validation.json`). Làm theo [PDF hướng dẫn tải](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/20bn-something-something_download_instructions_-_091622-v2.pdf). Tổng dung lượng khoảng 19–20 GB; số phần và kích thước mỗi phần thì trang web và PDF ghi khác nhau [chưa xác minh].
- Video ở dạng `<id>.webm` (VP9, cao 240 px). Tập validation có 24.777 video.
- Bản mirror trên HF ([morpheushoc/something-something-v2](https://huggingface.co/datasets/morpheushoc/something-something-v2/tree/main), 19,5 GB, video nén `tar.gz`) không ghi license, nên **không khuyến nghị**.

### A2. Cắt riêng phần cần dùng (≈ 24 lớp), không cần giải nén toàn bộ
Script `experiments/scripts/make_ssv2_subset.py` đọc nối tiếp các phần archive như `cat` và chỉ ghi ra video validation thuộc 24 lớp của `SSV2_PAIRS`. Script đã được thử trên archive giả lập.

```powershell
# Từ gốc repo. --parts: glob các phần archive đã tải (dùng đúng tên file trên máy)
python experiments/scripts/make_ssv2_subset.py `
  --json "D:/ssv2/labels/something-something-v2-validation.json" `
  --parts "D:/ssv2/20bn-something-something-v2-??" `
  --out "D:/ssv2_e029"
# Nếu đã giải nén sẵn: thay --parts bằng --video-dir "D:/ssv2/20bn-something-something-v2"
```

**Đã chạy (2026-12-15)** từ 2 phần archive `20bn-something-something-v2-00` (10,0 GB) và `-01` (9,4 GB) đặt ở gốc repo, nhãn lấy từ `20bn-something-something-download-package-labels.zip` (file nhãn trong zip là `labels/validation.json`, 24.777 video):
```powershell
python experiments/scripts/make_ssv2_subset.py --json data/ssv2_labels/labels/validation.json --parts "./20bn-something-something-v2-??" --out data/ssv2_e029
```
→ đủ 24/24 lớp, ghi **5.335/5.335** video (0 thiếu), 482 MiB, ở `data/ssv2_e029/` (thư mục `data/` đã nằm trong `.gitignore`). Số video từng lớp nằm trong `data/ssv2_e029/subset_manifest.json`; lớp ít nhất là `Turning the camera downwards while filming something` với 62 video, nên lớp nào cũng đủ 60 video. Các phần archive gốc ở gốc repo đã được thêm vào `.gitignore` (`20bn-something-something-v2-*`).

Kết quả:
```
D:/ssv2_e029/labels/something-something-v2-validation.json
D:/ssv2_e029/videos/<id>.webm         # MỌI video validation của 24 lớp
D:/ssv2_e029/subset_manifest.json     # số video mỗi lớp, id bị thiếu
```
- Script giữ **tất cả** video validation của 24 lớp, không chỉ 60 video mỗi lớp. Nhờ vậy cách lấy mẫu của notebook (sắp xếp id, `random.Random(0)`, lấy 60 video đầu tiên giải mã được) cho ra đúng các video như khi gắn toàn bộ SSv2.
- Nếu script báo lớp nào không có video: tên mẫu câu trong `SSV2_PAIRS` không khớp `template`. Sửa danh sách ở **cả** `make_ssv2_subset.py` và `build_notebook_e027_e029.py`.

### A3. Đưa lên Kaggle
1. Kaggle → *Datasets* → *New Dataset* → tải lên thư mục `ssv2_e029` (giữ nguyên `labels/` và `videos/`), **Private**, đặt tên ví dụ `ssv2-e029-pairs`. Không để Public vì license SSv2.
2. Mở notebook `E027_E029_order_state_probe_kaggle.ipynb`. *Add Input*: `ssv2-e029-pairs`, checkpoint TC-CLIP và `ViT-B-16.pt` như lần trước. **Không cần** UCF101, HMDB51 hay checkpoint ViFi-CLIP. *Accelerator*: GPU T4. *Internet*: On (để tải X-CLIP từ HF).
3. Sửa ô **0. Cấu hình**:
   ```python
   STAGES = ['E029']
   MODELS = ['tc_clip', 'xclip_hf']   # ViFi-CLIP bất biến thứ tự theo cấu trúc (D = 0), bỏ để khỏi tải ckpt
   ```
   Giữ nguyên các biến còn lại (`SSV2_PER_CLASS = 60`, `SSV2_JSON = None`: notebook tự tìm file `*validation*.json`).
4. *Run All*. Kiểm tra log ô 6:
   - `classes found 24 / 24 | missing: []`
   - `N videos, k failed to decode`: mong đợi N ≈ 1.440 và k nhỏ. Nếu k lớn, có thể bản decord 0.6.0 trên Kaggle không đọc được VP9 [chưa xác minh]. Khi đó gửi lại `E029/data.json`, mình sẽ thêm bước chuyển sang mp4.
   - Bảng in cuối ô: `fwd_acc2`, `rev_to_partner`, `direction_score` theo từng cặp.
5. Tải `results_E027_E029.zip` và **giải nén vào thư mục mới** `experiments/results/results_E029/`. Không giải nén vào `results_E027_E029/`, vì `setup/` của lần chạy E027 sẽ bị ghi đè.

### A4. Ước lượng giờ GPU (T4) [Giả thuyết]
| Phần | Cơ sở | Ước lượng |
|---|---|---|
| Cài đặt + checkpoint | như E027 | ≈ 0,4–0,5 h |
| TC-CLIP, ≤ 1.440 video × 2 biến thể | 0,166 s/video/biến thể (E027 UCF101: 3.768,8 s / 22.698, gồm giải mã) | ≈ 0,13 h |
| X-CLIP HF, ≤ 1.440 × 2 | 0,114 s/video/biến thể (E027 UCF101: 2.595,8 s / 22.698) | ≈ 0,09 h |
| **Tổng** | | **≈ 0,6–0,7 h** (riêng phần mô hình ≈ 0,22 h; video SSv2 ngắn hơn và nhỏ hơn UCF101 nên có thể nhanh hơn) |

### A5. Lưu ý khi đọc kết quả [Diễn giải]
- TC-CLIP đã fine-tune few-shot trên SSv2 chỉ đạt 7,3–14,0 % (K = 2…16) [Paper, [model card TC-CLIP](https://huggingface.co/byminji/TC-CLIP/blob/main/README.md)]. Bản zero-shot gần như chắc chắn còn yếu hơn, nên `fwd_acc2` có thể lại gần 50 % như E028 và kết quả D ≈ 0 sẽ khó diễn giải. **Vì vậy cần phần B.**

---

## B. Đối chứng dương nhạy thứ tự

### B1. Điều kiện của một đối chứng dương
1. **Kiến trúc** phải phụ thuộc thứ tự: có positional embedding theo thời gian và attention giữa các frame. Fine-tune trên SSv2 không đủ nếu kiến trúc không dùng thứ tự.
2. Mô hình **đã học phân biệt cả 2 lớp trong mỗi cặp** (huấn luyện có giám sát trên 174 lớp của SSv2).
3. Có checkpoint công khai, chạy được bằng `transformers` trên T4.

### B2. Các ứng viên
| Ứng viên | Kiến trúc / thứ tự | SSv2 | Đánh giá |
|---|---|---|---|
| **`MCG-NJU/videomae-base-finetuned-ssv2`** ([HF](https://huggingface.co/MCG-NJU/videomae-base-finetuned-ssv2)) | ViT-B, tubelet 2 × 16 × 16, attention không gian–thời gian đồng thời, 16 frame, 224 px | 174 nhãn SSv2 trong `config.json`, có `Opening [something]` (id 46) và `Closing [something]` (id 5). Model card ghi 70,6 % Top-1 [HF card, do HF viết, không phải tác giả] | **Chọn làm đối chứng chính.** Model card ghi nhầm "Kinetics-400 labels", nhưng `config.json` cho thấy đúng nhãn SSv2. License CC BY-NC 4.0 (dùng được cho nghiên cứu) |
| `facebook/timesformer-base-finetuned-ssv2` ([HF](https://huggingface.co/facebook/timesformer-base-finetuned-ssv2)) | Divided space-time attention, 8 frame, 224 px | 174 nhãn | Đối chứng phụ (tuỳ chọn) |
| TC-CLIP few-shot / base2novel SSv2 (thư mục `few_shot/`, `base2novel/` trên [HF byminji/TC-CLIP](https://huggingface.co/byminji/TC-CLIP/tree/main)) | Positional embedding chỉ theo không gian, CLS lấy trung bình theo thời gian [Code, header notebook E027] | 7–17 % | **Không phù hợp**: kiến trúc gần như bất biến thứ tự và độ chính xác thấp. Chưa kiểm tra file nào thuộc SSv2 trong các thư mục này |
| ViFi-CLIP SSv2 | Encode từng frame rồi lấy trung bình | – | **Loại**: D = 0 theo cấu trúc |

### B3. Thí nghiệm đề xuất: E030 (chưa ghi vào log, chưa cài đặt)
- **Mô hình:** VideoMAE-B SSv2 (TimeSformer tuỳ chọn). **Dữ liệu:** đúng các video E029 chọn (`configs/E029_ssv2_pairs.txt`). **Biến thể:** `orig` và `rev`. **Logit:** lấy ra 24 lớp của các cặp từ 174 logit, ánh xạ tên bằng cách bỏ `[ ]` và so khớp không phân biệt hoa thường.
- **Đầu vào:** 16 frame lấy ở tâm segment, resize cạnh ngắn về 224 rồi center crop 224, chuẩn hoá ImageNet theo `preprocessor_config.json`, 1 view. Giao thức này đơn giản hơn giao thức đánh giá trong paper VideoMAE [chưa xác minh chi tiết], nên độ chính xác tuyệt đối sẽ thấp hơn con số trên model card.
- **Kiểm tra đầu vào hợp lệ (gate):** Top-1 174 lớp trên tập video `orig` phải ≥ 50 %. Nếu thấp hơn thì nghi tiền xử lý sai, chưa đọc D.
- **Tiêu chí đề xuất (nhóm chốt trước khi chạy) [Giả thuyết]:**
  - *S1-ref′:* VideoMAE có D > 0 với CI95 > 0 ở `Opening|Closing` **và** ở ≥ 8/12 cặp. Đạt → phép thăm dò phát hiện được hiệu ứng chiều, nên D ≈ 0 của TC-CLIP / X-CLIP ở E029 có ý nghĩa.
  - Nếu VideoMAE cũng cho D ≈ 0 → nghi lỗi ở đường ống (`rev` không được áp dụng, chọn sai frame), không được kết luận về các mô hình CLIP.
- **Chi phí [Giả thuyết]:** ≤ 1.440 video × 2 biến thể, ViT-B 16 frame; vài phút GPU T4, cộng thời gian giải mã. Có thể chạy chung session với E029.
- **Code (đã cài 2026-12-15, chưa chạy trên GPU):** backend `videomae_hf` trong `order_probe.py` (`run_videomae_hf`). Ô E029 chạy backend này khi `'videomae_hf' in MODELS` (exp id `E030`, thư mục `E029/videomae_hf_ssv2_pairs/`). Test CPU nằm trong `test_probe.py::TestVideoMAE`. Đây là code thăm dò (đối chứng), không phải phương pháp mới, nên không vướng quy tắc 5.
  - Checkpoint cố định ở revision `e3f23b7a9bcc6f6b0bbf44da097c0f94548c6ec5` (HF main, sửa lần cuối 2023-04-22). Repo chỉ có `pytorch_model.bin`, sha256 `b960dafd…82fb`, notebook kiểm tra sha256 trước khi chạy. Transformers cần torch ≥ 2.6 để nạp file `.bin`; Kaggle lần trước có torch 2.11.
  - Đã kiểm tra `config.json` @ revision này: cả 24 lớp của `SSV2_PAIRS` đều khớp `id2label` sau khi bỏ `[ ]` (ví dụ Opening = 46, Closing = 5).
  - `preprocessor_config.json`: `size` 224 (cạnh ngắn), center crop, `resample` 2 (bilinear), mean/std ImageNet. Phần tiền xử lý được viết lại bằng PIL. Ở video đầu tiên, notebook so kết quả với processor của transformers và ghi `preprocessing_check.max_abs_diff` vào `metrics.json`. Nếu processor ở bản transformers trên Kaggle không gọi được thì chỉ ghi `failed: …` chứ không dừng notebook.
  - `preds.pkl` có `logits` (24 cột của các lớp cặp, để `probe_analyze.py pairs` đọc như với CLIP) và `logits_full` (174 lớp). `metrics.json` có `top1_174`, dùng cho gate.

---

## C. Thứ tự làm đề xuất
1. Nhóm chốt tiêu chí S1-ref′ (B3) và thêm dòng E030 `planned` vào `experiment_log.csv`.
2. ~~Cài backend VideoMAE (B3)~~ **đã xong 2026-12-15** (test CPU pass; chưa chạy thật trên GPU).
3. A1–A3: tải SSv2, cắt subset, tải lên Kaggle, `STAGES = ['E029']`, `MODELS = ['tc_clip', 'xclip_hf', 'videomae_hf']`.
4. Giải nén kết quả vào `experiments/results/results_E029/`, điền log E029/E030 và cập nhật `project/compute_budget.md` §3.
