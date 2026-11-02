# Hướng 1 – Lựa chọn thông tin thời gian hiệu quả trong nhận dạng hành động

> Nhận dạng hành động (action recognition) = cho một đoạn video, dự đoán **một nhãn** hành động cho cả đoạn.
> Mục tiêu hướng này: dùng **ít frame hơn / ít tính toán hơn** mà Accuracy giảm không đáng kể, bằng cách chọn frame thông minh (frame selection/sampling) và kết hợp đặc trưng theo thời gian (temporal feature aggregation).

Quy ước: mọi link đã được mở và kiểm tra trong phiên khảo sát ngày 30/10/2026. **[chưa xác minh]** = chưa kiểm tra được, phải tự kiểm tra lại trước khi dùng.

---

## 1. Phát biểu bài toán

Video có nhiều frame liên tiếp gần như giống nhau → mã hoá tất cả frame là **dư thừa**. Với một mô hình nhận dạng và một **ngân sách K frame** (hoặc ngân sách GFLOPs), cần trả lời: *chọn frame nào* và *gộp đặc trưng các frame ra sao* để Top-1 Accuracy trên UCF101 cao nhất.

**Câu hỏi nghiên cứu (RQ)**

- **RQ1.** Với cùng K, chiến lược chọn frame (đều – uniform, ngẫu nhiên – random, theo chuyển động – motion-based) ảnh hưởng đến Top-1 trên UCF101 bao nhiêu?
- **RQ2.** Đường Accuracy–GFLOPs bão hoà ở K bằng bao nhiêu, tức bao nhiêu phần trăm frame là dư thừa với UCF101?
- **RQ3.** Cách gộp đặc trưng thời gian có ngữ cảnh (như module TC của TC-CLIP) có giữ Accuracy tốt hơn trung bình đặc trưng (frame-mean) khi giảm K không?

**Giả thuyết kiểm chứng được** (ngưỡng là mục tiêu kiểm tra, không phải kết quả đã biết)

- **H1.** Với CLIP frame-mean, K = 8 frame đạt ≥ 95% Accuracy của K = 16.
- **H2.** Ở K ≤ 4, chọn frame theo chuyển động hơn uniform ≥ 1 điểm Top-1.
- **H3.** Khi giảm K từ 16 xuống 4, TC-CLIP mất ít điểm Top-1 hơn CLIP frame-mean.

---

## 2. Paper chính: TC-CLIP (ECCV 2024)

| Mục | Thông tin |
|---|---|
| Tên | *Leveraging Temporal Contextualization for Video Action Recognition* |
| Tác giả | Minji Kim, Dongyoon Han, Taekyung Kim, Bohyung Han (SNU & NAVER AI Lab) |
| Venue | ECCV 2024 – [ECVA](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/3099_ECCV_2024_paper.php), DOI 10.1007/978-3-031-72664-4_5 |
| arXiv | [2404.09490](https://arxiv.org/abs/2404.09490) |
| Code | [naver-ai/tc-clip](https://github.com/naver-ai/tc-clip) – giấy phép CC BY-NC 4.0 (chỉ dùng phi thương mại, phù hợp NCKH) |
| Checkpoint | [huggingface.co/byminji/TC-CLIP](https://huggingface.co/byminji/TC-CLIP) |

**Vấn đề.** Các cách đưa CLIP (mô hình ảnh–văn bản) sang video thường lấy trung bình đặc trưng từng frame hoặc chỉ cho frame "nhìn" frame lân cận → tận dụng kém thông tin thời gian.

**Ý tưởng – module Temporal Contextualization (TC)**, chạy ở từng lớp của bộ mã hoá ảnh ([arXiv HTML](https://arxiv.org/html/2404.09490v2)):

1. **Chọn token nhiều thông tin** (informative token selection): mỗi frame giữ top α·N patch token (token = mảnh ảnh 16×16) có điểm attention từ token [CLS] cao nhất, α = 0,3.
2. **Tóm tắt ngữ cảnh thời gian** (temporal context summarization): gộp các token đã chọn của **tất cả frame** thành k token ngữ cảnh bằng bipartite soft matching (ghép cặp token giống nhau rồi trộn – kỹ thuật kiểu Token Merging).
3. **Bơm ngữ cảnh** (temporal context infusion): đưa k token ngữ cảnh trở lại quá trình mã hoá từng frame.

Thêm **Video-conditional Prompting (VP)**: 4 vector prompt học được, cross-attention với token ngữ cảnh, đặt ở lớp cuối của bộ mã hoá văn bản.

**Thiết lập & chi phí** (Table 6, [arXiv HTML](https://arxiv.org/html/2404.09490v2)): backbone CLIP ViT-B/16, train 16 frame, test 2 clip × 1 crop, train trên 4×V100.

| Mô hình | GFLOPs/view | Throughput | Params |
|---|---|---|---|
| TC-CLIP | 304 | 24 | 127,5M |
| ViFi-CLIP | 285 | 38 | – |
| X-CLIP | 288 | 36 | – |

Paper không ghi rõ số frame dùng khi đo GFLOPs.

**Kết quả trên UCF101** ([arXiv HTML](https://arxiv.org/html/2404.09490v2), [HF model card](https://huggingface.co/byminji/TC-CLIP)):

| Giao thức | Split | TC-CLIP | So sánh |
|---|---|---|---|
| Zero-shot (train K400 → test UCF101) | trung bình 3 split | 80,4 ± 0,9; 82,9 ± 0,6 (thêm weight ensemble – WE); 85,4 ± 0,8 (WE + tên lớp diễn giải bằng LLM) | CLIP gốc 63,2 ± 0,2; X-CLIP 72,0 ± 2,3; ViFi-CLIP 78,9 ± 1,1 |
| Few-shot K = 2/4/8/16 mẫu/lớp | split 1 | 85,9 / 89,9 / 92,5 / 94,6 | bản tiền huấn luyện K400: 94,1 / 95,6 / 96,6 / 97,3 |
| Base-to-novel (Base / Novel / HM) | split 1 | 95,5 / 78,0 / 85,9 | |
| Có giám sát đầy đủ (fully-supervised) | – | **không có kết quả UCF101** (chỉ K400: 85,2) | |

**Hạn chế (nhận xét của mình, paper không có mục hạn chế)**

- Chậm hơn ViFi-CLIP (throughput 24 so với 38). Bản nhẹ chỉ đặt TC ở lớp 4, 8, 12 còn 291 GFLOPs, throughput 34.
- **Vẫn mã hoá đủ mọi frame đã lấy mẫu.** TC chọn token *bên trong* frame, không chọn *frame nào* được đưa vào → đúng khoảng trống mà Hướng 1 nhắm tới.
- Kết quả chủ yếu trên ViT-B/16.

**Chỗ có thể cải tiến (ý tưởng cho đề tài)**

- Chọn frame **trước** khi mã hoá: theo độ khác biệt giữa frame, hoặc tận dụng chính attention [CLS] / độ nổi bật token mà TC đã tính ở lớp đầu.
- Cho số frame hoặc số token ngữ cảnh k **thích ứng theo từng video** (video tĩnh dùng ít, video nhiều chuyển động dùng nhiều).
- Báo cáo Accuracy theo GFLOPs × số view thay vì chỉ Accuracy.

### ⚠️ Điểm lệch 1 – Giao thức đánh giá trên UCF101

Đề bài nói "đánh giá trên UCF101 bằng Accuracy", nhưng TC-CLIP **không có** kết quả có giám sát đầy đủ trên UCF101; UCF101 chỉ xuất hiện trong zero-shot, few-shot, base-to-novel.

| Lựa chọn | Ưu | Nhược | Chạy trên Colab/Kaggle |
|---|---|---|---|
| **A. Zero-shot K400 → UCF101 split 1** (khuyến nghị) | Không cần train; split chính thức; checkpoint 1 file 531 MB ([HF](https://huggingface.co/byminji/TC-CLIP/tree/main/zero_shot_k400)) | Accuracy thấp hơn có giám sát; paper báo trung bình 3 split → muốn so trực tiếp phải chạy cả val2, val3 | Được, chỉ eval |
| B. Few-shot / base-to-novel | Có checkpoint | Danh sách mẫu/lớp riêng của tác giả, khó giải thích cho người mới | Được, chỉ eval |
| C. Có giám sát (train trên UCF101) | Đúng nghĩa "Accuracy trên UCF101" thông dụng | TC-CLIP không có số tham chiếu; train lại tốn GPU | Fine-tune nhẹ thì có thể, train đầy đủ thì không |

→ **Giả định đang dùng:** chọn A cho TC-CLIP, kèm 1 mô hình có giám sát (VideoMAE hoặc C3D, xem §4) làm điểm tham chiếu. **Cần cô xác nhận** – xem [so-sanh-chon-huong.md §3](so-sanh-chon-huong.md#3-câu-hỏi-cần-hỏi-cô).

---

## 3. Paper liên quan

| Paper | Năm | Venue | Link | Code | Liên quan |
|---|---|---|---|---|---|
| MGSampler (Zhi và cs.) | 2021 | ICCV | [arXiv 2104.09952](https://arxiv.org/abs/2104.09952) | [MCG-NJU/MGSampler](https://github.com/MCG-NJU/MGSampler) | Lấy mẫu frame theo chuyển động → nền cho chiến lược "motion-based" của pilot |
| FrameExit (Ghodrati và cs.) | 2021 | CVPR (oral) | [arXiv 2104.13400](https://arxiv.org/abs/2104.13400) | [Qualcomm-AI-research/FrameExit](https://github.com/Qualcomm-AI-research/FrameExit) | Số frame thích ứng: dừng sớm khi đã đủ tự tin |
| OCSampler (Lin và cs.) | 2022 | CVPR (theo repo) | [arXiv 2201.04388](https://arxiv.org/abs/2201.04388) | [MCG-NJU/OCSampler](https://github.com/MCG-NJU/OCSampler) | Học cách chọn frame trong một bước, nén video thành 1 clip |
| AdaFocus V2 (Wang và cs.) | 2022 | CVPR | [arXiv 2112.14238](https://arxiv.org/abs/2112.14238) | [LeapLabTHU/AdaFocusV2](https://github.com/LeapLabTHU/AdaFocusV2) | Tính toán động theo cả không gian và thời gian |
| STTS (Wang và cs.) | 2022 | ECCV | [arXiv 2111.11591](https://arxiv.org/abs/2111.11591) | github.com/wangjk666/STTS (repo đã chuyển chỗ – **[chưa xác minh]** link mới) | Chọn token không gian–thời gian trong video transformer; gần TC nhất |
| X-CLIP (Ni và cs.) | 2022 | ECCV (oral) | [arXiv 2208.02816](https://arxiv.org/abs/2208.02816) | [aka.ms/X-CLIP](https://aka.ms/X-CLIP) | Baseline CLIP-video với cross-frame attention và video prompt |
| ViFi-CLIP (Rasheed và cs.) | 2023 | CVPR | [arXiv 2212.03640](https://arxiv.org/abs/2212.03640) | [muzairkhattak/ViFi-CLIP](https://github.com/muzairkhattak/ViFi-CLIP) | Fine-tune CLIP + trung bình frame; codebase gốc của TC-CLIP |

Đọc thêm nếu còn thời gian – **[chưa xác minh]**: Open-VCLIP, FROSTER, EVL, ST-Adapter, SMART, Token Merging cho video.

---

## 4. Baseline đề xuất

| Baseline | Frame / view | Top-1 UCF101 | Nguồn | Dùng để |
|---|---|---|---|---|
| **CLIP ViT-B/16, trung bình frame, zero-shot** | K tuỳ ý | 63,2 ± 0,2 (TB 3 split) | TC-CLIP Table 2 ([arXiv](https://arxiv.org/html/2404.09490v2)) | **Baseline chính của pilot**: chi phí tăng tuyến tính theo K, đặc trưng từng frame cache được → quét K rất rẻ |
| **TC-CLIP zero-shot** | 16, 2×1 | 80,4 / 82,9 (WE) | như trên | Mô hình chính; chạy với K ≠ 16 là lệch phân bố lúc train |
| X-CLIP `microsoft/xclip-base-patch16-zero-shot` | 32 | 72,0 (model card tự báo) | [HF](https://huggingface.co/microsoft/xclip-base-patch16-zero-shot), [docs](https://huggingface.co/docs/transformers/model_doc/xclip) | Dễ nạp bằng `transformers`, để đối chiếu |
| VideoMAE ViT-B, có giám sát trên UCF101 | 16, 5×3 | 91,3 | [MODEL_ZOO](https://github.com/MCG-NJU/VideoMAE/blob/main/MODEL_ZOO.md) (checkpoint Google Drive) | Điểm tham chiếu có giám sát (cố định 16 frame, không quét K được) |
| MMAction2 C3D | 16, 10 clip × 1 crop, 112 px | 83,08; 38,5 GFLOPs/view | [mmaction2/configs/c3d](https://github.com/open-mmlab/mmaction2/tree/main/configs/recognition/c3d) | Checkpoint UCF101 RGB duy nhất trong MMAction2 1.x (không có TSN/TSM/I3D cho UCF101) |
| `nateraw/videomae-base-finetuned-ucf101` | 16, 1 view | 75,8 | [HF](https://huggingface.co/nateraw/videomae-base-finetuned-ucf101) | Bản cộng đồng, yếu nhưng dùng ngay được |

**Chạy trên T4 16GB?** CLIP frame-mean: chắc chắn được (fp16). TC-CLIP: config mặc định dùng 16 frame, `test_batch_size: 8`, distributed, AMP, wandb ([zero_shot.yaml](https://github.com/naver-ai/tc-clip/blob/master/configs/zero_shot.yaml)) → trên 1 GPU: `torchrun --nproc_per_node=1`, `use_wandb=false`, giảm batch size. Có vừa 16GB hay không: **[chưa xác minh]** đến khi chạy thử.

---

## 5. Dataset UCF101

- Trang chính thức: [crcv.ucf.edu/data/UCF101.php](https://www.crcv.ucf.edu/data/UCF101.php) – 13.320 video, 101 lớp, 25 nhóm; dùng **3 split train/test** chuẩn.
- File: `UCF101.rar` ≈ 6,9 GB (6.932.971.618 byte); split: `UCF101TrainTestSplits-RecognitionTask.zip` (cùng thư mục `crcv.ucf.edu/data/UCF101/`). Chứng chỉ SSL của trang lỗi → tải bằng `wget --no-check-certificate` (script của MMAction2 cũng làm vậy).
- Split 1 test: **3.783 clip** (đếm từ `datasets_splits/ucf_splits/val1.txt` trong repo TC-CLIP).
- Mirror Kaggle (chỉ thấy qua kết quả tìm kiếm, trang không đọc được) – **[chưa xác minh]**:
  - [pevogam/ucf101](https://www.kaggle.com/datasets/pevogam/ucf101) – mô tả nói có file rar gốc + split.
  - [matthewjansen/ucf101-action-recognition](https://www.kaggle.com/datasets/matthewjansen/ucf101-action-recognition) – split **tự chia**, **không** phải giao thức chuẩn → không dùng để báo cáo.
  - Trước khi dùng mirror: so số video (13.320) và danh sách split với file chính thức.

---

## 6. Metric và cách đo

| Metric | Cách đo |
|---|---|
| **Top-1 Accuracy** | % clip test split 1 dự đoán đúng; ghi rõ số view (clip × crop). Chiến lược ngẫu nhiên: ≥ 3 seed, báo mean ± std |
| **GFLOPs/video** | = GFLOPs/view × số view, **cộng chi phí bộ chọn frame** nếu có. Đo bằng [fvcore](https://github.com/facebookresearch/fvcore) (1 phép nhân-cộng = 1 FLOP). Lưu ý [`torch.utils.flop_counter`](https://github.com/pytorch/pytorch/blob/main/torch/utils/flop_counter.py) đếm matmul là 2·m·n·k ≈ gấp đôi fvcore; [ptflops](https://github.com/sovrasov/flops-counter.pytorch), [thop](https://github.com/Lyken17/pytorch-OpCounter) đếm MAC → **luôn ghi quy ước đã dùng** |
| **Số frame** | K frame thực sự đi qua backbone/video |
| **Throughput** | clip/giây trên T4, fp16, batch cố định; ghi rõ có tính thời gian giải mã video hay không |

Ví dụ cách tính: C3D 38,5 GFLOPs/view × 10 clip = 385 GFLOPs/video.

---

## 7. Thiết kế pilot (≤ 1 tuần, ≈ 5–8 giờ GPU, chạy trên **Kaggle**)

Câu hỏi pilot trả lời: RQ1 và RQ2 ở mức thô; đánh giá TC-CLIP có chạy được trên T4 không.

**Thiết lập:** UCF101 split 1 test (3.783 clip) × K ∈ {1, 2, 4, 8, 16} × 3 chiến lược:

- **uniform** – chia video thành K đoạn đều, lấy frame giữa mỗi đoạn;
- **random** – mỗi đoạn lấy 1 frame ngẫu nhiên, 3 seed;
- **motion** – tính độ khác biệt giữa các frame liên tiếp ở ảnh xám độ phân giải thấp, chia video thành K đoạn có *tổng chuyển động* bằng nhau, lấy 1 frame mỗi đoạn (ý tưởng của MGSampler).

**Đường A – CLIP frame-mean (rẻ, làm trước).** Ước lượng **[chưa xác minh]** đến khi đo:

| Bước | Thời gian ước lượng |
|---|---|
| Gắn dataset/giải nén 1 lần | 20–30 phút |
| Giải mã mỗi clip 1 lần thành tập 32 frame cách đều + điểm chuyển động (decord, 2 vCPU) | 10–20 phút |
| Mã hoá 3.783 × 32 ≈ 121k ảnh bằng CLIP ViT-B/16 fp16, lưu đặc trưng ra đĩa | 10–20 phút GPU |
| 15 cấu hình + seed: chỉ là chọn chỉ số + trung bình trên đặc trưng đã lưu | vài giây/cấu hình |
| **Tổng** | **≈ 1–1,5 giờ GPU** |

GFLOPs ≈ K × (GFLOPs 1 frame CLIP, đo bằng fvcore) + chi phí tính điểm chuyển động.
*Mở rộng miễn phí khi đã có đặc trưng:* chọn K frame có đặc trưng CLIP **khác nhau nhất** (giảm dư thừa trực tiếp) – ứng viên cho đóng góp mới.

**Đường B – TC-CLIP (sau khi đường A chạy xong).** TC-CLIP không độc lập theo frame → mỗi cặp (K, chiến lược) phải forward lại. Chỉ chạy **K ∈ {4, 8, 16}**, 1 view để tiết kiệm; frame đã giải mã lưu thành tensor uint8 làm Kaggle dataset. Ước lượng **2–4 giờ GPU T4** **[chưa xác minh]**, chia nhiều phiên.

**Đầu ra pilot:** 1 biểu đồ Accuracy–GFLOPs (trục x log), 3 đường (3 chiến lược) cho CLIP + các điểm TC-CLIP; 1 bảng số; log đầy đủ theo [README §5](README.md#5-quy-ước-ghi-log-thí-nghiệm).

**Pilot đạt nếu:** (1) tái lập CLIP zero-shot split 1 ở K = 16 gần mức 63 điểm của paper (lệch ≤ ~2 điểm, vì paper báo TB 3 split); (2) có đủ 15 điểm cho đường A; (3) biết chắc TC-CLIP chạy hay không chạy được trên T4.

---

## 8. Rủi ro và phương án dự phòng

| Rủi ro | Dự phòng |
|---|---|
| TC-CLIP hỏng khi K nhỏ: train ở 16 frame; ở K = 1 chỉ còn ≈ 59 token được chọn (0,3 × 196), có thể ít hơn số token ngữ cảnh k → bước gộp lỗi **[cần đọc code]** | Chỉ báo TC-CLIP với K ≥ 4; đường cong đầy đủ dùng CLIP frame-mean (có thể thêm ViFi-CLIP) |
| Code TC-CLIP viết cho 4 GPU (distributed, hydra, wandb), bộ nhớ trên T4 chưa biết | 1 tiến trình, batch 1–2, fp16, 1 view; vẫn lỗi thì làm toàn bộ bằng pipeline CLIP frame-mean |
| Giới hạn dữ liệu/phiên: file 6,9 GB, SSL lỗi, Colab ngắt kết nối | Dùng Kaggle + mirror (kiểm tra số video và split trước); lưu frame/đặc trưng theo từng phần (shard), chạy tiếp được khi bị ngắt |
| Pilot cho thấy uniform đã gần tối ưu trên UCF101 (UCF101 ít đòi hỏi thời gian) | Vẫn là kết quả có giá trị (đo được mức dư thừa); đề xuất với cô thêm 1 dataset nhạy thời gian hơn nếu cần đóng góp mạnh hơn |
