# TC-CLIP – Leveraging Temporal Contextualization for Video Action Recognition

| Trường | Nội dung |
|---|---|
| Tác giả | Minji Kim, Dongyoon Han, Taekyung Kim, Bohyung Han |
| Năm / Venue | 2024 / ECCV 2024 |
| DOI / URL | 10.1007/978-3-031-72664-4_5 · [arXiv 2404.09490](https://arxiv.org/abs/2404.09490) · [ECVA](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/3099_ECCV_2024_paper.php) |
| Code / weights | [naver-ai/tc-clip](https://github.com/naver-ai/tc-clip) (CC BY-NC 4.0) · [HF byminji/TC-CLIP](https://huggingface.co/byminji/TC-CLIP) |
| PDF local | `literature/papers/2404.09490v2_TC-CLIP.pdf` |
| Xác minh | Đọc arXiv HTML v2, repo (README, `configs/`, `docs/DATASETS.md`, `docs/TRAIN_EVAL.md`), HF model card – 03/11/2026 |

## 1. Bài toán [Paper]
Chuyển CLIP ảnh–văn bản sang video: các cách cũ (frame-mean, cross-frame attention cục bộ) tận dụng kém thông tin thời gian toàn cục.

## 2. Đóng góp chính [Paper]
1. **Temporal Contextualization (TC)** – tóm tắt token thông tin của mọi frame thành *context tokens*, đưa vào attention của từng frame.
2. **Video-conditional Prompting (VP)** – prompt văn bản điều kiện theo context tokens.
3. SOTA trên zero-shot, few-shot, base-to-novel, fully-supervised (K400, HMDB51, UCF101, SSv2).

## 3. Kiến trúc [Paper]
- Backbone CLIP ViT-B/16 (ViT-L/14 chỉ có ở zero-shot, Table 15). Input 16 frame × 224², 197 token/frame.
- Lớp 1: MHSA thường. Từ lớp 2 → 12, mỗi lớp:
  1. **Seed selection:** điểm = attention [CLS]→patch, trung bình theo head (Eq. 5); giữ top α·N patch/frame, α = 0,3 (≈ 59 token/frame).
  2. **Context summarization:** gộp seed token của *tất cả* frame bằng bipartite soft matching kiểu ToMe → k = 96 context tokens (r = 100 cặp/vòng) → FFN.
  3. **Context infusion:** K, V của mỗi frame được nối thêm k context tokens (Eq. 7) + bias local/global học được theo lớp, theo head (Eq. 8). **Query vẫn theo từng frame** → mỗi frame vẫn giữ đủ 197 token qua mọi lớp.
- Biến thể nhẹ "§": TC chỉ ở lớp 4, 8, 12.
- VP: 4 prompt học được (khởi tạo "a photo of a"), cross-attention tới context tokens (stop-gradient), chèn trước lớp text thứ 12.

## 4. Chiến lược mô hình hoá thời gian
Trao đổi thông tin giữa các frame **chỉ qua context tokens** (k = 96 token chung cho cả video), không có attention thời gian trực tiếp giữa patch các frame.

## 5. Cơ chế chọn token
- Có **chọn** (top-α theo attention [CLS]) và **gộp** (bipartite matching), nhưng mục đích là *tóm tắt ngữ cảnh để thêm vào*, **không** loại token khỏi luồng tính toán. [Diễn giải]
- Ablation hữu ích (Table 8b, few-shot TB theo K): không gộp 85,6 · gộp ngẫu nhiên 87,1 · K-means 89,7 · bipartite 90,2. Table 1: tham chiếu toàn bộ patch mọi frame 91,9 < baseline 93,3 → tham chiếu không gian–thời gian "ngây thơ" làm hại. [Paper]

## 6. Dataset, giao thức, metric [Paper]
| Giao thức | Train | Test UCF101 |
|---|---|---|
| Zero-shot | K400 | 3 split chính thức, mean ± std |
| Few-shot K = 2/4/8/16 | shot split của ViFi-CLIP | split 1 |
| Base-to-novel | 16 shot lớp base (51 base / 50 novel) | split 1 |
| Fully-supervised | **chỉ K400** | **không có số UCF101** |

Test mặc định 2 clip × 1 crop; fully-supervised K400 dùng 4 × 3. Sampling kiểu TSN, 16 đoạn, 1 frame/đoạn. Metric: Top-1 (Top-5 cho K400).

## 7. Kết quả chính trên UCF101 (Top-1 %) [Paper]
| Giao thức | TC-CLIP | So sánh |
|---|---|---|
| Zero-shot | 80,4 ± 0,9 · WE 82,9 ± 0,6 · WE+LLM 85,4 ± 0,8 | CLIP 63,2 · X-CLIP 72,0 · ViFi-CLIP 78,9 · FROSTER 84,8 |
| Few-shot K=2/4/8/16 | 85,9 / 89,9 / 92,5 / 94,6 | ViFi-CLIP 80,7 / 85,1 / 90,0 / 92,7 |
| Base-to-novel (B/N/HM) | 95,5 / 78,0 / 85,9 | FROSTER 95,3 / 80,0 / 87,0 |
| K400 fully-sup. (tham khảo) | 85,2 / 96,9 (16f, 4×3) | X-CLIP 84,7 · ViFi-CLIP 83,9 |

## 8. Chi phí tính toán (Table 6, ViT-B/16, mỗi view) [Paper]
| Mô hình | GFLOPs | Params | Throughput (A6000, đơn vị không ghi) |
|---|---|---|---|
| ViFi-CLIP | 285 | 124,3M | 38 |
| TC-CLIP | 304 | 127,5M | 24 |
| TC-CLIP § | 291 | 127,5M | 34 |

→ TC **tăng** FLOPs (+6,7%) và **giảm** throughput (−37%) so với ViFi-CLIP. [Diễn giải từ số liệu Paper]
Table 7: chỉ thêm TC (không WE) ở zero-shot 78,6 so với baseline 78,9. [Paper]

## 9. Cấu hình huấn luyện [Paper + repo]
AdamW (0,9; 0,98), wd 0,001, cosine; 4× V100; Apex AMP O1. Zero-shot: lr 8e-6, batch 256, 10 epoch; few-shot: 2e-6, 64, 50 epoch; base-to-novel: 3,33e-6, 64, 12 epoch; fully-sup.: 2,2e-5, 512, 30 epoch (batch lớn nhờ gradient accumulation). Môi trường: Python 3.8, PyTorch 1.13.0, mmcv-full 1.7.0, decord 0.6.0, timm 0.4.12, hydra 1.3.2, wandb. Thời gian train: không ghi.
`[cần kiểm tra]` Docs nói `wise_ft` mặc định 0,7 khi eval zero-shot nhưng `zero_shot.yaml` để 0,0 → kiểm tra trong script trước E003.

## 10. Điểm mạnh [Diễn giải]
- SOTA nhất quán trên 4 giao thức; code + checkpoint đầy đủ cho mọi giao thức.
- Có sẵn điểm quan trọng token ([CLS] attention) và cơ chế gộp ToMe → hạ tầng có thể tái dùng cho pruning/merging.

## 11. Hạn chế [Diễn giải]
- Không phải phương pháp hiệu quả: đắt hơn và chậm hơn baseline frame-wise.
- Mỗi frame vẫn xử lý đủ 197 token × 12 lớp → dư thừa giữa các frame liền kề chưa được khai thác để giảm chi phí.
- Không có kết quả fully-supervised trên UCF101; code thiết kế cho 4 GPU + Apex.
- Không có mục Limitations trong paper.

## 12. Liên quan đến đề tài & cơ hội
- Chi phí TC-CLIP ≈ tuyến tính theo (số frame × số token/frame) ở mỗi lớp → giảm số frame/token ở lớp sâu giảm FLOPs trực tiếp. [Diễn giải]
- **Cảnh báo tính mới:** TC-CLIP đã có "chọn + gộp token theo thời gian" (cho context). Đề xuất của nhóm phải khác ở chỗ *loại bỏ khỏi luồng tính toán* và *theo tiến trình qua lớp*. [Diễn giải]
- **[Giả thuyết]** Context tokens giữ được tóm tắt toàn cục của các frame bị cắt/gộp → TC-CLIP có thể chịu được giảm frame ở lớp sâu tốt hơn mô hình frame-wise (ViFi-CLIP). Đây là ứng viên khác biệt kỹ thuật, cần thí nghiệm E00x để kiểm tra.
