# Ngân sách tính toán

> Trạng thái: **chưa biết GPU thật** → mặc định GPU miễn phí. Mọi ước lượng dưới đây là **[chưa xác minh]** cho tới khi đo ở E001/E003; cập nhật bảng §3 sau mỗi lần chạy.

## 1. Tài nguyên giả định

| Nguồn | GPU | Giới hạn | Trạng thái |
|---|---|---|---|
| Kaggle | T4 16GB (×2) / P100 16GB | ≈ 30 giờ GPU/tuần, phiên ≤ 12 giờ (nguồn thứ cấp – kiểm tra trong *Settings*) | [chưa xác minh] |
| Google Colab (free) | T4 thường gặp | phiên ≤ 12 giờ, hạn mức không công bố ([FAQ](https://research.google.com/colaboratory/faq.html)) | – |
| GPU lab UIT | ? | ? | **Hỏi cô (Q-S3)** |

## 2. Ước lượng chi phí các loại việc

Cơ sở: TC-CLIP 304 GFLOPs/view, throughput 24 trên 1×A6000 [Paper, Table 6]. Giả định T4 fp16 chậm hơn A6000 khoảng 3–4 lần → ~6–8 view/s [Giả định]. UCF101 split 1 test = 3.783 video.

| Việc | Khối lượng | Ước lượng | Ghi chú |
|---|---|---|---|
| Eval TC-CLIP zero-shot, split 1, 2 view | 7.566 view | ≈ 0,5–1 giờ GPU | Nút thắt có thể là CPU giải mã (decord) |
| Eval cả 3 split | ≈ 22.700 view | ≈ 1,5–3 giờ | Chỉ cần cho bảng cuối, không cần mỗi ablation |
| Eval 1 view (ablation nhanh) | 3.783 view | ≈ 15–30 phút | Dùng cho quét tham số |
| Đo throughput/FLOPs | vài phút/cấu hình | < 0,2 giờ | Input giả, không cần dataset |
| Fine-tune few-shot K=2 (202 video × 50 epoch) | ≈ 10k lượt fwd+bwd | ≈ 1–2 giờ | Khả thi |
| Fine-tune few-shot K=16 (1.616 video × 50 epoch) | ≈ 81k lượt | ≈ 8–12 giờ | Gần hết hạn mức 1 tuần |
| Train zero-shot trên K400 | ≈ 240k video × 10 epoch | **không khả thi** với GPU miễn phí | → chỉ dùng checkpoint công bố |

## 3. Nhật ký sử dụng thực tế

| Tuần | Nền tảng | Giờ GPU đã dùng | Exp ID | Ghi chú |
|---|---|---|---|---|
| 1 (02/11) | Kaggle, Tesla T4 | ≥ 0,35 | E001, E002 | 0,35 h = `wall_time_s` 1275,7 của eval E002 (gồm giải mã, không gồm cài đặt/tải dữ liệu); tổng thời gian session không được ghi lại. Nguồn: `experiments/results/results_E001_E002/results/E002/wise_ft_0.0/metrics.json`. Thông lượng thực tế: 2,67 s/batch 8 video × 2 view × 16f (`log_rank0.txt`) |
| 2 (12/11) | Kaggle, Tesla T4 | ≥ 0,66 | E003 | `wall_time_s` 2382,9 của phần đo (`results_E003/results/E003/summary.json`), không gồm cài đặt; ước lượng trước là 0,5–0,8 h |
| 2 (12/11) | Kaggle, Tesla T4 | ≥ 2,46 | E004, E005 | Tổng `wall_time_s` của 25 lần chạy + 1 lần đo nhiễu (`results_E004_E005/results/E005/runs.csv`, `test_uniform_T16_nondet/metrics.json`), không gồm cài đặt/kiểm tra; ước lượng trước 2,5–4 h. Chế độ tất định: phần model chậm hơn 39% (637,2 s so với 456,8 s ở 16f) |

## 4. Hệ quả cho thiết kế nghiên cứu [Diễn giải]
- Hướng chính phải **không cần train lại trên K400**: (a) phương pháp *training-free* chèn vào checkpoint có sẵn, (b) fine-tune nhẹ (few-shot K nhỏ, hoặc chỉ vài epoch trên UCF101).
- Ablation chạy 1 view trên split 1; chỉ cấu hình cuối mới chạy đủ 3 split × 2 view.
