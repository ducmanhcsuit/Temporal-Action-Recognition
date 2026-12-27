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
| E013–E016: tái lập zero-shot 3 split (`E013_E016_zeroshot_3models_ucf_hmdb_kaggle.ipynb`), `RUNS` mặc định | X-CLIP chính thức UCF101 + HMDB51; TC-CLIP và ViFi-CLIP HMDB51; X-CLIP HF UCF101 + HMDB51 (40.786 lượt video = 2 × 11.213 + 4 × 4.590) | ≈ 4,5 giờ (gồm ≈ 0,5 h cài đặt/tải) [Giả định] | Suy từ E002: 1.275,7 s / 3.783 video ≈ 0,34 s/video ở 32 frame/video; áp cho cả 4 model, HF ×1,1. Mỗi run 3 split: UCF101 ≈ 1,06 h, HMDB51 ≈ 0,43 h. Chia được 2 session (A: E013–E015 ≈ 2,9 h; B: E016 ≈ 2,2 h) |
| E013 + E014 chạy lại UCF101 (`RERUN_UCF101=True`, tuỳ chọn) | 2 × 11.213 video | + ≈ 2,1 giờ [Giả định] | Đã có kết quả ở E002 / E002v, chỉ chạy lại khi cần cùng môi trường |
| E023–E026: GTIM + Top-K frame cho TC-CLIP (`E023_E026_gtim_topk_tcclip_kaggle.ipynb`) | Cache 3.030 video + train 6 GTIM; dev1000 ≈ 42 cấu hình; split 1 test 21 cấu hình; cost 12 cấu hình; HMDB51 9 cấu hình | ≈ 6,5–7 giờ [Giả thuyết] (session A ≈ 2,9 h: E023 + E024 dev + E025; session B ≈ 3,6 h: E024 test + E026) | Suy từ E005 (tất định): ≈ 0,025 + 0,0085 × $\bar T$ s/video. Không gắn `results_E004_E005` / `results_E006_E010` làm Input thì + ≈ 0,55 h / 0,2 h chạy lại đường uniform-input |
| E027–E029: thăm dò thứ tự / trạng thái (`E027_E029_order_state_probe_kaggle.ipynb`) | TC-CLIP + X-CLIP HF 6 biến thể × 5.313 video; cache ViFi-CLIP 5.313 video; cặp HMDB51 ≈ 300 video; SSv2 tuỳ chọn | ≈ 3,0–3,3 giờ [Giả thuyết] | TC-CLIP ≈ 0,16 s/video/biến thể (E005), X-CLIP HF ≈ 0,08 (suy từ E016). `UCF_PER_CLASS = 10` giảm ≈ 1 h |

## 3. Nhật ký sử dụng thực tế

| Tuần | Nền tảng | Giờ GPU đã dùng | Exp ID | Ghi chú |
|---|---|---|---|---|
| 1 (02/11) | Kaggle, Tesla T4 | ≥ 0,35 | E001, E002 | 0,35 h = `wall_time_s` 1275,7 của eval E002 (gồm giải mã, không gồm cài đặt/tải dữ liệu); tổng thời gian session không được ghi lại. Nguồn: `experiments/results/results_E001_E002/results/E002/wise_ft_0.0/metrics.json`. Thông lượng thực tế: 2,67 s/batch 8 video × 2 view × 16f (`log_rank0.txt`) |
| 2 (12/11) | Kaggle, Tesla T4 | ≥ 0,66 | E003 | `wall_time_s` 2382,9 của phần đo (`results_E003/results/E003/summary.json`), không gồm cài đặt; ước lượng trước là 0,5–0,8 h |
| 2 (12/11) | Kaggle, Tesla T4 | ≥ 2,46 | E004, E005 | Tổng `wall_time_s` của 25 lần chạy + 1 lần đo nhiễu (`results_E004_E005/results/E005/runs.csv`, `test_uniform_T16_nondet/metrics.json`), không gồm cài đặt/kiểm tra; ước lượng trước 2,5–4 h. Chế độ tất định: phần model chậm hơn 39% (637,2 s so với 456,8 s ở 16f) |
| 14/12 | Kaggle, Tesla T4 | ≥ 2,69 | E027, E028 (E029 bỏ qua: không có SSv2) | Tổng `wall_time` 9.698 s: E027 TC-CLIP 1.430,3 + 3.768,8 s, X-CLIP HF 1.048,9 + 2.595,8 s, cache ViFi-CLIP 183,6 + 443,2 s; E028 103,9 + 78,2 + 44,8 s (`results_E027_E029/results/E02x/*/summary.json`, `vifi_cache/*/meta.json`). Gồm giải mã, không gồm cài đặt/tải; ước lượng trước ≈ 2,45 h cho phần tương ứng (1,4 + 0,7 + 0,25 + 0,1) (tổng 3,0–3,3 h gồm cài đặt và E029) |
| 15/12 | Kaggle, Tesla T4 | ≥ 0,26 | E029, E030 | Tổng `wall_time` 941,2 s: E029 TC-CLIP 465,0 s + X-CLIP HF 371,0 s, E030 VideoMAE-B 105,2 s (`results_E027_E029/results/E029/*_ssv2_pairs/summary.json`), 1.440 video × 2 biến thể. Gồm giải mã, không gồm cài đặt/tải checkpoint; tổng thời gian session không được ghi lại. Ước lượng trước ≈ 0,22 h cho phần model (+ ≈ 0,05–0,1 h VideoMAE) |
| 18/12 | Kaggle, Tesla T4 | ≥ 4,75 | E023, E024, E026 (E025 không ghi giờ) | 17.113 s: E023 cache 531,1 + train ≈ 71 s; E024 dev-a 2.120,5 s (chỉ thời gian model, `wall_time` bị dev-b ghi đè), dev-b 3.077,1 s, test 9.958,4 s; E026 1.354,3 s (`results_E023_E026/results/E02x/*/summary.json`, `*/metrics.json`). Không gồm cài đặt/tải/E025; ước lượng trước 6,5–7 h gồm các phần đó |
| 20/12 | Máy cá nhân, RTX 5050 Laptop 8 GB (không phải Kaggle) | ≈ 1,05 | E031, E032 | E031: `wall_time` 3.647,7 s cho 5.335 video × 98 tổ hợp, gồm giải mã (`results_E031_E032/E031/meta.json`); E032 train 12 GTIM ≈ 2–3 phút. Không gồm cài đặt, chạy thử và đo latency |
| 20/12 | Máy cá nhân, RTX 5050 Laptop 8 GB (không phải Kaggle) | ≈ 2,21 | E033 | 6.434,8 s cho 5.335 video × 154 tổ hợp, gồm giải mã (`results_E033/meta.json`) + 1.522 s train 54 bộ chấm điểm (`select/wall_time.txt`). Không gồm cài đặt, chạy thử và đo latency |
| 20/12 | Máy cá nhân, RTX 5050 Laptop 8 GB (không phải Kaggle) | ≈ 1,22 | E034 | `wall_time` 4.401 s cho 90 lần train `px` (`results_E034/summary.json`), có lúc chạy chung với phép thử nhỏ của E035 |

## 4. Hệ quả cho thiết kế nghiên cứu [Diễn giải]
- Hướng chính phải **không cần train lại trên K400**: (a) phương pháp *training-free* chèn vào checkpoint có sẵn, (b) fine-tune nhẹ (few-shot K nhỏ, hoặc chỉ vài epoch trên UCF101).
- Ablation chạy 1 view trên split 1; chỉ cấu hình cuối mới chạy đủ 3 split × 2 view.
