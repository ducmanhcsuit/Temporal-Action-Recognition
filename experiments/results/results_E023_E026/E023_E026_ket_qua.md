# E023–E026 – Kết quả GTIM + chọn Top-K frame cho TC-CLIP (chạy 18/12/2026, Kaggle T4)

Nguồn số liệu: `results/E023/train_summary.json`, `results/E024/{dev,test}_analysis/gtim_table.csv`, `results/E024/analysis_ucf101/analysis.csv`, `results/E024/test_analysis/gtim_cost.csv`, `results/E026/gtim_analysis*/gtim_table.csv`. Dòng tương ứng: E023–E026 trong `experiments/experiment_log.csv`. Tiêu chí G1–G5 ghi trong header notebook `E023_E026_gtim_topk_tcclip_kaggle.ipynb` trước khi chạy, dưới dạng *đề xuất*.

Số trong ngoặc vuông là CI95 bootstrap ghép cặp theo video. So sánh bội **chưa hiệu chỉnh**.

## Kết luận ngắn
1. **GTIM không hơn chọn frame đều.** Trên UCF101 test, `gtim_tch` kém `unif` ở mọi tỉ lệ giữ, và kém rõ ở ρ = 0,25 (−2,25 điểm [−3,20; −1,32]). HMDB51 cho cùng chiều (−1,76 [−3,46; −0,26]).
2. **Mục tiêu huấn luyện có trần thấp.** Trên dev, chọn frame theo chính mục tiêu đó (`oracle_tch`) chỉ đưa Top-1 về gần mức 16 frame (79,4–79,8 so với 79,9).
3. **Cắt frame giảm được GFLOPs và latency, không giảm bộ nhớ đỉnh.** Lợi ích này đến từ việc cắt frame, `unif` có cùng chi phí.

## 1. Đối chiếu tiêu chí

| ID | Kết quả | Căn cứ |
|---|---|---|
| G1 – có tín hiệu độ quan trọng frame | **Chỉ đạt trên giấy, không vững** | Vế Top-1 đạt nhờ `gtim_tf` ở ρ = 0,5 (+0,69 [0,04; 1,34] so với `rand`); vế overlap@K đạt nhờ `gtim_tch`. Không bộ điểm nào đạt cả hai vế. `unif` cũng hơn `rand` đúng +0,69 |
| G2 – GTIM hơn Uniform Selection | **Không đạt** | `gtim_tch` − `unif` = −0,29 (ρ = 0,5) và −2,25 (ρ = 0,25) |
| G3 – giảm chi phí | **Đạt một phần** | GFLOPs, latency và overhead đạt; bộ nhớ đỉnh không giảm (2,62 GB ở mọi ρ) |
| G4 – giữ được độ chính xác | **Đạt** ở ρ = 0,9 / 0,75 / 0,5 theo điểm ước lượng | 0,00 / −0,40 / −0,42 so với 16 frame. `unif` làm được bằng hoặc tốt hơn (+0,40 / −0,13 / −0,13) |
| G5 – phụ thuộc vị trí chèn, tỉ lệ | Mô tả | Mục 4 |

## 2. E024 – UCF101 split 1 test (3.783 video), cắt trước block 4, Top-1 %

16 frame (`none`): **80,70**.

| ρ (số frame) | `unif` | `rand` | `gtim_tf` | `gtim_tch` | `gtim_tch` − `unif` | `gtim_tch` − uniform-input cùng GFLOPs |
|---|---|---|---|---|---|---|
| 0,9 (15) | 81,10 | 80,70 | 81,10 | 80,70 | −0,40 [−1,03; 0,24] | +0,07 [−0,48; 0,61] |
| 0,75 (12) | 80,57 | 80,57 | 81,23 | 80,31 | −0,26 [−0,95; 0,45] | −0,12 [−0,78; 0,53] |
| 0,5 (8) | 80,57 | 79,88 ± 0,08 | 80,57 | 80,28 | −0,29 [−1,11; 0,53] | −0,37 [−1,11; 0,38] |
| 0,25 (4) | 79,75 | 78,49 ± 0,25 | 78,14 | 77,50 | **−2,25 [−3,20; −1,32]** | **−3,45 [−4,38; −2,60]** |

`rand` có 3 seed ở ρ ≤ 0,5 và 1 seed ở ρ > 0,5.

- Ở ρ = 0,25, `gtim_tch` còn kém cả `rand` (−0,99 [−1,80; −0,23]).
- Điểm sáng duy nhất là `gtim_tf` ở ρ = 0,75: +0,80 [0,17; 1,46] so với uniform-input. So với `unif` thì CI95 chứa 0 (+0,66 [−0,05; 1,32]), và đây là 1 trong nhiều phép so sánh, nên không coi là phát hiện. **[Diễn giải]**

## 3. E026 – Chuyển sang HMDB51 split 1 (1.530 video), Top-1 %, nhãn repo

16 frame: **51,76**.

| ρ | `unif` | `rand` (1 seed) | `gtim_tf` | `gtim_tch` | `gtim_tch` − `unif` |
|---|---|---|---|---|---|
| 0,5 | 52,61 | 52,88 | 51,63 | 51,90 | −0,72 [−2,03; 0,78] |
| 0,25 | 52,29 | 51,90 | 49,15 | 50,52 | **−1,76 [−3,46; −0,26]** |

Với nhãn đã sửa, kết luận không đổi (ρ = 0,25: −2,09 [−3,79; −0,46]).

## 4. Vì sao GTIM không hiệu quả

**Bộ chấm điểm gần như không dự đoán được độ hữu ích của frame (E023).** Trên 303 video giữ lại, tương quan Spearman với mục tiêu chỉ 0,049 ở lớp 4 và 0,095 ở lớp 7. Overlap@8 là 0,525, so với `unif` 0,505 và `rand` 0,496. Bản dùng nhãn thật (`sup`) cũng không khá hơn.

**Mục tiêu có trần thấp (dev1000, cắt trước block 4, `none` = 79,9).**

| ρ | `unif` | `gtim_tch` | `oracle_tch` (trần của mục tiêu) | `oracle_gt` (dùng nhãn thật) |
|---|---|---|---|---|
| 0,5 | 78,3 | 78,2 | 79,8 | 85,9 |
| 0,25 | 77,0 | 78,4 | 79,4 | 87,1 |

- `oracle_tch` chọn frame củng cố dự đoán sẵn có của mô hình, nên khó vượt 16 frame. Trên test, `unif` ở ρ = 0,5 đã chỉ kém 16 frame 0,13 điểm, gần như không còn chỗ để cải thiện. **[Diễn giải]**
- `oracle_gt` cao vì được xem nhãn đúng khi chọn frame. Nó không phải mức mà một phương pháp zero-shot có thể đạt. **[Diễn giải]**

**Vị trí chèn (dev, TB 3 tỉ lệ 0,75 / 0,5 / 0,25):** `gtim_tch` đạt 78,07 / 78,73 / 78,50 ở lớp 2 / 4 / 7; `unif` đạt 77,80 / 78,00 / 77,80. Quy tắc đặt trước chọn lớp 4.

**Dev và test ngược nhau ở ρ = 0,25:** `gtim_tch` − `unif` là +1,4 [−0,5; 3,3] trên dev nhưng −2,25 trên test. 821/1000 video dev có chung (lớp, nhóm quay) với pool train GTIM, còn test thì không có video nào. Tách dev theo tiêu chí này không cho kết quả rõ ràng (chung nhóm: +1,58 [−0,49; 3,78]; khác nhóm: +0,56 [−3,35; 4,47], n = 179), nên **chưa xác định được nguyên nhân**. Tập giữ lại của E023 cũng chia ngẫu nhiên theo video, không theo nhóm, nên overlap@K có thể lạc quan.

## 5. E025 – Chi phí phần ảnh (fp16, input giả trên GPU, không giải mã, 10 vòng warm-up, 50 vòng × 3)

Quy ước fvcore: 1 MAC = 1 FLOP.

| Cấu hình | GFLOPs ảnh | GFLOPs toàn model | Throughput b8 (view/s) | Latency b1 (ms) | Bộ nhớ đỉnh b8 (GB) |
|---|---|---|---|---|---|
| `none` | 300,32 | 422,25 | 9,20 | 102,35 | 2,62 |
| GTIM ρ = 1,0 (overhead) | 300,33 | 422,25 | 9,30 | 103,20 (+0,83 %) | 2,62 |
| GTIM ρ = 0,9 | 286,06 | 407,98 | 9,71 | 99,80 | 2,62 |
| GTIM ρ = 0,75 | 243,89 | 365,82 | 11,60 | 84,89 | 2,62 |
| GTIM ρ = 0,5 | 188,83 | 310,76 | 15,29 | 65,19 (−36 %) | 2,62 |
| GTIM ρ = 0,25 | 134,74 | 256,67 | 21,63 | 47,17 (−54 %) | 2,62 |

- Bộ nhớ đỉnh không giảm vì các block 1–3 vẫn xử lý đủ 16 frame. **[Diễn giải]** E009 đo 1,45 GB khi cắt trước block 2 ở ρ = 0,25.
- Latency ở trên chỉ tính phần ảnh. Text encoder cố định 121,93 GFLOPs nên mức tiết kiệm toàn model nhỏ hơn.

## 6. Kiểm tra độ tin cậy
- Tính lại Top-1 và hiệu ghép cặp từ `preds.pkl` bằng script riêng: Top-1 khớp `gtim_table.csv`, các CI95 lệch không đáng kể do seed bootstrap khác. Bootstrap theo nhóm quay (lớp, nhóm) cho cùng kết luận ở ρ = 0,5 và 0,25.
- UCF101: logits của `none` trùng từng bit với E005, E006 và E027; `G_L4_r0.25_unif` trùng từng bit với E006.
- HMDB51: 1/1.530 video có logits khác E010 và E027, Top-1 không đổi. Nguyên nhân chưa kiểm tra.
- Giờ GPU: ≥ 4,75 giờ T4 (không gồm cài đặt, tải dữ liệu và E025).

## 7. Đề xuất [Diễn giải]
- **Dừng tinh chỉnh bộ chấm điểm frame** cho zero-shot UCF101/HMDB51. E006 (training-free) và E024 (có học) cùng cho kết quả âm tính.
- Viết E006 + E024 + E027 thành một phần phân tích: chọn đều là baseline khó vượt, vì hai dataset này cần rất ít thông tin thời gian.
- Nếu muốn tiếp tục chọn frame theo nội dung, cần dữ liệu nhạy thời gian (SSv2), tức phương án (b) hoặc (c) trong mục 10 của `reports/biweekly/report_02.md`.
