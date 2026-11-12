# 06 – Lộ trình nghiên cứu

> Mốc giả định: Tuần 1 = 02/11–08/11/2026 (đổi nếu nhóm bắt đầu ngày khác). Báo cáo 2 tuần: **#01 ngày 15/11**, **#02 ngày 29/11**. Bắt đầu proposal: **30/11**.
> M = Trương Đức Mạnh (phụ trách kỹ thuật/môi trường) · T = Nguyễn Thị Ái Trâm (phụ trách tài liệu/phân tích). Cả hai đều đọc paper và chạy thí nghiệm; "phụ trách" = người chịu trách nhiệm nghiệm thu.

```mermaid
gantt
    title 4 tuần đầu
    dateFormat YYYY-MM-DD
    axisFormat %d/%m
    section Tuần 1 – Tài liệu
    Gặp cô, chốt giao thức + GPU        :w1a, 2026-11-03, 3d
    Đọc full text 10 paper lõi          :w1b, 2026-11-02, 7d
    Môi trường TC-CLIP (E001)            :w1c, 2026-11-04, 4d
    UCF101 + kiểm tra split (E001)       :w1d, 2026-11-04, 3d
    section Tuần 2 – Baseline
    Tái lập zero-shot (E002)             :w2a, 2026-11-09, 4d
    FLOPs/throughput (E003)              :w2b, 2026-11-11, 2d
    Phân tích dư thừa theo lớp (E004)    :w2c, 2026-11-11, 4d
    Uniform-input baseline (E005)        :w2d, 2026-11-12, 3d
    Báo cáo #01                          :milestone, r1, 2026-11-15, 0d
    section Tuần 3 – Phương pháp
    Candidate A training-free (E006)     :w3a, 2026-11-16, 5d
    Candidate B (E007)                   :w3b, 2026-11-18, 5d
    section Tuần 4 – Kiểm chứng
    A+ và ViFi-CLIP (E008)               :w4a, 2026-11-23, 4d
    Throughput cấu hình tốt nhất (E009)  :w4b, 2026-11-25, 2d
    HMDB51 zero-shot (E010)              :w4c, 2026-11-25, 3d
    Báo cáo #02 + quyết định             :milestone, r2, 2026-11-29, 0d
```

## 1. Danh sách thí nghiệm

| ID | RQ | Mục đích | Phụ trách | Tuần | GPU (ước lượng) |
|---|---|---|---|---|---|
| E001 | – | Môi trường + toàn vẹn dữ liệu (13.320 video; split 1 test 3.783) | M (env), T (data) | 1 | < 1 h |
| E002 | – | Tái lập TC-CLIP zero-shot K400→UCF101 split 1, 16f, 2×1 view | M | 2 | ≈ 1 h |
| E003 | RQ5 | GFLOPs (fvcore), params, throughput, peak memory: TC-CLIP, CLIP frame-mean | M | 2 | < 0,5 h |
| E004 | RQ1 | Cosine CLS/patch giữa frame liền kề theo từng lớp; split 1, 1 view | T | 2 | ≈ 0,5–1 h |
| E005 | RQ5 | Đường Top-1–GFLOPs khi đưa ít frame từ đầu: $T \in \{4,6,8,12,16\}$ | T | 2 | ≈ 1,5 h |
| E006 | RQ2–4 | Candidate A training-free: $\mathcal{S}$ × $\rho$ × hàm điểm – quét lưới trên **dev set** (1.000 video từ train split 1), chỉ cấu hình đã chốt mới chạy test split 1 | M | 3 | ≈ 3–5 h |
| E007 | RQ4 | Candidate B (sim theo CLS, theo vị trí) – cùng quy trình dev → test | T | 3–4 | ≈ 2–4 h |
| E008 | RQ6 | A+ vs A trên TC-CLIP; cùng lịch trên ViFi-CLIP (checkpoint zero-shot K400 – [chưa xác minh] có công bố) | M | 4 | ≈ 3 h |
| E009 | RQ5 | Throughput đo thật cho 3–5 cấu hình tốt nhất | M | 4 | < 0,5 h |
| E010 | RQ7 | HMDB51 zero-shot với cấu hình tốt nhất (cùng checkpoint) | T | 4 (hoặc 5) | ≈ 1 h |
| E011 | RQ7 | Tải + kiểm tra HMDB51; TC-CLIP zero-shot HMDB51 split 1 (tham chiếu 54,2) để kiểm tra pipeline | M | 1–2 | ≈ 0,5 h |
| E012 | RQ6–7 | Baseline ViFi-CLIP zero-shot (UCF101 + HMDB51 split 1; 16f và 32f; CLIP gốc làm mức sàn), điều kiện trước của E008. Checkpoint phải tải tay từ SharePoint | M | 1–2 | ≈ 1,5 h |

Tổng Tuần 3–4 ≈ 12–16 giờ GPU → vừa hạn mức Kaggle nếu chạy 1 view và dùng lưới thu gọn. [Ước lượng, chưa xác minh]

## 2. Kế hoạch 4 tuần, sản phẩm và tiêu chí nghiệm thu

### Tuần 1 – Tài liệu và hiểu bài toán
| Việc | Ai | Sản phẩm | Tiêu chí nghiệm thu |
|---|---|---|---|
| Gặp cô, hỏi câu ở `reports/supervisor_feedback/2026-11_questions.md` | M + T | Biên bản trong cùng file | Đã chốt: giao thức đánh giá, GPU, venue mục tiêu, ngôn ngữ báo cáo |
| Đọc full text TC-CLIP (lượt 3) + đọc code phần visual encoder có TC | M | Cập nhật `paper_notes/2024_ECCV_TC-CLIP.md` §12 + sơ đồ luồng tensor (shape mỗi bước) | Vẽ được luồng tensor từ input $[B,T,3,224,224]$ đến logit; chỉ ra đúng chỗ chèn hook giảm frame |
| Đọc full text TempMe, STA, Pollard & Wray | M | 3 paper notes đầy đủ 12 mục | Mỗi note có ≥ 1 bảng số chép kèm số Table |
| Đọc full text ToMe, vid-TLDR, RLT, LITE, STTS, ViFi-CLIP | T | 6 paper notes | Như trên; ghi rõ code có công bố không |
| Hoàn thiện `literature_matrix.csv` + kiểm tra `bibliography.bib` | T | CSV (hiện 63 dòng ở mức abstract) | Mọi dòng P0/P1 được xác minh lại từ full text; cột `verified` ghi rõ mức xác minh |
| Tìm kiếm bổ sung theo `00_research_overview.md` §4 | T | Thêm dòng vào matrix | Ghi số kết quả mỗi truy vấn + ngày tìm |
| E001 – môi trường | M | `project/environment.md` §3 điền đủ; `pip freeze` | `python -c "import ..."` chạy được; forward 1 batch giả qua TC-CLIP không lỗi |
| E001 – dữ liệu | T | `project/dataset.md` §4 | Đếm đúng 13.320 video, 101 lớp; split 1 test 3.783 khớp `val1.txt` |

### Tuần 2 – Tái lập baseline
| Việc | Ai | Sản phẩm | Tiêu chí nghiệm thu |
|---|---|---|---|
| E002 | M | Dòng log + `results/E002/preds.pkl` | Top-1 split 1 lệch ≤ 2 điểm so với 80,4 (TB 3 split của paper), **hoặc** giải thích được nguyên nhân (wise_ft, số view, decode) |
| E003 | M | Bảng GFLOPs/throughput/memory | fvcore GFLOPs TC-CLIP trong ±5% của 304; ghi đủ điều kiện đo theo `project/reproducibility.md` §4 |
| E004 | T | Biểu đồ cosine theo lớp + notebook | Có đường trung bình ± std qua video; ghi nhận xét H1 bị bác bỏ hay không |
| E005 | T | Biểu đồ Top-1 vs GFLOPs (đường uniform-input) | ≥ 5 điểm; random-input 3 seed |
| Báo cáo #01 | M + T | `reports/biweekly/report_01.md` | Theo template; mọi số có Exp ID |

### Tuần 3 – Thiết kế và cài đặt phương pháp
| Việc | Ai | Sản phẩm | Tiêu chí nghiệm thu |
|---|---|---|---|
| Hook giảm frame dùng chung (A, B) | M | `experiments/scripts/temporal_reduce.py` + 1 self-check | Với $\rho = 1$ cho kết quả **trùng bit** (hoặc sai khác < 0,1 điểm) với E002; GFLOPs khớp công thức `01` §3 |
| E006 (A) | M | Bảng + điểm trên biểu đồ E005 | Lưới thu gọn ≥ 12 cấu hình; random ≥ 3 seed |
| E007 (B) | T | Như trên | ≥ 6 cấu hình |
| Cập nhật `05_methodology.md` theo những gì đã cài | M + T | diff | Công thức trong doc = code |

### Tuần 4 – Kiểm chứng ban đầu
| Việc | Ai | Sản phẩm | Tiêu chí nghiệm thu |
|---|---|---|---|
| E008 (A+, ViFi-CLIP) | M | Bảng so sánh | Cùng lịch, cùng GFLOPs |
| E009 | M | Bảng throughput | 3 lần đo, std < 5% |
| E010 | T | Bảng HMDB51 | Cùng cấu hình E006–E008 tốt nhất |
| Cập nhật `04_research_gaps.md` bằng số đo | T | diff | Mỗi ô "Potential Improvement" có bằng chứng hoặc ghi "chưa có" |
| Báo cáo #02 + dàn ý proposal | M + T | `report_02.md`, `proposal/outline.md` | Có mục "Quyết định Go/Pivot" theo §3 |

## 3. Cổng quyết định cuối Tuần 4 (không ép kết luận dương tính)

| Kết quả quan sát | Quyết định |
|---|---|
| Có cấu hình A/B/A+ hơn uniform-input cùng GFLOPs ≥ 1 điểm (vượt std seed) **và** A+ > A rõ ràng | **Go** – proposal theo hướng phương pháp "context-preserving progressive temporal reduction" (G1) |
| Giảm trong mạng tốt hơn uniform-input nhưng hàm điểm không hơn random, hoặc A+ ≈ A | **Pivot nhẹ** – proposal theo Alt-1 (phân tích thực nghiệm G2 + G3), giữ A/B làm đối tượng phân tích |
| Giảm trong mạng không hơn uniform-input (H0 đứng) | **Pivot** – báo cáo kết quả âm tính; cân nhắc Alt-2 hoặc dataset nhạy thời gian hơn; hỏi ý kiến cô |
| E002 không tái lập được sau 1 tuần sửa | Chuyển baseline chính sang ViFi-CLIP hoặc CLIP frame-mean; TC-CLIP thành phần mở rộng |

## 4. Sau Tuần 4
- Tuần 5–8: proposal (`proposal/`), thí nghiệm đầy đủ (3 split × 2 view), ablation, few-shot fine-tune nhẹ.
- Khi có kết quả hứa hẹn: bắt đầu `paper/manuscript.md`; chọn venue với cô; lịch chi tiết lập lại dựa trên hạn nộp thật.

## 5. Rủi ro và giảm thiểu

| Rủi ro | Khả năng | Ảnh hưởng | Giảm thiểu |
|---|---|---|---|
| Không dựng được môi trường TC-CLIP (mmcv-full 1.7, Apex, PyTorch 1.13) trên Kaggle | Trung bình | Cao | Thay Apex bằng `torch.cuda.amp`; thay pipeline mmcv bằng decord + torchvision; giới hạn 4 ngày, quá hạn → baseline ViFi-CLIP/CLIP |
| Hết hạn mức GPU miễn phí | Cao | Trung bình | 1 view, split 1, lưới thu gọn; cache frame đã giải mã; hỏi GPU lab |
| Tính mới không đủ (TempMe/STA/vid-TLDR) | **Cao** | Cao | RQ6/A+ là điểm khác biệt; dự phòng Alt-1; tìm kiếm "cited by" định kỳ |
| UCF101 quá dễ → mọi phương pháp, kể cả random, đều tốt | Cao | Cao | Đối chứng uniform/random bắt buộc; thêm HMDB51; đề xuất SSv2 few-shot nếu có checkpoint |
| FLOPs giảm nhưng throughput không tăng | Trung bình | Trung bình | Lịch tĩnh (A, B) trước; đo E009 sớm; báo cáo trung thực |
| Overfit siêu tham số trên tập test | Trung bình | Cao | Giao thức zero-shot không dùng train split của UCF101 → lấy 1.000 video (phân tầng theo lớp) từ train split 1 làm **dev set** để chọn lịch/ngưỡng; test split chỉ dùng cho cấu hình đã chốt |
| Lệch kết quả tái lập | Trung bình | Trung bình | Kiểm tra wise_ft, số view, decode; ghi rõ trong báo cáo |
| Trùng lịch học/thi | Trung bình | Trung bình | Báo trước trong báo cáo 2 tuần; giảm phạm vi thay vì trễ báo cáo |
