# 02 – Câu hỏi nghiên cứu (bản tinh chỉnh sau khảo sát lần 1, 03/11/2026)

Câu hỏi gốc của đề tài: *Có thể chọn, cắt hoặc gộp thông tin thời gian một cách tiến trình qua các lớp để tăng hiệu quả nhận dạng hành động mà không làm giảm đáng kể độ chính xác không?*

| RQ | Câu hỏi (bản tinh chỉnh) | Thay đổi so với bản gốc & lý do | Thí nghiệm |
|---|---|---|---|
| **RQ1** | Trong mô hình CLIP-video (TC-CLIP, ViFi-CLIP), độ tương đồng giữa các frame thay đổi thế nào **theo độ sâu lớp** trên UCF101 và HMDB51? Bao nhiêu % frame ở mỗi lớp có thể bỏ mà dự đoán cuối gần như không đổi? | Bản gốc hỏi chung "bao nhiêu dư thừa" → đo cụ thể theo lớp, vì đây là căn cứ cho lịch giảm (RQ2) | E004 |
| **RQ2** | Bắt đầu giảm ở lớp nào và với lịch nào (giảm sớm/muộn, theo bậc/tuyến tính) thì tốt nhất ở cùng ngân sách GFLOPs? | Giữ; phải so với các lịch đã có (TempMe: gộp ở lớp 9–11; Pollard & Wray: lịch hằng/giảm/tăng) | E006, A-abl |
| **RQ3** | Hàm điểm quan trọng nào (ngẫu nhiên, dư thừa thời gian kiểu STA, độ lệch so với trung bình video, attention có sẵn của TC-CLIP) chọn frame tốt nhất? Có hàm nào **thắng được cắt ngẫu nhiên** một cách ổn định không? | Thêm yêu cầu thắng random – vì LITE báo đa số phương pháp không hơn random | E006, A-abl |
| **RQ4** | Cắt (prune) hay gộp (merge) frame giữ độ chính xác tốt hơn, ở mức giảm vừa và mạnh? | Bản gốc gộp chung trong RQ4; tách ra để so sánh trực tiếp | E006 vs E007 |
| **RQ5** | Trade-off Top-1 – GFLOPs – throughput đo thật – số token giữ lại: giảm FLOPs có chuyển thành tăng throughput trên GPU thật không (overhead gather/merge, batch nhỏ)? | Giữ; nhấn mạnh FLOPs lý thuyết ≠ thời gian chạy | E003, E009 |
| **RQ6** | Context tokens của TC-CLIP có giúp mô hình **chịu được** giảm frame ở lớp sâu tốt hơn mô hình frame-wise (ViFi-CLIP) không? Giữ seed token của frame bị cắt trong bước tạo context có bù được mất mát không? | **RQ mới** – đây là điểm khác biệt kỹ thuật tiềm năng duy nhất so với TempMe/STA/vid-TLDR (xem 04) | E008 |
| **RQ7** | Kết quả có tổng quát sang HMDB51 (zero-shot, cùng checkpoint), sang giao thức few-shot, và sang ViFi-CLIP không? | Thay RQ6 gốc; thu hẹp theo khả năng GPU (không có SSv2 fully-supervised) | E010+ |

**Thứ tự ưu tiên:** RQ1 → RQ5 (đo baseline) → RQ2/RQ3/RQ4 → RQ6 → RQ7. RQ6 quyết định có đóng góp mới hay không; nếu RQ6 âm tính, đề tài chuyển sang hướng phân tích thực nghiệm (xem `04_research_gaps.md` §4).
