# 03 – Giả thuyết nghiên cứu

> Tất cả là **[Giả thuyết]** – chưa có bằng chứng thực nghiệm. Ngưỡng số là *mục tiêu kiểm tra* đặt trước khi chạy, không phải kết quả dự đoán chắc chắn. Không chỉnh ngưỡng sau khi thấy kết quả; nếu đổi, ghi lý do vào nhật ký quyết định.

| ID | RQ | Giả thuyết | Bác bỏ nếu | Thí nghiệm |
|---|---|---|---|---|
| H1 | RQ1 | Cosine trung bình giữa CLS của 2 frame liền kề **tăng theo độ sâu** trong TC-CLIP trên UCF101 (lớp 12 cao hơn lớp 1). | Đường cong không tăng hoặc dao động trong khoảng sai số giữa các video | E004 |
| H2 | RQ2, RQ4 | Ở mức giảm ≈ 40% GFLOPs, giảm tiến trình bên trong mạng giữ Top-1 trong vòng **1 điểm** của mô hình đủ 16 frame **và** hơn uniform-input (ít frame từ đầu) cùng GFLOPs ≥ **1 điểm**. | Thua hoặc ngang uniform-input (chênh < độ lệch giữa các split) | E005, E006, E007 |
| H3 | RQ3 | Hàm điểm dựa trên dư thừa thời gian hơn cắt ngẫu nhiên ≥ **0,5 điểm** ở cùng lịch. | Chênh lệch < std của random qua 3 seed | E006 |
| H4 | RQ2 | Giảm ở lớp sâu (bắt đầu ≥ lớp 7) hại ít hơn giảm sớm (từ lớp 2–4) ở cùng $\sum T_l$. | Ngược lại hoặc không khác biệt | A-abl |
| H5 | RQ4 | Ở mức giảm mạnh (≤ 4 temporal token ở các lớp cuối), gộp tốt hơn cắt. | Cắt ≥ gộp | E006 vs E007 |
| H6 | RQ6 | TC-CLIP mất ít Top-1 hơn ViFi-CLIP dưới cùng lịch giảm; giữ seed token của frame bị cắt trong context làm mất ít hơn nữa. | Mức mất ngang nhau, hoặc giữ seed token không giúp | E008 |
| H7 | RQ7 | Xếp hạng các phương pháp trên HMDB51 giống trên UCF101. | Xếp hạng đảo | E010 |

**Giả thuyết không (H0) chung:** giảm temporal token bên trong mạng không tốt hơn việc đơn giản dùng ít frame hơn ở đầu vào. Nếu H0 không bị bác bỏ → đó là kết quả âm tính phải báo cáo trung thực, và là dữ kiện cho hướng "phân tích thực nghiệm".

**Rủi ro diễn giải:** UCF101 thiên về ngoại cảnh (appearance-biased) [Diễn giải, cần dẫn nguồn ở Tuần 1] → giảm frame có thể ít hại *vì dataset dễ*, không phải vì phương pháp tốt. Vì vậy H7 (HMDB51) và đối chứng uniform-input là bắt buộc.
