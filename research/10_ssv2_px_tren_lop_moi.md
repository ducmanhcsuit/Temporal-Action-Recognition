# 10 – `px` có dùng được cho lớp chưa thấy không? (E034, E035)

> Viết 20/12/2026, **trước khi chạy**, sau khi đã biết kết quả E033. Tiêu chí là đề xuất, nhóm chưa chốt chính thức. [Giả thuyết]
>
> **E034 đã chạy 20/12/2026:** Y1, Y2 đạt, nhưng `px` không hơn `motion` khi giấu nhóm lớp → `experiments/results/results_E034/E034_ket_qua.md`. E035 chưa chạy.

## 1. Vì sao
E033: `px` hơn tổ hợp cố định ở K = 2 và 3, nhưng được huấn luyện và đánh giá trên cùng 24 lớp. Cần biết lợi thế có còn trên lớp chưa thấy.

Video của 150 lớp còn lại **không có trên máy** (kho gốc đã xóa sau khi cắt 24 lớp). Vì vậy chia làm hai bước:
- **E034 (làm ngay):** giấu một nhóm lớp trong 24 lớp khi huấn luyện, đánh giá trên nhóm đó. Chỉ là phép thử gần đúng.
- **E035 (chờ dữ liệu):** dùng nguyên `px` và tổ hợp cố định của E033, không huấn luyện lại, trên 150 lớp còn lại. Đây mới là câu trả lời chính.

## 2. E034 – giấu lớp
- Dữ liệu, bảng tra, cách huấn luyện, 3 seed: như E033. K ∈ {2, 3}. Hàm loss giữ theo lựa chọn của E033 (K = 2: ranknet, K = 3: subset); lựa chọn đó đã dùng pool của cả 24 lớp, nên có rò rỉ rất nhỏ.
- Với mỗi lần giấu: bỏ mọi video pool của nhóm bị giấu, huấn luyện `px` và chọn `fixed` trên phần còn lại, đánh giá trên video test của nhóm bị giấu. Gộp lại đủ 1.440 video test.
- **Giấu theo nhóm (chính, khó hơn)**, 3 nhóm: *camera* (3 cặp: tiến/lùi, xoay trái/phải, xoay lên/xuống), *dịch chuyển* (5 cặp: lên/xuống, đẩy, kéo, lại gần/ra xa, hai vật lại gần/ra xa), *trạng thái và chứa đựng* (4 cặp: mở/đóng, gấp/mở ra, che/bỏ che, bỏ vào/lấy ra).
- **Giấu theo cặp (phụ)**, 12 lần. Dễ hơn, vì ví dụ đẩy và kéo rất giống nhau.

| ID | "Đạt" khi |
|---|---|
| Y1 (chính) | Giấu theo nhóm: `px` − `fixed` cùng GFLOPs có CI97,5 > 0 (hiệu chỉnh cho 2 giá trị K), ở ít nhất một K |
| Y2 | Như Y1 với giấu theo cặp |
| Y3 (mô tả) | Phần lợi thế của E033 còn giữ được khi giấu lớp |

Không quy tắc dừng: E034 chỉ là phép thử gần đúng.

## 3. E035 – 150 lớp còn lại
- **Cập nhật 20/12 (trước khi chạy E035, tiêu chí không đổi):** chạy trên Kaggle T4 bằng `experiments/notebooks/E035_px_150_lop_ssv2_kaggle.ipynb`, đọc kho SSv2 có sẵn ở đó. X0 chạy ngay trong notebook; không đạt thì notebook dừng.
- Tối đa 60 video validation mỗi lớp (như E029), chọn bằng `random.Random(0)` trên danh sách id đã sắp xếp của các video có trên đĩa.
- Cấu hình: đầy đủ, `unif`, `fixed`, `motion`, `px` (3 seed) ở K = 2, 3, 4. Top-1 trên 174 lớp.

| ID | "Đạt" khi |
|---|---|
| X0 | Chạy lại trên 1.440 video của E033: dự đoán trùng ≥ 99 % với bảng E033 ở mọi cấu hình |
| X1 (chính) | `px` − `fixed` cùng GFLOPs có CI97,5 > 0 theo video **và** CI95 > 0 khi bootstrap theo lớp, ở K = 2 hoặc K = 3 |
| X2 | `px` − `motion` có CI95 > 0 ở cùng K đó |

**Quy tắc:** X1 không đạt ở cả hai K → chỉ khẳng định cho 24 lớp cặp ngược chiều, không fine-tune backbone.
