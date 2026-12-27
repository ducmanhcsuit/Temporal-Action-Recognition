# E034 – `px` trên lớp bị giấu khi huấn luyện (chạy 20/12/2026, RTX 5050 Laptop)

Kế hoạch và tiêu chí Y1–Y3 (viết trước khi chạy, dạng *đề xuất*): `research/10_ssv2_px_tren_lop_moi.md`. Nguồn số liệu: `holdout_table.csv`, `summary.json`, `verify.txt` (tính lại bằng script độc lập). Log: dòng E034.

**Đây là phép thử gần đúng**, vẫn nằm trong 24 lớp cặp ngược chiều. Câu trả lời cho 150 lớp còn lại là E035. Backbone VideoMAE-B học SSv2 có giám sát và đã thấy cả 174 lớp; chỉ bộ chấm điểm là chưa thấy lớp bị giấu.

## Kết luận ngắn
1. **Y1 và Y2 đạt:** trên lớp chưa thấy, `px` vẫn hơn tổ hợp cố định ở cùng GFLOPs, ở cả K = 2 và K = 3.
2. **Nhưng `px` không còn hơn `motion` khi giấu cả nhóm lớp.** `motion` là chênh lệch pixel, không cần huấn luyện. Phần học thêm của `px` so với `motion` trong E033 (K = 2: +3,5 điểm) không chuyển sang nhóm lớp mới.

## 1. Kết quả (gộp đủ 1.440 video test, Top-1 174 lớp, TB 3 seed)

| Cách giấu | K | `fixed` cùng GFLOPs | `motion` | `px` lớp chưa thấy | `px` lớp đã thấy (E033) |
|---|---|---|---|---|---|
| Theo nhóm (3 nhóm, chính) | 2 | 53,49 | **58,13** | 57,11 | 61,64 |
| Theo nhóm | 3 | 68,86 | **72,01** | 71,88 | 73,52 |
| Theo cặp (12 lần, phụ) | 2 | 55,23 | 58,13 | **60,14** | 61,64 |
| Theo cặp | 3 | 70,59 | 72,01 | **72,57** | 73,52 |

`fixed` cũng được chọn lại mà không dùng lớp bị giấu.

## 2. Đối chiếu tiêu chí

| ID | Kết quả | `px` − `fixed` cùng GFLOPs [CI97,5] |
|---|---|---|
| Y1 (chính) – giấu theo nhóm | **Đạt** ở cả hai K | K = 2: +3,61 [0,98; 6,33]; K = 3: +3,01 [0,89; 5,19] |
| Y2 – giấu theo cặp | **Đạt** ở cả hai K | K = 2: +4,91 [2,46; 7,40]; K = 3: +1,98 [0,12; 3,80] |
| Y3 (mô tả) | Lợi thế ở K = 2 giảm từ +6,41 (E033) còn +3,61 khi giấu nhóm; ở K = 3 là +2,58 và +3,01 | |

Bootstrap theo lớp, CI95, khi giấu nhóm: K = 2 **[−0,15; 7,66], chứa 0**; K = 3 [0,21; 6,04]. Nghĩa là kết quả phụ thuộc vào vài lớp, chưa chắc cho lớp bất kỳ.

## 3. So với `motion` (không thuộc tiêu chí, CI95)

| | K = 2 | K = 3 |
|---|---|---|
| `px` − `motion`, giấu theo nhóm | −1,02 [−2,85; 0,79] | −0,14 [−1,67; 1,32] |
| `px` − `motion`, giấu theo cặp | +2,01 [0,18; 3,80] | +0,56 [−1,06; 2,11] |
| `motion` − `fixed` cùng GFLOPs, giấu theo nhóm | +4,63 [2,08; 7,12] | +3,15 [0,93; 5,37] |

Phép so cuối cộng chi phí của `px` cho `fixed`, nên hơi bất lợi cho `motion`.

## 4. Theo nhóm lớp (`px` − `fixed` cùng K, CI95)

| Nhóm bị giấu | K = 2 | K = 3 |
|---|---|---|
| Camera (3 cặp) | +6,94 [3,52; 10,56] | +2,04 [0,09; 4,26] |
| Dịch chuyển (5 cặp) | +2,83 [−1,06; 6,83] | +6,17 [2,83; 9,22] |
| Trạng thái và chứa đựng (4 cặp) | +2,36 [−1,81; 6,39] | −0,07 [−3,54; 3,54] |

Nhóm trạng thái và chứa đựng không cho lợi ích rõ ở mức nào. **[Diễn giải]** Cặp "lại gần / ra xa" là cặp kém nhất khi giấu theo cặp (−7,78 / −5,83).

## 5. Giới hạn
- Ba nhóm do người làm tự chia. Khi giấu nhóm, pool chỉ còn 2.055–3.567 video so với 3.895, nên một phần mức giảm có thể do ít dữ liệu hơn.
- Hàm loss giữ theo E033, vốn chọn trên pool của cả 24 lớp.
- Tập test đã được xem ở E031–E033.
- Giờ GPU 1,22 h (`wall_time` 4.401 s), có lúc chạy chung máy với phép thử nhỏ của E035.

## 6. Hệ quả [Diễn giải]
Ở E035, so với `motion` (X2) quan trọng không kém X1. Nếu `px` hơn `fixed` mà không hơn `motion`, nên dùng `motion`: đơn giản hơn và không cần huấn luyện.
