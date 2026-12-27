# 09 – Chọn đoạn ngay từ đầu vào trên SSv2 (E033)

> Viết 20/12/2026, **trước khi chạy**, sau khi đã biết kết quả E031–E032. Tiêu chí là đề xuất, nhóm chưa chốt chính thức. [Giả thuyết]
>
> **Đã chạy 20/12/2026:** W2 đạt ở K = 2 và 3, W4 không đạt → `experiments/results/results_E033/E033_ket_qua.md`.

## 1. Vì sao
E032: GTIM học được nội dung (K = 2) nhưng thua cách đưa ít đoạn từ đầu ở cùng GFLOPs, vì 3 block đầu vẫn xử lý đủ 8 đoạn. E033 bỏ hẳn phần lãng phí đó: chọn đoạn **trước block 1**.

## 2. Thiết kế
- Backbone, dữ liệu, chia pool/test, Top-1 174 lớp: y hệt E031. Cùng một tập test đã được xem ở E031–E032, nên các đối chứng (`fixed`, `unif`) không còn "mù" hoàn toàn.
- K ∈ {2, 3, 4} trong 8 đoạn; chạy mọi tập con (28 + 56 + 70).
- Bộ chấm điểm:
  - **`px` (chính):** CNN 3 tầng trên ảnh 56×56 (2 frame + chênh lệch với frame trước), thêm embedding vị trí, đầu ra qua GTIM. Không chạy backbone.
  - `emb`: GTIM trên patch embedding (cần embed đủ 8 đoạn).
  - `b4*` (chẩn đoán): GTIM trên đặc trưng block 4 của E031. Không hợp lệ về chi phí, chỉ cho biết bộ chấm điểm mạnh hơn thì được bao nhiêu.
  - `motion`: chênh lệch pixel, không huấn luyện.
- Mục tiêu không nhãn (`tch`) như E032, 3 seed. Hai hàm loss (RankNet; kỳ vọng log p trên phân phối softmax của các tập con), **chọn trên phần giữ lại của pool**, không nhìn test.
- GFLOPs tính cả bộ chấm điểm, và chỉ embed các đoạn được giữ.

## 3. Tiêu chí (trên test, bootstrap ghép cặp)
| ID | Câu hỏi | "Đạt" khi |
|---|---|---|
| W0 | Pipeline đúng? | Dự đoán của `unif` K = 2, 3, 4 trùng ≥ 99 % với uniform-input của E031 |
| W1 | Có chỗ để thắng? | `oracle_add` − `fixed` ≥ 2 điểm, CI95 > 0 |
| W2 (chính) | Chọn theo nội dung có lợi ở cùng chi phí? | `px` − `unif` ≥ +1 điểm **và** `px` − `fixed` nội suy ở cùng GFLOPs > 0, cả hai có CI98,33 > 0 (hiệu chỉnh cho 3 giá trị K), ở ít nhất một K |
| W3 | Dùng nội dung thật? | `px` − (chính các lựa chọn đó tráo giữa các video) có CI95 > 0 |
| W4 | Overhead nhỏ? | Bộ chấm điểm ≤ 1 % GFLOPs; latency batch 8 tăng ≤ 3 % |

**Quy tắc dừng:** W2 không đạt ở mọi K → dừng hướng chọn frame theo nội dung với thiết lập này.

## 4. Giới hạn biết trước
- Bộ chấm điểm phải nhìn đủ 16 frame, nên **không tiết kiệm thời gian giải mã**; chọn đều thì có.
- Các giới hạn khác như `research/08` §5.
