# 08 – Thử chọn đoạn thời gian theo nội dung trên SSv2 (E031–E032)

> Viết 20/12/2026, **trước khi chạy**. Tiêu chí là đề xuất, nhóm chưa chốt chính thức. [Giả thuyết]

> **Đã chạy 20/12/2026.** Kết quả: `experiments/results/results_E031_E032/E031_E032_ket_qua.md`. Nội dung bên dưới giữ nguyên như trước khi chạy.

## 1. Vì sao thử
E024/E026: trên UCF101/HMDB51 zero-shot, GTIM không hơn chọn đều. Hai khả năng: (a) hai dataset này cần quá ít thông tin thời gian (E027), (b) chọn theo nội dung vốn không có lợi. SSv2 giúp tách hai khả năng đó.

## 2. Khác gì E023–E026
| | E023–E026 | E031–E032 |
|---|---|---|
| Backbone | TC-CLIP zero-shot | VideoMAE-B fine-tune SSv2 (`MCG-NJU/videomae-base-finetuned-ssv2@e3f23b7`), đóng băng. TC-CLIP zero-shot chỉ đạt 7,85 % trên 24 lớp (E029) nên không đo được gì |
| Giao thức | Zero-shot | **Có giám sát** – không so trực tiếp được với số zero-shot |
| Đơn vị chọn | Frame (16) | Tubelet = 2 frame (8 đoạn) |
| Mục tiêu train | Logit từng frame | Đóng góp biên thật của từng đoạn, đo bằng cách chạy **mọi** tập con |

Dữ liệu: 5.335 video validation của 24 lớp cặp ngược chiều (`data/ssv2_e029`). **Test** = đúng 1.440 video của E029/E030. **Pool** = 3.895 video còn lại (train bộ chấm điểm, chọn tập con cố định). Độ chính xác tính trên đủ 174 lớp.

## 3. Thiết kế
- Giữ K ∈ {2, 4} trong 8 đoạn, cắt trước block 4 (cùng vị trí L* của E024).
- **E031:** chạy mọi tập con (28 + 70) cho từng video, nên mọi bộ chọn đều tra bảng được. `rand` là kỳ vọng chính xác trên mọi tập con.
- Bộ chọn: `unif`; `ends` (trải đều, giữ đoạn đầu và cuối); `fixed` (một tập con cố định tốt nhất, chọn trên pool, không nhãn); `motion` (chênh lệch pixel); `gtim_tf`; `oracle_tch` (tập con củng cố dự đoán của model đầy đủ nhất); `oracle_add` (top-K theo đóng góp biên, trần của GTIM); `oracle_gt` (dùng nhãn, chỉ chẩn đoán).
- **E032:** GTIM có học, cùng kiến trúc và siêu tham số E023, 3 seed, mục tiêu không nhãn (`tch`) và có nhãn (`sup`, chẩn đoán).
- **uniform-input:** cắt ngay từ đầu (trước block 1) với tập đều, so ở cùng GFLOPs bằng nội suy.

## 4. Tiêu chí (trên test, bootstrap ghép cặp)
| ID | Câu hỏi | "Đạt" khi |
|---|---|---|
| V0 | Pipeline đúng? | Top-1 174 lớp trên test lệch E030 (82,71) ≤ 0,5 điểm |
| V1 | SSv2 có cần nhiều đoạn? | Model đầy đủ − `unif` ≥ 2 điểm, CI95 > 0 ở K = 4 hoặc 2 |
| V2 | Chọn theo từng video có chỗ để thắng? | `oracle_add` − `fixed` ≥ 2 điểm, CI95 > 0 |
| V3 | Training-free đủ dùng? | `motion` hoặc `gtim_tf` − `unif` ≥ +1 điểm, CI95 > 0 |
| V4 (chính) | GTIM có học thắng nhờ **nội dung**? | `gtim_tch` − `unif` ≥ +1 điểm với CI97,5 > 0 (hiệu chỉnh cho 2 giá trị K) **và** `gtim_tch` − `fixed` có CI97,5 > 0 ở cùng K |
| V5 | Có lợi ở cùng chi phí? | `gtim_tch` − uniform-input cùng GFLOPs có CI95 > 0 |

`fixed` là đối chứng bắt buộc: nếu GTIM chỉ ngang `fixed` thì nó học **vị trí**, không phải nội dung.

## 5. Giới hạn biết trước
- Chỉ 24/174 lớp, đều là cặp ngược chiều; không đại diện cho toàn SSv2.
- Không có mã người quay trong file nhãn, nên pool và test có thể chung người quay.
- Pool lấy từ tập validation; bản `sup` dùng nhãn của pool nên chỉ là chẩn đoán.
- Chạy trên RTX 5050 Laptop 8 GB, không phải T4: GFLOPs so được với E025, latency thì không.
