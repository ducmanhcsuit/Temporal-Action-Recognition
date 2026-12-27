# E031–E032 – Chọn đoạn thời gian theo nội dung trên SSv2 (chạy 20/12/2026, RTX 5050 Laptop)

Kế hoạch và tiêu chí V0–V5 (viết trước khi chạy, dạng *đề xuất*): `research/08_ssv2_chon_frame_theo_noi_dung.md`. Nguồn số liệu: `E032/select_table.csv`, `E032/summary.json`, `E032/verify.txt`, `E031/{meta,gflops,latency}.json`. Log: dòng E031, E032.

**Đọc trước:** backbone là VideoMAE-B đã học SSv2 **có giám sát**. Không so trực tiếp với các số zero-shot của TC-CLIP.

## Kết luận ngắn
1. **SSv2 có tín hiệu mà UCF101/HMDB51 không có.** Chọn đều mất 7,2 điểm khi giữ 4/8 đoạn và 35,2 điểm khi giữ 2/8 đoạn.
2. **GTIM học được nội dung khi ngân sách rất thấp.** Giữ 2 đoạn: 64,17 %, hơn chọn đều 16,7 điểm và hơn tổ hợp cố định tốt nhất 5,4 điểm. Giữ 4 đoạn: không hơn tổ hợp cố định.
3. **Chưa có lợi về chi phí.** Ở cùng GFLOPs, đưa ít đoạn từ đầu vào vẫn tốt hơn GTIM 9,5 điểm (K = 2) và 1,9 điểm (K = 4).

## 1. Kết quả trên test (1.440 video, Top-1 174 lớp, cắt trước block 4; model đầy đủ 82,71)

| Bộ chọn | K = 2 | K = 4 | Ghi chú |
|---|---|---|---|
| `rand` (kỳ vọng chính xác) | 42,86 | 71,31 | |
| `unif` | 47,50 | 75,49 | |
| `ends` | 33,89 | 72,36 | giữ đoạn đầu và cuối |
| `gtim_tf` | 19,79 | 60,49 | gần như luôn chọn các đoạn đầu |
| `motion` | 58,68 | 76,32 | chênh lệch pixel |
| `fixed` | 58,75 | 78,06 | đoạn {3, 5} / {0, 2, 4, 6} (đánh số từ 0), chọn trên pool |
| **`gtim_tch`** (TB 3 seed) | **64,17** | **77,43** | không nhãn |
| `gtim_sup` (chẩn đoán) | 63,59 | 78,26 | dùng nhãn pool |
| `oracle_add` (chẩn đoán) | 72,22 | 81,60 | trần của GTIM |
| `oracle_tch` (chẩn đoán) | 81,04 | 82,71 | |
| `oracle_gt` (chẩn đoán) | 89,51 | 91,53 | xem nhãn đúng khi chọn |
| *uniform-input cùng GFLOPs* | *73,61* | *79,34* | nội suy |

## 2. Đối chiếu tiêu chí

| ID | Kết quả | Căn cứ |
|---|---|---|
| V0 – pipeline đúng | **Đạt** | 82,71; dự đoán trùng 100 % với E030 |
| V1 – SSv2 cần nhiều đoạn | **Đạt** | Đầy đủ − `unif`: 7,22 [5,69; 8,82] (K = 4), 35,21 [32,78; 37,78] (K = 2) |
| V2 – có chỗ để thắng | **Đạt** | `oracle_add` − `fixed`: +3,54 [2,01; 5,14], +13,47 [11,25; 15,90] |
| V3 – training-free đủ dùng | **Đạt ở K = 2, nhưng không hơn vị trí cố định** | `motion` − `unif` +11,18 [8,26; 14,10]; `motion` − `fixed` −0,07 [−2,29; 2,29] |
| V4 (chính) – GTIM thắng nhờ nội dung | **Đạt ở K = 2, không đạt ở K = 4** | K = 2: − `unif` +16,67, − `fixed` +5,42 [CI97,5 2,89; 7,94]. K = 4: − `unif` +1,94 [CI97,5 0,12; 3,84], − `fixed` −0,63 [−2,34; 1,00] |
| V5 – có lợi ở cùng chi phí | **Không đạt** | −9,45 [−11,55; −7,36] (K = 2), −1,91 [−3,33; −0,59] (K = 4) |

## 3. GTIM có thật sự dùng nội dung?
- **Tráo lựa chọn giữa các video:** giữ nguyên các tổ hợp GTIM đã chọn nhưng gán cho video khác thì Top-1 rơi từ 64,17 xuống 49,72 (K = 2) và từ 77,43 xuống 68,10 (K = 4). Lựa chọn của GTIM gắn với từng video.
- **Không dồn vào vài lớp (K = 2):** GTIM hơn `fixed` ở 21/24 lớp; CI95 bootstrap theo lớp là [3,31; 7,45].
- **K = 4 yếu hơn:** bootstrap theo lớp của `gtim_tch` − `unif` là [−0,69; 4,38], chứa 0.

## 4. Vì sao không có lợi về chi phí
- `unif` K = 4 đạt 75,49 % cả khi cắt trước block 4 (105,0 GFLOPs) lẫn khi cắt từ đầu vào (79,8 GFLOPs). Ba block đầu xử lý đủ 8 đoạn mà gần như không đổi lại độ chính xác. **[Diễn giải]** Hai cấu hình này trùng số do ngẫu nhiên: chúng khác nhau ở 28 video, mỗi bên đúng riêng 14.
- Ở K = 2, ngay cả `oracle_add` cũng không hơn uniform-input cùng GFLOPs (−1,39 [−3,23; 0,56]). Vì vậy cải tiến bộ chấm điểm ở vị trí này không giải quyết được vấn đề. **[Diễn giải]**

## 5. Chi phí (fvcore, 1 MAC = 1 FLOP)

| Cấu hình | GFLOPs | Latency batch 8 (ms, trung vị 5 lần) |
|---|---|---|
| Đầy đủ | 180,5 | 208,0 |
| GTIM K = 4 | 105,0 | 134,4 |
| GTIM K = 2 | 73,6 | 107,4 |
| `unif` K = 4 / K = 2 | 105,0 / 73,6 | 133,3 / 109,2 |
| Ít đoạn từ đầu vào, K = 4 / K = 2 | 79,8 / 38,0 | 109,0 / 72,0 |

fp16, input giả trên GPU, không giải mã, mỗi lần 3 s warm-up + 4 s đo. **Latency batch 1 không dùng được** (các lần lặp dao động 18–49 ms). Không so latency này với T4 (E025).

## 6. Giới hạn
- Chỉ 24/174 lớp, đều là cặp ngược chiều; 1 backbone, 1 vị trí cắt.
- Pool lấy từ tập validation; pool và test có thể chung người quay (không có mã người quay để kiểm tra).
- `gtim_tf` thất bại có thể do positional embedding làm lệch các đoạn đầu. **[Giả thuyết]**

## 7. Bước tiếp theo đề xuất: E033
Chọn đoạn **ngay ở đầu vào**, trước block 1, bằng bộ chấm điểm rất nhẹ không cần chạy backbone. So với chọn đều và tổ hợp cố định ở cùng K. Đây là phép thử quyết định: nếu vẫn không hơn tổ hợp cố định thì nên dừng hướng chọn frame theo nội dung. Ước lượng ≈ 2 giờ trên máy này cho K = 3 và 4. [Giả thuyết]
