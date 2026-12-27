# E033 – Chọn đoạn ngay từ đầu vào trên SSv2 (chạy 20/12/2026, RTX 5050 Laptop)

Kế hoạch và tiêu chí W0–W4 (viết trước khi chạy, dạng *đề xuất*): `research/09_ssv2_chon_tu_dau_vao.md`. Nguồn số liệu: `select/select_table.csv`, `select/summary.json`, `{meta,gflops,latency,decode_cost}.json`, `verify.txt` (tính lại bằng script độc lập). Log: dòng E033.

**Đọc trước:** backbone VideoMAE-B học SSv2 **có giám sát**, đóng băng; 24/174 lớp. Không so với số zero-shot của TC-CLIP.

## Kết luận ngắn
1. **Tiêu chí chính W2 đạt ở K = 2 và K = 3, không đạt ở K = 4.** Ở cùng GFLOPs, `px` hơn tổ hợp cố định tốt nhất 6,4 điểm (K = 2) và 2,6 điểm (K = 3). Quy tắc dừng **không** kích hoạt.
2. **Lợi thế theo GFLOPs chưa thành lợi thế thời gian.** Ở cùng latency GPU, chỉ K = 2 còn hơn rõ (+4,2); K = 3 không còn (+0,5, CI chứa 0). Tính cả giải mã thì `fixed` giữ nhiều đoạn hơn vừa nhanh tương đương vừa chính xác hơn.
3. **Vùng có lợi là vùng mất nhiều độ chính xác:** `px` thấp hơn model đầy đủ (82,71) 21,1 điểm ở K = 2 và 9,2 điểm ở K = 3.

## 1. Kết quả trên test (1.440 video, Top-1 174 lớp, cắt trước block 1)

| Bộ chọn | K = 2 | K = 3 | K = 4 | Ghi chú |
|---|---|---|---|---|
| `rand` (kỳ vọng chính xác) | 41,19 | 61,49 | 71,21 | |
| `unif` | 45,49 | 68,89 | 75,49 | |
| `motion` | 58,13 | 72,01 | 76,39 | chênh lệch pixel, không huấn luyện |
| `fixed` | 55,14 | 70,90 | **77,78** | {3, 5} / {2, 4, 6} / {0, 2, 4, 6} (đánh số từ 0), chọn trên pool |
| **`px`** (chính, TB 3 seed) | **61,64** | **73,52** | 77,48 | CNN nhỏ trên ảnh 56×56 |
| `emb` (TB 3 seed) | 60,44 | 73,50 | 78,73 | GTIM trên patch embedding |
| `b4*` (chẩn đoán) | 62,71 | 73,03 | 77,59 | dùng đặc trưng block 4, không hợp lệ về chi phí |
| `oracle_add*` (chẩn đoán) | 71,32 | 79,03 | 81,53 | trần của cách chấm điểm từng đoạn |
| `oracle_tch*` (chẩn đoán) | 80,90 | 82,78 | 82,71 | |
| `oracle_gt*` (chẩn đoán) | 89,17 | 92,29 | 91,53 | xem nhãn đúng khi chọn |
| GFLOPs (`px`) | 36,7 | 57,2 | 79,0 | đầy đủ: 180,5 |

## 2. Đối chiếu tiêu chí

| ID | Kết quả | Căn cứ |
|---|---|---|
| W0 – pipeline đúng | **Đạt** | Trùng dự đoán với E031: 99,89 / 99,85 / 99,94 % (K = 2 / 3 / 4) |
| W1 – có chỗ để thắng | **Đạt** ở cả ba K | `oracle_add` − `fixed`: +16,18 / +8,12 / +3,75, mọi CI95 > 0 |
| W2 (chính) – lợi ở cùng GFLOPs | **Đạt ở K = 2 và 3; không đạt ở K = 4** | xem bảng dưới |
| W3 – dùng nội dung thật | **Đạt** ở cả ba K | `px` − tráo giữa các video: +13,55 / +6,14 / +4,24, mọi CI95 > 0 |
| W4 – overhead nhỏ | **Không đạt** | GFLOPs đạt (+0,33 / 0,21 / 0,15 %); latency batch 8 tăng 8,3 / 9,2 / 4,0 %, vượt ngưỡng 3 % |

Chi tiết W2 (điểm %, CI98,33):

| | K = 2 | K = 3 | K = 4 |
|---|---|---|---|
| `px` − `unif` | +16,16 [12,87; 19,40] | +4,63 [2,36; 6,89] | +1,99 [0,14; 3,80] |
| `px` − `fixed` cùng GFLOPs | +6,41 [3,82; 9,09] | +2,58 [0,80; 4,31] | −0,31 [−1,99; 1,35] |

## 3. Kiểm tra độ vững (thêm sau khi có kết quả, không thuộc tiêu chí; `verify.txt`)

| `px` trừ … (CI95) | K = 2 | K = 3 | K = 4 |
|---|---|---|---|
| `motion` | +3,52 [1,76; 5,32] | +1,50 [−0,14; 3,10] | +1,09 [−0,09; 2,29] |
| Tổ hợp cố định tốt nhất **trên chính test** | +6,23 [3,82; 8,59] | +1,85 [0,12; 3,63] | −0,37 [−1,83; 1,13] |
| `fixed`, bootstrap theo lớp | +6,50 [3,70; 9,19] | +2,62 [1,04; 4,21] | −0,30 [−1,69; 1,02] |
| Lựa chọn của `px` tráo trong cùng lớp | +12,22 [10,78; 13,66] | +5,62 [4,54; 6,70] | +3,76 [2,81; 4,71] |
| `fixed` nội suy ở cùng latency GPU | +4,23 [2,19; 6,24] | +0,49 [−0,75; 1,78] | không tính |

- Tráo trong cùng lớp vẫn mất nhiều điểm: `px` phản ứng theo từng video, không chỉ đoán lớp. **[Diễn giải]**
- Kết quả K = 2 vững với mọi phép so. Kết quả K = 3 yếu hơn: chưa tách được khỏi `motion`, vốn không cần huấn luyện.
- `px` hơn `fixed` ở 20/24 lớp (K = 2) và 17/24 (K = 3). Lớp kém nhất ở cả hai mức là "Moving something closer to something" (−11,1 / −6,1).
- `b4*` không hơn hẳn `px`, dù đặc trưng mạnh hơn. Khoảng cách tới `oracle_add` (9,7 điểm ở K = 2) có vẻ không do đầu vào của bộ chấm điểm. **[Giả thuyết]**

## 4. Chi phí thời gian

| Cấu hình | Top-1 | GPU (ms/video) | Giải mã + resize (ms/video) | Tổng tuần tự | Tổng nếu chỉ resize đoạn giữ lại |
|---|---|---|---|---|---|
| `px` K = 2 | 61,64 | 5,2 | 33,4 + 23,1 | 61,8 | 46,7 |
| `px` K = 3 | 73,52 | 8,3 | 33,4 + 23,1 | 64,8 | 51,1 |
| `fixed` K = 2 | 55,14 | 4,8 | 26,1 + 8,0 | 38,9 | 38,9 |
| `fixed` K = 3 | 70,90 | 7,6 | 29,3 + 9,4 | 46,3 | 46,3 |
| `fixed` K = 4 | 77,78 | 9,9 | 29,6 + 12,3 | 51,7 | 51,7 |
| Đầy đủ | 82,71 | 25,7 | 33,4 + 23,1 | 82,2 | 82,2 |

- GPU: batch 8 chia 8, fp16, input giả, trung vị 7 lần, warm-up 2 s + đo 4 s; gồm thu nhỏ ảnh 56×56 trên GPU. `fixed` dùng latency đo của `unif` cùng K (cùng số token).
- Giải mã: 200 video test, decord 1 luồng, 1 tiến trình, file đã nằm trong cache hệ điều hành, trung vị 3 lần (`decode_cost.json`).
- Cột cuối là ước tính **có lợi cho `px`**: bỏ qua chi phí tạo ảnh 56×56 từ frame gốc.
- Ngay cả vậy, `fixed` K = 3 ngang thời gian `px` K = 2 mà hơn 9,3 điểm; `fixed` K = 4 ngang thời gian `px` K = 3 mà hơn 4,3 điểm.
- Đây là tổng tuần tự trên máy này. Nếu giải mã chạy song song trên nhiều nhân CPU hoặc bằng phần cứng thì nút thắt chuyển sang GPU, kết luận có thể khác; chưa đo. **[Diễn giải]**

## 5. So với E032 (cắt trước block 4)
`px` K = 3 ở đầu vào đạt 73,52 % với 57,2 GFLOPs; GTIM K = 2 của E032 đạt 64,17 % với 73,6 GFLOPs. Chuyển điểm cắt về đầu vào vừa rẻ hơn vừa chính xác hơn.

## 6. Giới hạn
- 24/174 lớp, đều là cặp ngược chiều; 1 backbone, không fine-tune cho đầu vào ít đoạn. `px` và `fixed` được chọn/huấn luyện trên **cùng 24 lớp** đó, chưa biết có dùng được cho lớp khác.
- Test đã được xem ở E031–E032, nên không còn mù hoàn toàn. `px` không thấy test khi huấn luyện hay chọn loss/epoch.
- Pool và test không trùng video, nhưng có thể chung người quay (không có mã để kiểm tra).

## 7. Bước tiếp theo đề xuất [Giả thuyết]
1. Kiểm tra `px` và `fixed` đã học (không huấn luyện lại) trên các lớp SSv2 còn lại, K = 2 và 3. Nếu lợi thế mất đi thì kết quả chỉ đúng cho 24 lớp này.
2. Chỉ khi bước 1 đạt: fine-tune nhẹ backbone với đầu vào 2–3 đoạn để giảm khoảng cách 9–21 điểm với model đầy đủ.
3. Khi viết báo cáo, nêu lợi ích theo GFLOPs và latency GPU riêng với thời gian đầu–cuối; không tuyên bố "nhanh hơn" chung chung.
