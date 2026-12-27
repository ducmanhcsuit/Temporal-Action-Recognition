# Báo cáo tiến độ NCKH – Số 02

**Đề tài:** Efficient Temporal Information Selection for Video Action Recognition
**Kỳ báo cáo:** 16/11/2026 – 20/12/2026 (Tuần 3–7). Kỳ này dài hơn 2 tuần vì báo cáo #02 dự kiến ngày 29/11 chưa được gửi. [nhóm điều chỉnh nếu cần]
**Thành viên:** Trương Đức Mạnh, Nguyễn Thị Ái Trâm · **GVHD:** TS. Dương Việt Hằng
**Ngày gửi:** [nhóm điền]

> Quy ước: **[Paper]** = số liệu/khẳng định của paper gốc · **[Diễn giải]** = nhận xét của nhóm · **[Giả thuyết]** = chưa kiểm chứng.
> Mọi số liệu thí nghiệm có mã `Exxx` tra được trong `experiments/experiment_log.csv`.
> Ô ghi **[nhóm điền]** là thông tin chưa có trong repo – nhóm bổ sung trước khi gửi.
> Giả thuyết của 2 báo cáo đọc paper được ghi kèm tiền tố để không nhầm với H1–H7 của đề cương: **CATEO-H1…H4** (báo cáo của Trâm), **GC-H1…H5** (báo cáo của Mạnh).

## Tóm tắt (đọc trong 1 phút)
1. **Giảm frame training-free trong TC-CLIP không hơn baseline "ít frame từ đầu".** Ở cùng GFLOPs phần ảnh, cấu hình tốt nhất kém uniform-input −0,66 điểm (CI95 [−1,43; 0,10]) trên UCF101 (E006), và kém hoặc ngang trên HMDB51 (E010). Gộp frame (E007) và giữ context token của frame bị cắt (E008) đều kém 7–17 điểm.
2. **Đã tái lập đủ 3 baseline zero-shot trên HMDB51 (3 split):** TC-CLIP 53,66 (E013), ViFi-CLIP 51,48 (E014), X-CLIP 46,97 (E015, cao hơn README +2,37 điểm, chưa rõ nguyên nhân); bản X-CLIP HF khớp bản gốc trong 0,03 điểm (E016).
3. **Mỗi thành viên đọc 1 paper và đề xuất 1 hướng:** Trâm – *Context-Aware Temporal Embedding of Objects* → mô hình hoá chuyển đổi trạng thái đối tượng; Mạnh – *Group Contextualization* → bộ chấm điểm GTIM + Top-K frame cho TC-CLIP.
4. **Thăm dò cho hướng CATEO (E027–E030):** cả 3 mô hình CLIP zero-shot **gần như không dùng thứ tự frame**. Đối chứng dương VideoMAE (fine-tune SSv2) phát hiện rõ hiệu ứng chiều ở 12/12 cặp, nên kết quả này không phải lỗi đo. Trên SSv2, mô hình CLIP zero-shot **không phân biệt được cả chiều thuận** (Opening/Closing ở mức may rủi).
5. **Hướng GC trên TC-CLIP (E023–E026): kết quả âm tính.** Bộ chấm điểm có học GTIM không hơn chọn frame đều ở tỉ lệ giữ nào trên UCF101, và kém rõ khi chỉ giữ 4 frame (−2,25 điểm [−3,20; −1,32]). HMDB51 cho cùng chiều (−1,76 [−3,46; −0,26]).
6. **Chuyển sang SSv2 thì chọn theo nội dung có tác dụng, trong phạm vi hẹp (E031–E034).** Với VideoMAE-B **có giám sát**, chọn đoạn ngay ở đầu vào hơn tổ hợp cố định tốt nhất ở cùng GFLOPs: +6,4 điểm khi giữ 2/8 đoạn, +2,6 điểm khi giữ 3/8 đoạn. Giữ 4/8 đoạn thì không hơn. Lợi thế này **chưa thành lợi thế thời gian** khi tính cả giải mã video, và mới thử trên 24/174 lớp. Khi giấu bớt lớp lúc huấn luyện (E034), bộ chấm điểm vẫn hơn tổ hợp cố định, nhưng với nhóm lớp chưa thấy thì **không hơn cách dùng chênh lệch pixel**, vốn không cần huấn luyện.
7. **Nhận định chung [Diễn giải]:** trên UCF101/HMDB51 zero-shot, một frame tĩnh giữ 84–88 % Top-1 (E027), nên "chọn frame nào" và "thứ tự frame" đóng góp rất ít. SSv2 là nơi cả hai câu hỏi có tín hiệu để nghiên cứu. **Cần cô quyết định hướng đi (mục 10).**

## 1. Mục tiêu của kỳ này
Lấy từ mục 9 của báo cáo #01.

| Mục tiêu | Người phụ trách | Trạng thái | Ghi chú |
|---|---|---|---|
| E011 + E012 (HMDB51 TC-CLIP; ViFi-CLIP, CLIP gốc) | M | **Đạt (đổi mã)** | Thay bằng E013 (TC-CLIP HMDB51 3 split), E014 (ViFi-CLIP HMDB51 3 split), E015/E016 (X-CLIP). E011/E012 vẫn để `planned` trong log, không chạy riêng. CLIP gốc chưa chạy |
| "Ít frame từ đầu" trên HMDB51 | T | **Đạt** | Thực hiện trong E010 (uniform-input T = 4/6/8/16), không phải mã E013 như dự kiến |
| Hook giảm frame dùng chung + self-check | M | **Đạt** | `experiments/scripts/temporal_reduce.py`; chế độ `none` trùng từng bit với forward gốc và với E005 (E006) |
| E006 – Candidate A ở ngân sách thấp | M | **Đạt** | 6 lịch × 5 hàm điểm trên dev1000, cấu hình chốt chạy test split 1 |
| Đọc lượt 2–3 paper P0, cập nhật `literature_matrix.csv` | M + T | [nhóm điền] | Kỳ này nhóm chuyển sang đọc 2 paper mới (mục 3) |
| Báo cáo #02 + quyết định Go/Pivot | M + T | **Trễ** | Gửi bằng báo cáo này; quyết định chờ cô (mục 10) |

## 2. Công việc đã hoàn thành

| Việc | Người làm | Sản phẩm (đường dẫn file) | Tiêu chí nghiệm thu đạt? |
|---|---|---|---|
| E006–E010: giảm frame trong TC-CLIP (cắt, gộp, giữ context), đo throughput, chuyển sang HMDB51 | M, T | `experiments/notebooks/E006_E010_temporal_reduce_kaggle.ipynb`, `experiments/scripts/temporal_reduce.py`, `analyze_reduce.py`, `experiments/results/results_E006_E010/` | Có – kiểm tra đồng nhất đạt; mọi so sánh dùng bootstrap ghép cặp |
| E013–E016: tái lập TC-CLIP, ViFi-CLIP, X-CLIP trên HMDB51 3 split (+ X-CLIP UCF101) | [nhóm điền] | `experiments/notebooks/E013_E016_zeroshot_3models_ucf_hmdb_kaggle.ipynb`, `experiments/results/results_E013_E016/` | Có, trừ X-CLIP HMDB51 lệch +2,37 điểm so với README (ngưỡng 2 điểm) |
| Báo cáo đọc paper *Context-Aware Temporal Embedding of Objects* + 4 giả thuyết CATEO-H1…H4 | T | `reports/Report_Context-Aware-Temporal-Embedding-of-Objects.docx` | – |
| Báo cáo đọc paper *Group Contextualization* + 5 giả thuyết GC-H1…H5 | M | `reports/Report_Group-Contextualization-for-Video-Recognition.docx` | – |
| E023–E026: huấn luyện GTIM, chọn Top-K frame trong TC-CLIP, đo chi phí, chuyển sang HMDB51; tiêu chí G1–G5 ghi trước khi chạy | M | `experiments/notebooks/E023_E026_gtim_topk_tcclip_kaggle.ipynb`, `experiments/scripts/gtim*.py`, kết quả `experiments/results/results_E023_E026/E023_E026_ket_qua.md` | Pipeline có: logits `none` trùng từng bit với E005/E006 (UCF101). Tiêu chí phương pháp G2 không đạt |
| E031–E032: chọn đoạn theo nội dung trên SSv2, cắt trước block 4 của VideoMAE-B; tiêu chí V0–V5 ghi trước khi chạy | M | `research/08_ssv2_chon_frame_theo_noi_dung.md`, `experiments/scripts/ssv2_vmae_subsets.py`, `ssv2_select_analyze.py`, kết quả `experiments/results/results_E031_E032/E031_E032_ket_qua.md` | Có – V0 đạt: dự đoán trùng 100 % với E030 |
| E033: chọn đoạn ngay ở đầu vào; tiêu chí W0–W4 và quy tắc dừng ghi trước khi chạy | M | `research/09_ssv2_chon_tu_dau_vao.md`, `experiments/scripts/ssv2_input_*.py`, `ssv2_decode_cost.py`, kết quả `experiments/results/results_E033/E033_ket_qua.md` | Có – W0 đạt (trùng ≥ 99,85 % với E031); số chính đã tính lại bằng script độc lập |
| E034: huấn luyện lại bộ chấm điểm khi giấu bớt lớp, đánh giá trên lớp bị giấu; tiêu chí Y1–Y3 ghi trước khi chạy | M | `research/10_ssv2_px_tren_lop_moi.md`, `experiments/scripts/ssv2_px_holdout.py`, `ssv2_px_holdout_verify.py`, kết quả `experiments/results/results_E034/E034_ket_qua.md` | Có – Y1, Y2 đạt; số chính đã tính lại bằng script độc lập |
| E027–E030: thăm dò thứ tự frame / chiều chuyển đổi (UCF101, HMDB51, SSv2) + đối chứng dương VideoMAE | T (+ M: backend VideoMAE, subset SSv2) | `experiments/notebooks/E027_E029_order_state_probe_kaggle.ipynb`, `experiments/scripts/order_probe.py`, `probe_analyze.py`, `make_ssv2_subset.py`, kết quả `experiments/results/results_E027_E029/E027_E029_ket_qua.md` | Có – test CPU `test_probe.py` pass; `orig` khớp các lần chạy trước; gate E030 đạt |
| Tải SSv2 chính thức (Qualcomm), cắt 5.335 video validation của 24 lớp, đưa lên Kaggle dạng **Private** | M | `data/ssv2_e029/` (không commit), `project/huong_dan_E029_ssv2_doi_chung_duong.md` | Có – 5.335/5.335 video, 0 lỗi giải mã |

## 3. Tài liệu đã đọc

| Paper | Venue, năm | Người đọc | Ghi chú | Ý chính liên quan đề tài |
|---|---|---|---|---|
| Context-Aware Temporal Embedding of Objects in Video Data (Farhan, Hossain) | arXiv 2408.12789, 2024 [venue chưa xác minh] | T | `reports/Report_Context-Aware-Temporal-Embedding-of-Objects.docx` (chưa có paper note) | Học embedding đối tượng theo ngữ cảnh không gian–thời gian (khoảng cách, frame lân cận, tần suất); chưa đánh giá trên action recognition [Paper]. Chưa mô hình hoá tương tác và chiều chuyển đổi trạng thái [Diễn giải] |
| Group Contextualization for Video Recognition (Hao, Zhang, Ngo, He) | CVPR 2022 [chưa xác minh: PDF không ghi venue] | M | `reports/Report_Group-Contextualization-for-Video-Recognition.docx` (chưa có paper note) | Chia kênh thành nhóm, mỗi nhóm hiệu chỉnh theo một loại ngữ cảnh (ECal-G/S/T/L) [Paper]. Chỉ tái cân bằng đặc trưng, không giảm token [Diễn giải] |
| VideoMAE (Tong et al.) | NeurIPS 2022 (`literature_matrix.csv` L44, `partial`) | M | – | Dùng checkpoint fine-tune SSv2 làm đối chứng dương cho E030; model card HF ghi 70,6 % Top-1 SSv2 [HF card, không phải tác giả] |

## 4. Kết quả thí nghiệm

**4a. Hướng giảm frame trong TC-CLIP (training-free, UCF101/HMDB51 zero-shot)**

| Exp ID | Câu hỏi | Cấu hình chính | Top-1 (%) | GFLOPs/view (phần ảnh) | Throughput (view/s) | So với baseline |
|---|---|---|---|---|---|---|
| E006 | H2–H4 | Cắt frame tại lớp $L$ (6 lịch), hàm điểm unif / red / dev / attn / rand | Tốt nhất A_L2_r0.25_unif **79,62** (test split 1) | 97,95 | – | −0,66 [−1,43; 0,10] so với uniform-input cùng GFLOPs (80,28); các cấu hình khác −1,21 đến −3,15 (CI95 < 0). `unif` là hàm điểm tốt nhất (không tính random) ở 4/6 lịch |
| E007 | H5 | Gộp frame liền kề | 62,99–73,54 | 81,53–140,38 | – | −7,43 đến −16,66 (CI95 < 0) |
| E008 | H6 | A+ (giữ seed token của frame bị cắt) | thấp hơn A 7,4–15,4 điểm | 88,03–145,93 | – | Riêng ở 4 frame cuối, TC-CLIP mất ít hơn ViFi-CLIP 1,2–1,6 điểm |
| E009 | RQ5 | A_L2_r0.25_unif, input ngẫu nhiên | – | 97,95 (32,6 % của 300,32) | 34,70 vs 10,45 (phần ảnh); 17,97 vs 8,18 (cả model) | Throughput tăng theo đúng tỉ lệ GFLOPs: 3,3× phần ảnh, 2,2× cả model |
| E010 | H7 | HMDB51, uniform-input T = 4/6/8/16 | 52,48 / 52,61 / 52,75 / 51,76 | – | – | 3 cấu hình của E006: −0,27, −0,40, −1,73 so với uniform-input; 16 frame không hơn 4–8 frame |

**4b. Baseline HMDB51 (3 split) và X-CLIP**

| Exp ID | Model | Cấu hình | Top-1 (%) theo split | TB | Tham chiếu |
|---|---|---|---|---|---|
| E013 | TC-CLIP | 16f, 2×1 view | 52,35 / 54,64 / 53,99 | **53,66** | 53,7 ± 0,7 [Paper, Table 2] – đạt |
| E014 | ViFi-CLIP (code gốc) | 32f, 1 view | 51,37 / 51,76 / 51,31 | **51,48** | 51,3 ± 0,6 [Paper, Table 1] – đạt |
| E015 | X-CLIP (code gốc) | 32f, 1 view | UCF101 73,62; HMDB51 46,97 | – | README 72,0 / 44,6 – UCF101 đạt, **HMDB51 lệch +2,37** (chưa rõ nguyên nhân) |
| E016 | X-CLIP (HF transformers) | 32f, 1 view | UCF101 73,59; HMDB51 47,00 | – | Lệch so với E015 ≤ 0,03 điểm – đạt |

**4c. Thăm dò thứ tự / chiều chuyển đổi (hướng CATEO)**

| Exp ID | Câu hỏi | Dữ liệu | Kết quả chính | Kết luận theo tiêu chí đặt trước |
|---|---|---|---|---|
| E027 | Mô hình có dùng thứ tự frame? Một frame tĩnh giữ bao nhiêu? | UCF101 + HMDB51 split 1 | `rev` − `orig`: TC-CLIP +0,05 (UCF101), +0,52 [−0,52; 1,63] (HMDB51); X-CLIP −0,08 / 0,00; ViFi-CLIP 0. `static` (1 frame): giảm 6,0–11,5 điểm, tức giữ 84–88 % Top-1 | S1 phần E027 đạt một phần (TC-CLIP HMDB51 vượt ngưỡng 0,5 điểm nhưng không có ý nghĩa thống kê) |
| E028 | Đảo video có đẩy sang lớp ngược chiều? | HMDB51 sit\|stand, catch\|throw | D ≈ 0, CI95 chứa 0 ở mọi model; phân biệt chiều thuận ở mức may rủi | S1 đạt; S1-ref (X-CLIP) **không đạt** |
| E029 | Như E028 trên SSv2 | 12 cặp mẫu câu ngược chiều, 1.440 video | TC-CLIP, X-CLIP: Top-1 24 lớp `orig` = `rev` (7,85 / 6,94); D > 0 ở 0/12 cặp; `fwd_acc2` 42,5–55,8 % | S1 đạt (12/12 cặp); S1-ref trên SSv2 **không đạt** |
| E030 | Đối chứng dương: phép thăm dò có nhạy với chiều? | như E029 | VideoMAE-B SSv2: Top-1 174 lớp 82,71 → 0,83 khi đảo; D > 0, CI95 > 0 ở **12/12** cặp; `rev_to_partner` 83,3–100 % | S1-ref′ (đề xuất) **đạt** |

**4d. GTIM + Top-K frame trong TC-CLIP (hướng GC, zero-shot, cắt trước block 4)**

| Exp ID | Câu hỏi | Kết quả chính | Kết luận theo tiêu chí đặt trước (đề xuất) |
|---|---|---|---|
| E023 | GTIM có đoán được frame hữu ích? | Tương quan Spearman với mục tiêu 0,049 (lớp 4) và 0,095 (lớp 7); overlap@8 0,525, so với `unif` 0,505 | G1 chỉ đạt trên giấy, không vững |
| E024 | GTIM có hơn chọn đều? (UCF101 test split 1) | `gtim_tch` − `unif`: −0,40 / −0,26 / −0,29 (CI95 chứa 0) khi giữ 15 / 12 / 8 frame; **−2,25 [−3,20; −1,32]** khi giữ 4 frame | G2 **không đạt**; G4 đạt khi giữ ≥ 8 frame, nhưng `unif` làm được bằng hoặc tốt hơn |
| E025 | Có giảm chi phí? | Giữ 8 frame: GFLOPs ảnh 300,32 → 188,83; latency batch 1 (phần ảnh) −36 %; overhead GTIM +0,83 %; bộ nhớ đỉnh không đổi (2,62 GB) | G3 đạt một phần |
| E026 | Trên HMDB51? | `gtim_tch` − `unif`: −0,72 [−2,03; 0,78] (8 frame), **−1,76 [−3,46; −0,26]** (4 frame) | Cùng chiều với UCF101 |

**4e. Chọn đoạn theo nội dung trên SSv2 (VideoMAE-B có giám sát, đóng băng; 16 frame = 8 đoạn)**

Số ở đây **không so được** với số zero-shot ở 4a–4d. Tập test là 1.440 video của E029/E030 (24 lớp, Top-1 trên 174 lớp); model đầy đủ đạt 82,71 % với 180,5 GFLOPs.

| Exp ID | Vị trí cắt | Cấu hình | Giữ 2 đoạn | Giữ 3 đoạn | Giữ 4 đoạn |
|---|---|---|---|---|---|
| E031 | Trước block 4 | Chọn đều | 47,50 | – | 75,49 |
| E031 | Trước block 4 | Tổ hợp cố định tốt nhất | 58,75 | – | 78,06 |
| E032 | Trước block 4 | GTIM (không dùng nhãn, TB 3 seed) | 64,17 (73,6 GFLOPs) | – | 77,43 (105,0 GFLOPs) |
| E033 | Đầu vào | Chọn đều | 45,49 | 68,89 | 75,49 |
| E033 | Đầu vào | Chênh lệch pixel (không huấn luyện) | 58,13 | 72,01 | 76,39 |
| E033 | Đầu vào | Tổ hợp cố định tốt nhất | 55,14 | 70,90 | 77,78 |
| E033 | Đầu vào | **Bộ chấm điểm nhẹ `px`** (TB 3 seed) | **61,64** (36,7 GFLOPs) | **73,52** (57,2 GFLOPs) | 77,48 (79,0 GFLOPs) |
| E033 | Đầu vào | `px` − tổ hợp cố định, cùng GFLOPs [CI98,33] | **+6,41 [3,82; 9,09]** | **+2,58 [0,80; 4,31]** | −0,31 [−1,99; 1,35] |

"Tổ hợp cố định tốt nhất" là một bộ vị trí dùng chung cho mọi video, chọn trên 3.895 video ngoài tập test.

- **E032:** GTIM hơn tổ hợp cố định khi giữ 2 đoạn (+5,42 [CI97,5 2,89; 7,94]) nhưng không hơn khi giữ 4 đoạn. Ở cùng GFLOPs, đưa ít đoạn từ đầu vào vẫn tốt hơn GTIM 9,45 và 1,91 điểm, vì 3 block đầu vẫn xử lý đủ 8 đoạn. Tiêu chí V5 (có lợi ở cùng chi phí) không đạt.
- **E033:** tiêu chí chính W2 đạt khi giữ 2 và 3 đoạn, nên quy tắc dừng không kích hoạt. Tiêu chí overhead W4 **không đạt**: bộ chấm điểm chỉ thêm ≤ 0,33 % GFLOPs nhưng làm latency GPU tăng 4,0–9,2 % (ngưỡng 3 %).
- **E034:** kiểm tra bộ chấm điểm `px` trên lớp chưa thấy khi huấn luyện, vẫn trong 24 lớp trên. Có hai cách giấu: theo nhóm (3 nhóm: camera, dịch chuyển, trạng thái và chứa đựng; phép thử chính, khó hơn) và theo cặp (12 lần). Kết quả gộp lại đủ 1.440 video test, TB 3 seed; tổ hợp cố định cũng được chọn lại mà không dùng lớp bị giấu.

| Top-1 (%) hoặc chênh lệch (điểm) | Giấu nhóm, giữ 2 đoạn | Giấu nhóm, giữ 3 đoạn | Giấu cặp, giữ 2 đoạn | Giấu cặp, giữ 3 đoạn |
|---|---|---|---|---|
| Tổ hợp cố định, nội suy ở cùng GFLOPs | 53,49 | 68,86 | 55,23 | 70,59 |
| Chênh lệch pixel (không huấn luyện) | 58,13 | 72,01 | 58,13 | 72,01 |
| `px`, lớp chưa thấy | 57,11 | 71,88 | 60,14 | 72,57 |
| `px`, lớp đã thấy (E033) | 61,64 | 73,52 | 61,64 | 73,52 |
| `px` chưa thấy − tổ hợp cố định [CI97,5] | **+3,61 [0,98; 6,33]** | **+3,01 [0,89; 5,19]** | **+4,91 [2,46; 7,40]** | **+1,98 [0,12; 3,80]** |
| `px` chưa thấy − chênh lệch pixel [CI95] | −1,02 [−2,85; 0,79] | −0,14 [−1,67; 1,32] | +2,01 [0,18; 3,80] | +0,56 [−1,06; 2,11] |

  Tiêu chí Y1 (giấu nhóm) và Y2 (giấu cặp) đều đạt ở cả hai mức. Phép so với chênh lệch pixel không thuộc tiêu chí đặt trước.

**Điều kiện đo:**
- Top-1 (E006–E030): Kaggle Tesla T4, batch 8, fp16 `torch.autocast`, 224 px, 1 view trừ E013 (2 view). TC-CLIP chạy ở chế độ tất định; X-CLIP và VideoMAE dùng `warn_only`. Top-1 (E031–E034): RTX 5050 Laptop 8 GB, batch 8, fp16, 224 px, 1 view.
- Số frame: TC-CLIP 16, X-CLIP 32, ViFi-CLIP 32 (E014, E027), VideoMAE 16.
- GFLOPs: fvcore, 1 MAC = 1 FLOP, 1 view, chỉ tính phần ảnh (text encoder cố định 121,9 GFLOPs, E003).
- Throughput (E009): T4, batch 8 view, fp16 autocast, input ngẫu nhiên đã nằm trên GPU (không tính giải mã), 20 vòng warm-up + 100 vòng × 3 lần, chế độ GPU mặc định.
- Chi phí (E025): T4, fp16, input giả trên GPU, không giải mã, 10 vòng warm-up + 50 vòng × 3 lần, chỉ phần ảnh.
- Latency (E033): RTX 5050 Laptop, batch 8, fp16, input giả trên GPU, không giải mã, 2 giây warm-up + 4 giây đo, trung vị 7 lần. Không so với số đo trên T4. Thời gian giải mã đo riêng: 200 video, decord 1 luồng CPU, trung vị 3 lần.
- E027–E030 không đo throughput. Giờ GPU là tổng `wall_time`, gồm giải mã, không gồm cài đặt.

## 5. Hình và bảng

**Bảng 1 – E029 + E030, thăm dò chiều trên 12 cặp SSv2** (`results_E027_E029/results/E029/analysis/pairs_table.csv`, n = 120 video mỗi cặp). D đo bằng đơn vị logit của từng mô hình nên không so trực tiếp giữa các mô hình; `rev_to_partner` không phụ thuộc thang đo.

| Model | Cặp có D > 0 (CI95 > 0) | CI95 chứa 0 | CI95 < 0 | `fwd_acc2` (%) | `rev_to_partner` (%) | `flip_rate` (%) |
|---|---|---|---|---|---|---|
| TC-CLIP | 0/12 | 11/12 | 1/12 (Pushing trái→phải\|phải→trái: −0,012, p = 0,030) | 44,2–53,3 | 42,5–55,0 | 2,5–16,7 |
| X-CLIP HF | 0/12 | 11/12 | 1/12 (Approaching\|Moving away, camera: −0,0021, p = 0,036) | 42,5–55,8 | 43,3–56,7 | 0–2,5 |
| VideoMAE-B SSv2 | **12/12** (Opening\|Closing: 8,96 [8,25; 9,65]) | 0 | 0 | 95,0–100 | 83,3–100 | 85,0–100 |

Hai cặp có CI95 < 0 có hiệu ứng ngược dấu, độ lớn ≈ 0,01 logit. Đây là 2/24 phép thử có p < 0,05 danh nghĩa; không phép thử nào còn ý nghĩa sau hiệu chỉnh Bonferroni (0,05/24). **[Diễn giải]**

**Bảng 2 – E027, Top-1 (%) theo biến thể đầu vào, nhãn repo** (`results_E027_E029/results/E027/analysis/order_table.csv`)

| Model | Dataset | orig | rev | shuf_s0 | static | half1 | half2 |
|---|---|---|---|---|---|---|---|
| TC-CLIP (16f) | UCF101 | 80,70 | 80,76 | 81,07 | 69,20 | 78,51 | 79,78 |
| X-CLIP HF (32f) | UCF101 | 74,04 | 73,96 | 74,04 | 63,36 | 71,66 | 72,38 |
| ViFi-CLIP (32f) | UCF101 | 77,58 | 77,58 | 77,58 | 66,14 | 76,13 | 75,68 |
| TC-CLIP | HMDB51 | 51,76 | 52,29 | 52,22 | 45,75 | 49,74 | 53,40 |
| X-CLIP HF | HMDB51 | 47,78 | 47,78 | 47,65 | 39,93 | 45,49 | 46,08 |
| ViFi-CLIP | HMDB51 | 51,31 | 51,31 | 51,31 | 43,59 | 48,76 | 50,20 |

**Bảng 3 – E033, độ chính xác so với thời gian cho mỗi video** (`results_E033/latency.json`, `decode_cost.json`). Phép đo này thêm sau khi có kết quả, không thuộc tiêu chí đặt trước.

| Cấu hình | Top-1 (%) | GPU (ms) | Giải mã + resize (ms) | Tổng tuần tự (ms) |
|---|---|---|---|---|
| `px`, giữ 2 đoạn | 61,64 | 5,2 | 56,5 | 61,8 |
| `px`, giữ 3 đoạn | 73,52 | 8,3 | 56,5 | 64,8 |
| Cố định, giữ 3 đoạn | 70,90 | 7,6 | 38,7 | 46,3 |
| Cố định, giữ 4 đoạn | **77,78** | 9,9 | 41,9 | 51,7 |
| Đầy đủ 8 đoạn | 82,71 | 25,7 | 56,5 | 82,2 |

`px` phải xem đủ 16 frame mới chọn được, còn tổ hợp cố định chỉ giải mã các frame cần dùng. Kể cả khi giả định `px` chỉ resize các frame được giữ (46,7 và 51,1 ms), tổ hợp cố định giữ thêm 1 đoạn vẫn mất thời gian tương đương mà chính xác hơn. Kết luận có thể khác nếu giải mã song song hoặc bằng phần cứng; nhóm chưa đo. **[Diễn giải]**

**Bảng 4 – Đối chiếu kết quả với giả thuyết của 2 báo cáo đọc paper**

| Giả thuyết | Nội dung (rút gọn) | Bằng chứng | Trạng thái |
|---|---|---|---|
| CATEO-H1 | Mô hình CLIP-based VAR chưa khai thác đầy đủ chuyển đổi trạng thái | E027, E029: không dùng thứ tự frame; E030: phép đo đáng tin; E029: không phân biệt được mẫu câu SSv2 ngay ở chiều thuận | **Được ủng hộ** (đo khoảng trống, chưa có phương pháp) |
| CATEO-H2 | Tương tác người–vật bổ sung cho đặc trưng thị giác | – | Chưa kiểm chứng (thăm dò không đo được) |
| CATEO-H3 | Mô hình hoá chuyển đổi trạng thái giúp phân biệt hành động cùng đối tượng | Gián tiếp: VideoMAE có giám sát phân biệt được 12/12 cặp, nghĩa là thông tin chiều *học được* | Chưa kiểm chứng |
| CATEO-H4 | Kết hợp tương tác + trạng thái giúp tổng quát hoá | – | Chưa kiểm chứng |
| GC-H1 | Ngữ cảnh toàn cục + biến thiên cục bộ cho tín hiệu độ quan trọng frame | E006: điểm training-free `dev`, `red` không hơn `unif`/`rand` [Diễn giải: ánh xạ sang 2 nhánh GTIM do nhóm đặt]. E023: Spearman 0,049–0,095. E032 (SSv2): tráo lựa chọn giữa các video làm mất 14,4 điểm (64,17 → 49,72) khi giữ 2 đoạn | UCF101: **không được ủng hộ**. SSv2: **được ủng hộ** khi giữ ít đoạn |
| GC-H2 | GTIM hơn / bổ sung cho Uniform Selection | E024, E026: không hơn ở tỉ lệ nào. E032 (SSv2): hơn chọn đều 16,67 điểm khi giữ 2 đoạn, nhưng thua cách đưa ít đoạn từ đầu ở cùng GFLOPs. E033: bộ chấm điểm ở đầu vào hơn chọn đều 16,16 / 4,63 / 1,99 điểm khi giữ 2 / 3 / 4 đoạn. E034: trên nhóm lớp chưa thấy vẫn hơn chọn đều 11,62 / 2,99 điểm (2 / 3 đoạn), nhưng không hơn chênh lệch pixel | UCF101/HMDB51: **không được ủng hộ**. SSv2: **được ủng hộ**, rõ nhất khi giữ ít đoạn và cắt ở đầu vào |
| GC-H3 | Giảm frame trước các tầng sau → giảm FLOPs / latency / bộ nhớ | E009: throughput tăng theo tỉ lệ GFLOPs; E003: text encoder cố định 29 % chặn mức tiết kiệm; E025: latency −36 % khi giữ 8 frame, bộ nhớ đỉnh không đổi | **Ủng hộ một phần** (không giảm bộ nhớ); `unif` có cùng lợi ích |
| GC-H4 | Giữ được độ chính xác ở một số tỉ lệ | E005, E010: 6–8 frame ≈ 16 frame (UCF101), 4–8 ≥ 16 (HMDB51); E024: giữ 8–15 frame lệch 0 đến −0,42 điểm | Ủng hộ, nhưng chọn đều làm được bằng hoặc tốt hơn |
| GC-H5 | Lợi ích phụ thuộc vị trí chèn, tỉ lệ, overhead | E024 dev: 78,07 / 78,73 / 78,50 khi cắt ở lớp 2 / 4 / 7. SSv2: lợi ích theo GFLOPs chỉ xuất hiện khi cắt ở đầu vào (E033), không khi cắt trước block 4 (E032), và mất khi giữ 4 đoạn | **Ủng hộ** trên SSv2; trên UCF101 chỉ mô tả |

## 6. Nhận xét kỹ thuật
- **Trên UCF101/HMDB51 zero-shot, thông tin thời gian đóng góp rất ít.** Một frame giữa giữ 84–88 % Top-1 (E027); đảo hay xáo trộn frame không đổi Top-1 có ý nghĩa (E027); 6–8 frame ngang 16 frame (E005, E010). **[Diễn giải]** Đây là lý do chung khiến cả hai hướng khó cho kết quả tốt trên hai dataset này: chọn frame theo nội dung khó hơn uniform khi frame nào cũng "đủ dùng", và mô hình hoá thứ tự không có gì để cải thiện khi nhãn đoán được từ ngoại hình.
- **Khoảng trống của hướng CATEO có hai tầng [Diễn giải]:** (1) mô hình CLIP không dùng thứ tự frame; (2) trên SSv2, mô hình không nhận ra loại chuyển đổi ngay cả khi video chạy đúng chiều (Top-1 24 lớp 7–8 %, mức ngẫu nhiên 4,17 %). VideoMAE có giám sát làm được cả hai việc, nên khoảng trống này có thể thu hẹp bằng huấn luyện. Ở giao thức zero-shot hiện tại thì không có tín hiệu để làm việc.
- **Giới hạn của E029:** khi mô hình ở mức may rủi với chiều thuận, D ≈ 0 không tách được "bỏ qua thứ tự" với "không hiểu lớp". Bằng chứng mô hình bỏ qua thứ tự trên các lớp *nhận ra được* đến từ E027.
- **X-CLIP không phải mô hình nhạy thứ tự trong thực tế** dù có temporal position embedding trong MIT: đảo video chỉ đổi 0,3 % dự đoán (E027), D ≈ 0 ở mọi cặp (E028, E029). Lý do chưa kiểm tra trong code **[chưa xác minh]**.
- **Vì sao GTIM thất bại trên UCF101/HMDB51 [Diễn giải]:** gần như không còn chỗ để cải thiện. Chọn đều 8 frame chỉ kém 16 frame 0,13 điểm (E024), và chọn theo đúng mục tiêu huấn luyện cũng chỉ đưa Top-1 về gần mức 16 frame trên tập dev. Cả bản training-free (E006) lẫn bản có học (E024) đều âm tính.
- **SSv2 có tín hiệu mà UCF101/HMDB51 không có.** Giữ 2/8 đoạn bằng chọn đều mất 35,2 điểm (E031). `px` phản ứng theo từng video: tráo lựa chọn của nó giữa các video cùng lớp làm mất 12,2 điểm khi giữ 2 đoạn và 5,6 điểm khi giữ 3 đoạn (E033).
- **Kết quả E033–E034 cần đọc thận trọng:**
  - Lợi thế chỉ xuất hiện ở vùng mất nhiều độ chính xác: `px` kém model đầy đủ 21,1 điểm (2 đoạn) và 9,2 điểm (3 đoạn). Backbone chưa được fine-tune cho đầu vào ít đoạn.
  - Ở cùng latency GPU, mức 3 đoạn chỉ còn hơn +0,49 [−0,75; 1,78]. Ở mức này `px` cũng chưa tách được khỏi cách dùng chênh lệch pixel (+1,50 [−0,14; 3,10]).
  - Ở E033, `px` được huấn luyện trên chính 24 lớp dùng để đánh giá. E034 cho thấy lợi thế so với tổ hợp cố định còn giữ được trên lớp chưa thấy, nhưng phần hơn chênh lệch pixel thì không, khi giấu cả nhóm lớp. Nếu điều này lặp lại trên 150 lớp còn lại, nên dùng chênh lệch pixel vì đơn giản hơn **[Diễn giải]**.
  - Lợi thế ở E034 không đều giữa các lớp: khi giấu nhóm và giữ 2 đoạn, bootstrap theo lớp cho CI95 [−0,15; 7,66], chứa 0. Nhóm trạng thái và chứa đựng không có lợi ích rõ ở mức nào (+2,36 [−1,81; 6,39] và −0,07 [−3,54; 3,54], so với tổ hợp cố định cùng số đoạn).
  - E034 chỉ là phép thử gần đúng: vẫn trong 24 lớp cặp ngược chiều, và backbone đã học cả 174 lớp. Giấu nhóm còn làm giảm dữ liệu huấn luyện (2.055–3.567 so với 3.895 video), nên một phần mức giảm có thể do thiếu dữ liệu.
  - Tập test đã được xem ở E031–E033, nên không còn mù hoàn toàn.
- **Tiêu chí S1-ref′ (E030)** được ghi vào header notebook **trước** khi chạy, nhưng mới ở dạng đề xuất; nhóm cần xác nhận chính thức.
- **VideoMAE đạt 82,71 % trên 24 lớp này** (1 view), cao hơn 70,6 % trên model card (toàn bộ validation). Điều này hợp lý vì đây là các lớp có chuyển động rõ **[Diễn giải, chưa xác minh]**. Phần tiền xử lý nhóm tự viết khớp processor của transformers (sai khác tối đa 2,4·10⁻⁷).

## 7. Khó khăn gặp phải
| Khó khăn | Ảnh hưởng | Đã thử | Cần hỗ trợ? |
|---|---|---|---|
| SSv2 không có trên Kaggle; license chỉ cho nghiên cứu | Không chạy được E029 ở lần 14/12 | Tải bản chính thức (19,4 GB) về máy, cắt 482 MiB video của 24 lớp, đưa lên Kaggle dạng Private | Không |
| X-CLIP HMDB51 cao hơn README +2,37 điểm (E015) | Không dùng làm baseline HMDB51 được cho tới khi rõ nguyên nhân | Đối chiếu bằng bản HF (E016): khớp bản gốc, nên lệch không do code của nhóm | Không |
| Không có mô hình CLIP-based nào nhạy thứ tự để làm đối chứng | Phép thăm dò HMDB51 (E028) không đọc được | Dùng VideoMAE (không phải CLIP) làm đối chứng dương | Không |
| Hướng CATEO cần huấn luyện trên SSv2 (≈ 169k video train [chưa xác minh]) | GPU miễn phí có thể không đủ [Giả thuyết] | Chưa ước lượng chi tiết | **Có** – GPU lab (mục 10) |
| Output E029 giải nén đè `setup/` của lần chạy E027 | Mất `inputs.json` của lần 14/12 (thông tin checkpoint ViFi-CLIP); `versions.json` không đổi | Ghi chú trong `E027_E029_ket_qua.md` | Không |
| GPU miễn phí kỳ này: ≈ 15,30 giờ T4 (E006 3,19 + E007 1,01 + E008 1,40 + E010 0,31 + E013–E016 1,69 + E023–E026 4,75 + E027–E030 2,95); luỹ kế ≈ 18,8 giờ. Thêm ≈ 4,5 giờ trên máy cá nhân (E031–E034). `project/compute_budget.md` §3 chưa có dòng cho E006–E016 | Còn trong hạn mức | – | Chờ cô trả lời về GPU lab |
| Bộ chọn ở đầu vào phải giải mã đủ 16 frame (E033) | Nhanh hơn model đầy đủ, nhưng không còn lợi thế so với tổ hợp cố định khi tính thời gian đầu–cuối | Đo riêng thời gian giải mã (Bảng 3) | Không |

## 8. Các quyết định đã đưa ra
| Ngày | Quyết định | Lý do / bằng chứng | Phương án thay thế đã loại |
|---|---|---|---|
| 16/11 | Cổng quyết định roadmap §3 → **Pivot**: báo cáo E006 là kết quả âm tính; không làm thêm biến thể gộp (B) hay A+ khi không fine-tune; mọi khẳng định về giảm frame cần dữ liệu nhạy thời gian | `next_action` của E006, E007, E008, E010: không cấu hình nào hơn uniform-input cùng GFLOPs; HMDB51 không nhạy số frame hơn UCF101 | Quét thêm lịch/hàm điểm (dev cho thấy `unif` đã tốt nhất) |
| 01/12 [nhóm xác nhận] | Mỗi thành viên đọc 1 paper, đề xuất 1 hướng mới (CATEO – T, GC – M) | Cần hướng có nhiều chỗ cải thiện hơn | – |
| 14/12 | Ghi tiêu chí S1, S1-ref vào notebook trước khi chạy E027–E028; báo cáo cả kết quả âm tính | Tránh chọn tiêu chí theo kết quả | – |
| 15/12 | Thêm đối chứng dương VideoMAE (E030), chạy cùng session và cùng tập video với E029 | S1-ref (X-CLIP) thất bại ở E027–E028 | TC-CLIP few-shot SSv2 (positional embedding chỉ theo không gian, độ chính xác 7–17 % [Paper]); ViFi-CLIP (D = 0 theo cấu trúc) |
| 15/12 | Dữ liệu SSv2 trên Kaggle để **Private**, chỉ gồm 24 lớp cần dùng | License SSv2 chỉ cho nghiên cứu | Dùng bản mirror HF (không ghi license) |
| 18/12 [nhóm xác nhận] | Dừng tinh chỉnh bộ chấm điểm frame cho UCF101/HMDB51 zero-shot | E006 và E024 cùng âm tính; E026 cùng chiều | Đổi kiến trúc hoặc mục tiêu huấn luyện của GTIM |
| 20/12 | Thử chọn frame theo nội dung trên SSv2 với VideoMAE có giám sát (E031–E032) | SSv2 nhạy với thông tin thời gian (E030); chưa cần huấn luyện backbone | – |
| 20/12 | Chuyển điểm cắt về đầu vào (E033), đặt trước quy tắc dừng | E032: cắt trước block 4 thua cách đưa ít đoạn từ đầu ở cùng GFLOPs | Cải tiến bộ chấm điểm ở block 4 (với 2 đoạn, oracle cũng không hơn cách đưa ít đoạn từ đầu) |
| 20/12 | Thử trên lớp bị giấu trong 24 lớp trước (E034), rồi mới chạy 150 lớp còn lại (E035) | E033 huấn luyện và đánh giá trên cùng 24 lớp; video của 150 lớp còn lại không có trên máy | Fine-tune backbone ngay |

## 9. Kế hoạch 2 tuần tới (21/12 – 03/01)
Phụ thuộc quyết định của cô ở mục 10. Các việc đánh dấu (chung) làm được cho mọi phương án.

| Việc | Người phụ trách | Sản phẩm | Tiêu chí nghiệm thu | Hạn |
|---|---|---|---|---|
| (chung) Paper note cho CATEO, GC, VideoMAE; thêm 2 dòng mới vào `literature_matrix.csv` | T, M | `literature/paper_notes/…` | Mỗi note có ≥ 1 bảng số chép kèm số Table; venue đã xác minh | 24/12 |
| (chung) Bổ sung `compute_budget.md` §3 cho E006–E016; nhóm chốt tiêu chí S1-ref′ | M | `project/compute_budget.md`, log E030 | Số giờ khớp `experiment_log.csv` | 22/12 |
| (nếu chọn phương án (a), mục 10) **E035:** đánh giá `px` và tổ hợp cố định **đã có** trên 150 lớp SSv2 còn lại, không huấn luyện lại | M | `research/10_ssv2_px_tren_lop_moi.md` §3, notebook `E035_px_150_lop_ssv2_kaggle.ipynb` (đã chuẩn bị, **chưa chạy**) | Tiêu chí đã ghi trước: `px` hơn tổ hợp cố định ở cùng GFLOPs khi giữ 2 hoặc 3 đoạn (X1), và hơn chênh lệch pixel ở cùng mức đó (X2). Ước lượng ≈ 1–1,2 giờ T4 [Giả thuyết] | 27/12 |
| (chỉ khi bước trên đạt) Ước lượng chi phí fine-tune backbone với đầu vào 2–3 đoạn | M | Mục mới trong `project/compute_budget.md` | Có ước lượng giờ GPU cho ít nhất 1 cấu hình | 03/01 |
| (nếu chọn CATEO) Đọc 4 paper trong báo cáo CATEO (Look for the Change, Something-Else, Action Genome, Joint Discovery of Object States) | T | Paper notes | Xác định giao thức đánh giá và dataset (SSv2 / ChangeIt / Action Genome) | 01/01 |
| (nếu chọn CATEO) Ước lượng chi phí huấn luyện trên SSv2 và tìm checkpoint CLIP đã học SSv2 để lặp lại thăm dò E029 | T + M | Mục mới trong `project/compute_budget.md` | Có ước lượng giờ GPU cho ít nhất 1 cấu hình; ghi rõ checkpoint nào đã kiểm tra | 01/01 |

## 10. Câu hỏi cần cô góp ý
1. **Chọn hướng đi tiếp.** Trên UCF101/HMDB51 zero-shot, cả bản training-free lẫn bản có học của bộ chọn frame đều không hơn chọn đều, nên nhóm đề xuất không tiếp tục hướng GC trên hai dataset này. Còn 3 phương án:
   (a) **Chọn frame theo nội dung trên SSv2:** đã có kết quả dương đầu tiên (E033), còn giữ được so với tổ hợp cố định trên lớp chưa thấy (E034), và chi phí thử tiếp thấp. Rủi ro: lợi ích mới thấy theo GFLOPs, ở mức độ chính xác còn thấp, trên 24 lớp; với nhóm lớp chưa thấy, bộ chấm điểm có học không hơn chênh lệch pixel.
   (b) **CATEO:** mô hình hoá chuyển đổi trạng thái trên SSv2. Khoảng trống lớn và đã đo được (E029–E030), nhưng cần huấn luyện, tức cần nhiều GPU.
   (c) **Kết hợp:** bộ chọn frame có ý thức trạng thái, đánh giá cả độ chính xác lẫn chi phí. [Giả thuyết]
   Cả ba đều phải bỏ giao thức zero-shot hiện tại. Nhóm nghiêng về làm (a) trước, vì bước kiểm tra tiếp theo rẻ và cho biết có nên đầu tư fine-tune hay không. [nhóm xác nhận] Cô thấy hướng này có phù hợp không?
2. **GPU lab:** nếu chọn (b), (c), hoặc (a) đến bước fine-tune, nhóm có được dùng GPU lab không? GPU miễn phí (T4, giới hạn theo tuần) có thể không đủ để huấn luyện trên SSv2 [Giả thuyết].
3. **Giao thức:** nếu chuyển sang SSv2, cô muốn nhóm theo giao thức nào (few-shot, base-to-novel hay fully-supervised)?
4. **Kết quả âm tính:** nhóm có nên viết các kết quả E006–E010, E023–E026 (bộ chọn frame training-free và có học đều không hơn chọn đều) và E027–E030 (CLIP zero-shot bất biến thứ tự, có đối chứng dương) thành một phần phân tích trong bài báo không?
5. **Tiêu chí S1-ref′:** cô có đồng ý với tiêu chí đối chứng dương (gate Top-1 ≥ 50 %; D > 0 với CI95 > 0 ở Opening\|Closing và ≥ 8/12 cặp) không?
6. **Thước đo hiệu quả:** với bộ chọn frame ở đầu vào, lợi thế so với tổ hợp cố định có ở GFLOPs nhưng mất khi tính thời gian đầu–cuối, vì phải giải mã đủ 16 frame. Cô muốn nhóm lấy thước đo nào làm chính: GFLOPs, latency GPU hay thời gian đầu–cuối?
