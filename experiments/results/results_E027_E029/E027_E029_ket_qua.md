# E027–E030 – Kết quả thăm dò thứ tự frame / trạng thái (E027–E028 chạy 14/12/2026, E029–E030 chạy 15/12/2026, Kaggle T4)

Nguồn số liệu: `results/E027/analysis/order_table.csv`, `results/E027/analysis/class_*.csv`, `results/E028/analysis/pairs_table.csv`, `results/E029/analysis/pairs_table.csv`, `results/E029/*_ssv2_pairs/{orig,rev}/metrics.json`, `results/E029/data.json`. Dòng tương ứng: E027–E030 trong `experiments/experiment_log.csv`. Tiêu chí S1 / S1-ref được chốt trước khi chạy trong header notebook `E027_E029_order_state_probe_kaggle.ipynb`. Tiêu chí S1-ref′ (E030) được ghi vào header notebook **trước** lần chạy 15/12, dưới dạng *đề xuất*; nhóm chưa xác nhận chốt chính thức.

Lưu ý về thư mục: output 15/12 được giải nén đè vào thư mục này. `setup/` (versions.json, inputs.json, pip_freeze.txt, patch diff của tc-clip/VideoX) giờ là của lần chạy 15/12. `versions.json` giống hệt lần 14/12 (torch 2.11.0, transformers 5.20.2, T4). `inputs.json` của 14/12 (thông tin ckpt ViFi-CLIP) bị ghi đè; `ViFi-CLIP_patch.diff` vẫn là của 14/12. `E029/skipped.json` là file cũ từ 14/12, không còn đúng.

## 1. E027 – Biến thể đầu vào (Top-1 %, 1 view, nhãn repo)

| Model | Dataset | orig | rev | shuf_s0 | static | half1 | half2 | % dự đoán đổi khi `rev` |
|---|---|---|---|---|---|---|---|---|
| TC-CLIP (16f) | UCF101 | 80,70 | 80,76 | 81,07 | 69,20 | 78,51 | 79,78 | 5,1 |
| X-CLIP HF (32f) | UCF101 | 74,04 | 73,96 | 74,04 | 63,36 | 71,66 | 72,38 | 0,3 |
| ViFi-CLIP (32f) | UCF101 | 77,58 | 77,58 | 77,58 | 66,14 | 76,13 | 75,68 | 0 |
| TC-CLIP | HMDB51 | 51,76 | 52,29 | 52,22 | 45,75 | 49,74 | 53,40 | 12,0 |
| X-CLIP HF | HMDB51 | 47,78 | 47,78 | 47,65 | 39,93 | 45,49 | 46,08 | 0,3 |
| ViFi-CLIP | HMDB51 | 51,31 | 51,31 | 51,31 | 43,59 | 48,76 | 50,20 | 0 |

`orig` khớp các lần chạy trước (TC-CLIP HMDB51 = E010 uniform T16; X-CLIP HF = E016 split 1; ViFi-CLIP lệch E002v/E014 split 1 ≤ 0,06 điểm do đi qua cache đặc trưng).

Nhận xét:
- **Thứ tự frame gần như không được dùng.** `rev` − `orig`: TC-CLIP +0,05 [−0,50; 0,61] (UCF101), +0,52 [−0,52; 1,63], McNemar p = 0,40 (HMDB51); X-CLIP HF −0,08 / 0,00; ViFi-CLIP 0 tuyệt đối. `shuf_s0` cho kết quả tương tự `rev` → không có cấu trúc theo chiều thời gian. (số đo của nhóm, `order_table.csv`)
- TC-CLIP đổi 5–12 % dự đoán khi đảo nhưng Top-1 không đổi có ý nghĩa: thay đổi trông như nhiễu (do cách ghép token kiểu ToMe phụ thuộc vị trí), không phải tín hiệu chiều. **[Diễn giải]**
- ViFi-CLIP bất biến **theo cấu trúc** (encode từng frame rồi lấy trung bình), nên "ủng hộ S1" của ViFi-CLIP là hiển nhiên, không phải phát hiện thực nghiệm. **[Diễn giải]**
- X-CLIP (dự kiến làm đối chứng "có dùng thứ tự") cũng gần như bất biến: 0,3 % dự đoán đổi, KL trung bình ≤ 5·10⁻⁵. Có thể vì phần duy nhất phụ thuộc vị trí là positional embedding của MIT, còn cross-frame message attention không có vị trí thời gian. **[Diễn giải, chưa xác minh trong code HF]**
- **Một frame tĩnh giữ 84–88 % Top-1** (`static` giảm 10,7–11,5 điểm trên UCF101, 6,0–7,8 điểm trên HMDB51, mọi p < 0,001). Nhiều frame có ích (đa dạng ngoại hình), thứ tự thì không. **[Diễn giải]**
- Nửa đầu/nửa cuối: `half1` giảm 1,5–2,6 điểm ở mọi model. Riêng TC-CLIP HMDB51, `half2` **cao hơn** `orig` +1,63 [0,13; 3,07], p = 0,033 – một kết quả đơn lẻ, chưa giải thích.
- Theo lớp: mức độ "nửa đầu ≠ nửa cuối" (`half_disagree_pct`) tương quan mạnh giữa 3 model (Spearman 0,75–0,92) → đây là tính chất của lớp/video hơn là của model. Các lớp phụ thuộc chuyển động nhiều nhất (static gap lớn): Fencing, HighJump, FrisbeeCatch, JumpRope, Diving (UCF101); somersault, clap, eat, brush hair (HMDB51). **[Diễn giải]**

## 2. E028 – Cặp hành động ngược chiều trên HMDB51 (324 video, split 1–3 gộp)

| Model | Cặp | fwd_acc2 % | rev_to_partner % | D (logit) [CI95] |
|---|---|---|---|---|
| TC-CLIP | sit\|stand | 50,0 | 50,0 | −0,030 [−0,088; 0,029] |
| X-CLIP HF | sit\|stand | 47,6 | 52,4 | −0,001 [−0,004; 0,002] |
| ViFi-CLIP | sit\|stand | 48,8 | 51,2 | 0 |
| TC-CLIP | catch\|throw | 45,5 | 55,1 | +0,013 [−0,030; 0,056] |
| X-CLIP HF | catch\|throw | 44,9 | 54,5 | −0,001 [−0,003; 0,001] |
| ViFi-CLIP | catch\|throw | 50,6 | 49,4 | 0 |

- Không model nào bị đảo video đẩy về lớp đối ứng (D ≈ 0, CI95 chứa 0).
- **Nhưng phép thử có độ nhạy thấp:** ngay cả với video gốc, phân biệt 2 lớp đã ở mức may rủi và lệch mạnh về `sit` (TC-CLIP: sit 74 %, stand 25 %; ViFi-CLIP: 80 % / 17 %); Top-1 51 lớp trên sit/stand chỉ 3–10 %. Mô hình không nhận ra `stand` thì không thể cho thấy hiệu ứng chiều. **[Diễn giải]**

## 3. E029 + E030 – Cặp mẫu câu ngược chiều trên SSv2 (1.440 video, 60 video × 24 lớp)

Dữ liệu: SSv2 validation, cắt bằng `make_ssv2_subset.py` (5.335 video của 24 lớp), notebook lấy 60 video/lớp theo `random.Random(0)`, **0 video lỗi giải mã** (`E029/data.json`). Cả 3 model chạy trên **cùng** danh sách `configs/E029_ssv2_pairs.txt`, biến thể `orig` / `rev`, 1 view.

### 3.1 Top-1 trên tập video cặp
| Model | Exp | Frame | Top-1 24 lớp orig / rev | Top-1 174 lớp orig / rev |
|---|---|---|---|---|
| TC-CLIP zero-shot | E029 | 16 | 7,85 / 7,85 | – |
| X-CLIP HF zero-shot | E029 | 32 | 6,94 / 6,94 | – |
| VideoMAE-B SSv2 (đối chứng dương) | E030 | 16 | 89,86 / 2,15 | **82,71** / 0,83 |

Mức ngẫu nhiên 24 lớp = 4,17 %. Gate E030 (Top-1 174 lớp trên `orig` ≥ 50 %) **đạt**. Phần tiền xử lý tự viết khớp `VideoMAEImageProcessor` của transformers (sai khác tuyệt đối lớn nhất 2,4·10⁻⁷).

### 3.2 Thăm dò chiều (`pairs_table.csv`, subset `both`, n = 120 mỗi cặp)
| Model | Cặp có D > 0, CI95 > 0 | CI95 chứa 0 | CI95 < 0 | D (logit) | fwd_acc2 % | rev_to_partner % | flip_rate % |
|---|---|---|---|---|---|---|---|
| TC-CLIP | 0/12 | 11/12 | 1/12 (Pushing trái→phải\|phải→trái: −0,012 [−0,022; −0,0017], p = 0,030) | −0,012 … +0,012 | 44,2–53,3 | 42,5–55,0 | 2,5–16,7 |
| X-CLIP HF | 0/12 | 11/12 | 1/12 (Approaching\|Moving away, camera: −0,0021 [−0,0038; −0,0002], p = 0,036) | −0,003 … +0,002 | 42,5–55,8 | 43,3–56,7 | 0–2,5 |
| VideoMAE-B | **12/12** | 0 | 0 | +5,50 … +10,85 (Opening\|Closing: 8,96 [8,25; 9,65]) | 95,0–100 | 83,3–100 | 85,0–100 |

Nhận xét:
- **Đối chứng dương hoạt động.** Đảo video đẩy VideoMAE sang lớp mẫu câu ngược chiều ở 83–100 % video của mọi cặp (signflip p = 0,0002 ở cả 12 cặp, mức nhỏ nhất đo được với 5.000 hoán vị). Như vậy đường ống thăm dò (chọn frame, đảo chỉ số, ánh xạ nhãn) phát hiện được hiệu ứng chiều; D ≈ 0 của các mô hình CLIP **không phải lỗi đường ống**. (số đo của nhóm)
- **TC-CLIP và X-CLIP không bị đảo video tác động:** Top-1 24 lớp `orig` và `rev` bằng nhau tuyệt đối; D ≈ 0 ở 11/12 cặp. Hai cặp có CI95 < 0 (ngược dấu, độ lớn ≈ 0,01 logit) là 2/24 phép thử có p < 0,05 danh nghĩa, không cặp nào còn ý nghĩa sau hiệu chỉnh Bonferroni (0,05/24 ≈ 0,002). **[Diễn giải]**
- **Giới hạn quan trọng:** ngay với video thuận, TC-CLIP và X-CLIP chỉ phân biệt 2 lớp trong cặp ở mức may rủi (`fwd_acc2` 42–56 %) và Top-1 24 lớp chỉ 7–8 %. Mô hình không nhận ra "Opening" so với "Closing" ngay cả khi video chạy đúng chiều, nên E029 không tách được hai khả năng "mô hình bỏ qua thứ tự" và "mô hình không hiểu mẫu câu SSv2". Bằng chứng mô hình bỏ qua thứ tự trên các lớp **mà nó nhận ra được** đến từ E027 (UCF101/HMDB51: `rev`, `shuf` không đổi Top-1). **[Diễn giải]**
- D tính theo đơn vị logit của từng mô hình nên **không so sánh trực tiếp giữa các mô hình** (biên độ margin: TC-CLIP ≤ 0,05, X-CLIP ≤ 0,14, VideoMAE ≈ 4–5,6). Để so sánh, dùng `rev_to_partner` và `flip_rate`. `flip_rate` của TC-CLIP lên tới 16,7 % chủ yếu do margin rất gần 0. **[Diễn giải]**
- VideoMAE trên 24 lớp này (82,71 %, 1 view) cao hơn con số 70,6 % trên model card HF (toàn bộ validation). Điều này hợp lý vì đây là tập con các lớp "chuyển động rõ" [Diễn giải, chưa xác minh].

## 4. Đối chiếu tiêu chí đã chốt trước

| ID | Tiêu chí | Kết quả | Kết luận |
|---|---|---|---|
| S1 (phần E028) | TC-CLIP, ViFi-CLIP: CI95 của D chứa 0 hoặc rev_to_partner ≤ 50 % | Đạt ở cả 2 cặp | Đạt (độ nhạy thấp, xem §2) |
| S1 (phần E027) | \|rev − orig\| ≤ 0,5 điểm | ViFi-CLIP 0; TC-CLIP UCF101 0,05; **TC-CLIP HMDB51 0,52 (repo) / 0,59 (nhãn sửa)** | **Không đạt trọn**: vượt ngưỡng ở TC-CLIP HMDB51, dù chênh không có ý nghĩa (CI95 chứa 0) |
| S1-ref | X-CLIP: D > 0 với CI95 > 0 trên sit\|stand | D = −0,001 [−0,004; 0,002] | **Không ủng hộ** – không có đối chứng dương |
| S1 (phần E029) | TC-CLIP: CI95 của D chứa 0 hoặc rev_to_partner ≤ 50 % | 12/12 cặp (11 cặp CI chứa 0; cặp còn lại rev_to_partner 43,3 %) | Đạt, nhưng mô hình ở mức may rủi ngay với video thuận (xem §3) |
| S1-ref (SSv2) | X-CLIP: D > 0 với CI95 > 0 | 0/12 cặp | **Không ủng hộ**, nhất quán với E027: X-CLIP bất biến thứ tự trong thực tế |
| S1-ref′ (E030, đề xuất) | Gate Top-1 174 lớp ≥ 50 %; VideoMAE D > 0, CI95 > 0 ở Opening\|Closing và ≥ 8/12 cặp | Gate 82,71 %; 12/12 cặp, Opening\|Closing 8,96 [8,25; 9,65] | **Đạt** – phép thăm dò nhạy với chiều thời gian |

Đọc chung sau E029–E030 **[Diễn giải]**: (1) phép thăm dò đã được kiểm chứng bằng đối chứng dương, nên kết quả "TC-CLIP / X-CLIP / ViFi-CLIP không phản ứng với việc đảo chiều" là đáng tin về mặt đo lường; (2) trên SSv2, các mô hình CLIP zero-shot thất bại ngay ở bước nhận dạng mẫu câu, nên khoảng trống thể hiện ở hai tầng: không nhận ra chuyển đổi trạng thái và không dùng thứ tự frame. Đọc trước E029 (giữ nguyên): dữ liệu phù hợp với ý "các mô hình CLIP-based zero-shot gần như không dùng thứ tự thời gian" (H1 của báo cáo CATEO), nhưng **chưa kiểm chứng được** ý "không khai thác chuyển đổi trạng thái", vì (a) không model nào làm đối chứng dương, (b) UCF101/HMDB51 thiên lệch tĩnh mạnh (1 frame giữ 84–88 % Top-1), (c) cặp HMDB51 ít video và mô hình không phân biệt được ngay cả chiều thuận. Ngưỡng điểm 0,5 nhỏ hơn mức nhiễu của HMDB51 (nửa độ rộng CI95 ≈ 1 điểm); lần sau nên chốt tiêu chí dạng tương đương theo CI.

## 5. Việc tiếp theo đề xuất
1. Đưa bảng §1, §3 và §4 vào báo cáo 2 tuần tới, nêu rõ: S1-ref (X-CLIP) thất bại; S1-ref′ (VideoMAE) đạt; S1 đạt nhưng mô hình CLIP ở mức may rủi trên các cặp SSv2.
2. Nhóm xác nhận lại tiêu chí S1-ref′ (đã ghi trước khi chạy, dạng đề xuất) để ghi chính thức.
3. Muốn tách "không dùng thứ tự" khỏi "không nhận ra lớp" trên SSv2: thăm dò một mô hình CLIP **đã học** các lớp SSv2 (ví dụ checkpoint few-shot / base2novel SSv2 của TC-CLIP, ≈ 7–17 % [Paper]) hoặc tự fine-tune nhẹ trên các cặp. Đây là thí nghiệm mới, cần ước lượng giờ GPU trước [Giả thuyết].

Giờ GPU: E027 2,63 h + E028 0,06 h (14/12); E029 0,23 h + E030 0,03 h (15/12). Đều là tổng `wall_time`, gồm giải mã, không gồm cài đặt. Xem `project/compute_budget.md` §3.
