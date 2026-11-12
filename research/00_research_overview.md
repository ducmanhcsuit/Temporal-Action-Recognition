# 00 – Tổng quan & Kế hoạch nghiên cứu (bản 1, 03/11/2026)

> Tài liệu kế hoạch chính. Chi tiết ở các file `01`–`06`. Nhãn: **[Paper]** = paper gốc báo cáo · **[Diễn giải]** = nhận xét của nhóm/trợ lý · **[Giả thuyết]** = chưa kiểm chứng.

## 1. Tổng quan đề tài

| Mục | Nội dung |
|---|---|
| Tên đề tài | Efficient Temporal Information Selection for Video Action Recognition |
| Hướng | Progressive Temporal Token Pruning / Merging – **đề xuất thu hẹp:** *giảm temporal token tiến trình có bảo toàn ngữ cảnh cho mô hình CLIP-video* (xem §6) |
| Nhóm | Trương Đức Mạnh (M), Nguyễn Thị Ái Trâm (T) · GVHD: TS. Dương Việt Hằng – UIT, ĐHQG-HCM |
| Baseline | TC-CLIP (ECCV 2024), CLIP ViT-B/16, 16 frame – code + checkpoint công khai (CC BY-NC 4.0) |
| Dataset | UCF101 (chính), HMDB51 (tổng quát hoá) |
| Metric | Top-1, GFLOPs (fvcore), throughput đo thật, số temporal token giữ lại, params, bộ nhớ đỉnh |
| Mục tiêu | Giảm ≥ 30–40% GFLOPs encoder ảnh của TC-CLIP mà Top-1 giảm ≤ 1 điểm, **và** tốt hơn đơn giản dùng ít frame hơn [mục tiêu kiểm tra, chưa có bằng chứng] |
| Mục tiêu dài hạn | Đề cương sau 1 tháng → bài báo trước khi tốt nghiệp |

**Lập luận khoa học.** TC-CLIP mã hoá mỗi frame qua đủ 12 lớp với 197 token, cộng thêm 96 context token; nó *đắt hơn* baseline frame-wise ViFi-CLIP (304 vs 285 GFLOPs, throughput 24 vs 38) [Paper, Table 6]. Chi phí gần như tuyến tính theo số frame mỗi lớp (`01` §3) → bỏ/gộp frame dư thừa ở lớp sâu giảm FLOPs trực tiếp. Riêng TC-CLIP, context tokens có thể giữ tóm tắt của frame bị loại – đây là điểm khác biệt tiềm năng so với công trình trước [Giả thuyết].

## 2. Hiện trạng (03/11/2026)

| Hạng mục | Trạng thái |
|---|---|
| Khảo sát chọn hướng (`../docs/`) | Xong (trước đây): Hướng 1 (chọn thông tin thời gian) được chọn |
| Xác minh TC-CLIP (paper, repo, HF) | **Xong** – `literature/paper_notes/2024_ECCV_TC-CLIP.md` |
| Kiểm tra tính mới lần 1 | **Xong ở mức abstract** – 63 mục trong `literature_matrix.csv`; 6 paper notes |
| Môi trường / dataset / GPU | **Chưa** – chưa tải UCF101, chưa chọn GPU, chưa chạy baseline |
| Thí nghiệm | **Chưa có thí nghiệm nào được chạy.** E001–E010 ở trạng thái `planned` |

## 3. Thông tin còn thiếu & giả định cần kiểm tra (TASK 2)

| # | Thông tin thiếu / giả định | Ảnh hưởng | Cách giải quyết |
|---|---|---|---|
| 1 | Giao thức UCF101: zero-shot (có số tham chiếu) hay supervised (TC-CLIP không có số) | Toàn bộ thiết kế thí nghiệm | Hỏi cô (Q1). **Giả định đang dùng: zero-shot + training-free** |
| 2 | GPU khả dụng | Phạm vi (có fine-tune hay không) | Hỏi cô (Q2). Giả định: Kaggle T4 ~30 h/tuần [chưa xác minh] |
| 3 | Mức tính mới cô yêu cầu, venue, hạn tốt nghiệp | Chọn Go vs Alt-1 | Hỏi cô (Q3, Q4) |
| 4 | TC-CLIP chạy được trên 1 GPU 16GB? (code cho 4×V100, Apex, mmcv-full 1.7) | Có thể phải đổi baseline | E001, giới hạn 4 ngày |
| 5 | Eval zero-shot có bật `wise_ft` không (docs 0,7 vs config 0,0) | Tái lập lệch số | Đọc script trước E002 |
| 6 | Checkpoint ViFi-CLIP zero-shot K400 tải được không: README có link SharePoint, nhưng chưa tải thử được (HEAD trả 404, có thể do server không hỗ trợ HEAD) [chưa xác minh] | E008, E012 | Mở link bằng trình duyệt; nếu chết thì hỏi tác giả, hoặc E008 dùng CLIP gốc làm đối chứng frame-wise |
| 7 | Code công khai của vid-TLDR, STA, TempMe | Có tái hiện baseline được không | Kiểm tra ở Tuần 1 |
| 8 | UCF101 "thiên về ngoại cảnh" – cần dẫn nguồn | Lập luận cho HMDB51/SSv2 | Tìm nguồn ở Tuần 1; đến lúc đó ghi [Diễn giải] |
| 9 | Kinh nghiệm PyTorch/Linux của 2 thành viên | Ước lượng thời gian | Nhóm tự đánh giá, cập nhật roadmap |

## 4. Chiến lược khảo sát tài liệu (TASK 4)

**Nguồn:** arXiv, CVF Open Access (CVPR/ICCV/ECCV + workshop), OpenReview (ICLR/NeurIPS), ACL Anthology, Google Scholar ("Cited by" của TC-CLIP, TempMe, vid-TLDR, STA, ToMe), Papers with Code, DBLP (lấy BibTeX).

**Từ khoá (ghi số kết quả + ngày tìm vào matrix):**
| Nhóm | Truy vấn |
|---|---|
| Lõi | "progressive temporal token merging video", "temporal token pruning action recognition", "layer-wise frame merging vision transformer", "token reduction CLIP video recognition", "efficient video CLIP token merging zero-shot" |
| Baseline | "TC-CLIP" cited-by, "ViFi-CLIP token", "X-CLIP efficient inference" |
| Cơ chế | "bipartite soft matching video", "temporal redundancy token", "adaptive token video transformer", "early exit video recognition" |
| Phản biện | "random token dropping baseline video", "token pruning throughput GPU speedup" |

**Tiêu chí chọn (inclusion):** (1) giảm token/frame/tính toán trong mô hình video hoặc ViT, hoặc là baseline CLIP-video; (2) hội nghị/tạp chí có bình duyệt, hoặc arXiv ≥ 2024 có liên quan trực tiếp; (3) có số liệu Top-1 + chi phí. **Loại (exclusion):** chỉ nén/lượng tử hoá mô hình; chỉ video dài/LLM không có ý tưởng chuyển được; không truy được nguồn gốc. **Ưu tiên đọc:** P0 (full text, 3 lượt) → P1 (lượt 2) → P2/P3 (abstract). Mỗi paper P0–P1 có 1 note theo `paper_notes/_template.md`.

## 5. Câu hỏi nghiên cứu & giả thuyết (tóm tắt – chi tiết `02`, `03`)

| RQ | Nội dung ngắn | Giả thuyết |
|---|---|---|
| RQ1 | Dư thừa giữa frame thay đổi theo lớp thế nào? | H1: tăng theo độ sâu |
| RQ2 | Giảm ở lớp nào, lịch nào? | H4: giảm muộn hại ít hơn |
| RQ3 | Hàm điểm nào thắng random? | H3: dư thừa thời gian > random ≥ 0,5 điểm |
| RQ4 | Cắt hay gộp? | H5: gộp tốt hơn khi giảm mạnh |
| RQ5 | Trade-off Top-1/GFLOPs/throughput | H2: −40% GFLOPs, −≤ 1 điểm, > uniform-input ≥ 1 điểm |
| RQ6 | Context tokens có giúp chịu giảm frame? (**mới**) | H6: TC-CLIP + A+ mất ít hơn ViFi-CLIP |
| RQ7 | Tổng quát sang HMDB51 / few-shot / ViFi-CLIP? | H7: xếp hạng giữ nguyên |

H0: giảm trong mạng không hơn dùng ít frame ở đầu vào – nếu đứng, báo cáo trung thực.

## 6. Khoảng trống nghiên cứu (tóm tắt – chi tiết `04`)

**Đánh giá thẳng:** giả thuyết ban đầu *không đủ mới* nếu phát biểu nguyên trạng – TempMe (ICLR'25) đã gộp thời gian tiến trình trong CLIP (retrieval), STA (ICCV'23) đã cắt tiến trình theo dư thừa thời gian (AR), Pollard & Wray (CVPRW'25) đã khảo sát lịch gộp theo lớp, vid-TLDR (CVPR'24) đã training-free trên UCF101 + ViFi-CLIP. Ghép các kỹ thuật này vào TC-CLIP **không** phải đóng góp.

**Khoảng trống hẹp còn lại** (chưa thấy công trình nào – cần tìm kỹ thêm):
- **G1** – tương tác giữa giảm temporal token và cơ chế context thời gian (TC-CLIP) → ứng viên phương pháp *A+ context-preserving*.
- **G2** – giảm temporal token training-free cho CLIP-AR dưới giao thức zero-shot/few-shot (ảnh hưởng tới lớp chưa thấy).
- **G3** – phân tích dư thừa theo lớp trong mô hình CLIP-video.

**Dự phòng:** Alt-1 phân tích thực nghiệm (G2+G3); Alt-2 giảm overhead của chính TC; Alt-3 chọn frame đầu vào.

## 7. Phương pháp (tóm tắt – chi tiết `05`)
Candidate A (cắt tiến trình) → B (gộp frame liền kề) → **A+ (cắt có bảo toàn context – ứng viên đóng góp)** → C (lai) → D (thích ứng). Tất cả training-free trên checkpoint zero-shot trước; fine-tune nhẹ chỉ khi cần. Đối chứng bắt buộc: uniform-input, random cùng lịch, ToMe, (vid-TLDR, STA-score nếu có code).

## 8. Lộ trình 4 tuần (tóm tắt – chi tiết `06`)

| Tuần | Trọng tâm | Sản phẩm chính | Mốc |
|---|---|---|---|
| 1 (02–08/11) | Tài liệu + môi trường | 10 paper notes P0/P1, matrix xác minh full text, E001, biên bản họp cô | Họp cô |
| 2 (09–15/11) | Tái lập baseline | E002–E005: Top-1 zero-shot, GFLOPs/throughput, đường cong dư thừa, đường uniform-input | **Báo cáo #01 – 15/11** |
| 3 (16–22/11) | Cài đặt phương pháp | Hook giảm frame + self-check; E006 (A), E007 (B) | – |
| 4 (23–29/11) | Kiểm chứng | E008 (A+), E009 (throughput), E010 (HMDB51), gap cập nhật, dàn ý proposal | **Báo cáo #02 – 29/11 + Go/Pivot** |

## 9. Phân công 2 tuần đầu (TASK 8)

| Ngày | Mạnh (kỹ thuật) | Trâm (tài liệu/phân tích) |
|---|---|---|
| T1 (03–04/11) | Gửi câu hỏi cho cô; đọc TC-CLIP lượt 3 | Đọc ToMe, vid-TLDR lượt 2 |
| T1 (05–06/11) | E001: dựng môi trường Kaggle, forward batch giả | E001: tải/kiểm tra UCF101, tạo `ucf101_dev1000.txt` |
| T1 (07–08/11) | Đọc TempMe, STA, Pollard & Wray; vẽ luồng tensor TC-CLIP | Đọc RLT, LITE, STTS, ViFi-CLIP; tìm kiếm bổ sung; hoàn thiện matrix + bib |
| T2 (09–11/11) | E002: eval zero-shot split 1 | Viết script trích CLS/patch theo lớp (hook) trên CLIP gốc |
| T2 (11–13/11) | E003: GFLOPs/throughput/memory | E004: phân tích dư thừa theo lớp trên TC-CLIP |
| T2 (12–14/11) | Hỗ trợ E005; chuẩn bị hook giảm frame (chưa chạy) | E005: đường uniform/random-input |
| T2 (15/11) | Báo cáo #01 (phần thí nghiệm) | Báo cáo #01 (phần tài liệu, khoảng trống) |

Tiêu chí nghiệm thu từng việc: `06_research_roadmap.md` §2.

## 10. Sản phẩm kỳ vọng (TASK 9)

| Sản phẩm | Hạn | Tiêu chí nghiệm thu |
|---|---|---|
| Paper notes P0 (6) + P1 (≥ 4) | 08/11 | Đủ 12 mục, có bảng số kèm số Table |
| `literature_matrix.csv` | 08/11 | Mọi dòng P0/P1 xác minh lại từ full text; thêm kết quả tìm kiếm bổ sung |
| Môi trường + dữ liệu (E001) | 08/11 | Forward chạy; 13.320 video; 3.783 test split 1 |
| Tái lập baseline (E002) | 12/11 | Lệch ≤ 2 điểm so với 80,4 hoặc giải thích được |
| Bảng hiệu quả (E003) | 13/11 | GFLOPs trong ±5% của 304; đủ điều kiện đo |
| Báo cáo #01 | 15/11 | Theo template; mọi số có Exp ID |
| Candidate A, B + self-check | 22/11 | $\rho=1$ trùng E002; GFLOPs khớp công thức |
| Báo cáo #02 + dàn ý proposal + quyết định Go/Pivot | 29/11 | Theo bảng cổng quyết định `06` §3 |

## 11. Rủi ro chính (chi tiết `06` §5)
1. **Tính mới không đủ** (cao) → A+/RQ6 là điểm khác biệt; dự phòng Alt-1.
2. **UCF101 quá dễ** → đối chứng uniform/random bắt buộc, thêm HMDB51.
3. **Môi trường TC-CLIP** (mmcv-full 1.7, Apex) → giới hạn 4 ngày, dự phòng ViFi-CLIP.
4. **Hạn mức GPU** → dev set 1.000 video, 1 view, lưới thu gọn.
5. **FLOPs ≠ throughput** → lịch tĩnh trước, đo E009.
6. **Overfit cấu hình trên test** → chọn trên dev set từ train split.

## 12. Câu hỏi cho GVHD (TASK 10)
Danh sách đầy đủ + chỗ ghi câu trả lời: `reports/supervisor_feedback/2026-11_questions.md`. Ba câu chặn tiến độ: (1) giao thức zero-shot vs supervised; (2) GPU; (3) mức tính mới chấp nhận được (A+ vs phân tích thực nghiệm).
