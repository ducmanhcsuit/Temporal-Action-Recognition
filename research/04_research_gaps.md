# 04 – Phân tích khoảng trống nghiên cứu (bản 1, 03/11/2026)

> Cơ sở: khảo sát lần 1 (abstract, trang HTML, repo; **chưa đọc full text** mọi paper). Các khẳng định về paper khác là **[Paper]** ở mức abstract. Phải đọc full text ở Tuần 1 trước khi đưa vào proposal.

## 1. Phân loại các phương pháp liên quan

| Nhóm | Phương pháp (venue) | Đơn vị | Vị trí | Prune / merge | Training-free | AR? | CLIP? |
|---|---|---|---|---|---|---|---|
| Chọn frame đầu vào | AdaFrame (CVPR'19), SCSampler (ICCV'19), FrameExit (CVPR'21), OCSampler (CVPR'22), MGSampler (ICCV'21) | frame/clip | input | select | không | có | không |
| Giảm token đầu vào | RLT (NeurIPS'24) | patch lặp theo thời gian | input | prune | có/không | có | không |
| Chọn token có học | STTS (ECCV'22) | frame + vùng | trong mạng | select | không | có | không |
| Cắt token tiến trình | **STA (ICCV'23)** | token không gian–thời gian | 3 giai đoạn trong mạng | prune | có | có (K400, SSv2) | không |
| Gộp token tổng quát | ToMe (ICLR'23), Pollard & Wray (CVPRW'25) | token | mọi lớp, có lịch | merge | có | có | không |
| Gộp token training-free | **vid-TLDR (CVPR'24)** | token nổi bật/nền | 4 block đầu | merge | có | có (**UCF101**, SSv2; **ViFi-CLIP** B2N) | có (1 thí nghiệm) |
| Gộp thời gian tiến trình | **TempMe (ICLR'25)** | frame → clip | lớp 9–11 CLIP | merge | không (LoRA) | **không** (retrieval) | có |
| Gộp không gian–thời gian | STTM (ACM TOMM), TESTA (EMNLP-F'23), FrameFusion (ICCV'25) | token | plug-in / lớp đầu | merge | khác nhau | STTM có | TESTA/FrameFusion: VLM |
| Video-LLM | FastV, DyCoke, PruneVid, FastVID, HoliTom | token thị giác | trước/trong LLM | cả hai | có | không | – |
| Context thời gian | **TC-CLIP (ECCV'24)** | seed token → context | mọi lớp | merge để **thêm** context | – | có | có |

## 2. Bảng khoảng trống

| Existing Method | Selection Strategy | Advantages | Limitations | Potential Improvement |
|---|---|---|---|---|
| Input frame selection (FrameExit, OCSampler…) | Chọn frame trước khi vào backbone, thường cần policy network học | Tiết kiệm lớn, đơn giản khi suy luận | Quyết định trước khi "hiểu" video; cần train policy; không dùng được đặc trưng trung gian | Quyết định ở lớp giữa khi đặc trưng đã có ngữ nghĩa [Giả thuyết] |
| RLT | Bỏ patch lặp lại giữa frame ở input | Training-free được, nhanh | Chỉ input-level, dựa trên pixel; nhạy với rung camera | Đo dư thừa trên đặc trưng sâu thay vì pixel [Giả thuyết] |
| STA | Điểm dư thừa thời gian + ngữ nghĩa, cắt 3 lần | Training-free, tiến trình, AR | Chưa thử trên CLIP frame-wise, chưa zero-shot, không UCF101 | Kiểm tra trên mô hình CLIP; dùng làm baseline/hàm điểm |
| ToMe / Pollard & Wray | Gộp cặp token giống nhau mỗi lớp, lịch r_i | Plug-and-play, đã khảo sát lịch | Trên mô hình frame-wise chỉ gộp *trong frame*; không có CLIP/zero-shot | Gộp theo trục thời gian giữa các frame |
| vid-TLDR | Gộp token nền theo độ nổi bật ở lớp đầu | Training-free, đã có UCF101 + ViFi-CLIP | Không tường minh theo thời gian; chỉ lớp đầu | Bổ sung giảm theo trục thời gian ở lớp sâu |
| TempMe | Gộp frame → clip tiến trình ở lớp 9–11 | Đúng "progressive temporal merging" trong CLIP | Retrieval, cần LoRA, lịch cố định, không xét context tokens | Training-free cho AR; lịch thích ứng; tương tác với context tokens |
| TC-CLIP | Chọn top-30% token theo [CLS]-attn, gộp thành 96 context tokens | SOTA CLIP-AR, có sẵn điểm quan trọng + code ToMe | **Tăng** FLOPs, giảm throughput; mỗi frame vẫn đủ 197 token × 12 lớp | Cắt/gộp frame ở lớp sâu, giữ thông tin frame bị loại qua context tokens [Giả thuyết – RQ6] |

## 3. Đánh giá tính mới của giả thuyết ban đầu

**Kết luận: giả thuyết ban đầu ("progressive temporal token pruning/merging để giảm chi phí AR") KHÔNG đủ mới nếu phát biểu nguyên trạng.** [Diễn giải]
- *Cắt tiến trình theo dư thừa thời gian cho AR* → STA đã làm (training-free, K400/SSv2).
- *Gộp thời gian tiến trình trong CLIP* → TempMe đã làm (cho retrieval).
- *Lịch gộp theo lớp cho video* → Pollard & Wray đã khảo sát.
- *Training-free merging trên UCF101 + ViFi-CLIP* → vid-TLDR đã có.

Ghép các kỹ thuật này lại cho TC-CLIP **chưa phải đóng góp** (theo yêu cầu đề bài: phải có khác biệt kỹ thuật + bằng chứng thực nghiệm).

**Khoảng trống hẹp còn lại** (chưa tìm thấy công trình nào, cần tìm kỹ thêm ở Tuần 1):
1. **G1 – Tương tác giữa giảm temporal token và cơ chế context thời gian.** Với TC-CLIP, frame bị cắt/gộp vẫn có thể đóng góp qua context tokens. Chưa ai đo hay khai thác điều này. → Ứng viên đóng góp: *context-preserving progressive temporal reduction* (Candidate A+ trong 05).
2. **G2 – Giảm temporal token training-free cho CLIP-AR trong giao thức zero-shot/few-shot.** Các phương pháp trên được đánh giá ở supervised (K400/SSv2) hoặc retrieval. Chưa rõ giảm token có làm hỏng khả năng tổng quát sang lớp chưa thấy (novel classes) không.
3. **G3 – Phân tích dư thừa theo lớp trong mô hình CLIP-video** (RQ1) – như Pollard & Wray nhưng cho họ CLIP + zero-shot.

## 4. Các hướng thay thế (nếu RQ6/G1 âm tính)

| Hướng | Nội dung | Ưu | Nhược | Đầu ra khả thi |
|---|---|---|---|---|
| **Alt-1 (khuyến nghị dự phòng)** – Phân tích thực nghiệm | Benchmark có kiểm soát: ToMe, vid-TLDR, STA-score, TempMe-schedule, random, uniform-input trên TC-CLIP/ViFi-CLIP, zero-shot + few-shot, UCF101 + HMDB51; đo FLOPs **và** throughput | Rủi ro thấp; G2 + G3 vẫn chưa ai làm; kết quả âm tính vẫn có giá trị | Đóng góp "phân tích", hợp workshop / hội nghị trong nước-khu vực hơn hội nghị lớn | Workshop paper / báo cáo NCKH |
| Alt-2 – Làm TC-CLIP rẻ hơn | Giảm overhead của chính TC (số context token k thích ứng theo video, ít lớp TC hơn, chọn seed rẻ hơn) | Gắn chặt baseline, dễ đo | Phạm vi hẹp, cải tiến nhỏ (TC-CLIP § đã có biến thể 3 lớp) | Phần phụ của paper chính |
| Alt-3 – Chọn frame đầu vào | Hướng 1 cũ trong `../docs/huong-1-chon-frame.md` | Pipeline rẻ (cache đặc trưng) | Rất đông công trình | Baseline/đối chứng cho hướng chính |

## 5. Việc cần làm để chốt khoảng trống (Tuần 1–4)
1. Đọc full text TempMe, STA, vid-TLDR, Pollard & Wray, LITE; điền `paper_notes/`.
2. Tìm thêm (Google Scholar "cited by" của TC-CLIP, TempMe, vid-TLDR; từ khoá ở `00_research_overview.md` §4) – đặc biệt công trình 2025–2026 giảm token cho CLIP-AR.
3. Sau E006–E008 (Tuần 3–4): cập nhật bảng §2 bằng số đo thật; quyết định G1 có đứng được không.
