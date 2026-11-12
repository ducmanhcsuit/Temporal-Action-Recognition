# Brief chung cho các subagent khảo sát (04/11/2026)

> File này là bối cảnh chung cho 8 subagent (T1–T8) chạy song song. Mỗi agent nhận thêm phần việc riêng của track trong prompt.

## 1. Dự án
- Đề tài NCKH sinh viên UIT (ĐHQG-HCM): **"Efficient Temporal Information Selection for Video Action Recognition"** — hướng Progressive Temporal Token Pruning/Merging, đang thu hẹp thành *giảm temporal token tiến trình có bảo toàn ngữ cảnh cho mô hình CLIP-video*.
- Baseline: **TC-CLIP** (ECCV 2024), CLIP ViT-B/16, 16 frame. Theo TC-CLIP Table 6 (ghi chép của nhóm): TC-CLIP 304 GFLOPs / throughput 24, ViFi-CLIP 285 GFLOPs / 38 — mỗi frame vẫn đi đủ 197 token × 12 lớp + 96 context token.
- Giao thức dự kiến: zero-shot K400 → UCF101 (chính), HMDB51 (tổng quát hoá); training-free; few-shot là phụ. Chỉ GPU miễn phí (Kaggle T4/P100, Colab); không train lại trên K400.
- Đánh giá tính mới hiện tại: ý tưởng gốc KHÔNG đủ mới vì TempMe (ICLR'25), STA (ICCV'23), vid-TLDR (CVPR'24), Pollard & Wray "Video, How Do Your Tokens Merge?" (CVPRW'25). Khoảng trống còn lại (chưa kiểm chứng kỹ):
  - **G1**: tương tác giữa giảm temporal token và context tokens của TC-CLIP (giữ thông tin frame bị cắt qua context) → ứng viên đóng góp chính.
  - **G2**: giảm temporal token training-free cho CLIP-AR dưới zero-shot / few-shot / base-to-novel.
  - **G3**: phân tích dư thừa giữa frame theo độ sâu lớp trong CLIP-video.
  - Dự phòng: **Alt-1** benchmark phân tích có kiểm soát; **Alt-2** giảm overhead của chính TC-CLIP; **Alt-3** chọn frame đầu vào.
- Chưa có thí nghiệm nào chạy xong.
- Đọc thêm nếu cần: `research/00_research_overview.md`, `research/04_research_gaps.md`, `literature/literature_matrix.csv` (63 paper L01–L63, phần lớn mới xác minh ở mức abstract), `literature/paper_notes/`.
- Hôm nay: **04/11/2026**. Ưu tiên công trình 2024–2026 (CVPR/ICCV/ECCV/NeurIPS/ICLR/ICML/AAAI/WACV 2025–2026, arXiv 2025–2026). Đừng giả định kiến thức sẵn có là đầy đủ — phải tìm.

## 2. Quy tắc bắt buộc
1. **Không bịa.** Chỉ đưa vào CSV paper mà bạn **đã thực sự mở trang** (WebFetch) trong phiên này. Không chắc → ghi `[chưa xác minh]`.
2. **Uy tín** = bình duyệt tại CVPR/ICCV/ECCV/NeurIPS/ICLR/ICML/AAAI/IJCAI/ACM MM/WACV/BMVC (kể cả workshop chính thức của CVPR/ICCV/ECCV, ghi rõ "Workshop") hoặc TPAMI/IJCV/TIP/TCSVT/TMM/TNNLS/TOMM; ACL/EMNLP/NAACL (main/Findings) chấp nhận cho track video-language. Preprint arXiv chỉ tính khi thuộc 2025–2026 và liên quan trực tiếp → venue ghi `arXiv (preprint)`.
3. **Venue phải xác minh** từ trang chính thức (CVF Open Access, OpenReview, DBLP, ACL Anthology, DOI/publisher, trang hội nghị). Chỉ dựa vào comment arXiv → cột `verified` ghi `partial (venue từ arXiv comment)`.
4. **URL gốc**: `https://arxiv.org/abs/<id>`, `https://openaccess.thecvf.com/...`, `https://openreview.net/forum?id=...`, `https://doi.org/...`, `https://aclanthology.org/...`. Không dùng link Semantic Scholar/Google Scholar làm URL chính.
5. **Nhãn** cho mọi khẳng định kỹ thuật trong file ghi chú: **[Paper]** (paper báo cáo, kèm Table/Figure), **[Forum]** (thảo luận; kèm link + ngày), **[Diễn giải]** (nhận xét của bạn), **[Giả thuyết]** (chưa kiểm chứng).
6. **Con số** luôn kèm nguồn + số Table/Figure. FLOPs: ghi quy ước nếu paper nói (fvcore 1 MAC = 1 FLOP hay khác; nếu paper không nói → "quy ước không nêu"). Throughput: ghi GPU, batch, độ phân giải, số frame, precision nếu có.
7. **Kết quả âm tính / phản biện** (không hơn random, FLOPs giảm nhưng latency không giảm, không tái lập được…) ghi ngang hàng với kết quả tích cực.
8. **Chỉ nghiên cứu**: không đăng ký tài khoản, không gửi form, không liên hệ tác giả, không dùng nguồn lậu (Sci-Hub, LibGen), không tải PDF về repo.
9. **Phạm vi ghi file**: chỉ tạo/sửa file trong `literature/survey_2026-11/tracks/` mang tiền tố track của bạn (ví dụ `t3_*`). Không sửa file nào khác trong repo. Script phụ trợ đặt trong scratchpad: `C:\Users\LOQ\AppData\Local\Temp\claude\724c699085707fdc\64fb1100-ece1-4e17-bbc0-2246d1b64bea\scratchpad`.
10. **Ghi dần**: cập nhật file sau mỗi ~5 paper để phần đã làm không mất nếu bị dừng.
11. WebSearch/WebFetch có thể là deferred tool → nạp bằng ToolSearch (`select:WebSearch,WebFetch`). Dùng WebSearch mode "standard" mặc định, "extended" cho công trình rất mới/ngách. Full text: ưu tiên `https://arxiv.org/html/<id>` hoặc trang CVF/OpenReview PDF.

## 3. File đầu ra của mỗi track (thư mục `literature/survey_2026-11/tracks/`)

### 3.1 `tN_papers.csv` — UTF-8, RFC 4180 (dùng Python `csv` module để ghi), đúng thứ tự cột:
```
id,title,first_author,year,venue,url,category,mechanism,granularity_location,training_free,datasets_task,frames_ucf101_protocols,relevance,priority,verified,note_file,access_level,in_existing_matrix,code_url
```
- `id`: paper mới dùng id tạm `TN-01`, `TN-02`… (N = số track); paper đã có trong L01–L63 giữ **L-id cũ**.
- `category`: dùng bộ hiện có — `A-2D, A-3D, A-transformer, A-VLM, B-frame, C-prune, C-merge, C-select, C-adaptive, D-baseline, Dataset`; được thêm `C-videoLLM` (nén token cho Video-LLM), `E-eval` (phương pháp luận/benchmark/phân tích).
- `mechanism`: 1 cụm ngắn tiếng Anh. `granularity_location`: đơn vị token + vị trí (input/lớp nào/tiến trình). `training_free`: yes/no/optional/n/a.
- `datasets_task`: dataset + nhiệm vụ. `frames_ucf101_protocols`: số frame/view; có UCF101/HMDB51 không, giao thức (ZS/FS/B2N/supervised).
- `relevance`: vai trò với đề tài (ví dụ "Novelty threat G1", "baseline bắt buộc", "ý tưởng chuyển được"). `priority`: P0 (đe doạ trực tiếp/baseline bắt buộc) → P3 (bối cảnh).
- `verified`: ghi rõ đã mở gì, ví dụ `yes (CVF page + full text)`, `yes (OpenReview + abstract)`, `partial (venue từ arXiv comment)`.
- `note_file`: `survey_2026-11/tracks/tN_notes.md` nếu có ghi chú trong file notes, ngược lại để trống.
- `access_level`: `full` (đã đọc phương pháp + bảng kết quả) | `abstract`.
- `in_existing_matrix`: L-id hoặc `no`. `code_url`: link repo chính thức nếu có, ngược lại trống.

### 3.2 `tN_forum.csv` — cột:
```
source,url,date,related_paper,insight,type,reliability
```
`type` ∈ {reviewer_critique, reproduction_issue, practitioner_tip, other}; `reliability` ∈ {high, medium, low} kèm lý do ngắn. `date` = ngày đăng của thảo luận (YYYY-MM-DD hoặc YYYY-MM). Nguồn: OpenReview reviews/rebuttal, GitHub issues, r/MachineLearning, r/computervision, Zhihu, alphaXiv/HF Papers.

### 3.3 `tN_notes.md` — tiếng Việt, giữ thuật ngữ tiếng Anh, các mục:
1. **Nhật ký tìm kiếm**: bảng `truy vấn | nguồn | ngày | số kết quả đã xem | số qua sàng lọc | số đưa vào`.
2. **Ghi chú full text**: mỗi paper `access_level=full` 6–12 dòng: bài toán, cơ chế (prune/merge/select · không gian/thời gian · vị trí · training-free?), dataset/giao thức, con số chính kèm Table, quy ước FLOPs + điều kiện throughput, hạn chế, liên quan G1/G2/G3.
3. **Hệ quả tính mới cho G1/G2/G3**: công trình gần nhất (link), giống/khác, kết luận sơ bộ (còn mới / mới một phần / đã bị làm).
4. **Hướng khả thi phát hiện** (≥2): mô tả 1–2 câu, công trình gần nhất, tính mới 1–5, khả thi trên GPU T4 miễn phí 1–5 + ước lượng giờ GPU, rủi ro chính.
5. **Điểm reviewer/giám khảo hay tấn công** (từ OpenReview/forum) + thí nghiệm phòng thủ.
6. **Danh sách [chưa xác minh]**.
7. **Trạng thái**: số paper mới, số paper cũ đã xác minh lại, số full text, số forum; chỉ tiêu nào chưa đạt và vì sao.

## 4. Báo cáo cuối của agent (tin nhắn trả về, ≤300 từ)
Số liệu đếm (mới / cũ xác minh lại / full / forum), 3 phát hiện quan trọng nhất, mối đe doạ tính mới lớn nhất cho G1, chỉ tiêu chưa đạt. Chi tiết nằm trong file, không chép lại.
