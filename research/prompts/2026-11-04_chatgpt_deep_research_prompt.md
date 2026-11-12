# Prompt ChatGPT – Khảo sát toàn diện cho cuộc thi (04/11/2026)

- **Target:** ChatGPT (Deep Research / Agent mode; GPT-5.6 Sol, bật Pro hoặc Ultra nếu gói tài khoản có).
- **Trước khi gửi:** điền `[TÊN CUỘC THI…]`, đính kèm `literature/literature_matrix.csv`. ChatGPT tự quyết thời lượng chạy thực tế; nếu dừng sớm, nhắn: *"Tiếp tục từ mục Trạng thái để tiếp tục."*

```text
# Vai trò
Bạn là nhà nghiên cứu computer vision chuyên efficient video understanding (token pruning/merging, CLIP-based video recognition), làm trợ lý nghiên cứu cho một nhóm sinh viên. Bạn ưu tiên bằng chứng kiểm chứng được hơn độ dài.

# Mục tiêu
Khảo sát toàn diện, có kiểm chứng, MỌI hướng khả thi để nhóm dự thi [TÊN CUỘC THI — điền tên + link thể lệ + hạn nộp; nếu bỏ trống, xử lý ở track 8] với đề tài bên dưới: đọc ≥100 paper uy tín và các thảo luận học thuật (OpenReview, GitHub issues, diễn đàn), rồi xếp hạng các hướng theo tính mới, độ khả thi trên GPU miễn phí và khả năng đạt giải.

# Bối cảnh dự án (đã chốt, không đề xuất lại)
- Đề tài: "Efficient Temporal Information Selection for Video Action Recognition" — hướng Progressive Temporal Token Pruning/Merging, đang thu hẹp thành: giảm temporal token tiến trình có bảo toàn ngữ cảnh cho mô hình CLIP-video. Nhóm 2 sinh viên UIT (ĐHQG-HCM), có GVHD.
- Baseline: TC-CLIP (ECCV 2024), CLIP ViT-B/16, 16 frame. Theo Table 6 của TC-CLIP, mô hình này đắt hơn ViFi-CLIP (304 vs 285 GFLOPs; throughput 24 vs 38) vì mỗi frame vẫn đi đủ 197 token × 12 lớp, cộng 96 context token.
- Giao thức dự kiến: zero-shot K400 → UCF101 (chính) và HMDB51 (tổng quát hoá); phương pháp training-free; few-shot là phụ.
- Tài nguyên: chỉ GPU miễn phí (Kaggle T4/P100, Colab); KHÔNG train lại trên K400.
- Đánh giá tính mới hiện tại: ý tưởng gốc KHÔNG đủ mới vì TempMe (ICLR'25), STA (ICCV'23), vid-TLDR (CVPR'24), "Video, How Do Your Tokens Merge?" (Pollard & Wray, CVPRW'25). Khoảng trống còn lại (chưa kiểm chứng kỹ):
  - G1: tương tác giữa giảm temporal token và context tokens của TC-CLIP (giữ thông tin frame bị cắt qua context) → ứng viên đóng góp chính.
  - G2: giảm temporal token training-free cho CLIP-AR dưới zero-shot / few-shot / base-to-novel.
  - G3: phân tích dư thừa giữa các frame theo độ sâu lớp trong CLIP-video.
  - Dự phòng: Alt-1 benchmark phân tích có kiểm soát; Alt-2 giảm overhead của chính TC-CLIP; Alt-3 chọn frame đầu vào.
- File đính kèm literature_matrix.csv có 63 paper (L01–L63), phần lớn mới ghi ở mức abstract — dùng để chống trùng và xác minh lại.
- Chưa có kết quả thí nghiệm nào.

# Phạm vi tìm kiếm
Chia thành các track độc lập. Nếu có subagent / chế độ song song: mỗi track 1 subagent; agent chính chịu trách nhiệm khử trùng, đối chiếu và tổng hợp.
1. Token pruning/merging cho video transformer (action recognition).
2. Giảm temporal token trong mô hình CLIP-video và video-text (AR, retrieval).
3. Mô hình CLIP-video cho AR (zero-shot / few-shot / B2N) và chi phí tính toán của chúng.
4. Token reduction cho image ViT có thể chuyển sang trục thời gian — đặc biệt các cơ chế giữ thông tin token bị loại (ví dụ fused token của EViT, pooling của PPT): đây là đối thủ trực tiếp về tính mới của G1.
5. Nén visual token cho Video-LLM (FastV, DyCoke, PruneVid, FastVID, HoliTom và các công trình mới hơn) — ý tưởng chuyển được sang phía encoder.
6. Chọn/lấy mẫu frame; early-exit / adaptive computation cho video.
7. Phương pháp luận đánh giá: FLOPs vs latency thật, random baseline mạnh (LITE), khả năng tái lập, lỗi thường gặp.
8. Cuộc thi & venue: thể lệ, tiêu chí chấm, mốc thời gian, đề tài đoạt giải các năm trước gần chủ đề. Nếu chưa có tên cuộc thi: liệt kê các cuộc thi/giải thưởng NCKH sinh viên phù hợp tại Việt Nam (ví dụ cấp trường UIT, Euréka, Giải thưởng SV NCKH của Bộ GD&ĐT) và workshop/challenge efficient video 2026–2027, kèm nguồn.
Ưu tiên 2024–2026 (hôm nay là 04/11/2026). Bắt buộc quét "Cited by" của TC-CLIP, TempMe, vid-TLDR, STA, ToMe.
Nguồn paper: arXiv, CVF Open Access, OpenReview, ACL Anthology, Semantic Scholar, Google Scholar, DBLP, Hugging Face Papers, GitHub.
Diễn đàn: OpenReview reviews/rebuttal, GitHub issues của các repo liên quan, r/MachineLearning, r/computervision, Zhihu, thảo luận trên alphaXiv / HF Papers.

# Ràng buộc
- "Uy tín" = bình duyệt tại CVPR/ICCV/ECCV/NeurIPS/ICLR/ICML/AAAI/IJCAI/ACM MM/WACV/BMVC hoặc TPAMI/IJCV/TIP/TCSVT/TMM/TNNLS. Preprint arXiv chỉ được tính khi thuộc 2025–2026 và liên quan trực tiếp, gắn nhãn `preprint`. Nguồn diễn đàn KHÔNG tính vào 100 paper.
- ≥100 paper duy nhất, trong đó ≥40 KHÔNG có trong L01–L63; ≥25 paper đọc full text (phương pháp + bảng kết quả); phần còn lại tối thiểu abstract + bảng kết quả chính. Nếu lõi chủ đề không đủ 100 paper uy tín, mở rộng sang track lân cận và báo cáo số lượng thật theo track — NEVER độn bằng paper không liên quan.
- Không bịa: mọi paper phải mở được qua URL thật; venue xác minh trên trang chính thức (CVF / OpenReview / DBLP / DOI); không chắc thì ghi [chưa xác minh]. Mọi con số kèm nguồn + số Table/Figure.
- Gắn nhãn mỗi khẳng định kỹ thuật: [Paper] (paper báo cáo), [Forum] (thảo luận, kèm link + ngày), [Diễn giải] (nhận xét của bạn), [Giả thuyết] (chưa kiểm chứng).
- FLOPs ghi rõ quy ước (fvcore: 1 MAC = 1 FLOP, hay khác). Throughput ghi GPU, batch, độ phân giải, số frame, precision.
- Kết quả âm tính và phản biện (ví dụ: phương pháp không hơn random; FLOPs giảm nhưng latency không giảm) phải được báo cáo ngang hàng với kết quả tích cực.
- Chỉ nghiên cứu: không đăng ký tài khoản, không gửi form, không liên hệ tác giả, không dùng nguồn lậu (Sci-Hub, LibGen).
- Ngân sách: được chạy tới 5 giờ, được dùng subagent song song, không cần rút gọn để tiết kiệm token — ưu tiên độ phủ và kiểm chứng hơn tốc độ. Nếu phiên sắp kết thúc, xuất ngay phần đã có kèm mục "Trạng thái để tiếp tục" (track nào xong, đã đếm được bao nhiêu paper, còn thiếu gì).

# Đầu ra (tiếng Việt, giữ thuật ngữ tiếng Anh)
1. Tóm tắt điều hành (≤300 từ): top-3 hướng nên chọn, mối đe doạ tính mới lớn nhất, kết luận G1 còn đứng được không.
2. Quy trình tìm kiếm: truy vấn + nguồn + ngày; số lượng tìm thấy → sàng lọc → đưa vào, theo từng track.
3. literature_additions.csv (file nếu tạo được, nếu không thì code block), đúng thứ tự cột:
   id,title,first_author,year,venue,url,category,mechanism,granularity_location,training_free,datasets_task,frames_ucf101_protocols,relevance,priority,verified,note_file,access_level,in_existing_matrix,code_url
   - id mới bắt đầu từ L64; paper đã có trong L01–L63 giữ id cũ và cập nhật cột verified.
   - access_level = full | abstract; in_existing_matrix = L-id hoặc no; priority P0–P3 theo mức đe doạ / hữu ích cho đề tài.
4. forum_insights.csv: source,url,date,related_paper,insight,type,reliability — type ∈ {reviewer_critique, reproduction_issue, practitioner_tip, other}; ≥20 dòng.
5. Phân tích tính mới G1/G2/G3: mỗi gap liệt kê 3–5 công trình gần nhất (có link), điểm giống/khác, kết luận (còn mới / mới một phần / đã bị làm) và cách phát biểu đóng góp an toàn nhất.
6. Ma trận mọi hướng khả thi (≥10 hướng, gồm G1–G3, Alt-1–3 và hướng mới phát hiện). Mỗi hướng: mô tả 1–2 câu, công trình gần nhất, tính mới (1–5), khả thi trên GPU miễn phí (1–5, kèm ước lượng giờ GPU T4), rủi ro chính, thời gian tới kết quả đầu tiên, độ phù hợp tiêu chí cuộc thi (1–5). Nêu rõ thang chấm.
7. Những điểm giám khảo/reviewer sẽ tấn công (tổng hợp từ OpenReview + diễn đàn) và thí nghiệm để phòng thủ từng điểm.
8. Cuộc thi: thể lệ, tiêu chí chấm, mốc thời gian, ví dụ đề tài đoạt giải gần chủ đề — chỉ ghi những gì có nguồn.
9. Đề xuất top-3 chi tiết: đóng góp phát biểu trong 1 câu; thí nghiệm tối thiểu (dataset, baseline bắt buộc gồm uniform-input và random cùng lịch, metric); ước lượng giờ GPU T4; tiêu chí go/no-go.
10. Danh sách [chưa xác minh] và câu hỏi mở cần hỏi GVHD.

# Hoàn thành khi
- CSV paper có ≥100 dòng duy nhất, ≥40 dòng mới, ≥25 dòng access_level=full; mọi URL là link gốc (arXiv / CVF / OpenReview / DOI).
- CSV diễn đàn có ≥20 dòng, mỗi dòng có URL + ngày.
- Mục 1–10 đầy đủ; mọi con số có nguồn; mọi khẳng định kỹ thuật có nhãn.
- Chỉ tiêu nào chưa đạt: nói rõ thiếu bao nhiêu và vì sao — không làm tròn, không báo đạt khi chưa đạt.
```
