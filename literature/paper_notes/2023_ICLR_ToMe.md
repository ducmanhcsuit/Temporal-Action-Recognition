# ToMe: Token Merging – Your ViT But Faster

| Trường | Nội dung |
|---|---|
| Tác giả | Bolya, D. et al. (danh sách đầy đủ: chép từ arXiv ở lượt 2) |
| Năm / Venue | 2023 / ICLR (oral) |
| DOI / URL / Code | [arXiv 2210.09461](https://arxiv.org/abs/2210.09461) · code: [cần kiểm tra – thường dẫn facebookresearch/ToMe] |
| Người đọc / ngày / lượt | Claude (abstract), 03/11/2026, lượt 1 → **Trâm đọc lượt 2 ở Tuần 1 (đọc kỹ thuật toán bipartite soft matching)** |

1. **Bài toán:** [Paper] Tăng tốc ViT không cần train lại.
2. **Đóng góp:** [Paper] Bipartite soft matching: chia token thành 2 tập xen kẽ, ghép r cặp giống nhau nhất (cosine của key) và lấy trung bình có trọng số; proportional attention theo kích thước token.
3. **Kiến trúc:** chèn vào mọi block ViT.
4. **Mô hình hoá thời gian:** không chuyên cho thời gian; với video gộp chung token không gian–thời gian.
5. **Cơ chế:** merge · tổng quát · mọi lớp (r token/lớp → giảm dần) · training-free (train tuỳ chọn).
6. **Dataset:** ImageNet; video AR (ViT-L, ~2,2× throughput, giảm ~0,2–0,3%) – dataset video: đọc lượt 2.
7. **Metric:** Top-1, throughput.
8. **Chi phí:** chi phí ghép cặp nhỏ so với attention [đọc số cụ thể].
9. **Điểm mạnh:** đơn giản, plug-and-play; **TC-CLIP đã dùng chính thuật toán này** để tạo context tokens → code có sẵn trong repo baseline.
10. **Hạn chế:** [Diễn giải] Trên mô hình frame-wise (attention trong từng frame), ToMe chỉ gộp trong frame nếu áp nguyên trạng → không khai thác dư thừa giữa frame.
11. **Liên quan:** Baseline merging tổng quát bắt buộc; nền tảng thuật toán cho Candidate B.
12. **Cơ hội:** Áp dụng bipartite matching **theo trục thời gian** (giữa token cùng vị trí / giữa frame) thay vì trong frame. [Giả thuyết]
