# vid-TLDR: Training Free Token Merging for Light-weight Video Transformer

| Trường | Nội dung |
|---|---|
| Tác giả | Choi, J. et al. (đã xác minh first author; danh sách đầy đủ: chép từ arXiv ở lượt 2) |
| Năm / Venue | 2024 / CVPR |
| DOI / URL / Code | [arXiv 2403.13347](https://arxiv.org/abs/2403.13347) · code: [cần kiểm tra] |
| Người đọc / ngày / lượt | Claude (abstract + HTML), 03/11/2026, lượt 1 → **Trâm đọc lượt 2–3 ở Tuần 1** |

1. **Bài toán:** [Paper] Giảm token video không cần train lại.
2. **Đóng góp:** [Paper] Gộp token dựa trên độ nổi bật attention; token nền (background) bị gộp; training-free.
3. **Kiến trúc:** áp dụng lên nhiều backbone (UMT cho retrieval, VideoMAE cho AR, ViFi-CLIP).
4. **Mô hình hoá thời gian:** không gộp theo trục thời gian một cách tường minh – gộp không gian–thời gian theo độ nổi bật. [Diễn giải từ abstract; xác nhận ở lượt 2]
5. **Cơ chế:** merge · không gian–thời gian · **nhiều lớp đầu (4 block đầu, có ngân sách/lớp)** · training-free.
6. **Dataset:** retrieval, QA; **AR trên UCF101 & SSv2 (VideoMAE); base-to-novel trên UCF101 với ViFi-CLIP.**
7. **Metric:** Top-1, GFLOPs [chép số ở lượt 2].
8. **Chi phí:** [đọc lượt 2].
9. **Điểm mạnh:** Training-free, đã chạy trên chính dataset (UCF101) và một mô hình CLIP (ViFi-CLIP) của nhóm.
10. **Hạn chế:** [Diễn giải] Gộp ở các lớp đầu theo độ nổi bật không gian, không khai thác dư thừa giữa các frame một cách tường minh.
11. **Liên quan:** **Baseline bắt buộc** (cùng dataset, cùng họ mô hình). Đe doạ tính mới số 2.
12. **Cơ hội:** So sánh trực tiếp trên TC-CLIP; xét gộp theo trục thời gian ở lớp sâu (bổ sung, không thay thế, gộp không gian ở lớp đầu). [Giả thuyết]
