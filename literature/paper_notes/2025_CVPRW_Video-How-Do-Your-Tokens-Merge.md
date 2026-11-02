# Video, How Do Your Tokens Merge?

| Trường | Nội dung |
|---|---|
| Tác giả | Pollard & Wray |
| Năm / Venue | 2025 / CVPR Workshops (eLVM) |
| DOI / URL / Code | [arXiv 2506.03885](https://arxiv.org/abs/2506.03885) |
| Người đọc / ngày / lượt | Claude (abstract), 03/11/2026, lượt 1 → **Mạnh đọc lượt 2 ở Tuần 1** |

1. **Bài toán:** [Paper] Khảo sát có hệ thống ToMe training-free cho video.
2. **Đóng góp:** [Paper] So sánh gộp không gian–thời gian chung vs tách rời; lịch r_i theo lớp: hằng / giảm dần / tăng dần; ~2,5× tăng tốc.
3. **Kiến trúc:** TimeSformer, Motionformer, VideoMAE, ViViT.
4. **Mô hình hoá thời gian:** theo backbone.
5. **Cơ chế:** merge · không gian–thời gian hoặc tách rời · mọi lớp, có lịch · training-free.
6. **Dataset:** K400, SSv2, EPIC-KITCHENS-100 (AR).
7. **Metric:** Top-1, tăng tốc.
8. **Chi phí:** [đọc lượt 2].
9. **Điểm mạnh:** Là một **bài phân tích thực nghiệm được nhận ở workshop CVPR** → mẫu tham khảo cho hướng dự phòng "empirical study" của nhóm.
10. **Hạn chế:** [Diễn giải] Không có mô hình CLIP/vision-language, không có UCF101, không có zero-shot.
11. **Liên quan:** Làm yếu mọi khẳng định "lịch gộp theo lớp cho video là mới". RQ2/RQ5 phải so với các lịch của paper này.
12. **Cơ hội:** Lặp lại phân tích cho họ mô hình CLIP-video (zero-shot/few-shot) – chưa thấy công trình nào. [Diễn giải, cần tìm kỹ thêm]
