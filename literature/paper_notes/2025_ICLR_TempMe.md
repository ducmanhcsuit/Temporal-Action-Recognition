# TempMe: Video Temporal Token Merging for Efficient Text-Video Retrieval

| Trường | Nội dung |
|---|---|
| Tác giả | Shen, L. et al. (đã xác minh first author; danh sách đầy đủ: chép từ arXiv ở lượt 2) |
| Năm / Venue | 2025 / ICLR |
| DOI / URL / Code | [arXiv 2409.01156](https://arxiv.org/abs/2409.01156) · code: [cần kiểm tra] |
| Người đọc / ngày / lượt | Claude (abstract + HTML), 03/11/2026, lượt 1 → **Mạnh đọc lượt 2–3 ở Tuần 1** |

1. **Bài toán:** [Paper] Giảm chi phí CLIP cho text-video retrieval do dư thừa thời gian giữa các frame.
2. **Đóng góp:** [Paper] Gộp token theo thời gian *tiến trình* trong CLIP ViT: ImgMe (gộp trong frame) rồi ClipMe (gộp giữa các clip + trong clip). Ví dụ 12 frame → 6 clip (lớp 9) → 3 (lớp 10) → 1 (lớp 11). Paper cho biết bắt đầu gộp sớm hơn thì hại.
3. **Kiến trúc:** [Paper] CLIP đóng băng + LoRA (~0,5M tham số).
4. **Mô hình hoá thời gian:** gộp frame kề nhau thành clip theo tầng → thời gian được mô hình hoá ngầm qua việc gộp.
5. **Cơ chế:** merge · thời gian (frame/clip) + không gian · **tiến trình qua lớp** · cần train LoRA.
6. **Dataset:** MSRVTT, ActivityNet, DiDeMo, LSMDC (retrieval) + QA. **Không có action recognition.**
7. **Metric:** R@1 …, GFLOPs, throughput [chép số ở lượt 2].
8. **Chi phí:** [đọc lượt 2].
9. **Điểm mạnh:** [Diễn giải] Gần như chính xác ý tưởng "progressive temporal token merging" của nhóm, đã được chấp nhận ở ICLR.
10. **Hạn chế:** [Diễn giải] Chỉ retrieval; cần train; lịch gộp cố định, không thích ứng theo video; không xét mô hình có context tokens như TC-CLIP.
11. **Liên quan:** **Đe doạ tính mới số 1.** Nếu nhóm chỉ "áp dụng progressive temporal merging cho AR", reviewer sẽ coi là "TempMe cho recognition".
12. **Cơ hội:** [Giả thuyết] (a) training-free trên checkpoint TC-CLIP; (b) dùng context tokens để giữ thông tin frame bị gộp/cắt; (c) lịch thích ứng theo nội dung; (d) phân tích riêng cho AR (UCF101 vs dữ liệu nhạy thời gian). Cần kiểm tra trong thực nghiệm, so sánh trực tiếp với lịch kiểu TempMe.
