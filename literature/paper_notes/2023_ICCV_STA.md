# STA: Prune Spatio-temporal Tokens by Semantic-aware Temporal Accumulation

| Trường | Nội dung |
|---|---|
| Tác giả | Ding, S. et al. (đã xác minh first author; danh sách đầy đủ: chép từ arXiv ở lượt 2) |
| Năm / Venue | 2023 / ICCV |
| DOI / URL / Code | [arXiv 2308.04549](https://arxiv.org/abs/2308.04549) · code: [cần kiểm tra] |
| Người đọc / ngày / lượt | Claude (abstract), 03/11/2026, lượt 1 → **Mạnh đọc lượt 2 ở Tuần 1** |

1. **Bài toán:** [Paper] Tăng tốc video transformer bằng cắt token, không cần train.
2. **Đóng góp:** [Paper] Điểm quan trọng = dư thừa thời gian giữa các frame liên tiếp + tầm quan trọng ngữ nghĩa; cắt token **tiến trình, 3 lần bên trong mạng**.
3. **Kiến trúc:** ViT (VideoMAE), VideoSwin.
4. **Mô hình hoá thời gian:** tích luỹ thời gian (temporal accumulation) để đo token nào lặp lại giữa các frame.
5. **Cơ chế:** prune · không gian–thời gian · tiến trình (3 giai đoạn; vị trí lớp cụ thể: đọc lượt 2) · training-free.
6. **Dataset:** K400, SSv2 (AR). Không có UCF101, không có mô hình CLIP.
7. **Metric:** Top-1, GFLOPs, throughput [chép số ở lượt 2].
8. **Chi phí:** [đọc lượt 2].
9. **Điểm mạnh:** Gần nhất với "progressive temporal pruning cho AR"; training-free.
10. **Hạn chế:** [Diễn giải] Chưa thử trên mô hình CLIP frame-wise (nơi attention độc lập theo frame nên dư thừa thời gian không được "nhìn thấy" trong attention).
11. **Liên quan:** Đe doạ tính mới số 3; **baseline nên tái hiện** (điểm dư thừa thời gian của STA làm 1 hàm importance trong ablation RQ3).
12. **Cơ hội:** Kiểm tra STA-score có còn hiệu quả trên TC-CLIP; so với điểm [CLS]-attention có sẵn của TC-CLIP. [Giả thuyết]
