# Câu hỏi cho buổi gặp GVHD – Tuần 1 (11/2026)

Gửi trước cho cô 1–2 ngày. Ghi câu trả lời ngay dưới mỗi câu; sau buổi họp cập nhật `research/` và `project/` tương ứng.

## A. Bắt buộc phải chốt (chặn tiến độ Tuần 2)

1. **Giao thức đánh giá trên UCF101.** TC-CLIP **không báo** kết quả supervised trên UCF101; chỉ có zero-shot (train K400 → test UCF101, TB 3 split: 80,4%), few-shot và base-to-novel (split 1). Nhóm đề xuất: giao thức chính = **zero-shot với checkpoint công bố + phương pháp training-free**; phụ = few-shot K nhỏ (fine-tune nhẹ). Cô có đồng ý, hay cần kết quả supervised (train trên UCF101)?
   > Trả lời:
2. **Tài nguyên GPU.** Lab có GPU / tài khoản cloud cho nhóm không (loại GPU, số giờ/tuần)? Nếu không, kế hoạch dựa trên Kaggle/Colab miễn phí (≈ 30 giờ T4/tuần) và **không** train lại trên K400.
   > Trả lời:
3. **Mức tính mới cần đạt.** Khảo sát cho thấy ý tưởng "progressive temporal token pruning/merging" đã có công trình rất gần: TempMe (ICLR 2025 – gộp thời gian tiến trình trong CLIP, cho retrieval), STA (ICCV 2023 – cắt tiến trình theo dư thừa thời gian cho AR), vid-TLDR (CVPR 2024 – training-free, đã có UCF101 + ViFi-CLIP). Nhóm đề xuất thu hẹp vào **tương tác giữa giảm temporal token và context tokens của TC-CLIP** (giữ thông tin frame bị cắt qua context). Nếu thí nghiệm không ủng hộ, chuyển sang **bài phân tích thực nghiệm có kiểm soát**. Cô thấy hướng nào chấp nhận được cho mục tiêu bài báo?
   > Trả lời:

## B. Ảnh hưởng đến kế hoạch dài hạn

4. **Venue mục tiêu và thời hạn:** cô nhắm hội nghị/tạp chí nào (trong nước, khu vực, workshop quốc tế)? Ngày tốt nghiệp/bảo vệ dự kiến của nhóm?
   > Trả lời:
5. **Dataset thứ hai:** HMDB51 zero-shot (rẻ, cùng checkpoint) có đủ để chứng minh tổng quát hoá không, hay cô muốn dataset nhạy thời gian hơn (SSv2 – tốn GPU hơn nhiều)?
   > Trả lời:
6. **Baseline dự phòng:** nếu không dựng được môi trường TC-CLIP trên GPU miễn phí trong 1 tuần, nhóm chuyển baseline chính sang ViFi-CLIP (frame-wise, đơn giản hơn) – cô có đồng ý?
   > Trả lời:
7. **Định nghĩa "temporal token":** nhóm định nghĩa là *toàn bộ token của một frame* (giảm theo trục thời gian), khác với gộp từng patch kiểu ToMe. Cô có muốn xét cả mức patch không?
   > Trả lời:

## C. Quy trình

8. **Báo cáo 2 tuần:** gửi qua email hay họp trực tiếp? Ngôn ngữ (Việt/Anh)? Mẫu ở `reports/biweekly/report_template.md` có phù hợp không?
   > Trả lời:
9. **Phân công và thứ tự tác giả** cho bài báo sau này – có cần thống nhất từ bây giờ không?
   > Trả lời:
10. Có anh/chị hoặc nhóm nào trong lab làm token pruning/CLIP-video để nhóm hỏi kinh nghiệm không?
   > Trả lời:

## Biên bản họp
```text
Ngày: ___   Thành phần: ___
Quyết định:
1.
Việc cần làm:
1.
```
