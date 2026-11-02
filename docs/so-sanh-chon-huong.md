# So sánh và chọn hướng

Chi tiết từng hướng: [huong-1-chon-frame.md](huong-1-chon-frame.md) · [huong-2-do-ben-vung.md](huong-2-do-ben-vung.md).
Điểm dưới đây chấm **trước pilot**, dựa trên khảo sát tài liệu. **Chấm lại sau pilot (Tuần 4)** bằng số đo thật.

---

## 1. Ma trận quyết định

Thang 1–5 (5 = tốt nhất cho mình; với "Rủi ro" thì 5 = rủi ro thấp).

| Tiêu chí | Trọng số | Hướng 1 – Chọn frame | Hướng 2 – Độ bền vững |
|---|---|---|---|
| Chạy được trên Colab/Kaggle | 25% | **5** – pilot chính ≈ 1–1,5 giờ GPU nhờ cache đặc trưng CLIP; TC-CLIP chỉ cần eval | **3** – eval đầy đủ 20–40 giờ (vượt hạn mức), phải rút gọn xuống ≈ 3–5 giờ; CPU giải mã + tạo nhiễu là nút thắt |
| Có sẵn code / checkpoint | 20% | **4** – TC-CLIP có code + checkpoint zero-shot; CLIP/X-CLIP nạp được qua `transformers`; nhưng code TC-CLIP viết cho 4 GPU | **4** – YOWOv2 có checkpoint UCF101-24 + lệnh eval sẵn; nhưng ST2ST **không có code**, repo YOWO dùng PyTorch cũ |
| Thời gian đến kết quả đầu tiên | 15% | **5** – sau khi cache xong, mỗi cấu hình chỉ mất vài giây | **3** – phải chuẩn bị dữ liệu UCF101-24 (không có mirror Kaggle) và viết bộ tạo nhiễu |
| Khả năng có đóng góp mới | 20% | **3** – chọn frame đã nhiều công trình (MGSampler, OCSampler, FrameExit…); khoảng trống là "chọn frame trước khi mã hoá cho mô hình kiểu TC-CLIP"; UCF101 ít đòi hỏi thông tin thời gian | **5** – khảo sát không tìm thấy công trình về nhiễu / TTA cho phát hiện hành động trên UCF101-24 → benchmark đã là đóng góp (*cần tìm kỹ thêm để chắc*) |
| Rủi ro | 10% | **4** – rủi ro chính: TC-CLIP hỏng khi K nhỏ → vẫn còn đường CLIP frame-mean | **2** – TTA cho detection chưa ai kiểm chứng; code video-mAP dễ lỗi; không có số tham chiếu |
| Phù hợp năng lực SV mới bắt đầu | 10% | **4** – pipeline phân loại đơn giản, metric dễ hiểu | **3** – phải hiểu detection, IoU, nối tube, frame-/video-mAP |
| **Tổng có trọng số** | 100% | **4,20** | **3,50** |

Cách tính: Hướng 1 = 0,25·5 + 0,20·4 + 0,15·5 + 0,20·3 + 0,10·4 + 0,10·4 = 4,20; Hướng 2 = 0,25·3 + 0,20·4 + 0,15·3 + 0,20·5 + 0,10·2 + 0,10·3 = 3,50.

**Kiểm tra độ nhạy:** nếu cô coi trọng tính mới hơn (đóng góp mới 35%, chạy được trên Colab 10%): Hướng 1 = 3,90; Hướng 2 = 3,80 → hai hướng gần như ngang nhau. Nghĩa là lựa chọn phụ thuộc chủ yếu vào **cô ưu tiên an toàn hay tính mới**, và vào **có GPU lab hay không**.

---

## 2. Khuyến nghị

**Mặc định: chọn Hướng 1**, vì với GPU miễn phí và người mới bắt đầu, hướng này cho kết quả thật nhanh nhất (đường cong Accuracy–GFLOPs có ngay trong tuần pilot), rủi ro thấp, và vẫn có khoảng trống rõ (TC-CLIP chọn token trong frame nhưng không chọn frame).

Vẫn chạy **cả 2 pilot** ở Tuần 3 (tổng ≈ 8–13 giờ GPU, vừa hạn mức Kaggle 1 tuần) rồi chấm lại.

**Đổi sang Hướng 2 nếu có ít nhất một trong các điều kiện:**

- Cô ưu tiên tính mới / muốn hướng tới bài báo, và chấp nhận rủi ro cao hơn.
- Có GPU lab hoặc cloud ≥ 24GB, hoặc nhiều giờ GPU hơn mức miễn phí → điểm "chạy được" của Hướng 2 lên 4–5.
- Pilot Hướng 2 chạy trọn 19 lượt trong ≤ 5 giờ GPU **và** có loại nhiễu làm frame-mAP sụt ≥ 15–20% tương đối.
- Pilot Hướng 1 cho thấy uniform, random và motion **chênh nhau không quá độ lệch giữa các seed** ở mọi K → khoảng trống của Hướng 1 trên UCF101 yếu.

**Cân nhắc lại cả hai (quay về giai đoạn 0)** nếu: TC-CLIP không chạy được trên T4 **và** YOWOv2 không tái lập được số sạch (lệch > 2 điểm sau khi đã sửa lỗi).

---

## 3. Câu hỏi cần hỏi cô

1. **Hướng 1 – giao thức:** "Accuracy trên UCF101" là theo zero-shot như TC-CLIP (train Kinetics-400, test UCF101 split 1), hay có giám sát (train/fine-tune trên UCF101)? TC-CLIP **không có** kết quả có giám sát trên UCF101.
2. **Hướng 1 – trọng tâm:** cô muốn tập trung vào *chọn frame* (trước khi đưa vào mô hình), *cách gộp đặc trưng thời gian* (như module TC), hay cả hai?
3. **Hướng 2 – tác vụ:** ST2ST là bài *nhận dạng* (1 nhãn/video) và kỹ thuật superframe phá toạ độ box, còn đề bài là *phát hiện* trên UCF101-24. Cô muốn: (A) đưa TTA sang detector YOWOv2, (B) làm nhận dạng trước rồi chuyển sang phát hiện, hay (C) tập trung vào tăng cường dữ liệu? Giai đoạn đầu chỉ báo frame-mAP được không?
4. **Hướng 2 – loại nhiễu:** chỉ cần nhiễu ảnh (noise, blur, sáng/tối, tương phản), hay cần cả nhiễu theo thời gian / nén video (rơi frame, MPEG, H.265)?
5. **Sản phẩm kỳ vọng:** báo cáo NCKH cấp khoa/trường, bài hội nghị (hội nghị nào?), hay báo cáo kỹ thuật? Một benchmark/phân tích có đo đạc cẩn thận có được tính là đóng góp không, hay bắt buộc có phương pháp mới?
6. **Thời hạn:** hạn nộp cuối và các mốc báo cáo tiến độ?
7. **Tài nguyên:** lab có GPU hoặc tài khoản cloud cho sinh viên không? Bao nhiêu giờ/tuần?
8. **Phạm vi:** chỉ chọn 1 hướng hay cô muốn làm cả 2? Có anh chị khoá trên làm hướng tương tự để hỏi không?

Ghi câu trả lời của cô ngay dưới đây, rồi chấm lại ma trận §1:

```text
Ngày họp: ___
1. ...
2. ...
```
