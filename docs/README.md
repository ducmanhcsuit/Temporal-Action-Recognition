# Quy trình khởi động NCKH – Nhận dạng / phát hiện hành động trong video

**Hạn nộp: ___**  ·  Người thực hiện: ___  ·  GV hướng dẫn: ___

Bộ tài liệu gồm 4 file:

| File | Dùng để |
|---|---|
| [README.md](README.md) | Quy trình tổng, lịch, việc Tuần 1, mẫu ghi chú và log (file này) |
| [huong-1-chon-frame.md](huong-1-chon-frame.md) | Hướng 1 – Chọn frame & kết hợp đặc trưng thời gian (UCF101, Accuracy + GFLOPs) |
| [huong-2-do-ben-vung.md](huong-2-do-ben-vung.md) | Hướng 2 – Độ bền vững của mô hình phát hiện hành động (UCF101-24, mAP) |
| [so-sanh-chon-huong.md](so-sanh-chon-huong.md) | Ma trận chọn hướng + câu hỏi cần hỏi cô |

> Xem sơ đồ: VS Code Markdown Preview **không** tự vẽ Mermaid – cài extension *Markdown Preview Mermaid Support* (`bierner.markdown-mermaid`), hoặc mở file trên GitHub/GitLab.

---

## 1. Các giai đoạn

```mermaid
flowchart TD
    A["0. Làm rõ đề bài với cô"] --> B["1. Đọc tài liệu"]
    B --> C["2. Tái lập baseline"]
    C --> D["3. Pilot cho cả 2 hướng"]
    D --> E{"4. Chọn hướng"}
    E -->|"Hướng 1"| F["5. Thiết kế thí nghiệm chính"]
    E -->|"Hướng 2"| F
    E -.->|"cả 2 pilot đều không khả thi"| A
    F --> G["6. Thực nghiệm + ablation"]
    G -.->|"kết quả không như giả thuyết"| F
    G --> H["7. Viết báo cáo"]
```

| # | Giai đoạn | Việc chính | Đầu ra | Tiêu chí "xong" |
|---|---|---|---|---|
| 0 | Làm rõ đề bài | Gặp cô, hỏi các câu ở [so-sanh-chon-huong.md §3](so-sanh-chon-huong.md#3-câu-hỏi-cần-hỏi-cô) | Biên bản họp ½ trang | Đã biết: giao thức đánh giá, sản phẩm cô kỳ vọng, hạn nộp, có GPU lab hay không |
| 1 | Đọc tài liệu | Đọc 2 paper chính (đủ 3 lượt) + lượt 1 các paper liên quan | Mỗi paper 1 ghi chú theo [mẫu §4](#4-mẫu-ghi-chú-đọc-paper) | Tự giải thích được ý tưởng chính của 2 paper chính trong 5 phút, không cần nhìn |
| 2 | Tái lập baseline | Chạy **eval** checkpoint công khai (không huấn luyện lại) | 1 dòng log/baseline | Số đo lại được lệch ≤ ~2 điểm so với số trong paper/repo, hoặc đã giải thích được vì sao lệch |
| 3 | Pilot | Thí nghiệm nhỏ ≤ 1 tuần, ≈ 10 giờ GPU/hướng | Bảng + 1 biểu đồ/hướng | Có số liệu thật đủ để chấm ma trận quyết định |
| 4 | Chọn hướng | Chấm ma trận trong [so-sanh-chon-huong.md](so-sanh-chon-huong.md), trình cô | Hướng đã chốt + phạm vi | Cô đồng ý bằng lời/tin nhắn |
| 5 | Thiết kế thí nghiệm chính | Viết câu hỏi nghiên cứu cuối cùng, phương pháp đề xuất, danh sách ablation, số seed | Kế hoạch thí nghiệm 1–2 trang | Mỗi thí nghiệm trả lời đúng 1 câu hỏi nghiên cứu, ước lượng được giờ GPU |
| 6 | Thực nghiệm | Chạy theo kế hoạch, ghi log đầy đủ | Bảng kết quả, biểu đồ | Mọi số trong báo cáo truy được về 1 dòng log |
| 7 | Viết báo cáo | Theo mẫu của khoa/trường | Báo cáo + slide | Cô duyệt bản cuối |

---

## 2. Lịch theo tuần

Ngày bắt đầu trong sơ đồ (02/11/2026) chỉ là mốc giả định – đổi dòng đầu tiên của mỗi task `a1` nếu bắt đầu ngày khác. Giai đoạn khảo sát + pilot gói trong **4 tuần**; từ Tuần 5 lập lịch chi tiết sau khi đã chốt hướng.

```mermaid
gantt
    title Khảo sát và pilot (Tuần 1-4)
    dateFormat YYYY-MM-DD
    axisFormat %d/%m
    section Tuần 1
    Gặp cô làm rõ đề bài          :a1, 2026-11-02, 2d
    Đọc 2 paper chính (lượt 1-2)  :a2, 2026-11-02, 5d
    Chuẩn bị Colab/Kaggle + dataset :a3, 2026-11-04, 3d
    section Tuần 2
    Đọc paper liên quan (lượt 1)  :b1, 2026-11-09, 5d
    Tái lập baseline Hướng 1      :b2, 2026-11-09, 3d
    Tái lập baseline Hướng 2      :b3, 2026-11-11, 3d
    section Tuần 3
    Pilot Hướng 1 (Kaggle)        :c1, 2026-11-16, 5d
    Pilot Hướng 2 (Kaggle/Colab)  :c2, 2026-11-16, 5d
    section Tuần 4
    Tổng hợp + chấm ma trận       :d1, 2026-11-23, 3d
    Trình cô và chốt hướng        :milestone, d2, 2026-11-26, 0d
    Kế hoạch thí nghiệm chính     :d3, 2026-11-26, 3d
```

Tài nguyên GPU (đều miễn phí, giới hạn có thể đổi theo thời gian):

- **Google Colab**: phiên tối đa 12 giờ, ngắt khi để rảnh; Google không công bố hạn mức GPU – FAQ chính thức: *"notebooks can run for at most 12 hours, depending on availability and your usage patterns"*, *"Colab does not publish these limits"* ([nguồn](https://research.google.com/colaboratory/faq.html)). → Dùng cho việc ngắn, lưu kết quả lên Google Drive thường xuyên.
- **Kaggle**: khoảng 30 giờ GPU/tuần, phiên tối đa 12 giờ, GPU T4/P100 – theo nguồn thứ cấp ([gpuperhour.com](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)); trang docs chính thức không đọc được trong phiên này → **[chưa xác minh]**, kiểm tra hạn mức thật trong *Kaggle → Settings*. → Dùng cho pilot chính (2 pilot ước lượng ≈ 8–13 giờ GPU, vừa hạn mức 1 tuần).

---

## 3. Checklist Tuần 1

Mỗi việc làm xong trong 1 buổi.

- [ ] Nhắn hẹn gặp cô; gửi trước danh sách câu hỏi ở [so-sanh-chon-huong.md §3](so-sanh-chon-huong.md#3-câu-hỏi-cần-hỏi-cô).
- [ ] Đọc lượt 1 paper TC-CLIP (tóm tắt, hình, kết luận) → điền mẫu ghi chú.
- [ ] Đọc lượt 1 paper ST2ST → điền mẫu ghi chú.
- [ ] Đọc lượt 2 TC-CLIP: vẽ lại sơ đồ phương pháp bằng tay, ghi các câu chưa hiểu.
- [ ] Đọc lượt 2 ST2ST: vẽ lại sơ đồ phương pháp, ghi các câu chưa hiểu.
- [ ] Tạo/kiểm tra tài khoản Kaggle, bật GPU cho notebook, ghi lại hạn mức GPU thực tế vào [§2](#2-lịch-theo-tuần).
- [ ] Trên Kaggle: tìm và gắn bản mirror UCF101 / UCF101-24 vào một notebook nháp (chỉ kiểm tra cấu trúc thư mục, chưa chạy gì).
- [ ] Đọc README repo baseline Hướng 1 (xem [huong-1 §4](huong-1-chon-frame.md#4-baseline-đề-xuất)): ghi lại lệnh eval, checkpoint, yêu cầu thư viện.
- [ ] Đọc README repo baseline Hướng 2 (xem [huong-2 §5](huong-2-do-ben-vung.md#5-baseline-đề-xuất)): ghi lại cách chuẩn bị dữ liệu và lệnh eval.
- [ ] Tạo bảng log thí nghiệm (Google Sheet hoặc `log.csv` trên Drive) theo [quy ước §5](#5-quy-ước-ghi-log-thí-nghiệm).

---

## 4. Mẫu ghi chú đọc paper

Đọc 3 lượt, mỗi lượt có mục đích riêng; đừng cố hiểu hết ngay lượt 1.

```text
# [Tên paper] – [Venue, năm] – [link] – [link code]

## Lượt 1 – Lướt (10–15 phút): đọc tiêu đề, abstract, hình, các tiêu đề mục, kết luận
- Bài toán: ...
- Đóng góp chính (≤ 3 ý): ...
- Dataset + metric: ...
- Có liên quan đến đề tài của mình không? Vì sao? ...

## Lượt 2 – Hiểu phương pháp (1–2 giờ): đọc kỹ phần phương pháp + thí nghiệm, bỏ qua chứng minh
- Sơ đồ pipeline (vẽ lại bằng tay, chụp ảnh dán vào):
- Input → các khối chính → output:
- Bảng kết quả quan trọng nhất (chép số + số trang/bảng):
- Ablation cho thấy thành phần nào quan trọng nhất:
- Chi phí tính toán (GFLOPs, số frame, GPU dùng để train):
- Thuật ngữ chưa hiểu → tra xong ghi nghĩa:

## Lượt 3 – Phản biện (2–4 giờ, chỉ với paper chính)
- Giả định ngầm của tác giả:
- Điểm yếu / thí nghiệm còn thiếu:
- Nếu mình làm lại, mình đổi gì?
- Ý tưởng có thể phát triển thành đóng góp của mình:
```

---

## 5. Quy ước ghi log thí nghiệm

Mỗi lần chạy = 1 dòng. Không có dòng log thì số đó không được đưa vào báo cáo.

| Cột | Ví dụ | Ghi chú |
|---|---|---|
| `run_id` | `h1-uniform-k8-s0` | `hướng-chiếnlược-tham số-seed` |
| `ngay` | 2026-11-16 | |
| `huong` | 1 / 2 | |
| `model_ckpt` | tên + link checkpoint | đúng file đã tải |
| `data_split` | UCF101 split1 test | ghi rõ nếu chỉ chạy tập con (vd 20%) |
| `config` | `K=8, strategy=uniform` hoặc `corruption=gauss, severity=3` | |
| `seed` | 0 | chiến lược ngẫu nhiên: chạy ≥ 3 seed, báo mean ± std |
| `metric` | Top-1 = …  /  frame-mAP@0.5 = … | |
| `gflops_per_video` | … | ghi rõ số view (clip × crop) |
| `gpu_type` / `gio_gpu` | T4 / 0.8 | để theo dõi hạn mức Kaggle/Colab |
| `notebook` | link Kaggle/Colab (bản đã lưu) | |
| `ghi_chu` | lỗi, khác biệt so với paper… | |

Thói quen tối thiểu: cố định seed; ghi phiên bản thư viện chính (`torch`, `mmaction2`…) vào ô đầu notebook; lưu file dự đoán thô (`.pkl`/`.json`) để tính lại metric mà không cần chạy lại GPU.
