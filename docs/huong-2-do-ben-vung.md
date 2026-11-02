# Hướng 2 – Cải thiện tính ổn định của mô hình phát hiện hành động

> Phát hiện hành động không gian–thời gian (spatio-temporal action detection) = trong video, **khoanh hộp (box) quanh người** ở từng frame **và** gán nhãn hành động cho hộp đó; nối các hộp qua thời gian thành "ống" (tube).
> Khác với nhận dạng (recognition) – chỉ dự đoán 1 nhãn cho cả video.
> Mục tiêu hướng này: đo và giảm mức **sụt mAP** khi video bị nhiễu, mờ, thay đổi ánh sáng, bằng tăng cường dữ liệu (data augmentation) hoặc thích nghi mô hình lúc kiểm thử (test-time adaptation – TTA: cập nhật mô hình trên chính dữ liệu test, không cần nhãn).

Quy ước: mọi link đã được mở và kiểm tra trong phiên khảo sát ngày 30/10/2026. **[chưa xác minh]** = chưa kiểm tra được, phải tự kiểm tra lại trước khi dùng.

---

## 1. Phát biểu bài toán

Mô hình phát hiện hành động được train trên video sạch, nhưng video thực tế có nhiễu cảm biến, rung/mờ chuyển động, thiếu sáng. Cần: (1) **đo** mỗi loại nhiễu làm giảm frame-mAP / video-mAP trên UCF101-24 bao nhiêu; (2) **giảm** mức sụt đó với chi phí tính toán chấp nhận được.

**Câu hỏi nghiên cứu (RQ)**

- **RQ1.** Mỗi loại nhiễu (noise, blur, ánh sáng) ở từng mức độ làm frame-mAP@0.5 của một detector nhẹ (YOWOv2) giảm bao nhiêu? Loại nào nguy hiểm nhất?
- **RQ2.** Mức sụt đến chủ yếu từ **định vị người** (box) hay từ **phân loại hành động**?
- **RQ3.** Tăng cường dữ liệu khi fine-tune, hoặc TTA không cần nhãn, khôi phục được bao nhiêu phần mAP bị mất, và tốn thêm bao nhiêu thời gian suy luận?

**Giả thuyết kiểm chứng được** (ngưỡng là mục tiêu kiểm tra, không phải kết quả đã biết)

- **H1.** Ở mức nghiêm trọng cao nhất, Gaussian noise và motion blur làm frame-mAP@0.5 giảm ≥ 20% tương đối so với dữ liệu sạch.
- **H2.** Phần sụt do phân loại lớn hơn phần sụt do định vị: AP phát hiện người không phân lớp (class-agnostic AP) giảm ít hơn frame-mAP.
- **H3.** Chỉ cần ước lượng lại thống kê BatchNorm trên dữ liệu test bị nhiễu (không backprop) đã khôi phục được ≥ 1/3 phần mAP bị mất.

---

## 2. Paper chính: ST2ST (CVPR Workshops 2024)

| Mục | Thông tin |
|---|---|
| Tên | *ST2ST: Self-Supervised Test-time Adaptation for Video Action Recognition* |
| Tác giả | Masud An-Nur Islam Fahim, Mohammed Innat, Jani Boutellier (Univ. of Vaasa / KUET) |
| Venue | CVPR 2024 Workshops – *1st Workshop on Test-Time Adaptation: Model Adapt Thyself! (MAT)*, tr. 1057–1066 – [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2024W/MAT/html/Fahim_ST2ST_Self-Supervised_Test-time_Adaptation_for_Video_Action_Recognition_CVPRW_2024_paper.html) |
| arXiv / Code | Không có trong PDF và trang CVF; tìm không thấy repo → **không có code công khai [chưa xác minh hoàn toàn]** |

**Vấn đề.** Video test bị lệch phân bố so với lúc train (mưa, ánh sáng, nén), và luồng test có tương quan theo thời gian (lấy mẫu Dirichlet với tham số 0,001, theo RoTTA).

**Ý tưởng.**

- Mỗi clip 4 frame được ghép thành một ảnh **"superframe"** (xếp các frame thành lưới, giữ nguyên độ phân giải).
- Mô hình gốc được **đóng băng** làm teacher, cho logit trên clip thường.
- Mô hình đang thích nghi học sao cho logit trên superframe khớp teacher (L1), cộng thêm loss prototype lớp theo batch (L2).
- Thiết lập: Adam, lr 1e-3, 6 vòng lặp/batch, batch ≤ 4 do giới hạn bộ nhớ GPU. Không cần dữ liệu train.

**Thiết lập thí nghiệm.** Backbone VideoSwin, VideoMAE, UniFormer-V2; dataset **chỉ Kinetics-400 và SSv2**, dùng bộ nhiễu của ViTTA; ablation theo từng loại nhiễu (Table 4): zoom, brightness, saturation, contrast, resolution, noise, blur, JPEG.

**Kết quả chính** – Top-1 trên dữ liệu nhiễu, Table 2, K400 / SSv2 ([CVF](https://openaccess.thecvf.com/content/CVPR2024W/MAT/html/Fahim_ST2ST_Self-Supervised_Test-time_Adaptation_for_Video_Action_Recognition_CVPRW_2024_paper.html)):

| Backbone | Không thích nghi | Có ST2ST |
|---|---|---|
| VideoSwin | 47,17 / 42,18 | 54,57 / 53,24 (dùng 8 frame thay vì 32) |
| VideoMAE | 54,11 / 42,04 | 71,59 / 59,10 |
| UniFormer-V2 | 49,30 / 44,48 | 73,40 / 56,23 |

So với phương pháp khác trên VideoSwin (Table 3): ViTTA 54,55 / 49,66; ST2ST 54,57 / 53,24.

**Hạn chế (nhận xét của mình)**

- Không có code; chỉ phân loại; không thí nghiệm trên UCF101.
- Mỗi batch thêm 6 lần backward → độ trễ cao; batch tối đa 4.
- Số baseline ở Table 3 trùng khớp Table 1 của ViTTA (batch 8) → có vẻ chép lại chứ không chạy lại; so VideoSwin 8 frame với 32 frame là không cân bằng; ablation chỉ trên tập con 2.900 video.
- **Superframe là phép xếp lưới không gian → phá vỡ toạ độ box**, nên không dùng thẳng cho bài toán phát hiện được.

**Chỗ có thể cải tiến:** thay superframe bằng một tác vụ tự giám sát không đụng tới toạ độ (ví dụ đảo thứ tự frame, nhất quán giữa 2 phép tăng cường quang học) để dùng được cho detector.

### ⚠️ Điểm lệch 2 – Nhận dạng (ST2ST) vs phát hiện (đề bài)

| | ST2ST | Đề bài Hướng 2 |
|---|---|---|
| Tác vụ | Nhận dạng: 1 nhãn/clip | Phát hiện: box + nhãn mỗi frame, nối thành tube |
| Dataset | K400, SSv2 (bản nhiễu) | UCF101-24 |
| Metric | Top-1 Accuracy | frame-mAP, video-mAP |

**Khảo sát (≈ 18 lượt tìm) không tìm thấy công trình nào về độ bền vững với nhiễu hay TTA cho phát hiện hành động không gian–thời gian trên UCF101-24.** Gần nhất chỉ có:

- Agarwal và cs., *Unsupervised Domain Adaptation for Spatio-Temporal Action Localization*, BMVC 2020 ([arXiv 2010.09211](https://arxiv.org/abs/2010.09211)) – thích nghi **giữa các dataset**, không phải nhiễu; không có code.
- T3AL, *Test-Time Zero-Shot Temporal Action Localization*, CVPR 2024 ([arXiv 2404.05426](https://arxiv.org/abs/2404.05426)) – chỉ định vị theo **thời gian**, không có box.
- Cách đo độ bền vững cho detector có thể mượn từ Michaelis và cs., *Benchmarking Robustness in Object Detection* (dẫn trong [bethgelab/imagecorruptions](https://github.com/bethgelab/imagecorruptions)).

→ Đây vừa là **rủi ro** (không có số liệu tham chiếu) vừa là **cơ hội** (một benchmark đo được đã là đóng góp). Nên tìm kỹ thêm ở Tuần 2 trước khi khẳng định với cô.

**3 cách bắc cầu (để hỏi cô):**

| Cách | Nội dung | Ưu | Nhược |
|---|---|---|---|
| **A. Đưa TTA không cần box sang YOWOv2** | Ước lượng lại thống kê BatchNorm; Tent (tối thiểu entropy) trên điểm lớp của các box tin cậy; căn chỉnh thống kê đặc trưng backbone 3D kiểu ViTTA | Đúng tinh thần ST2ST, đúng đề bài | Chưa ai chứng minh hiệu quả trên detection; YOWOv2 có dùng BatchNorm không **[chưa xác minh]** |
| **B. Làm nhận dạng trước, rồi chuyển** | Tái lập TTA với checkpoint UCF101 + dữ liệu nhiễu ViTTA đã công bố, rồi đưa phương pháp tốt nhất sang detector | Có số liệu tham chiếu để kiểm tra pipeline | Lệch đề bài ở giai đoạn đầu; dữ liệu nhiễu UCF101 ≈ 83,8 GB |
| **C. Bền vững nhờ tăng cường dữ liệu** | Fine-tune ngắn YOWOv2-Tiny với AugMix / nhiễu tổng hợp; theo giao thức của Schiappa: train ở mức 1–3, test ở mức 4–5 và loại nhiễu chưa thấy | Đơn giản, chắc có kết quả | Cần GPU để fine-tune; đóng góp ít mới hơn |

→ **Giả định đang dùng:** pilot chỉ làm benchmark (đo, chưa sửa); giai đoạn chính kết hợp **C** (chắc ăn) và **A** (phần mới). **Cần cô xác nhận** – xem [so-sanh-chon-huong.md §3](so-sanh-chon-huong.md#3-câu-hỏi-cần-hỏi-cô).

---

## 3. Benchmark nhiễu cho video và công cụ

| Nguồn | Nội dung | Link |
|---|---|---|
| Schiappa và cs., CVPR 2023 (tr. 14698–14708) | HMDB51-P, **UCF101-P**, Kinetics400-P, SSv2-P; 90 nhiễu = loại × 5 mức. Noise (Gaussian, shot, impulse, speckle), blur (zoom, motion, defocus), digital (JPEG, MPEG1, MPEG2), thời gian (đổi tốc độ, đảo ngược, xáo trộn, đóng băng frame…), camera (xoay, tịnh tiến) | [paper](https://openaccess.thecvf.com/content/CVPR2023/html/Schiappa_A_Large-Scale_Robustness_Analysis_of_Video_Action_Recognition_Models_CVPR_2023_paper.html), [code](https://github.com/Maddy12/ActionRecognitionRobustnessEval); không thấy link tải trực tiếp bộ -P |
| ViTTA – Lin và cs., CVPR 2023 (tr. 22952–22961) | 12 nhiễu ở mức 5 (Gaussian/pepper/salt/shot/impulse noise, zoom/defocus/motion blur, JPEG, contrast, rain, H.265 ABR) trên UCF101, SSv2, K400. TANet trên UCF101: sạch 96,67 → nhiễu 51,35 → ViTTA 78,20 | [paper](https://openaccess.thecvf.com/content/CVPR2023/html/Lin_Video_Test-Time_Adaptation_for_Action_Recognition_CVPR_2023_paper.html), [code](https://github.com/wlin-at/ViTTA), [dữ liệu + checkpoint UCF101](https://huggingface.co/datasets/wlin21at/ViTTA) (UCF101 nhiễu ≈ 83,8 GB) |
| Yi và cs., NeurIPS 2021 Datasets & Benchmarks | Nguồn gốc các bộ video -C, có script sinh nhiễu | [code](https://github.com/Newbeeyoung/Video-Corruption-Robustness), arXiv 2110.06513 |
| `imagecorruptions` | `corrupt(img, corruption_name, severity=1..5)`: 15 nhiễu ImageNet-C + 4 nhiễu thêm (speckle noise, Gaussian blur, spatter, saturate), mọi kích thước ảnh; `pip install imagecorruptions` | [bethgelab/imagecorruptions](https://github.com/bethgelab/imagecorruptions), gốc ImageNet-C: [hendrycks/robustness](https://github.com/hendrycks/robustness) |

UCF101-24 là tập con của UCF101 → có thể tái dùng video nhiễu của ViTTA nếu số frame được giữ nguyên **[chưa xác minh]**.
Lưu ý: nhiễu `brightness` kiểu ImageNet-C làm ảnh **sáng hơn**; trường hợp **thiếu sáng** cần tự viết (giảm gamma/độ sáng) **[kiểm tra lại trong code]**.

---

## 4. Paper liên quan

| Paper | Năm | Venue | Link | Code | Liên quan |
|---|---|---|---|---|---|
| Tent (Wang và cs.) | 2021 | ICLR | [arXiv 2006.10726](https://arxiv.org/abs/2006.10726) | [DequanWang/tent](https://github.com/DequanWang/tent) (đã lưu trữ) | TTA đơn giản nhất: tối thiểu entropy, chỉ cập nhật tham số BatchNorm → dễ đưa sang detector |
| ViTTA (Lin và cs.) | 2023 | CVPR | xem §3 | [wlin-at/ViTTA](https://github.com/wlin-at/ViTTA) | TTA cho video bằng căn chỉnh thống kê đặc trưng, không cần box → ứng viên số 1 cho cách A |
| TeCo | 2023 | ICLR | [arXiv 2302.14309](https://arxiv.org/abs/2302.14309) | không thấy | Entropy + loss nhất quán theo thời gian |
| Schiappa và cs. | 2023 | CVPR | xem §3 | xem §3 | Giao thức benchmark độ bền vững video (UCF101-P) |
| Yi và cs. | 2021 | NeurIPS D&B | arXiv 2110.06513 | xem §3 | Giao thức nhiễu video -C |
| AugMix | 2020 | ICLR | [arXiv 1912.02781](https://arxiv.org/abs/1912.02781) | [google-research/augmix](https://github.com/google-research/augmix) | Baseline tăng cường dữ liệu cho cách C (2020, cũ hơn mốc 2021 nhưng là chuẩn) |
| Agarwal và cs. | 2020 | BMVC | [arXiv 2010.09211](https://arxiv.org/abs/2010.09211) | không có | Thích nghi miền cho định vị hành động không gian–thời gian – gần đề bài nhất |
| YOWOv2 (Yang và cs.) | 2023 | arXiv (venue **[chưa xác minh]**) | [arXiv 2302.06848](https://arxiv.org/abs/2302.06848) | [yjh0410/YOWOv2](https://github.com/yjh0410/YOWOv2) | Detector nhẹ, baseline chính |

Đọc thêm nếu còn thời gian: PixMix (CVPR 2022, được Schiappa thử cho video; code **[chưa xác minh]**), T3AL (CVPR 2024).

---

## 5. Baseline đề xuất

Detector có checkpoint UCF101-24 công khai (F-mAP = frame-mAP, V-mAP = video-mAP, đều ở IoU 0,5, split 1):

| Mô hình | Checkpoint | F-mAP | V-mAP | GFLOPs / Params | FPS (RTX 3090, batch 1) | Đánh giá |
|---|---|---|---|---|---|---|
| **YOWOv2-Nano / Tiny** (K = 16 frame) | GitHub releases `yowo_v2_{nano,tiny}_ucf24.pth` | 78,8 / 80,5 | 48,0 / 51,3 | 1,3 / 2,9 G; 3,5M / 10,9M | 42 / 50 | **Chọn làm baseline chính** |
| YOWOv2-Large (K = 32) | có | 87,0 | 52,8 | 91,9 G; 109,7M | 22 | Chạy được trên T4 nhưng chậm |
| YOWO (16 frame) | Dropbox / Baidu | 80,4 | 48,8 | 43,7 G; 121,4M | 34 | Code cũ |
| YOWOv3 | [HF](https://huggingface.co/manh6054/YOWOv3) | 88,33 (abstract chỉ ghi "mAP") | không ghi | 39,8 G; 59,8M | không ghi | Chỉ arXiv; README nói môi trường lỗi trên Windows |

Nguồn: [YOWOv2 repo](https://github.com/yjh0410/YOWOv2), [YOWOv2 arXiv](https://arxiv.org/abs/2302.06848) (Table II có số YOWO); [YOWO repo](https://github.com/wei-tim/YOWO), [arXiv 1911.06644](https://arxiv.org/abs/1911.06644); [YOWOv3 repo](https://github.com/AakiraOtok/YOWOv3), [arXiv 2408.02623](https://arxiv.org/abs/2408.02623).

Lệnh eval của YOWOv2: `python eval.py -d ucf24 -v yowo_v2_tiny --cal_frame_mAP` (hoặc `--cal_video_mAP`).
**Chạy trên T4 16GB?** Nano/Tiny: được (rất nhẹ); nút thắt là **CPU giải mã ảnh + tạo nhiễu**, không phải GPU. FPS trên T4 **[chưa xác minh]**.

---

## 6. Dataset UCF101-24

- 3.207 video chưa cắt (untrimmed), 24 lớp; mọi paper báo cáo trên **split 1**.
- **Annotation đã sửa** (nên dùng): [gurkirt/corrected-UCF101-Annots](https://github.com/gurkirt/corrected-UCF101-Annots) – 3.194 video annotation tốt, đánh giá trên "911 test videos of split 1"; có `finalAnnots.mat`, `pyannot.pkl` và code MATLAB `compute_mAPs.m`. Số video train split 1: **[chưa xác minh]**.
- Nguồn tải (frame + annotation):
  - Google Drive của YOWOv2: [link](https://drive.google.com/file/d/1Dwh90pRi7uGkH5qLRjQIFiEmMJrAog5J).
  - Gói `UCF101_v2.tar.gz` của MMAction2 (rgb-images, brox-images, `UCF101v2-GT.pkl`, lấy từ MOC, dựa trên annotation đã sửa): [hướng dẫn](https://mmaction2.readthedocs.io/en/latest/dataset_zoo/ucf101_24.html).
  - Dung lượng các gói: **[chưa xác minh]**. Mirror Kaggle: **không tìm thấy** → tải 1 lần rồi tạo **Kaggle dataset riêng tư** để dùng lại giữa các phiên.

---

## 7. Metric và cách đo

| Metric | Cách đo |
|---|---|
| **frame-mAP@0.5** | Mỗi keyframe: box dự đoán đúng nếu IoU với box thật ≥ 0,5 **và** đúng lớp; tính AP cho từng lớp trên toàn bộ keyframe test, lấy trung bình 24 lớp |
| **video-mAP@δ** | Nối box qua các frame thành tube; tube đúng nếu IoU không gian–thời gian ≥ δ và đúng lớp. Ngưỡng chuẩn δ ∈ {0,2; 0,5; 0,75; 0,5:0,95} (bảng của MOC, ECCV 2020 – [arXiv 2001.04608](https://arxiv.org/abs/2001.04608)); YOWO báo thêm δ = 0,1 |
| **class-agnostic AP@0.5** (cho RQ2) | Như frame-mAP nhưng bỏ qua nhãn lớp – chỉ đo khả năng tìm đúng người |
| **Độ sụt tuyệt đối** | mAP_sạch − mAP_nhiễu(loại, mức) |
| **Độ sụt tương đối** | (mAP_sạch − mAP_nhiễu) / mAP_sạch; lấy trung bình theo mức để xếp hạng loại nhiễu (tương tự mPC/rPC của Michaelis và cs. – định nghĩa chính xác **[chưa xác minh]**) |
| **Chi phí** (cho RQ3) | FPS và thời gian thêm/clip khi bật TTA |

Chỉ dùng nhiễu **quang học** (noise, blur, độ sáng, độ tương phản) → box thật vẫn đúng; **không** dùng nhiễu hình học (xoay, zoom, tịnh tiến) ở giai đoạn này vì làm sai box thật.

---

## 8. Thiết kế pilot (≤ 1 tuần, ≈ 3–5 giờ GPU, chạy trên **Kaggle**, dự phòng Colab)

Câu hỏi pilot trả lời: RQ1 ở mức thô; pipeline eval + nhiễu chạy ổn định trong giới hạn miễn phí.

**Thiết lập:** YOWOv2-Tiny, checkpoint UCF101-24, split 1 test.

- Nhiễu: Gaussian noise, motion blur, defocus blur, brightness (sáng hơn), contrast (từ `imagecorruptions`) + **thiếu sáng** (tự viết, giảm gamma).
- Mức độ: **1, 3, 5** ở pilot (đủ 5 mức để dành cho thí nghiệm chính).
- Tổng: 1 sạch + 6 nhiễu × 3 mức = **19 lượt eval**.

**Ước lượng chi phí** (giả định, **[chưa xác minh]** đến khi đo):

| Cách chạy | Ước lượng |
|---|---|
| Đầy đủ: ≈ 910 video × ~180 frame ≈ 160k keyframe; T4 ~30–60 clip/s (CPU giải mã 16 ảnh + tạo nhiễu mỗi clip) | 45–90 phút/lượt → **20–40 giờ** cho bộ đầy đủ → **vượt hạn mức miễn phí** |
| **Rút gọn (dùng cho pilot):** lấy 1/10 keyframe (≈ 16k) cho frame-mAP | ≈ 5–9 phút/lượt → **≈ 1,5–3 giờ** cho 19 lượt |
| Cài đặt + tải dữ liệu + chạy thử | ≈ 1–2 giờ |

Mẹo giảm chi phí: giải mã + tạo nhiễu **mỗi frame 1 lần/video** rồi trượt cửa sổ 16 frame (thay vì 16 lần/clip); cố định 1 seed nhiễu/video; fp16; tránh nhiễu chậm (glass blur); video-mAP chỉ tính cho sạch + mức 3, hoặc trên 200 video test chọn đều theo lớp.

**Đầu ra pilot:** bảng 19 dòng (frame-mAP, độ sụt tuyệt đối/tương đối) + biểu đồ mAP theo mức độ cho từng loại nhiễu; nếu kịp: class-agnostic AP cho sạch và mức 5 (trả lời sơ bộ RQ2).

**Pilot đạt nếu:** (1) eval sạch trên tập rút gọn cho frame-mAP gần 80,5 (lệch ≤ ~2 điểm do lấy mẫu keyframe); (2) đủ 19 lượt; (3) thấy rõ ít nhất 1 loại nhiễu làm sụt mạnh (≥ 15–20% tương đối) – nếu không, bài toán "cải thiện độ bền vững" thiếu động lực.

---

## 9. Rủi ro và phương án dự phòng

| Rủi ro | Dự phòng |
|---|---|
| Tính toán / I/O: hạn mức tải Google Drive, phiên bị ngắt, CPU nghẽn | Tạo Kaggle dataset riêng tư; dùng tập con + bước nhảy keyframe như trên; lưu kết quả sau mỗi lượt |
| Repo cũ: YOWO/YOWOv2 phụ thuộc PyTorch cũ, code nối tube cho video-mAP dễ lỗi | Báo frame-mAP trước; dùng code đánh giá của repo annotation đã sửa hoặc MMAction2 |
| TTA không giúp hoặc làm mô hình sụp (entropy với batch nhỏ trên detection chưa được kiểm chứng) | Chỉ ước lượng lại BatchNorm, reset theo từng video; hoặc chuyển sang cách C (tăng cường dữ liệu). Benchmark đo được vẫn là đóng góp vì chưa thấy công trình trước |
| Không có số tham chiếu từ paper nào để so | Tái lập số sạch của YOWOv2 làm mốc; mô tả giao thức nhiễu thật chi tiết để người khác lặp lại được |
