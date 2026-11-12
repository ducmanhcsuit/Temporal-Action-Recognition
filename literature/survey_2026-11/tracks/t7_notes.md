# Track T7: Phương pháp luận đánh giá + xác minh backbone/dataset (04/11/2026)

> Phạm vi: (a) FLOPs vs latency/throughput thật trong token reduction, benchmark so sánh các phương pháp, random baseline, tái lập; (b) thiên lệch ngoại cảnh (scene/static bias) của UCF101/HMDB51 và dataset nhạy thời gian; (c) quy ước đếm FLOPs của fvcore. Kèm theo: xác minh lại L09, L33–L46, L60–L63.
> File đi kèm: `t7_papers.csv` (36 dòng: 15 paper mới T7-01…T7-15, 21 dòng L-id xác minh lại), `t7_forum.csv` (11 dòng).
> Nhãn: **[Paper]** = paper/tài liệu chính thức báo cáo (kèm Table/Section); **[Forum]** = thảo luận (kèm link + ngày); **[Diễn giải]** = nhận xét của T7; **[Giả thuyết]** = chưa kiểm chứng.

---

## 1. Nhật ký tìm kiếm

| truy vấn | nguồn | ngày | số kết quả đã xem | số qua sàng lọc | số đưa vào |
|---|---|---|---|---|---|
| "Principles of Visual Tokens for Efficient Video Understanding" Hao Sevilla-Lara 2025 | WebSearch → arXiv abs/HTML → CVF ICCV 2025 page + PDF | 04/11 | 10 | 1 | 1 (L09, full) |
| fvcore `docs/flop_count.md`, `fvcore/nn/flop_count.py`, `jit_analysis.py` | GitHub raw (repo chính thức) | 04/11 | 3 file | – | quy ước FLOPs (§2.13) |
| fvcore "scaled_dot_product_attention" unsupported operator | WebSearch + `torch/utils/flop_counter.py` (PyTorch chính thức) | 04/11 | 7 | 2 | ghi chú kỹ thuật |
| RESOUND representation bias ECCV 2018 | WebSearch → CVF PDF + Crossref DOI | 04/11 | 10 | 1 | 1 (T7-01, full) |
| "Why Can't I Dance in the Mall" NeurIPS 2019 | WebSearch → arXiv PDF + NeurIPS proceedings index + Reviews page | 04/11 | 10 | 1 | 1 (T7-02, full) + 1 forum |
| "Human Action Recognition without Human" | arXiv API + Crossref | 04/11 | 3 | 1 | 1 (T7-03, full) |
| "What Makes a Video a Video" CVPR 2018 | CVF page + PDF | 04/11 | 1 | 1 | 1 (T7-04, full) |
| Venue L33–L46 | CVF (9 trang), PMLR, NeurIPS proceedings index, Crossref, OpenReview search API | 04/11 | 14 | 14 | 14 (xác minh lại) |
| Dataset L60–L63 | arXiv API + full text, trang chính thức Serre lab, Crossref, CVF | 04/11 | ~10 | 4 | 4 (xác minh lại) |
| "The Efficiency Misnomer" Dehghani ICLR 2022 | WebSearch → OpenReview search API + ICLR virtual + arXiv PDF | 04/11 | 10 | 1 | 1 (T7-05, full) |
| OpenReview search "Throughput gain token" (reviews/comments) | OpenReview search API | 04/11 | 8 | 3 | 3 forum |
| OpenReview search "random baseline token pruning video" | OpenReview search API | 04/11 | 0 (HTTP 429, trang forum bị challenge) | – | – |
| "Which Tokens to Use? Investigating Token Reduction in ViTs" | WebSearch → CVF ICCVW page + PDF | 04/11 | 10 | 1 | 1 (T7-06, full) |
| "Token Pruning in MLLMs: Are We Solving the Right Problem?" | WebSearch → ACL Anthology page + PDF | 04/11 | 10 | 1 | 1 (T7-07, full) |
| GitHub issues `facebookresearch/ToMe` "speed"/"slower"; `raoyongming/DynamicViT` "speed" | GitHub search API (sau đó bị rate-limit) → WebFetch từng issue | 04/11 | 11 | 3 | 3 forum |
| GitHub issues `naver-ai/tc-clip` (tất cả) | WebFetch | 04/11 | 11 | 1 (#10) | 0 |
| GitHub issues `pkunlp-icler/FastV` "speed" | WebFetch | 04/11 | 3 | 2 | 2 forum |
| GitHub issues `mlvlab/vid-TLDR` (tất cả) | WebFetch | 04/11 | 3 | 2 | 2 forum |
| GitHub issues `LunarShen/TempMe` (tất cả) | WebFetch | 04/11 | 4 | 0 | 0 |
| Static bias background/foreground ICCV 2023 (StillMix, SCUBA/SCUFO) | CVF page + PDF | 04/11 | 1 | 1 | 1 (T7-08, full) |
| "Only Time Can Tell" WACV 2021 | CVF page + PDF | 04/11 | 1 | 1 | 1 (T7-09, full) |
| Kowal "A Deeper Dive… Static vs Dynamic" CVPR 2022 | CVF page + PDF | 04/11 | 1 | 1 | 1 (T7-10, full) |
| Brattoli "Rethinking Zero-Shot Video Classification" CVPR 2020 | CVF page + PDF (các mục chính) | 04/11 | 1 | 1 | 1 (T7-11) |
| CLIP zero-shot UCF101 middle frame (Table 11) | arXiv PDF + PMLR page | 04/11 | 1 | 1 | 1 (T7-12, full phần giao thức + Table 11) |
| Điều kiện đo FLOPs/throughput của ViFi-CLIP, TC-CLIP | CVF PDF ViFi-CLIP; arXiv TC-CLIP + supp. ECVA | 04/11 | 3 | 2 | 2 dòng L49, L01 |
| ShuffleNet V2 ECCV 2018; RegNet CVPR 2020 | CVF + Crossref | 04/11 | 2 | 2 | 2 (T7-13, T7-14) |
| "benchmark token reduction video transformers random token dropping strong baseline 2025" | WebSearch extended | 04/11 | 9 | 3 (đã có L06, L07, L09) | 0 mới |
| "Are We Using the Right Benchmark" VTC-Bench | WebSearch → ACL Anthology + arXiv HTML | 04/11 | 10 | 1 | 1 (T7-15) |
| "frame shuffling single frame accuracy CLIP video action recognition 2024 2025" | WebSearch extended | 04/11 | 9 | 1 (TC-CLIP supp.) | 0 mới |

---

## 2. Ghi chú full text

### 2.1 L09 – LITE: Principles of Visual Tokens for Efficient Video Understanding (ICCV 2025, pp. 21254–21264)
- **Venue đã chốt**: ICCV 2025 (trang CVF Open Access); arXiv 2411.13626 v1 11/2024, v2 03/2025. Code: github.com/maggieHao/Efficient-LITE. **[Paper]**
- **Nhận định chính xác về random** (bản CVF):
  - Abstract: *"most methods do not outperform the baseline of randomly discarding tokens."* **[Paper]**
  - Section 3, "Principle 1: Random is better than most": *"we compare the current state-of-the-art to random token selection, using the SS-V2 dataset and the VideoMAE architecture. Figure 2 shows the trade-off between computing resources (GFLOPs) and accuracy. […] surprisingly, the random baseline is comparable or superior to others like ToMe [3] or video-specific models [10] across all computational budgets."* ([10] = STA.) Caption Figure 2: *"Random sampling of tokens is comparable to or outperforms most sophisticated models for token selection"*. **[Paper]**
  - Principle 2 (cũng Figure 2): chọn token theo attention *"very much on-par with the random baseline"*; theo motion vector *"also worse, especially for the lower computational budgets"*; theo saliency (CPFE) *"It's not better than random."* **[Paper]**
  - Section 5.4: *"Random baseline. As shown in Tab. 4, the random baseline performs surprisingly well, achieving results comparable to the state-of-the-art methods in Tab. 1. However, as P-Ratio decreases, the performance gap between LITE and the random baseline widens"*. Random = trung bình 3 seed (Section 5.1). **[Paper]**
- **Table 4 (SSv2, VideoMAE ViT-B, 16×224², tube 2×16×16, 2×3 view)**: VideoMAE đầy đủ 181 GFLOPs → 70.50; Random70 118 → 70.19; Random50 80 → 68.57; Random30 46 → 66.73; STA 116 → 70.30; ToMe 86 → 69.63; LITE70 118 → 70.44; LITE50 80 → 69.91; LITE30 46 → 68.33. **[Paper]**
- **[Diễn giải]** Ở cùng ngân sách, Table 4 *không* cho thấy random thắng hẳn: Random70 (118 GF) 70.19 so với STA (116 GF) 70.30; ToMe (86 GF, 69.63) nằm giữa Random70 và Random50. Đọc an toàn là "random **ngang** SOTA" (Table 4), còn "random tốt hơn đa số" dựa trên đường cong Figure 2. Khi giữ ít token (30%), LITE hơn random 1.6 điểm (68.33 so với 66.73).
- **Cơ chế**: MLP selector học bắt chước oracle Grad-CAM (dùng nhãn thật), đặt giữa patch embedding và block 1 (chọn một lần ở input, spatio-temporal); cần huấn luyện; LITE++ có ngân sách thích ứng (Table 6: giảm thêm tới ~1/3 GFLOPs, mất <1%). **[Paper]**
- **Dataset/giao thức**: K400, SSv2 (supervised); chuyển selector sang UCF101/SSv2/AVA không huấn luyện lại. Table 3: UCF101: VideoMAE 181 GF → 91.25; LITE90 159 → 91.33; LITE70 118 → 90.85. **[Paper]**
- **FLOPs/throughput**: chỉ "GFLOPs × views"; **quy ước không nêu** (không nêu tool). **Không** báo cáo latency/throughput; chỉ ghi "2 NVIDIA RTX 3090 24GB". **[Paper]**
- **Hạn chế**: oracle dùng nhãn thật (Table 5: 78.52 với nhãn thật so với 70.00 với nhãn dự đoán, ở 50% token); trên TimeSformer hiệu quả kém hơn (Table 7: 0.5 P-Ratio → 48.28 so với 56.23 đầy đủ); không có VLM/CLIP. **[Paper]**
- **Liên quan**: G2/Alt-1: random token drop (≥3 seed) là baseline **bắt buộc**. Việc selector giữ nguyên độ chính xác trên UCF101 khi bỏ 30% token cho thấy UCF101 "dễ" với giảm token. **[Diễn giải]**

### 2.2 T7-01 – RESOUND: Towards Action Recognition without Representation Bias (ECCV 2018, LNCS pp. 520–535)
- **Bài toán**: định nghĩa và đo *representation bias* của dataset. Paper giới thiệu Diving48. **[Paper]**
- **Định nghĩa** (Eq. 9): B(D, φ) = log[M(D, φ) / M_rnd]; M = accuracy của biểu diễn φ, M_rnd = mức ngẫu nhiên. **[Paper]**
- **Cách đo** (Section 5.2): ResNet-50 đóng băng, huấn luyện trên ImageNet (object), Places365 (scene), COCO-attributes (people); đặc trưng 2048-d mỗi frame; linear classifier; 25 frame đều/clip test, trung bình điểm; split chính thức. **[Paper]**
- **Table 1** (B_object / B_scene / B_people / M_rnd): **UCF101** (13,320 clip, 101 lớp) **4.33 / 4.09 / 4.23 / 0.010**; **HMDB51** (6,766 clip, 51 lớp) **3.16 / 2.92 / 2.98 / 0.020**; Kinetics (bảng ghi 429,256 mẫu, 400 lớp) 4.51 / 3.96 / 4.31 / 0.0025; **Diving48** (18,404, 48 lớp) **1.48 / 1.26 / 1.44 / 0.021**. **[Paper]**
- **Câu trích then chốt** (Section 5.2): *"UCF101 is relatively small but has the second largest average bias, and is the dataset most strongly biased to scene representations."* Section 2: UCF101, HMDB51, ActivityNet, Kinetics *"have strong static biases that enable static representations to perform surprisingly well"*; TSN RGB 3 frame đạt 85.1% UCF101. **[Paper]**
- **[Diễn giải]** Đảo Eq. 9 (log tự nhiên, khớp với Choi et al.): mô hình chỉ có scene đạt ≈ e^4.09 × 0.0099 ≈ **59%** trên UCF101 (object-only ≈ 75%); trên HMDB51 scene-only ≈ e^2.92 × 0.0196 ≈ **36%**; Diving48 scene-only ≈ 7%.
- Diving48 Table 3: C3D 64 frame tốt nhất chỉ đạt 27.60%, và tăng đơn điệu theo số frame. **[Paper]**
- **Hạn chế**: đặc trưng CNN 2018, linear probe từng frame, không phải CLIP. Nhãn "Kinetics 429,256" khác 306,245 của Kay et al. (phiên bản không rõ, `[chưa xác minh]`).
- **Liên quan**: đây là **nguồn uy tín chính** cho nhận định "UCF101 thiên về ngoại cảnh". Nó cũng là lý do cần một dataset đối chứng nhạy thời gian.

### 2.3 T7-02 – Why Can't I Dance in the Mall? Learning to Mitigate Scene Bias in Action Recognition (NeurIPS 2019)
- **Con số trực tiếp** (Section 1): *"the action classification accuracy of ResNet-50 backbone pre-trained on the Places365 dataset […] on UCF-101: 59.7%. 2) the random chance accuracy on UCF-101: 1.0%. […] The scene representation bias of UCF-101 is log(59.7/1.0) = 4.09. […] Thus, the UCF-101 dataset has quite a large scene representation bias."* Con số này khớp RESOUND Table 1. **[Paper]**
- **Cơ chế**: loss đối kháng dự đoán scene (pseudo-label từ Places365) + loss entropy trên video đã che người; pre-train Mini-Kinetics-200 (76,103 video train còn tải được) → transfer. **[Paper]**
- **Kết quả** (Table 1, 3D-ResNet-18): HMDB51 53.6 → 56.7; Diving48 18.0 → 20.5. Cột UCF101 bị lệch khi trích xuất (`[chưa xác minh]` con số UCF101 chính xác). **[Paper]**
- **Số clip**: UCF-101 13,320; HMDB-51 6,766 (Section 4.1). **[Paper]**
- **Reviewer NeurIPS** **[Forum]** (https://papers.nips.cc/paper_files/paper/2019/file/ab817c9349cf9c4f6877e1894a1faa00-Reviews.html, 2019):
  - *"Severe scene bias of UCF-101 has been recognized before by (He et al, 2016…)"*
  - Mô hình *"evaluated on well-known action datasets, all with a known high scene bias"*.
  - Rebuttal bổ sung Diving48.
- **Liên quan**: nguồn uy tín thứ hai, có con số. Reviewer coi scene bias của UCF101 là điều đã được công nhận.

### 2.4 T7-03 – Human Action Recognition without Human (ECCV 2016 Workshops, LNCS pp. 11–17)
- Thiết lập: che vùng trung tâm (người) bằng nền đen ("without human") hoặc chỉ giữ vùng trung tâm ("with human"). Dùng two-stream CNN đã huấn luyện, không huấn luyện lại; UCF101 split 1. **[Paper]**
- **Table 1** (video đầy đủ): spatial 74.86, temporal 80.33, two-stream 84.30. **Table 2**: without human: spatial 45.33 / temporal 26.80 / two-stream **47.42**; with human: 51.26 / 40.50 / **56.91**. Kết luận: *"the setting without a human (47.42%) was close to the setting with a human (56.91 %)"*. **[Paper]**
- **Hạn chế**: workshop, 4 trang; mặt nạ thô ở tâm ảnh (không phát hiện người); chỉ split 1. Nên trích **kèm** T7-01/T7-02.

### 2.5 T7-04 – What Makes a Video a Video (CVPR 2018, pp. 7366–7375)
- C3D 16 frame; UCF101 split 1 và Kinetics val; temporal generator class-agnostic + frame selector bất biến chuyển động. **[Paper]**
- Lặp 1 frame ngây thơ: 54% so với 79% (UCF101), 31% so với 47% (Kinetics) (Fig. 3). Dùng framework của paper, khoảng cách còn **6%** (UCF101) và **5%** (Kinetics). Đây là cận trên đóng góp của motion. **[Paper]**
- Fig. 5: khoảng **40% lớp UCF101** và 35% lớp Kinetics đạt hiệu năng tương đương (<1%) mà không cần motion. *"retaining just 1/4 of the frames in a clip, we are able to achieve results comparable to that obtained by using all frames"* (Section 1). **[Paper]**
- **Hạn chế**: chỉ C3D; accuracy cấp clip; generator có thể "ảo giác" motion.
- **Liên quan G2**: bỏ 75% frame trên UCF101 có thể gần như không mất gì, nên giảm temporal token trên UCF101 sẽ trông "miễn phí". Cần dataset đối chứng nhạy thời gian. **[Diễn giải]**

### 2.6 T7-05 – The Efficiency Misnomer (ICLR 2022 Poster)
- Luận điểm: FLOPs, số tham số, tốc độ (throughput/latency) và bộ nhớ có thể mâu thuẫn nhau. *"no single cost indicator is sufficient. Incomplete reporting (e.g., showing only FLOPs […]) […] can be misleading. For example, a model with low FLOPs may not actually be fast, given that FLOPs does not take into account information such as degree of parallelism […] or hardware-related details like the cost of a memory access."* (Section 1). **[Paper]**
- Định nghĩa (Section 2): throughput = số mẫu/giây; latency = thời gian một forward pass, *"ignores parallelism introduced by batching"*. FLOPs = số phép nhân-cộng; *"the number of multiply-accumulate (MAC) as a single unit […] is also used"*. Hai quy ước có thể lệch nhau ×2. **[Paper]**
- **Table 1** (ViT-B, 224², Scenic, 64 TPU-v3): theo thứ tự ViT-B/8, /16, /32, /64. **[Paper]**

  | | ViT-B/8 | ViT-B/16 | ViT-B/32 | ViT-B/64 |
  |---|---|---|---|---|
  | Số token | 785 | 197 | 50 | 17 |
  | Tham số (M) | 86.5 | 86.6 | 88.2 | 95.3 |
  | GFLOPs | 78.54 | 17.63 | 4.42 | 0.93 |
  | ms/example | 7.17 | 1.30 | 0.39 | 0.11 |

- Section 4: *"we suggest always reporting and plotting curves using all available cost indicators, and refraining from highlighting results using just a single one […] narrowing down the efficiency claims to the exact setup that models are evaluated"*. **[Paper]**
- **[Diễn giải]** 17.63 GFLOPs/frame × 16 frame ≈ 282 GFLOPs, khớp ViFi-CLIP 281 GFLOPs (ViFi-CLIP Table 4) và 285 (TC-CLIP Table 6). Điều này gợi ý các paper CLIP-video đếm theo quy ước 1 MAC = 1 FLOP (kiểu fvcore), dù họ **không nêu tool**.

### 2.7 T7-06 – Which Tokens to Use? Investigating Token Reduction in Vision Transformers (ICCV 2023 Workshops NIVT, pp. 773–783)
- 10 phương pháp (Top-K, EViT, DynamicViT, ATS, ToMe, DPC-KNN, K-Medoids, các phương pháp soft-merging) cộng baseline mẫu bán kính cố định. Backbone DeiT-T/S/B; keep rate 0.25/0.5/0.7/0.9 tại 3 giai đoạn; ImageNet, NABirds, COCO, NUS-WIDE; mỗi phương pháp được fine-tune. **[Paper]**
- Abstract: *"we find that the Top-K pruning method is a surprisingly strong baseline"*. Section 4: ở keep rate 50–90%, Top-K tốt nhất 36% số lần và nằm trong top-3 83% số lần. EViT hơn Top-K tới 2 điểm ở keep rate 25%. Với DeiT-T/S, hard-merging (ToMe, DPC-KNN) hay thắng ở 25–50%. **[Paper]**
- Mẫu giảm token không nhất quán khi đổi dung lượng backbone (Fig. 4). **[Paper]**
- **Hạn chế**: chỉ ảnh; **không đo throughput**; không có random baseline.
- **Liên quan**: mẫu thiết kế cho Alt-1: xếp hạng phương pháp qua nhiều cấu hình, nhiều dung lượng backbone.

### 2.8 T7-07 – Token Pruning in MLLMs: Are We Solving the Right Problem? (Findings of ACL 2025, pp. 15537–15549)
- Training-free, cắt token thị giác trong LLM (LLaVA-1.5-7B/13B, LLaVA-Next-7B, Qwen2-VL-72B). **[Paper]**
- **Table 1**: ở mức giảm 75% và 88.9%, Random và Pooling *"outperformed carefully designed methods on nearly 2/3 benchmarks"* (Section 4). FastV/SparseVLM thua random trên nhiều benchmark. **[Paper]**
- Position bias: FastV ưu tiên token cuối chuỗi (Fig. 2, 8,910 mẫu POPE). **[Paper]**
- **Section 7.1 / Table 7** (LLaVA-Next-7B, giữ 320/2880 token; latency = tổng thời gian):

  | Phương pháp | Latency (phút:giây) | FLOPs | POPE F1 |
  |---|---|---|---|
  | Vanilla | 36:16 | 100% | 86.5 |
  | FastV | 18:17 | 12.8% | 78.3 |
  | SparseVLM | 23:11 | 15.6% | 82.3 |
  | MustDrop | 23:40 | 11.5% | 82.1 |

  Paper viết: *"SparseVLM's FLOPs are only 2.8% higher than those of FastV, yet its latency is 26.8% greater"*. MustDrop có FLOPs **thấp hơn** FastV nhưng chạy **chậm hơn**. Lý do: cả ba phương pháp cần attention map đầy đủ nên không dùng được FlashAttention, và cắt ở nhiều lớp làm tăng overhead. **[Paper]**
- Summary 4: *"(i) FLOPs are not a reliable metric for evaluating speed gains; greater emphasis should be placed on actual latency. (ii) […] ensuring compatibility with Flash Attention."* **[Paper]**
- **Điều kiện đo latency**: GPU và batch **không nêu**. **[Paper]**
- **Liên quan G1**: TC-CLIP chọn seed token bằng attention của [CLS], nên sẽ gặp cùng xung đột với kernel attention hợp nhất (FlashAttention/SDPA). Cần đo wall-clock, không chỉ FLOPs. **[Diễn giải]**

### 2.9 T7-08 – Mitigating and Evaluating Static Bias of Action Representations in the Background and the Foreground (ICCV 2023, pp. 19911–19923)
- **Benchmark SCUBA**: giữ tiền cảnh người (mặt nạ do người gán: 910 video test UCF101, 256 HMDB51) và thay nền bằng ảnh khác. **SCUFO**: lặp 1 frame SCUBA thành video tĩnh. **[Paper]**
- **Table 4** (UCF101, pretrain K400, 3 seed; cột IID / SCUBA / SCUFO):
  - TSM: **94.62 / 25.60 / 4.21**; thêm StillMix: 94.30 / 37.18 / 0.79.
  - Swin-T: **96.21 / 42.31 / 5.78**; thêm StillMix: 96.02 / 58.22 / 3.44.

  **[Paper]**
- *"all examined methods exhibit static bias"* (Section 1). **[Paper]**
- **Hạn chế**: nền tổng hợp; domain gap lớn (Table 1: accuracy giảm 5.6–52 lần); chỉ dùng tập con có mặt nạ.
- **Liên quan**: SCUBA có thể dùng làm probe cho mô hình CLIP sau giảm token. **[Giả thuyết]** Giảm token nền có thể làm thay đổi độ phụ thuộc vào ngoại cảnh, và có thể đo được bằng SCUBA.

### 2.10 T7-09 – Only Time Can Tell: Discovering Temporal Data for Temporal Modeling (WACV 2021, pp. 535–544)
- Thí nghiệm người: 20 người gán nhãn, 15–30 video/lớp, so sánh frame bị xáo trộn với frame đúng thứ tự. Dữ liệu: Kinetics (400 lớp) và Something-Something (174 lớp). **[Paper]**
- Kết quả: **50 temporal classes** (32 từ K400, 18 từ SS); 35,045 video (32,081 train / 2,964 test) (Section 3.2). *"The proportion of classes that require temporal analysis is small for both datasets"* (Fig. 2). **[Paper]**
- Fig. 5: accuracy trên các lớp tĩnh tương quan chặt với accuracy truyền thống; accuracy trên temporal classes chững lại. **[Paper]**
- **TC-CLIP supp.** (Appendix D, Table 16) dùng đúng temporal subset này cho K400 và SSv2: *"TC-CLIP's gains over ViFi-CLIP on the temporal subsets are more substantial than the gains when evaluated on the full validation splits"*. **[Paper]**
- **Liên quan**: đây là chẩn đoán rẻ cho G2 (xem hướng H1 ở §4).

### 2.11 T7-10 – A Deeper Dive Into What Deep Spatiotemporal Networks Encode (CVPR 2022, pp. 13999–14009)
- Đếm đơn vị (kênh) mã hoá thông tin static/dynamic theo từng lớp; mô hình gồm C2D, I3D, X3D, SlowFast, **MViT, TimeSformer**. **[Paper]**
- Phát hiện: đa số mô hình thiên static. *"Some datasets that are commonly assumed to be biased toward dynamics are actually biased toward static information"*: Diving48 mã hoá dynamics tương đương Kinetics, còn SSv2 giảm mạnh nhất khi huấn luyện bằng frame xáo trộn (Fig. 5). Do đó *"SSv2 is a better alternative for benchmarking temporally capable networks"*. **[Paper]**
- Với transformer, lượng thông tin dynamic tăng tới khoảng giữa độ sâu rồi chững lại hoặc giảm nhẹ (Section 4.1, Fig. 3). **[Paper]**
- **Liên quan G3**: G3 phải định vị so với Kowal et al. **[Giả thuyết]** Dư thừa thời gian trong CLIP-video có thể cao nhất ở nửa sau mạng. Khi chọn đối chứng nhạy thời gian, ưu tiên SSv2 hơn Diving48.

### 2.12 T7-12 – CLIP (ICML 2021, PMLR 139:8748–8763); đọc phần giao thức và Table 11
- Giao thức: *"For the two video datasets (UCF101 and Kinetics700), we use the middle frame of each video clip as the input image. […] UCF101 [has 3 splits] and we report the average over all splits."* (Appendix A.1). Metric: accuracy (Table 9). **[Paper]**
- **Table 11** (zero-shot UCF101, **1 frame giữa**): RN50 63.6; ViT-B/32 64.5; **ViT-B/16 69.8**; ViT-L/14 76.2; ViT-L/14-336px 76.9. Kinetics-700 với ViT-B/16: 52.4. **[Paper]**
- **ViFi-CLIP Table 1** (32 frame, single view, sau fine-tune K400): zero-shot UCF101: vanilla CLIP 63.2 ± 0.2, ViFi-CLIP 76.8 ± 0.7; HMDB51: 40.8 ± 0.3 và 51.3 ± 0.6. **[Paper]**
- **[Diễn giải]** Hai paper cho "vanilla CLIP ViT-B/16" chênh nhau 6.6 điểm (69.8 với 1 frame, bộ prompt của CLIP; so với 63.2 với nhiều frame, prompt của ViFi-CLIP). Mức chênh do giao thức/prompt này **lớn hơn** mức suy giảm điển hình do giảm token. Vì vậy phải cố định prompt và split khi so sánh. Mặt khác, 1 frame đã đạt khoảng 70% zero-shot UCF101, nên phần lợi nhờ mô hình hoá thời gian trên UCF101 là hạn chế.

### 2.13 Quy ước đếm FLOPs của fvcore (nguồn chính thức, GitHub facebookresearch/fvcore)
- `fvcore/nn/flop_count.py`, docstring của `FlopCountAnalysis`: *"1. Flop is not a well-defined concept. We just produce our best estimate. 2. We count one fused multiply-add as one flop."* Hàm `flop_count()`: *"We count one Multiply-Add as one FLOP."* Vậy **fvcore: 1 MAC = 1 FLOP**. **[Paper: tài liệu/mã nguồn chính thức]**
- `docs/flop_count.md`: *"flops is in fact sometimes ambiguously defined due to research/production needs, or community convention"*. Tài liệu cũng viết *"[recent research](arXiv 2003.13678) shows that flop count is poorly correlated with GPU latency"* (RegNet, T7-14) và giới thiệu `fvcore.nn.ActivationCountAnalysis`. **[Paper: docs chính thức]**
- Bảng `_DEFAULT_SUPPORTED_OPS`: addmm, bmm, _convolution, einsum, matmul, mm, linear, batch_norm, group_norm, layer_norm, instance_norm, upsample_nearest2d, upsample_bilinear2d, adaptive_avg_pool2d, grid_sampler. **Không có** `aten::scaled_dot_product_attention`, softmax hay gelu. Op không có handler sẽ vào `unsupported_ops` và không được đếm. **[Paper: mã nguồn]**
- **[Diễn giải]** Nếu đường code CLIP dùng SDPA hợp nhất, fvcore sẽ đếm thiếu phép nhân QKᵀ·V. Cần kiểm tra `flops.unsupported_ops()` và thêm handler bằng `set_op_handle`.
- PyTorch `torch/utils/flop_counter.py` (FlopCounterMode) dùng quy ước khác: *"matrix multiplication counts 2 * m * n * k FLOPs"* (`mm_flop` trả về `m * n * 2 * k`), và có đăng ký công thức cho các kernel SDPA (flash/efficient/cudnn). Vậy **PyTorch FlopCounterMode = 2 × fvcore** cho matmul. **[Paper: mã nguồn]**
- ShuffleNet V2 (T7-13), chú thích 1: *"the definition of FLOPs follows [35], i.e. the number of multiply-adds"*, cùng quy ước với fvcore. **[Paper]**

### 2.14 Điều kiện đo của baseline (L01 TC-CLIP, L49 ViFi-CLIP)
- **TC-CLIP**: *"Throughput per view (TP) is measured on a single A6000 GPU"*. Table 6: TC-CLIP 304 GFLOPs / TP 24; ViFi-CLIP 285 / 38; TC-CLIP† (chỉ áp dụng ở lớp 4/8/12) 291 / 34; Open-VCLIP 308 / 29; X-CLIP 288 / 36. **Không nêu** batch, precision, warm-up hay tool FLOPs. **[Paper]**
- **ViFi-CLIP**: *"Throughput per view (TP) is measured using a single A100 GPU"*. Table 4: ViFi-CLIP 16 frame, 281 GFLOPs, TP 71.1. **[Paper]**
- **[Diễn giải]** Cùng kiến trúc ViFi-CLIP mà TP là 71.1 (A100, paper gốc) và 38 (A6000, TC-CLIP). Throughput **không so sánh được giữa các paper**, nên nhóm phải tự đo lại mọi baseline trong cùng một điều kiện.

---

## 3. Hệ quả tính mới cho G1/G2/G3 (góc nhìn phương pháp luận)

| Gap | Công trình gần nhất (T7) | Giống / khác | Kết luận sơ bộ |
|---|---|---|---|
| **G1**: giảm temporal token có tương tác với context tokens của TC-CLIP | Không nguồn nào của T7 đụng tới. Gần nhất về kỹ thuật đo: Wen et al. ACL-F'25 (T7-07): chọn token theo attention xung đột với FlashAttention; LITE (L09): chọn token khó thắng random | Khác: các nguồn này không có context tokens, không dùng CLIP-AR | **Còn mới** (từ góc T7). Rủi ro lớn: UCF101 thiên ngoại cảnh (T7-01/02/04/12), nên lợi ích của việc "giữ thông tin frame bị cắt qua context" có thể **không đo được** trên UCF101. Bắt buộc có temporal subset/SSv2 và random baseline. **[Diễn giải]** |
| **G2**: giảm temporal token training-free cho CLIP-AR dưới ZS/FS/B2N | LITE (L09): chuyển selector sang UCF101 gần như không mất accuracy, nhưng là VideoMAE supervised; Brattoli (T7-11): giao thức ZS có trùng lớp | Chưa có nguồn T7 đánh giá giảm token trong CLIP zero-shot có kiểm soát static bias | **Mới một phần**. Đóng góp đáng tin chỉ khi kèm random, đối chứng 1 frame và temporal subset. **[Diễn giải]** |
| **G3**: phân tích dư thừa giữa frame theo độ sâu lớp trong CLIP-video | Kowal et al. CVPR'22 (T7-10): đếm static/dynamic theo lớp cho TimeSformer/MViT (không phải CLIP, không phải pruning); Pollard & Wray (L06): lịch gộp theo lớp | Khác: CLIP frame-wise + context tokens + zero-shot | **Mới một phần**. Phải trích và định vị so với Kowal. **[Diễn giải]** |

---

## 4. Hướng khả thi phát hiện

**H1: Đánh giá giảm temporal token có kiểm soát static bias cho CLIP-video.**
- **Mô tả**: chạy các phương pháp giảm token (random, bỏ frame đều, ToMe, Top-K theo [CLS]-attention, biến thể TC-CLIP-aware) ở cùng ngân sách FLOPs. Đo trên ba tập:
  - (a) UCF101 đầy đủ (3 split);
  - (b) **UCF101-hard**: các mẫu mà CLIP 1 frame giữa đoán sai (lọc kiểu VTC-Bench, T7-15);
  - (c) **temporal subset của K400** (32 lớp, Only Time Can Tell T7-09; TC-CLIP supp. Table 16 đã dùng).

  Thước đo chính là mức tụt accuracy trên (b) và (c) so với (a).
- **Công trình gần nhất**: VTC-Bench (ACL'26), LITE (ICCV'25), TC-CLIP supp. Table 16.
- **Tính mới**: 3/5.
- **Khả thi trên T4**: 5/5, chỉ cần inference. Ước lượng **[Giả thuyết]** khoảng 1–2 GPU-h cho mỗi lượt 3 split UCF101 (đã gồm giải mã) × khoảng 10 cấu hình, tức **10–20 GPU-h**; K400 temporal subset thêm khoảng 2–4 GPU-h.
- **Rủi ro**: phải tải K400 val của các lớp temporal (video có thể đã mất); UCF101-hard có thể quá nhỏ.

**H2: Benchmark "cùng ngân sách, đo wall-clock trung thực" (Alt-1 mở rộng).**
- **Mô tả**: báo cáo song song GFLOPs bằng hai công cụ (fvcore 1 MAC = 1 FLOP; PyTorch FlopCounterMode để đối chiếu ×2, có hỗ trợ SDPA) và throughput/latency thật trên T4. Đo ở batch 1 và batch lớn nhất vừa bộ nhớ, fp16, có warm-up, có `torch.cuda.synchronize`. Tách số đo model-only và end-to-end có giải mã. Vẽ đường Pareto ở ≥3 tỉ lệ giữ token.
- **Công trình gần nhất**: Haurum ICCVW'23 (ảnh, không đo latency), Wen ACL-F'25 (MLLM), Efficiency Misnomer ICLR'22.
- **Tính mới**: 2–3/5.
- **Khả thi trên T4**: 4/5; **[Giả thuyết]** 10–25 GPU-h.
- **Rủi ro**: tính mới thấp, phù hợp mức workshop. Kernel attention trên T4 có thể khác GPU Ampere (FlashAttention-2 trên Turing: `[chưa xác minh]`), nên kết luận chỉ đúng cho phần cứng đã đo.

**H3 (gắn với G1): đo giá trị của context tokens trên đúng nơi cần thời gian.**
- **Mô tả**: so sánh TC-CLIP-aware reduction (giữ thông tin frame bị cắt qua context) với reduction thường, **trên temporal subset/SSv2 few-shot** thay vì chỉ UCF101.
- **Tính mới**: 4/5.
- **Khả thi**: 3/5 (phải sửa code TC-CLIP); **[Giả thuyết]** 20–40 GPU-h.
- **Rủi ro**: hiệu ứng nhỏ, dễ bị nhiễu bởi seed và prompt.

---

## 5. Điểm reviewer/giám khảo hay tấn công và thí nghiệm phòng thủ

| # | Điểm bị tấn công | Nguồn | Thí nghiệm phòng thủ |
|---|---|---|---|
| 1 | Không có random baseline, hoặc phương pháp không hơn random | **[Paper]** LITE Principle 1 + Table 4; Wen Table 1; Haurum (baseline đơn giản Top-K mạnh) | Random token drop và random frame drop ở cùng GFLOPs, ≥3 seed (mean ± std); thêm uniform frame subsampling; Top-K theo [CLS]-attention |
| 2 | Chỉ báo FLOPs, không có latency thật; FLOPs không dự đoán tốc độ | **[Paper]** Efficiency Misnomer §1/§4; ShuffleNet V2 §1; Wen §7.1 Table 7. **[Forum]** DynamicViT review 2021-07-16; DynamicViT #30 (2023-03-13, "actual speed is mainly determined by the number of sequentially executed operations instead of FLOPs") | Đo throughput (video/s) và latency (ms/video) trên T4 theo checklist bên dưới |
| 3 | Speedup phụ thuộc batch; số token khác nhau giữa các mẫu phá vỡ batching | **[Forum]** DynamicViT review 2021-07-16; DynamicViT #30 | Báo cáo cả batch 1 và batch lớn; ngân sách token cố định cho mỗi video |
| 4 | Overhead của bước chấm điểm/chọn token; xung đột FlashAttention/SDPA | **[Paper]** Wen §7.1. **[Forum]** FastV #31 (2024-10-12); comment DynamicViT 2021-08-18 ("token removal cost compared with MSA") | Tính cả op chọn token vào FLOPs và thời gian; báo cáo backend attention (eager/SDPA) |
| 5 | Baseline cấu hình không công bằng (lịch hoặc ngân sách khác; grid search chọn giá trị tốt nhất) | **[Forum]** vid-TLDR #3 (2025-02-19): ToMe chạy cùng lịch r cho kết quả gần như vid-TLDR (R@1 49.9 so với 47.0 trong paper) ở cùng 176 GFLOPs; tác giả *"selected the highest-performing value"* | Mọi phương pháp chạy cùng lịch và cùng GFLOPs; chọn siêu tham số trên tập held-out (không phải test split) |
| 6 | Chỉ đánh giá trên dataset thiên ngoại cảnh (UCF101/HMDB51) | **[Forum]** reviewer NeurIPS 2019. **[Paper]** RESOUND Table 1; Choi §1; Kowal Fig. 5; Huang Fig. 3/5; CLIP Table 11 | Thêm temporal subset K400 / SSv2 (few-shot); báo cáo mốc CLIP 1 frame |
| 7 | "Zero-shot" nhưng lớp train và lớp test trùng nhau (K400 → UCF101) | **[Paper]** Brattoli CVPR'20 §2/§3.3 | Báo cáo thêm tập con UCF101 không trùng lớp với K400 (lọc theo khoảng cách tên lớp) |
| 8 | Con số zero-shot nhạy với prompt và giao thức | **[Paper]** CLIP Table 11 (69.8) so với ViFi-CLIP Table 1 (63.2). **[Diễn giải]** | Cố định template; báo cáo mean ± std trên 3 split chính thức |
| 9 | Không tái lập được, thiếu code | **[Forum]** vid-TLDR #2: code AR chưa phát hành (trả lời ngày 2025-03-03); ToMe #39 (2024-05-10): đo sai do CUDA async | Công bố code và file dự đoán thô (quy tắc 3 của CLAUDE.md); tự cài lại baseline và kiểm tra khớp số trên 1 split |
| 10 | Quy ước FLOPs mơ hồ (MAC hay 2×), tool đếm thiếu | **[Paper]** fvcore docstring; PyTorch `flop_counter.py`; Efficiency Misnomer §2 | Ghi rõ "fvcore, 1 MAC = 1 FLOP"; liệt kê `unsupported_ops`; đối chiếu bằng FlopCounterMode |

### Bộ tiêu chuẩn báo cáo tối thiểu (đề xuất cho nhóm)

**A. Độ chính xác**
- Top-1 (kèm top-5) mean ± std trên **3 split chính thức** UCF101/HMDB51 cho zero-shot, như TC-CLIP và ViFi-CLIP. **[Paper]**
- Random baseline: mean ± std trên ≥3 seed (LITE dùng 3). **[Paper]**
- Cố định số frame, số view và prompt template giữa mọi phương pháp. **[Diễn giải]**

**B. Chi phí tính toán**
- GFLOPs mỗi view × số view. Ghi "fvcore `FlopCountAnalysis`, 1 fused multiply-add = 1 FLOP". **[Paper: docstring fvcore]**
- In `unsupported_ops()`. Nếu có SDPA hợp nhất thì thêm handler, hoặc đối chiếu bằng `torch.utils.flop_counter` (2 FLOPs/MAC).
- Tính cả op chọn/gộp token. Tách chi phí text encoder (TC-CLIP có video-conditional prompting). **[Diễn giải]**

**C. Tốc độ**
- Ghi đủ điều kiện đo (đúng quy tắc 7 của CLAUDE.md):
  - GPU (T4 16 GB), phiên bản driver/CUDA/PyTorch;
  - batch {1, batch lớn nhất vừa bộ nhớ}; độ phân giải 224; 16 frame; số view;
  - precision (fp16 autocast hay fp32); backend attention;
  - `torch.no_grad()`, `cudnn.benchmark`.
- **Warm-up**: theo hàm `benchmark` chính thức của ToMe (`tome/utils.py`): mặc định `runs=40`, `throw_out=0.25` (bỏ 10 lượt đầu), `batch_size=64`, input ngẫu nhiên (không giải mã), `torch.cuda.synchronize()` trước khi bắt đầu và khi kết thúc đếm giờ. **[Paper: mã nguồn chính thức]**
- Nhóm nên dùng ≥10 lượt warm-up, ≥30 lượt đo, lặp 3 lần và báo cáo median. **[Diễn giải]**
- Luôn `torch.cuda.synchronize()` trước khi lấy thời gian. **[Forum]** ToMe #39.
- Báo cáo hai số: (i) **model-only** (tensor đã nằm trên GPU) và (ii) **end-to-end** (gồm giải mã video + tiền xử lý). Maintainer ToMe nhấn mạnh speedup biến mất nếu dataloader là nút thắt. **[Forum]** ToMe #39, #35.
- Bộ nhớ đỉnh (`torch.cuda.max_memory_allocated`).

**D. Trình bày**
- Đường Pareto accuracy–GFLOPs và accuracy–throughput tại ≥3 tỉ lệ giữ token; không chỉ một điểm. **[Paper]** Efficiency Misnomer §4; LITE Fig. 2.

**E. Dataset**
- UCF101 + HMDB51 kèm ≥1 đối chứng nhạy thời gian (temporal subset K400 hoặc SSv2), mốc CLIP 1 frame, và tập con UCF101 không trùng lớp với K400. **[Diễn giải]** dựa trên T7-01/02/09/10/11/12.

**F. Siêu tham số**
- Chọn tỉ lệ giữ token và lớp áp dụng trên tập held-out (ví dụ tập train của split 1, hoặc tập con K400 val), **không** chọn trên test. **[Diễn giải]** rút ra từ vid-TLDR #3.

---

## 6. Danh sách [chưa xác minh]
- HMDB51: mỗi split 70 train / 30 test mỗi lớp (3,570 / 1,530). Chỉ thấy ở nguồn thứ cấp; chưa mở được PDF ICCV 2011. Đã xác minh: trang chính thức ghi **6,849 clip**; UCF101 TR, RESOUND Table 1 và Choi et al. dùng **6,766**.
- SSv2 có 220,847 clip: chỉ thấy trong LITE (ICCV'25); chưa mở trang chính thức v2. Bài L63 (ICCV'17) là v1 với 108,499 video.
- RESOUND Table 1 ghi Kinetics 429,256 mẫu, khác 306,245 của Kay et al.; không rõ phiên bản.
- Số lớp K400 trùng với UCF101/HMDB51 trong giao thức zero-shot của ViFi-CLIP/TC-CLIP: chưa tìm thấy con số.
- Choi et al. Table 1: con số UCF101 chính xác (cột bị lệch khi trích xuất).
- FlashAttention-2 không hỗ trợ T4 (Turing): chưa kiểm tra trong phiên này.
- Đường code TC-CLIP/CLIP có gọi SDPA hợp nhất hay không (ảnh hưởng tới số đếm fvcore): chưa kiểm tra code.
- Ngày chính xác của review NeurIPS 2019 (chỉ biết năm).
- Review OpenReview của TempMe (ICLR'25), RLT (NeurIPS'24), ToMe (ICLR'23): trang forum bị challenge và API trả 429, nên **chưa đọc**.
- Bản TPAMI mở rộng của Kowal et al.: chưa mở.
- Số liệu temporal subset trong TC-CLIP supp. Table 16: bảng bị vỡ khi trích xuất, chưa ghi lại số.
- Code URL của VTC-Bench: chỉ thấy qua snippet tìm kiếm, nên để trống trong CSV.
- Mọi ước lượng GPU-h ở §4 đều là **[Giả thuyết]**, cần đo thực tế.

---

## 7. Trạng thái
- **Paper mới**: **15** (T7-01…T7-15), đều thuộc venue uy tín theo brief: ECCV'18 ×2, NeurIPS'19, ECCVW'16, CVPR'18, ICLR'22, ICCVW'23, Findings ACL'25, ICCV'23, WACV'21, CVPR'22, CVPR'20 ×2, ICML'21, ACL'26. Chỉ tiêu ≥6: **đạt**. Lưu ý: phần lớn là công trình phương pháp luận "kinh điển" trước 2024; nhóm 2025–2026 gồm T7-07, T7-15 và L09.
- **Paper cũ xác minh lại**: **21 dòng**:
  - L09: arXiv → **ICCV 2025**.
  - L33–L46: chốt các dòng partial: L34 TSN **ECCV 2016** (Crossref); L39 TimeSformer **ICML 2021** (PMLR 139:813-824); L44 VideoMAE **NeurIPS 2022** (proceedings); L45 UniFormer **ICLR 2022 Poster** (OpenReview record).
  - L60–L63: L62 HMDB51 có **6,849 clip** (trang chính thức) và **6,766** (số các paper hay dùng); L62 vẫn ở mức partial vì chưa mở PDF ICCV 2011.
  - L01, L49: chỉ ghi các sự kiện về điều kiện đo FLOPs/throughput.
- **Full text**: **12 paper** (LITE + 11: T7-01…T7-10, T7-12), cộng 2 báo cáo dataset (L60, L61). Chỉ tiêu ≥3: **đạt**.
- **Forum**: **11 dòng** (3 OpenReview/NeurIPS review, 8 GitHub issue: ToMe ×2, DynamicViT, FastV ×2, vid-TLDR ×2). Chỉ tiêu ≥5: **đạt**.
- **Chưa đạt / hạn chế**:
  1. OpenReview chặn trang forum (challenge) và rate-limit (429), nên chưa có review của các paper video token reduction (TempMe/RLT/ToMe).
  2. Chưa tìm được paper uy tín đo FLOPs và latency **riêng cho token reduction trong video AR**; bằng chứng hiện có đến từ ảnh và MLLM (Wen, Haurum) hoặc GitHub issue.
  3. Ít công trình 2025–2026 chuyên về đánh giá cho video.
