# Track T6 – Chọn/lấy mẫu frame, early-exit, adaptive computation cho video (ghi chú, 04/11/2026)

> Phạm vi: chọn frame đầu vào (có học / training-free), lấy mẫu thích ứng, early exit theo frame/lớp, số frame thích ứng, chọn frame bằng CLIP. Vai trò: baseline/đối chứng "giảm ở đầu vào" (uniform-input, H0) và hướng dự phòng Alt-3.
> File đi kèm: `t6_papers.csv` (28 dòng: 7 paper cũ L26–L32 xác minh lại + 21 paper mới), `t6_forum.csv` (7 dòng).
> Nhãn: **[Paper]** paper báo cáo (kèm Table/Figure) · **[Forum]** thảo luận (link + ngày) · **[Diễn giải]** nhận xét của T6 · **[Giả thuyết]** chưa kiểm chứng.
> Mức độ đọc: SMS, SLLM, SOSampler đọc trực tiếp text PDF (pdftotext); EMNLP-F'23, BOLT, MaxInfo, Eventful, VidTFS đọc qua HTML arXiv/ar5iv bằng công cụ trích xuất — các số then chốt của BOLT (Table 6, 11) và EMNLP-F'23 (Table 1) đã đối chiếu lại với PDF gốc.

---

## 1. Nhật ký tìm kiếm

| # | Truy vấn | Nguồn | Ngày | Số kết quả đã xem | Qua sàng lọc | Đưa vào |
|---|---|---|---|---|---|---|
| 1 | training-free frame selection CLIP zero-shot action recognition | WebSearch | 04/11/2026 | 10 | 3 | 1 (VidTFS, không tính quota) |
| 2 | adaptive frame sampling efficient video recognition 2024 2025 CVPR ECCV | WebSearch | 04/11/2026 | 10 | 2 | 1 (Uni-AdaFocus) |
| 3 | early exit video transformer action recognition temporal | WebSearch | 04/11/2026 | 10 | 2 | 0 (HaltingVT: arXiv 2024, không venue) |
| 4 | "uniform sampling" strong baseline frame selection video recognition hard to beat | WebSearch | 04/11/2026 | 10 | 4 | 1 (MaxInfo) |
| 5 | Search-Map-Search frame selection CVPR 2023 | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 |
| 6 | An Empirical Study of Frame Selection for Text-to-Video Retrieval EMNLP | WebSearch + ACL Anthology | 04/11/2026 | 10 | 1 | 1 |
| 7 | MaxInfo training-free key-frame selection WACV 2026 | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 |
| 8 | BOLT boost large VLMs without training inverse transform sampling | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 |
| 9 | Frame Flexible Network CVPR 2023 temporal frequency deviation | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 |
| 10 | Adaptive Keyframe Sampling long video CVPR 2025 | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 |
| 11 | training-free early exit ViT video confidence threshold layer skipping CLIP | WebSearch | 04/11/2026 | 7 | 2 | 1 (MuE) |
| 12 | text-guided frame selection zero-shot video AR CLIP UCF101 HMDB51 test-time | WebSearch (extended) | 04/11/2026 | 9 | 2 | 0 (TEAR: không có chọn frame; venue ICPR – ngoài danh sách) |
| 13 | "Only Time Can Tell" Sevilla-Lara WACV | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 |
| 14 | dynamic inference efficient video recognition survey 2024 | WebSearch | 04/11/2026 | 10 | 1 | 0 |
| 15 | AR-Net ECCV 2020 ecva.net | WebSearch + ECVA + Crossref | 04/11/2026 | 10 | 1 | L32 (chốt venue) |
| 16 | early exiting efficient video recognition 2023 2024 ECCV ICCV | WebSearch (extended) | 04/11/2026 | 9 | 1 | 0 (TLEE – IEEE IoTJ, ngoài danh sách) |
| 17 | AdaCLIP pragmatic multimodal video retrieval ACM MM 2023 | WebSearch + Crossref + GitHub | 04/11/2026 | 10 | 2 | 1 |
| 18 | Q-Frame query-aware frame selection ICCV 2025 | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 |
| 19 | Revisiting the "Video" in Video-Language Understanding (ATP) | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 |
| 20 | number of frames ablation zero-shot CLIP UCF101 HMDB51 8 vs 16 vs 32 | WebSearch | 04/11/2026 | 10 | 2 | 1 (TP-CLIP) |
| 21 | frame selection action recognition 2024 2025 TCSVT TIP TMM keyframe | WebSearch (extended) | 04/11/2026 | 9 | 0 | 0 (chỉ thấy Springer/ACM journal ngoài danh sách) |
| 22 | early exit CLIP intermediate layers zero-shot training-free | WebSearch | 04/11/2026 | 10 | 0 | 0 |
| 23 | Dynamic and Compressive Adaptation of Transformers From Images to Videos (InTI) | WebSearch + arXiv + ECVA index | 04/11/2026 | 10 | 1 | 1 (không tính quota – không tìm thấy venue) |
| 24 | "Sample Less, Learn More" frame feature restoration ACM MM 2023 | WebSearch + Crossref + arXiv PDF | 04/11/2026 | 10 | 1 | 1 |
| 25 | early exit video recognition transformer 2024 2025 dynamic depth | WebSearch (extended) | 04/11/2026 | 9 | 2 | 1 (Eventful Transformers) |
| 26 | Generative Frame Sampler ACL 2025 | WebSearch + ACL Anthology | 04/11/2026 | 10 | 1 | 1 |
| 27 | efficient AR frame selection 2024 2025 AAAI WACV ICCV CLIP | WebSearch (extended) | 04/11/2026 | 9 | 1 | 0 |
| 28 | zero-shot AR keyframe selection CLIP training-free test-time 2025 | WebSearch (extended) | 04/11/2026 | 9 | 0 | 0 |
| 29 | CVPR 2024 / ECCV 2024 / NeurIPS 2023 efficient video recognition dynamic frame sampling | WebSearch (extended) | 04/11/2026 | 9 | 2 | 1 (SOSampler, BMVC 2024) |
| 30 | OpenReview API search "Frame-Voyager uniform sampling" | api2.openreview.net/notes/search | 04/11/2026 | 8 notes | 4 | 4 dòng forum |
| 31 | OpenReview API search "frame selection action recognition uniform sampling baseline" | api2.openreview.net | 04/11/2026 | 15 notes | 0 | 0 |
| 32 | GitHub issues của 7 repo (MGSampler, OCSampler, FrameExit, tc-clip, BOLT, AKS, MaxInfo) | GitHub API + trang issue | 04/11/2026 | ~90 issue | 5 | 3 dòng forum |
| 33 | Xác minh venue L26–L32 + paper mới | CVF Open Access (curl, meta citation_*), ECVA, Crossref API, ACL Anthology, BMVA archive | 04/11/2026 | 30 trang | – | – |
| 34 | "Cited by" FrameExit / OCSampler (2023+, lọc từ khoá exit/sampler/selection) | Semantic Scholar API, OpenAlex API | 04/11/2026 | 0 (HTTP 429 cả hai, kể cả thử lại) | – | – |

Ghi chú truy cập: trang OpenReview forum và DBLP chặn bằng challenge/Anubis → nội dung review lấy qua endpoint tìm kiếm của OpenReview API; venue xác minh bằng CVF/ECVA/Crossref/ACL Anthology/BMVA thay cho DBLP.

---

## 2. Ghi chú full text

### T6-01 · Search-Map-Search (SMS), CVPR 2023 — [CVF PDF, đọc trực tiếp]
- **Bài toán:** chọn tổ hợp frame tốt nhất cho bộ nhận dạng (không chấm điểm từng frame độc lập, không RL).
- **Cơ chế:** select · thời gian · input · *có học*: (1) tìm kiếm phân cấp tổ hợp frame có loss thấp nhất trên mỗi video train; (2) học hàm ánh xạ đặc trưng (transformer 2 lớp) từ toàn bộ frame → biểu diễn tổ hợp tối ưu; (3) lúc test tìm tổ hợp gần biểu diễn dự đoán. Có chế độ "infer only" (chỉ chọn frame lúc test trên recognizer đã train sẵn).
- **Dataset/giao thức:** ActivityNet, FCVID (untrimmed), UCF101 split 1 (9.537/3.783), supervised, ResNet-50 TSN-style, metric mAP, 3 run.
- **Số chính [Paper, Table 2]:** UCF101 – Base (TSN chia đoạn + random trong đoạn) **90,65 ± 0,13 (3 frame) vs 90,70 ± 0,10 (8 frame)**; SMS infer-only 91,45 / 91,58; SMS train&infer 91,94 / 92,25. ActivityNet 8 frame: Base 77,34 → SMS train&infer 83,72.
- **Tác giả tự nhận [Paper, §4.2]:** trên UCF101 "phần không liên quan đã bị cắt", giới hạn tiềm năng chọn frame; cải thiện trung bình chỉ 1,42 mAP.
- **FLOPs/throughput:** Fig. 2 vẽ mAP theo GFLOPs/video trên ActivityNet; quy ước FLOPs không nêu; không có throughput.
- **Hạn chế [Diễn giải]:** cần search offline đắt + train mapping; recognizer CNN, không CLIP, không zero-shot.
- **Liên quan:** H0 – trên UCF101, 3 frame ≈ 8 frame (Δ = 0,05 mAP) → giảm frame đầu vào gần như "miễn phí" trên dataset trimmed/tĩnh.

### T6-04 · An Empirical Study of Frame Selection for Text-to-Video Retrieval, EMNLP Findings 2023 — [arXiv HTML + PDF Table 1]
- **Bài toán:** so sánh có kiểm soát 6 bộ chọn frame cho retrieval.
- **Cơ chế:** select · thời gian · input (trước fusion). Training-free (parameter-free): Uniform, Random, **Redun-A** (k-medoids++ trên [CLS] frame, giữ frame tâm cụm), **N-InT** (top-K cosine text–frame). Có học: LQ-A, InT. Backbone BLIP ViT-B/16 (vẫn fine-tune backbone) và X-Pool.
- **Dataset:** MSR-VTT (16 → K ∈ {12, 8, 6, 4, 1}), DiDeMo (32 → K ∈ {24…1}), ActivityNet Captions.
- **Số chính [Paper, Table 1, MSR-VTT R@1]:** K=12: Uni 51,7 · Rand 51,8 · Redun-A 52,3 · N-InT 50,4. K=8: Uni 50,9 · **Rand 52,4** · Redun-A 50,8. K=1: Uni 24,3 · Redun-A 39,4 · N-InT 41,7. DiDeMo K=8: Uni 54,6 → Redun-A 57,7.
- **Hiệu năng [Paper, Table 2]:** Base 16 frame 1107,6 GFLOPs / 245,8 ms; Uni 16⇒12: 836,7 GFLOPs / 191,9 ms; Redun-A 16⇒6: 861,7 GFLOPs / 112,1 ms (các phương pháp ở K khác nhau). Quy ước FLOPs không nêu; GPU 4×A40.
- **Kết luận [Paper]:** chọn frame tốt giúp nhanh hơn mà gần giữ độ chính xác; lợi ích lớn ở K nhỏ, nhỏ ở K lớn; text-guided chỉ thắng ở K=1. Tác giả nêu hạn chế: K cố định cho cả dataset.
- **Hạn chế [Diễn giải]:** không báo phương sai; Random ≥ Uniform ở K=12 và K=8 → chênh lệch ~1,5 điểm có thể chỉ là nhiễu; so sánh hiệu năng không cùng K.
- **Liên quan:** Q1 (analog gần nhất cho CLIP-AR training-free), H0.

### T6-05 · BOLT, CVPR 2025 — [arXiv HTML + PDF Table 6, 11]
- **Bài toán:** chọn frame theo câu hỏi cho VLM video dài, không train.
- **Cơ chế:** select · thời gian · input của VLM · **training-free**: cosine CLIP-L/14 giữa query và frame (1 fps) → top-K / watershed / **inverse transform sampling** (CDF của điểm đã luỹ thừa α).
- **Dataset:** Video-MME, MLVU, LongVideoBench, EgoSchema, NextQA; LLaVA-OneVision-7B, InternVL2.
- **Số chính:** [Paper, Table 6, 16 frame, Video-MME] Uniform 56,85 · Uniform+shuffle 56,25 · **Random 55,15 (−1,70)** · Top-K 57,10 · Watershed 57,23 · ITS 57,78 (+0,93). [Paper, Table 3] ITS vs uniform: Video-MME 53,8→56,1 (8f), 56,9→57,8 (16f), 58,5→59,9 (32f); NextQA gần như không đổi (77,4→77,4 ở 8f).
- **Chi phí [Paper, Table 11]:** A100, LLaVA-OV-7B, 16 frame: VLM 1,32 s; **trích đặc trưng CLIP 1,21 s**; ITS 0,003 s → **tổng +90,9%**.
- **Hạn chế [Paper]:** phụ thuộc chất lượng similarity query–frame; khi điểm phẳng ITS suy biến thành uniform (Fig. 4). Một số ô âm (long video 16f: −0,9).
- **Liên quan [Diễn giải]:** trong CLIP-AR, recognizer **chính là** CLIP → chọn frame bằng đặc trưng CLIP của mọi frame ứng viên tốn bằng (hoặc hơn) việc mã hoá uniform → phải dùng proxy rẻ (độ phân giải thấp, vài lớp đầu, pixel diff) thì Alt-3 mới có ý nghĩa hiệu năng.

### T6-07 · MaxInfo, WACV 2026 — [arXiv HTML v3]
- **Cơ chế:** select · thời gian · input · **training-free, không cần query**: [CLS] CLIP mỗi frame → truncated SVD (rank R) → rectangular MaxVol chọn các hàng có thể tích lớn nhất; K **thích ứng** theo tolerance τ. Biến thể Fast/Slow/Chunk.
- **Dataset:** MVBench, EgoSchema, Video-MME, LongVideoBench, MLVU; LLaVA-Video, Qwen2-VL, InternVL2/3.5, MiniCPM.
- **Số chính [Paper, Table 1]:** LLaVA-Video-7B EgoSchema 57,3→63,7; LVB 58,2→61,5; nhưng **Qwen2-VL-7B Video-MME 63,3→62,1 (−1,2), EgoSchema 66,7→64,3 (−2,4)**; InternVL2-2B −0,4. [Table 7] CLIP-threshold 44,3 vs MaxInfo 48,8 (Qwen2-VL-2B).
- **Chi phí [Paper, Table 9]:** Qwen2-VL, 512 frame, A100: mã hoá CLIP 0,296 s; MaxVol 0,0109 s; suy luận VLLM-2B 2,979 s.
- **Hạn chế [Diễn giải]:** không phương sai/ý nghĩa thống kê; nhạy τ, R; mâu thuẫn nội bộ (R khuyến nghị 12–15 nhưng cấu hình tốt nhất R=8); tự khẳng định (không kiểm chứng) video ngắn hợp với uniform (Appendix A).
- **Liên quan:** Q1 – bộ chọn training-free dễ chuyển nhất sang CLIP-AR (query-agnostic, MaxVol rẻ); G2.

### T6-15 · Sample Less, Learn More (SLLM), ACM MM 2023 — [arXiv PDF, đọc trực tiếp]
- **Cơ chế:** prune frame ở input + **khôi phục đặc trưng** frame bị bỏ: chỉ mã hoá nửa số frame lấy đều; module FFRes (3 lớp) nội suy đặc trưng frame bỏ từ 2 frame kề (lúc train được giám sát bằng đặc trưng frame bỏ qua encoder đóng băng); kèm GPT-4 label augmentation. Có học.
- **Dataset/giao thức:** K400, ActivityNet, UCF101, HMDB51; supervised và **zero-shot K400→ActivityNet/UCF101/HMDB51**; baseline ActionCLIP (ViT-B/32, B/16), Text2Vis, TAM; 8/16 frame, 1 view, RTX 3090.
- **Số chính – zero-shot [Paper, Table 4]:** ActionCLIP B/16: **UCF 70,75 (8f) vs 70,44 (16f); HMDB 48,80 vs 48,96**; Text2Vis: UCF 66,77 vs 66,41; HMDB 35,26 vs 36,01. [Table 8] (có label aug) #Timg 8/6/4: UCF **73,50/73,67/72,64**, HMDB 46,28/44,49/43,60, K400 75,23/73,76/71,96; GFLOPs 38,52/29,62/20,96 (16f gốc 73,87).
- **Ablation [Paper, Table 6, ZS UCF101]:** bỏ FFRes 73,21 (−0,29); bỏ label aug 70,84 (−2,66); bỏ cả hai 70,75 → **phần lớn lợi ích ZS đến từ label augmentation, không từ khôi phục frame**.
- **Sampler [Paper, Table 10, HMDB51 supervised Text2Vis]:** MGSampler vs vanilla: 82,96 vs 82,74 (16f), 80,97 vs 80,40 (8f); throughput 73,28 vs 79,21 video/s (MGSampler chậm hơn).
- **FLOPs:** quy ước không nêu; throughput đo trên RTX 3090 (batch không nêu).
- **Hạn chế [Diễn giải]:** Table 2 báo UCF101 supervised Top-1 ≈ 99,9% cho mọi mô hình (kể cả TAM) – bất thường, nghi giao thức; không có phương sai.
- **Liên quan:** **bằng chứng H0 trực tiếp trên CLIP-AR zero-shot**: 8 frame ≈ 16 frame trên UCF101 (Δ ≤ 0,4), HMDB51 nhạy hơn khi xuống 4–6 frame.

### T6-18 · Eventful Transformers, ICCV 2023 — [ar5iv full text]
- **Cơ chế:** adaptive computation theo thời gian · token · mọi phép token-wise (qkv, proj, MLP) + cập nhật delta cho attention: gate so token hiện tại với token tham chiếu, chỉ tính lại top-r token thay đổi nhiều nhất (hoặc theo ngưỡng); buffer giữ output cũ.
- **Training-free?** Tóm tắt nói "thường không cần train lại"; **nhưng với ViViT (phân loại), thay thẳng làm giảm ~10% ở r=100**, phải fine-tune mô hình temporal trên output của spatial đã chuyển đổi [Paper, §5.2, App. A].
- **Số chính [Paper, Table D, EPIC-Kitchens 100 verbs, 12 view]:** gốc 67,14% / 7,12 TFLOPs; r=140: 65,52% / 2,98 TFLOPs (−1,62 điểm, 2,4× ít FLOPs). K400 (App. Table A): 79,06% / 3,360 → 77,62% / 1,814 TFLOPs.
- **FLOPs ≠ latency [Paper, Table 1–2]:** ViTDet 1024: FLOPs giảm ~6,6× nhưng GPU chỉ nhanh ~2,27× (86,6 → 38,1 ms); ViViT: GPU 950 → 545 ms (1,74×). Attention-value chạy half precision cho cả hai.
- **Hạn chế [Paper]:** overhead bộ nhớ (buffer attention 805 MB ở 1024), cài đặt PyTorch chưa tối ưu; policy ngưỡng kém top-r.
- **Liên quan:** Q3 và G2/G3 – "early exit theo token qua thời gian" gần nhất cho video ViT; cảnh báo training-free cho phân loại có thể sụp và FLOPs không thành tốc độ.

### T6-20 · Scalable Frame Sampling (SOSampler), BMVC 2024 — [BMVA PDF, đọc trực tiếp]
- **Cơ chế:** chọn top-N frame theo giá trị ước lượng độc lập từng frame (dựa confidence của **classifier cố định**), học sampler MobileNetV2-TSM; giảm không gian tìm kiếm O(T^N) → O(T).
- **Dataset:** ActivityNet-v1.3, Mini-Kinetics, Mini-Sports1M, COIN; ResNet50, X3D-S, TimeSformer.
- **Số chính [Paper, Table 5, N/T = 8/30, 16/60, 32/100]:** ActivityNet R50: Uniform 77,1/79,4/80,4 · **OCSampler 78,0/79,1/80,1** · SOSampler 78,7/80,2/81,1. ActivityNet **TimeSformer: Uniform 88,5/89,9/90,3 · OCSampler 85,0/85,3/84,5** · SOSampler 89,5/90,1/90,5. Kết quả OCSampler tái lập bằng trọng số của tác giả gốc (chú thích 1).
- **Kết luận [Paper]:** OCSampler kém cả uniform từ N=16, T=60 trở lên và với TimeSformer.
- **FLOPs:** GFLOPs/video, quy ước không nêu.
- **Liên quan:** **kết quả âm tính quan trọng cho Alt-3**: bộ chọn có học CVPR'22 thua uniform 3,5–5,8 điểm với backbone transformer; SOSampler chỉ hơn uniform +0,2–1,0 ở backbone transformer.

### T6-14 · VidTFS, arXiv 2024 (không đạt tiêu chí uy tín) — [arXiv HTML v2]
- **Cơ chế:** frozen CLIP ViT-B/16 chấm cosine giữa frame và các "bước" giả thuyết do LLM sinh; chọn top frame (khử trùng) → captioner + LLM suy luận. Training-free.
- **UCF101:** chỉ đo bằng metric sinh văn bản (SPICE/CIDEr/METEOR/SBERT) và LLM-judge; **không có Top-1, không có baseline CLIP zero-shot** [Paper, Table 2, 5]. So uniform/random chỉ bằng độ tương đồng CLIP của frame được chọn với nhãn đúng (Suppl. Table 6: ActivityNet 0,815 uniform / 0,813 random / 0,831 VidTFS).
- **Chi phí [Paper, Table 15]:** ~15 s/10 video (Vicuna-13B, A100), chủ yếu do LLM.
- **Liên quan:** Q1 – xác nhận khoảng trống: chưa có bảng Top-1 "chọn frame training-free vs uniform" cho CLIP zero-shot AR.

---

## 3. Câu hỏi then chốt và hệ quả tính mới

### Q1. Có phương pháp chọn frame đầu vào training-free cho CLIP zero-shot AR chưa? So với uniform?
- **Chưa tìm thấy** paper uy tín nào báo Top-1 zero-shot UCF101/HMDB51 cho bộ chọn frame training-free dựa CLIP so với uniform (≈10 truy vấn, #1, #12, #20, #27, #28) [Diễn giải; giới hạn: tìm kiếm web, chưa quét "cited by" đầy đủ]. Gần nhất:
  - VidTFS (arXiv 2024): training-free CLIP, có UCF101 nhưng chỉ metric sinh văn bản [Paper].
  - Analog retrieval: Redun-A (k-medoids [CLS]) hơn uniform +0,6 (K=12), +1,1 (K=4), +15,1 R@1 (K=1) trên MSR-VTT; nhưng Random cũng hơn Uniform ở K=8 (52,4 vs 50,9) [Paper, EMNLP-F'23 Table 1].
  - Analog Video-LLM: BOLT ITS +0,9 (16f) đến +4,5 (MLVU 8f), overhead +90,9% [Paper, BOLT Table 3, 6, 11]; MaxInfo −2,4…+6,4 [Paper, MaxInfo Table 1]; AKS tái lập độc lập thấp hơn paper, có người thấp hơn cả uniform [Forum, AKS #29, 2025-08-20].
  - Training-free motion sampler cho AR (MGSampler) trên CLIP-AR (Text2Vis, supervised HMDB51) chỉ +0,2–0,6 và chậm hơn ~7,5% [Paper, SLLM Table 10].
- **Hệ quả [Diễn giải]:** khoảng trống "training-free CLIP frame selection cho zero-shot AR" có thật nhưng **mỏng**: lợi ích kỳ vọng trên UCF101 (video ngắn, đã cắt) nhỏ, và chi phí chọn (phải mã hoá mọi frame ứng viên bằng CLIP) có thể triệt tiêu tiết kiệm.

### Q2. Bằng chứng uniform / ít frame là baseline rất mạnh trên UCF101/HMDB51 (đối chứng H0)
- **CLIP-AR zero-shot:**
  - ActionCLIP B/16 (K400→): UCF 70,75 (8f) vs 70,44 (16f); HMDB 48,80 vs 48,96 [Paper, SLLM Table 4].
  - SLLM (có label aug) 8/6/4 frame: UCF 73,50/73,67/72,64; HMDB 46,28/44,49/43,60 [Paper, SLLM Table 8].
  - TP-CLIP: UCF 77,1/81,1/81,0/81,2 và HMDB 52,5/54,1/54,2/54,4 ở 4/8/16/32 frame [Paper, TP-CLIP Table 10; backbone của bảng này chưa rõ – xem §6].
- **Supervised UCF101:** TSN-style R50: 3 frame 90,65 vs 8 frame 90,70 mAP; chọn frame tốt nhất chỉ +0,8–1,5 [Paper, SMS Table 2].
- **Uniform vs random/learned:** Random < Uniform (55,15 vs 56,85) [Paper, BOLT Table 6]; OCSampler < Uniform ở ngân sách lớn và với TimeSformer (−3,5 đến −5,8) [Paper, SOSampler Table 5]; reviewer ICLR đòi so với "best uniform configuration" [Forum, Frame-Voyager review 0eReGS6JM9, 2024-11-01].
- **Thiên lệch tĩnh của dataset:** ước lượng chặt hơn về ảnh hưởng của chuyển động giảm từ 25% xuống 6% trên UCF101 và từ 15% xuống 5% trên Kinetics [Paper, Huang et al. CVPR'18, abstract]; nhiều lớp nhận ra được từ 1 frame → bộ "temporal classes" [Paper, Only Time Can Tell, abstract; TC-CLIP Table 16 dùng bộ này cho K400/SSv2]; 1 frame chọn tốt thường đủ mạnh cho video-language [Paper, ATP abstract].
- **Hệ quả cho H2 [Giả thuyết dựa trên Paper]:** với ViFi-CLIP ≈ 285 GFLOPs/view (TC-CLIP Table 6; số frame khi đo không ghi rõ – giả định 16 như cấu hình train) → ~17,8 GFLOPs/frame [Diễn giải, giả định tuyến tính theo số frame]; uniform-input 8 frame (−50% GFLOPs) trên UCF101 nhiều khả năng mất ≈ 0 điểm. Tiêu chí H2 ("hơn uniform-input ≥ 1 điểm ở −40% GFLOPs") **gần như không thể đạt trên UCF101**; nên chuyển điểm so sánh sang ngân sách ≤ 4 frame tương đương (≥ 75% giảm) và HMDB51/tập temporal, nơi uniform bắt đầu tụt (TP-CLIP 4f: −4,0 UCF; SLLM 4f: −2,7 HMDB).
- **Cảnh báo nhiễu nghịch [Paper, FFN abstract]:** mô hình train ở T frame bị tụt khi test ở số frame khác ("Temporal Frequency Deviation"). TC-CLIP train 16 frame → uniform-input 8 frame cho TC-CLIP có thể yếu *giả tạo* [Giả thuyết]; ViFi-CLIP frame-mean ít bị hơn (mean-pool bất biến số frame) [Giả thuyết].

### Q3. Early exit theo lớp/frame trong video ViT/CLIP: có ai làm training-free?
- **Theo frame:** FrameExit (gate có học) [Paper, CVF abstract]; **AdaFocus V2 có "conditional-exit" áp dụng không cần train thêm** trên mô hình đã train [Paper, CVF abstract]; Uni-AdaFocus thêm sample-wise exit (có học) [Paper, arXiv abstract]; TLEE (IoTJ 2023, ngoài danh sách) có học.
- **Theo token qua thời gian:** Eventful Transformers chuyển đổi không cần train cho detection, nhưng **phân loại ViViT tụt ~10% nếu không fine-tune** [Paper, §5.2].
- **Theo lớp:** MuE dùng độ tương đồng giữa các lớp làm tín hiệu thoát (VLM, không video) [Paper, abstract]; HaltingVT (arXiv 2024) có học.
- **Kết luận [Diễn giải]:** chưa thấy early exit training-free (theo frame hay theo lớp) cho CLIP zero-shot AR. Cơ chế post-hoc đơn giản nhất (ngưỡng độ tự tin zero-shot sau mỗi nhóm frame) đã có tiền lệ (AdaFocus V2) nhưng chưa được thử cho CLIP-AR.

### Hệ quả tính mới cho G1/G2/G3/Alt-3
| Khoảng trống | Công trình gần nhất (T6) | Giống | Khác | Kết luận sơ bộ |
|---|---|---|---|---|
| **G1** (giảm temporal token + context tokens TC-CLIP) | [InTI](https://arxiv.org/abs/2408.06840) (arXiv 2024, venue chưa thấy); [SLLM](https://doi.org/10.1145/3581783.3611696) (ACM MM'23); [Eventful](https://arxiv.org/abs/2308.13494) (ICCV'23) | InTI nén frame tiến trình trong ViT ảnh→video; SLLM giữ thông tin frame bị bỏ bằng nội suy; Eventful giữ trạng thái token cũ | Đều có học (trừ Eventful-detection); không ai dùng context tokens kiểu TC-CLIP; không zero-shot B2N | **Còn mới (từ góc T6)**, nhưng phải thắng uniform-input ở cùng GFLOPs trên HMDB51/tập temporal, nếu không reviewer sẽ quy về H0 |
| **G2** (training-free cho CLIP-AR ZS/FS/B2N) | [EMNLP-F'23](https://aclanthology.org/2023.findings-emnlp.455), [MaxInfo](https://arxiv.org/abs/2502.03183), [BOLT](https://arxiv.org/abs/2503.21483) | Chọn frame training-free bằng đặc trưng CLIP | Retrieval / Video-LLM, không AR zero-shot | **Mới một phần** (biến thể chọn frame còn trống nhưng lợi ích nhỏ); bằng chứng SLLM cho thấy giảm frame không hại ZS |
| **G3** (dư thừa theo độ sâu trong CLIP-video) | [Eventful](https://arxiv.org/abs/2308.13494), [MuE](https://arxiv.org/abs/2211.11152) | Khai thác dư thừa theo thời gian/theo lớp | Không phân tích theo độ sâu cho CLIP-AR zero-shot | **Còn mới (từ góc T6)** |
| **Alt-3** (chọn frame đầu vào) | AdaFrame→OCSampler→SMS→SOSampler; MGSampler; BOLT/MaxInfo/Q-Frame/AKS | – | – | **Đông, khó bán như đóng góp chính**; dùng làm baseline/đối chứng + phân tích chi phí chọn |

---

## 4. Hướng khả thi phát hiện

1. **D1 – Anytime/early-exit theo frame training-free cho CLIP zero-shot AR.** Xử lý frame theo thứ tự thô→mịn (1→2→4→8→16, uniform lồng nhau), dừng khi margin/entropy softmax zero-shot vượt ngưỡng hiệu chỉnh trên K400-val (không dùng test); báo số frame trung bình, Top-1, GFLOPs, throughput so với uniform-K cố định.
   - Gần nhất: FrameExit (gate có học), AdaFocus V2 conditional-exit (post-hoc), Uni-AdaFocus.
   - Tính mới **3/5** · Khả thi T4 **5/5**: với ViFi-CLIP frame-mean dùng đặc trưng cache → ~1–2 giờ GPU (UCF101 + HMDB51 split 1, 32 frame/video) [Giả thuyết].
   - Rủi ro: trên UCF101 phần lớn video thoát ở 1–2 frame → reviewer quy cho thiên lệch tĩnh; phải kèm HMDB51 + phân tích theo lớp temporal; với TC-CLIP phải forward lại theo từng mức (~4 giờ T4 cho 10 cấu hình) [Giả thuyết].
2. **D2 – Thoát sớm theo frame nhưng giữ đóng góp context (cầu nối G1).** Frame "bị bỏ" chỉ chạy L lớp đầu của TC-CLIP (rẻ) để sinh seed token cho context tokens rồi dừng; frame giữ lại chạy đủ 12 lớp. So với uniform-input cùng GFLOPs và với cắt hẳn frame.
   - Gần nhất: TC-CLIP (context), SLLM (khôi phục frame bỏ – có học), Eventful (tái dùng trạng thái), InTI (nén frame có học).
   - Tính mới **3–4/5** [Giả thuyết] · Khả thi T4 **3/5**: sửa forward TC-CLIP; ~6–10 giờ T4 cho UCF101 + HMDB51 zero-shot, vài lịch L [Giả thuyết].
   - Rủi ro: lệch phân phối train/test (FFN-TFD; Eventful-ViViT −10% khi không fine-tune) → training-free có thể sụp; seed token từ lớp nông có thể kém thông tin.
3. **D3 – Benchmark "chi phí chọn frame thực" cho CLIP-AR (phục vụ Alt-1/Alt-3).** So uniform / random / MGSampler-diff / k-medoids-CLS / MaxVol / top-K text–frame, mỗi bộ chọn tính cả overhead (proxy: CLIP ở 112 px hoặc 4 lớp đầu, pixel diff), trên đường cong Top-1–GFLOPs–throughput T4.
   - Gần nhất: EMNLP-F'23 (retrieval), SOSampler (supervised), BOLT/MaxInfo (Video-LLM).
   - Tính mới **2/5** · Khả thi T4 **5/5** (~2–3 giờ GPU với cache) [Giả thuyết]. Rủi ro: kết quả âm tính (uniform thắng) – vẫn có giá trị cho H0.

---

## 5. Điểm reviewer/giám khảo hay tấn công + thí nghiệm phòng thủ

| Điểm tấn công | Nguồn | Thí nghiệm phòng thủ |
|---|---|---|
| So với uniform cùng số frame là không công bằng khi bộ chọn đã "nhìn" nhiều frame hơn; phải so với **cấu hình uniform tốt nhất** | [Forum] [Frame-Voyager review 0eReGS6JM9](https://openreview.net/forum?id=LNL7zKvm7e&noteId=0eReGS6JM9), 2024-11-01 | Vẽ đường uniform K ∈ {1,2,4,6,8,12,16} (× số clip) trên trục GFLOPs có tính overhead; so ở cùng GFLOPs và với điểm uniform tốt nhất |
| Lợi ích giảm dần khi tăng số frame; thiếu latency/bộ nhớ | [Forum] [review 2h0Jgh5QM8](https://openreview.net/forum?id=LNL7zKvm7e&noteId=2h0Jgh5QM8), 2024-10-28; [VideoITG review](https://openreview.net/forum?id=8I8NNAcosC&noteId=x3fvPaYQPN), 2025-11-11 | Báo throughput T4 (batch cố định, fp16, warm-up, có/không giải mã), bộ nhớ đỉnh; tách thời gian bộ chọn |
| FLOPs giảm nhưng tốc độ không giảm tương ứng | [Paper] Eventful Table 1–2 (6,6× FLOPs vs 2,27× GPU) | Đo wall-clock thật trên T4; giải thích overhead gather/scatter |
| Lợi ích 1–2 điểm nhỏ so với độ phức tạp, nhiều siêu tham số, không tái lập | [Forum] [A.I.R. review](https://openreview.net/forum?id=SZVpOKw0YD&noteId=kDJ2uKT1Uz), 2025-11-01; [AKS #29](https://github.com/ncTimTang/AKS/issues/29), 2025-08-20 | 3 split, seed cho random, bootstrap/khoảng tin cậy; chọn siêu tham số trên K400-val; công bố log + code |
| UCF101 thiên lệch tĩnh → giảm frame "dễ" | [Paper] Huang et al. CVPR'18; Only Time Can Tell (WACV'21); SLLM Table 8 (HMDB nhạy hơn) | Bắt buộc HMDB51; phân tích theo lớp temporal/shuffle test; nếu được, tập SSv2 few-shot |
| Lệch số frame train/test (TC-CLIP train 16f) | [Paper] FFN (CVPR'23) | Báo song song ViFi-CLIP frame-mean và TC-CLIP; đo đường TC-CLIP theo T trước khi kết luận |
| Baseline uniform không tái lập được | [Forum] [FrameExit #3](https://github.com/Qualcomm-AI-research/FrameExit/issues/3), 2021-09-09 | Dùng checkpoint công khai (TC-CLIP/ViFi-CLIP), log đầy đủ trong `experiment_log.csv` |
| Chi phí bộ chọn nằm ngoài pipeline (tính offline) | [Forum] [MGSampler #2](https://github.com/MCG-NJU/MGSampler/issues/2), 2022-03-25 | Tính overhead bộ chọn vào GFLOPs và throughput |

---

## 6. Danh sách [chưa xác minh]
- TP-CLIP Table 10: backbone (ViT-B/16 hay ViT-H/14?) và việc có train lại cho từng số frame hay không; caption bảng ghi nhầm "visual encoders".
- InTI: venue (ECCV 2024?) – không có trong chỉ mục ECVA; backbone có phải CLIP không.
- GenS: nhận định "CLIP/SigLIP chỉ hơn uniform rõ ở ngân sách thưa (16 frame), ở 256 frame chỉ +0,7–1,1" lấy từ snippet tìm kiếm, chưa mở bảng.
- MGSampler: danh sách 5 dataset và kết quả UCF101/HMDB51.
- OCSampler: kết quả UCF101 (nếu có); batch/precision của throughput 123,9 video/s.
- AR-Net: danh sách dataset cụ thể.
- Uni-AdaFocus: có UCF101/HMDB51 không; con số cụ thể.
- MuE: chi tiết huấn luyện (có cần train lớp thoát không).
- SLLM Table 2: UCF101 supervised Top-1 ≈ 99,9% – nghi giao thức, chưa kiểm tra.
- FrameExit "oral" (chỉ thấy trong ghi chú cũ `docs/huong-1-chon-frame.md`).
- HaltingVT (arXiv 2401.04975) và TEAR (Springer LNCS 10.1007/978-3-031-78354-8_21, có thể ICPR 2024) – không đưa vào CSV vì venue chưa xác minh/ngoài danh sách.
- Các ước lượng giờ GPU ở §4 – chưa đo.

---

## 7. Trạng thái
- **Paper mới:** 21 dòng (`in_existing_matrix = no`); tính quota "uy tín": **19** (loại VidTFS và InTI – preprint 2024); trong đó **15 paper 2023–2026** (SMS, FFN, EMNLP-F'23, SLLM, AdaCLIP, Eventful, MuE, SOSampler, Uni-AdaFocus, BOLT, AKS, Q-Frame, TP-CLIP-W, GenS, MaxInfo) và 4 paper cũ hơn nhưng chưa có trong ma trận (MGSampler, Only Time Can Tell, ATP, What Makes a Video).
- **Paper cũ xác minh lại:** 7/7 (L26–L32) trên CVF/ECVA; **L32 AR-Net chốt venue = ECCV 2020** (ECVA + Crossref DOI 10.1007/978-3-030-58571-6_6).
- **Full text:** 8 (SMS, EMNLP-F'23, BOLT, MaxInfo, SLLM, Eventful, SOSampler, VidTFS) – 7 uy tín; 5/8 training-free hoặc dựa CLIP.
- **Forum:** 7 dòng (4 OpenReview, 3 GitHub).
- **Chỉ tiêu chưa đạt / hạn chế:** đạt cả 3 chỉ tiêu. Hạn chế: chưa quét được "Cited by" của OCSampler/FrameExit/AdaFocus (Semantic Scholar và OpenAlex trả HTTP 429, Google Scholar không truy cập) → có thể sót paper AR 2024–2026 chọn frame/early exit ít nổi; OpenReview/DBLP chặn truy cập trực tiếp nên forum lấy qua API tìm kiếm; chưa có thảo luận Reddit/Zhihu. Việc nên làm tiếp: quét "Cited by" khi API hết giới hạn; đọc full text FFN (TFD trên mô hình CLIP?) và TP-CLIP Table 10.
