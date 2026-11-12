# T1 – Token pruning/merging cho video transformer (AR) · ghi chú khảo sát

> Track T1 · thực hiện 04/11/2026 · người thực hiện: Claude (subagent T1).
> Nhãn: **[Paper]** = paper báo cáo (kèm Table/Figure) · **[Forum]** = thảo luận (link + ngày) · **[Diễn giải]** = nhận xét của T1 · **[Giả thuyết]** = chưa kiểm chứng.
> File đi kèm: `t1_papers.csv` (27 dòng: 9 paper cũ xác minh lại + 18 paper mới), `t1_forum.csv` (9 dòng).
> Quy ước FLOPs: chỉ ghi "fvcore" khi paper nói rõ; fvcore đếm 1 MAC = 1 FLOP. Nếu paper không nói → "quy ước không nêu".

---

## 1. Nhật ký tìm kiếm

| Truy vấn | Nguồn | Ngày | Số kết quả đã xem | Qua sàng lọc | Đưa vào |
|---|---|---|---|---|---|
| Full text STA (2308.04549), vid-TLDR (2403.13347v2), Pollard & Wray (2506.03885v1) | arXiv HTML (curl → text) + trang CVF | 04/11/2026 | 3 | 3 | 3 (full) |
| Xác minh venue 8 paper cũ (L03–L08, L10, L12) + L09 | CVF meta tags, NeurIPS proceedings, ECVA, iclr.cc, Crossref (DOI) | 04/11/2026 | 9 | 9 | 9 |
| OpenReview forum ToMe (`JroZRaRw7Eu`) | WebFetch, curl, API v1/v2 | 04/11/2026 | 0 (bị chặn "browser challenge") | 0 | 0 |
| DBLP API, Semantic Scholar API | API | 04/11/2026 | 0 (HTTP 429) | 0 | 0 |
| "Cited by" STA (18), vid-TLDR (33), Pollard & Wray (0), RLT (10), TC-CLIP (13), ToMe lọc "video" (140 → ~23) | OpenAlex API (chỉ để phát hiện) | 04/11/2026 | ~120 | 14 | 5 (STPM, Objects, Eventful, Flux, TrajViT) |
| `training-free token merging video transformer action recognition 2025 Kinetics-400 Something-Something` | WebSearch extended | 04/11/2026 | 9 | 2 | 1 (L09 venue ICCV'25) |
| `"Dynamic and Compressive Adaptation of Transformers From Images to Videos"` | WebSearch | 04/11/2026 | 10 | 1 | 1 (InTI) |
| `temporal token merging frames inside CLIP ViT video action recognition efficient 2025 arXiv` | WebSearch extended | 04/11/2026 | 9 | 2 | 0 (TempMe = L02) |
| `abs:token AND (pruning OR merging OR reduction) AND video AND "action recognition"` / `... AND Kinetics` | arXiv API | 04/11/2026 | 14 | 4 | 2 (privacy-AR, MaMe) |
| `video transformer token pruning action recognition ICCV/CVPR/AAAI 2025 spatiotemporal redundancy` | WebSearch extended | 04/11/2026 | 9 | 2 | 0 (journal ngoài danh sách) |
| `"token merging" video recognition "VideoMAE" 2025 OR 2026 training-free` | WebSearch extended | 04/11/2026 | 10 | 2 | 1 (MaMe) |
| `CLIP video action recognition token pruning zero-shot efficiency 2025` | WebSearch extended | 04/11/2026 | 9 | 2 | 1 (Patch Ranking) |
| `drop redundant frames inside vision transformer intermediate layers ...` | WebSearch extended | 04/11/2026 | 10 | 1 | 0 |
| `reuse tokens across frames ... Eventful Transformers follow-up` | WebSearch extended | 04/11/2026 | 9 | 2 | 0 (Video-LLM → track khác) |
| `video transformer pruned tokens fused into summary token ...` | WebSearch extended | 04/11/2026 | 9 | 3 | 1 (privacy-AR; PO-GUISE+ loại vì T-ITS ngoài danh sách) |
| `co:"<venue>" AND token AND video AND (pruning OR merging OR reduction OR compression OR redundancy)` cho 9 venue (ECCV'26, CVPR'26, ICCV'25, NeurIPS'25, AAAI'26, WACV'26, ICLR'26, AAAI'25, CVPR'25) | arXiv API (trường comment) | 04/11/2026 | ~130 | 6 | 4 (RepShift, EarlyTom, AutoGaze, LMFT) |
| `ti:` MC-ViT, EVEREST, ElasticTok, ATS, Token Turing Machines | arXiv API | 04/11/2026 | 7 | 4 | 3 (MC-ViT, EVEREST, TTM) |
| TCA (token condensation as TTA) | arXiv API + CVF | 04/11/2026 | 1 | 1 | 1 |
| `training-free temporal token merging CLIP video recognition zero-shot UCF101 HMDB51 context tokens` + `abs:CLIP AND "action recognition" AND (merging OR pruning ...)` | WebSearch extended + arXiv API | 04/11/2026 | 12 | 0 | 0 (không thấy công trình trùng G1/G2) |
| GitHub issues: vid-TLDR (3), ToMe (48), Pollard & Wray (1), RLT (9) | GitHub API + trang web | 04/11/2026 | 61 | 9 | 9 dòng forum |

---

## 2. Ghi chú full text

### L04 – STA (ICCV 2023) — full
- **Bài toán/cơ chế** [Paper]: prune token cho video ViT không cần train. Điểm = tích luỹ dư thừa thời gian kiểu Markov chain (affinity softmax giữa key của frame t+1 và token còn lại của frame t) nhân (1 − saliency kích hoạt chuẩn hoá), Eq. 2–5. **Bỏ cùng số r token trong mỗi lát thời gian** (không bỏ cả frame); lát đầu tiên dùng phương pháp ảnh (ToMe-drop tốt nhất, Table 6a).
- **Vị trí** [Paper]: 3 lần, cuối block 1, 1+L/3, 1+2L/3; lịch giảm dần r, r/2, r/4 (Table 6d: giảm dần 84.96 vs tăng dần 77.68 ở ~cùng throughput). Thứ tự tích luỹ xen kẽ F-B-F tốt hơn F-F-F (Table 6b).
- **Dataset/giao thức** [Paper]: K400 (5×3 view), SSv2 (2×3 view); VideoMAE ViT-S/B/L/H 16 frame (tubelet 2 → 8 lát × 196), VideoSwin-T/S/B 32 frame. Không UCF101/HMDB51, không CLIP.
- **Con số** [Paper, Table 2]: ViT-B K400 81.2 → 80.8 (r1=64) với 180 → 96 GFLOPs (−47%); SSv2 70.6 → 69.9. ViT-L 85.1 → 85.0 ở 597 → 308 GFLOPs (−48%). ViT-H 86.3 → 86.1 ở 1192 → 611 GFLOPs.
- **Throughput** [Paper, §4.1]: clips/s, batch 32, 1× Tesla V100 32G; precision không nêu. Baseline ViT-L 19.5 clips/s → STA64 ~47 clips/s (Table 6 caption + 6d). ViT-B 53 → 96 clips/s (Table 7, STA48). **FLOPs: fvcore** [Paper].
- **Khác** [Paper]: Table 1 "trajectory sum" cho thấy random pruning không giảm dư thừa thời gian; Fig. 5 STA thắng random ở mọi r. Bản fine-tune STA48-ViT-B: 80.6 (−0.6), train 15 h vs 28 h (Table 7).
- **Hạn chế** [Diễn giải]: chỉ mô hình joint space-time (VideoMAE) và VideoSwin; ràng buộc "cùng r mỗi lát" giữ cấu trúc nhưng không bỏ được frame dư thừa nguyên vẹn; không có code chính thức tìm thấy [chưa xác minh].
- **Liên quan** [Diễn giải]: G2 – STA chưa được thử trên CLIP-AR zero-shot bởi tác giả, nhưng InTI đã chạy lại STA trên CLIP ViT-B (supervised) → STA^temp-B 95.5 UCF101 / 72.9 HMDB51 ở 192 GFLOPs (InTI Table 7).

### L03 – vid-TLDR (CVPR 2024) — full
- **Cơ chế** [Paper, §3]: saliency = độ sắc (negative entropy chuẩn hoá) của hàng attention ngay ở lớp 1 (Eq. 5); merging kiểu ToMe nhưng **mass của token nền đặt về 0** (mask s > mean, Eq. 8–11) ⇒ thực chất là merge + prune; chỉ chạy ở **4 block đầu** (ngân sách giảm dần, ví dụ UMT-B MSRVTT 600/200/100/0, Table A).
- **Dataset** [Paper]: retrieval 7 benchmark + VideoQA với UMT-B/L (chính); AR với VideoMAE-B (UCF101, SSv2, Table 5); base-to-novel UCF101 với ViFi-CLIP (Table 6).
- **Con số AR** [Paper, Table 5]: VideoMAE UCF101 180.5 GFLOPs/91.3 → +ToMe 58.4/75.7 → +vid-TLDR 56.1/90.1; SSv2 70.8 → ToMe 58.5 → vid-TLDR 69.6 (56.6 GFLOPs).
- **Con số CLIP B2N** [Paper, Table 6]: ViFi-CLIP 563 GFLOPs: base 92.9 / novel 67.7 / HM 78.3 → +ToMe (279): 72.0/44.8/55.3 → +vid-TLDR (279): 91.3/**63.2**/74.7 ⇒ novel giảm 4.5 điểm ở 50% FLOPs.
- **Quy ước/đo** [Paper]: quy ước FLOPs **không nêu**; **không đo throughput/latency** (grep toàn văn: không có "throughput"). Số frame cho ViFi-CLIP không nêu [Diễn giải: 563 GFLOPs ≈ gấp đôi 285 GFLOPs@16f của TC-CLIP Table 6 ⇒ có lẽ 32 frame – chưa xác minh]. Cấu hình lớp/ngân sách cho thí nghiệm AR không có trong Table A.
- **Tái lập** [Forum, vid-TLDR#2, 2024-09-02]: script AR chưa công bố (tác giả hẹn "sau", 2025-03-03). [Forum, #3, 2025-02-19]: baseline ToMe trong paper dùng lịch đều 20–25 token/lớp; người dùng chạy ToMe với lịch dồn đầu của vid-TLDR thì gần bằng vid-TLDR.
- **Liên quan** [Diễn giải]: đe doạ trực tiếp G2 (training-free trên CLIP-AR B2N UCF101 đã có, dù chỉ 1 bảng); ngược với G1 vì cố ý xoá thông tin nền.

### L06 – Pollard & Wray "Video, How Do Your Tokens Merge?" (CVPRW eLVM 2025) — full
- **Cơ chế** [Paper, §3]: ToMe (bipartite, cosine của key, size-weighted, proportional attention trừ VideoMAE). ViViT/VideoMAE: ghép cạnh qua mọi frame (spatio-temporal); TimeSformer/Motionformer (divided): **merge từng frame độc lập** để không phá temporal attention. Lịch: hằng / giảm (2r→0) / tăng (0→2r); r = 10% token gốc mỗi lớp ≈ 60% token toàn mạng.
- **Giao thức** [Paper, §4.1]: TimeSformer 8f, Motionformer 16f, VideoMAE 16f, ViViT 32f (bản base); **1 view/clip**; tự fine-tune checkpoint EK-100 (TimeSformer/ViViT/VideoMAE) và SSv2 (ViViT) trên 4× GH200.
- **Con số** [Paper, Table 1, lịch hằng]: ViViT K400 63.43 → 63.08, SSv2 50.63 → 50.15 (2.46×, 106.00 → 260.72 FPS); VideoMAE K400 62.09 → 56.10, SSv2 64.58 → 61.10 (2.55×); TimeSformer K400 76.63 → 71.14, **SSv2 50.66 → 25.11** (2.04×); Motionformer SSv2 61.39 → 24.10 (2.19×).
- **Baseline ngẫu nhiên** [Paper, Table 1]: VideoMAE random drop K400 55.02 / SSv2 57.29 (2.58×) – chỉ kém merge 1.1 / 3.8 điểm; random merge rất tệ (VideoMAE K400 20.64).
- **Lịch** [Paper, Table 2–3, Fig. 3]: giảm dần ~4× nhưng sụp (VideoMAE K400 20.82); tăng dần an toàn nhưng chỉ ~1.4–1.7×.
- **Đo tốc độ** [Paper]: FPS / "images per second" (Fig. 9); **GPU suy luận, batch, precision, warm-up không nêu; không báo FLOPs**. Baseline VideoMAE K400 62.09 thấp bất thường so với paper gốc [Diễn giải: do 1 view + pipeline dữ liệu chung; tác giả không giải thích].
- **Phân tích lớp** [Paper, Fig. 7]: nhân bản lớp 1 → merge theo màu/hình; lớp 12 → gần phân đoạn đối tượng. Merging "gần như hoàn toàn theo thị giác", không ngữ nghĩa (Fig. 8).
- **Liên quan** [Diễn giải]: G3 – đã có phân tích lịch theo lớp cho video ViT, nhưng không có CLIP, không zero-shot, không UCF101/HMDB51. Cảnh báo cho CLIP frame-wise: merge trong frame của mô hình divided làm hỏng nặng bài toán thời gian (SSv2).

### L10 – STTM (ACM TOMM 20(4), Art. 120, 01/2024) — full (bản PDF tác giả, jdl.link)
- [Paper] Module "Spatial-temporal Token Merger": meta token thích nghi (chọn tăng dần kiểu k-center) → điểm tương ứng → merge không gian ở lớp 6 rồi merge không gian–thời gian ở lớp 9 (ViT-B/TimeSformer 12 lớp), merge ratio 0.5; thêm đặc trưng chuyển động từ tổng hợp tuyến tính vị trí. Giữ nguyên số frame T.
- [Paper] **Cần fine-tune** (module khởi tạo ngẫu nhiên; 30 epoch AdamW); backbone khởi tạo ImageNet-1k; 1 clip × 3 crop.
- [Paper, Table 6] ViT-B 8f: 540 → 345 GFLOPs, K400 75.0 → 73.3, SSv2 57.3 → 56.5; tăng lên 11f ở ~cùng chi phí (537 GFLOPs): 76.1 / 59.3. TimeSformer 590 → 368: K400 75.8 → 74.4.
- [Paper] Chỉ báo "hardware-independent GFLOPs" (công cụ không nêu); không throughput. Năm chốt: **2024** (online 11/01/2024, Crossref).
- [Diễn giải] Không training-free, không CLIP; chỉ dùng làm bối cảnh "cross-frame merging cho AR".

### T1-01 – InTI "Dynamic and Compressive Adaptation of Transformers From Images to Videos" (arXiv 2408.06840, venue [chưa xác minh]) — full
- [Paper] Gộp **cả frame** theo cặp kề nhau: token cùng vị trí của frame 2j, 2j+1 được nội suy tuyến tính với trọng số softmax do mạng ngữ cảnh đa tỉ lệ (token/cube/frame-CLS/global) dự đoán ⇒ mỗi lần chèn **giảm nửa số frame**; chèn 2 lần (sau block 5 và 7 của CLIP ViT-B; 10 và 14 của ViT-L) ⇒ 16 → 8 → 4 frame.
- [Paper] Học có giám sát (full fine-tune K400/SSv2); views 16×3×4. Không training-free, không zero-shot.
- [Paper, Table 1] ViT-B naive 281 GFLOPs/83.4 → InTI_{5,7} 182 (−35%)/84.1; ViT-L 1297/86.7 → 811 (−37%)/87.1; chèn càng sớm càng rẻ (InTI_{3,5} −48%) nhưng lợi ích chính xác nhỏ hơn.
- [Paper, Table 7, supervised] UCF101/HMDB51 (ViT-B): Native 281 GFLOPs 92.3/65.4; ToMe^temp 192: 95.8/72.7; STA^temp 192: 95.5/72.9; InTI^temp 184: 96.4/74.0.
- [Paper, Table 4] Latency thật (ViT-L, V100, batch không nêu): Naive 235 ms; STA^temp 195 ms; InTI^temp 153 ms. Quy ước FLOPs không nêu.
- [Paper] Lập luận: prune/merge làm vỡ cấu trúc không gian từng frame; nội suy cùng vị trí giữ cấu trúc ⇒ tương thích module không gian.
- [Diễn giải] **Công trình gần nhất với Q1** cho CLIP-AR: giảm temporal token ở mức cả frame, tiến trình bên trong ViT. Khác đề tài: cần học, supervised, không có context token, không zero-shot. Không tính vào chỉ tiêu "uy tín" (chưa thấy venue).

### T1-02 – EarlyTom (CVPR 2026) — full
- [Paper, §3.2] **Training-free**: bên trong vision encoder (SigLIP của LLaVA-OneVision), tại lớp được chọn, chia đoạn video theo độ tương đồng frame (cosine trung bình token cùng vị trí, làm mượt EMA, ngắt khi < τ_seg); gộp các frame giữa đoạn nếu sim > τ_merge và là cực đại cục bộ (Eq. 2), trung bình có trọng số theo similarity (Eq. 3). Sau encoder: chọn token không gian tách động/tĩnh (global top-K vs local-window top-K) để tránh "video sink tokens".
- [Paper, Table 3] Bắt đầu gộp ở lớp 6 cân bằng nhất (avg 58.9, TTFT 387 ms); lớp 4 nhanh hơn nhưng giảm chính xác.
- [Paper, Table 5] Chỉ stage-1 (gộp frame trong encoder): giữ 73.9% token (trung bình, phụ thuộc mẫu), avg 58.4 vs 59.1 vanilla (98.8%).
- [Paper, Table 1] LLaVA-OV-7B, 1× A100: FLOPs prefill 36.5T vs 82.6T (giữ 25%); TTFT giảm tới 2.65×. FLOPs theo công thức 4LD² + 2L²D + 2LDM mỗi lớp [Diễn giải: đếm MAC, tương đương quy ước fvcore].
- [Paper] Benchmark: MVBench, EgoSchema, LongVideoBench, VideoMME; **không có AR**.
- [Diễn giải] Đe doạ Q1: "gộp cả frame training-free, thích nghi theo độ tương đồng, bên trong ViT" đã có ở CVPR 2026 (bối cảnh Video-LLM). Đề tài phải khác ở: CLIP-AR zero-shot/few-shot, tương tác với context token (G1), đo trên T4.

### T1-03 – MaMe (CVPR 2026 Findings; đọc bản mở rộng arXiv 2604.13432) — full
- [Paper] Merge mềm hoàn toàn bằng phép nhân ma trận (cosine, ReLU(S − τ), ngưỡng theo cột), không sort/scatter; không sửa attention ⇒ tương thích FlashAttention.
- [Paper, Table 6, K400, 16×224, RTX 3090, FP16, batch không nêu] VideoMAE-B: baseline 13.24 videos/s / 76.81%; ToMe r=96 13.76/75.54; **ToMe r=128 14.06/73.34**; MaMe τ=0.9 13.33/76.03. VideoMAE-L: 6.25/82.31 → ToMe r=32 6.97/82.05 → MaMe τ=0.8 **9.28/81.47 (+48.5%)**.
- [Paper, Table 3, ImageNet zero-shot, 3090, FP32] CLIP ViT-L/14: 51.22 img/s/70.34 → ToMe r=12 52.86/66.00 → MaMe τ=0.8 64.01/69.95.
- [Paper, Table 1] Off-the-shelf DeiT/MAE: A100, batch 1024, FP16; MaMe ở 8 lớp đầu, τ=0.8.
- [Diễn giải] Bằng chứng quan trọng cho phản biện "FLOPs ≠ tốc độ": trên GPU tầm trung, ToMe gần như không tăng tốc VideoMAE-B và CLIP zero-shot nhưng mất 3–4 điểm. Số baseline VideoMAE-B 76.81 thấp hơn paper gốc (giao thức 1 view? [chưa xác minh]).

### T1-04 – Representation Shift (ICCV 2025) — full
- [Paper, Eq. 4] Điểm quan trọng training-free = ‖F(x) − x‖₂ (thay đổi biểu diễn qua attention/MLP); không cần attention map ⇒ dùng được với FlashAttention, CNN, SSM; thay được điểm của vid-TLDR.
- [Paper, Table 1, RTX A6000] Riêng FlashAttention: UMT-B 32 → 85 vid/s (2.7×), DeiT-S 2308 → 3552 img/s, độ chính xác giữ nguyên.
- [Paper, Table 2, A6000, batch 20, 12 frame 224²] UMT-B: 303.3 → 156.4 GFLOPs; throughput 32 (base) → 57 (prune theo attention, ×1.78) → **175 (RS + FA, ×5.47)**; UMT-L 12 → 23 → 66 (×5.50). Nhưng R@1 SSv2-label UMT-B 64.0 → 59.1 (attention-prune 58.0).
- [Diễn giải] Trong 5.47× có 2.7× là của FlashAttention; phần do pruning trên nền FA ≈ 175/85 ≈ 2.1×. Hệ quả cho đề tài: TC-CLIP chọn seed bằng [CLS]-attention ⇒ buộc phải materialize attention map, mất lợi ích kernel fused; baseline tốc độ công bằng phải gồm "full model + SDPA/FA". Không có thí nghiệm AR.

### T1-06 – From Pixels to Privacy (arXiv 2603.26336, 2026; venue [chưa xác minh]) — full
- [Paper, §3.2] ViT-B (tubelet 2×16×16, 16 frame) với 2 CLS token (action/privacy) che lẫn nhau; điểm s_i = α_act − λ·α_priv → giữ top-k tubelet ở nhiều lớp; **tubelet bị cắt được gộp thành 1 token dư (residual) có trọng số attention của act_CLS** (kiểu EViT) rồi nối vào chuỗi.
- [Paper] Train đối kháng (GRL); đánh giá bằng I3D-R50 train lại trên video đã ẩn danh: VP-UCF, VP-HMDB, PA-HMDB.
- [Paper, Table 3, VP-HMDB] keep 1.0: 81.05 top-1 / 76.62 cMAP; keep 0.9/lớp: 79.59 / 70.32; keep 0.8: 69.03 / 60.32.
- [Diễn giải] Chứng tỏ ý "giữ ngữ cảnh của token video bị cắt bằng 1 token tổng hợp" đã xuất hiện trong video-AR ViT (mục tiêu riêng tư, có train) ⇒ G1 không thể tuyên bố "fused token" là mới; phần mới phải là *context token liên frame của TC-CLIP* làm kênh mang thông tin frame bị bỏ, training-free, zero-shot.

---

## 3. Hệ quả tính mới cho G1/G2/G3

### Câu hỏi then chốt 1 – Có công trình 2024–2026 nào giảm token ở mức *cả frame* một cách tiến trình bên trong ViT cho AR?
- **Có, gần nhất là InTI** (arXiv 2408.06840, 2024): gộp cặp frame kề nhau bằng nội suy cùng vị trí ở sau block 5 và 7 của CLIP ViT-B, 16 → 8 → 4 frame, cho AR (K400, SSv2, UCF101, HMDB51) [Paper, Table 1, 7]. Nhưng **có học + supervised**, venue chưa xác minh.
- **EarlyTom (CVPR 2026)**: gộp frame **training-free**, thích nghi theo similarity, bên trong vision encoder từ lớp ~6 [Paper, §3.2, Table 3] — nhưng cho Video-LLM QA, không phải AR.
- Các công trình khác chỉ gần một phần [Paper]: STTS (ECCV'22, L08) chọn frame có học bên trong mạng; TempMe (ICLR'25, L02) gộp frame→clip tiến trình trong CLIP cho retrieval (LoRA); STA bỏ token trong *từng lát* (không bỏ frame); Pollard & Wray merge trong từng frame (divided) hoặc chung (joint); STTM giữ nguyên T; Eventful Transformers tái sử dụng token không đổi theo thời gian (không bỏ frame).
- **Kết luận** [Diễn giải]: "giảm tiến trình theo trục thời gian ở mức frame bên trong ViT" **đã bị làm** (InTI cho CLIP-AR có học; EarlyTom training-free cho Video-LLM). Chưa thấy phiên bản **training-free trên CLIP-AR đánh giá zero-shot/few-shot/B2N** ⇒ chỉ còn mới ở mức tổ hợp giao thức (G2), không ở cơ chế.

### Câu hỏi then chốt 2 – Có công trình giữ thông tin frame/token bị cắt qua token tóm tắt/context (giống G1) trong video?
- **Có các dạng gần** [Paper]: (i) fused/residual token kiểu EViT trong video-AR ViT (From Pixels to Privacy, 2026, có train, mục tiêu riêng tư); (ii) bộ nhớ nén quá khứ (MC-ViT ICML'24 – consolidation phi tham số; Token Turing Machines CVPR'23 – memory token); (iii) anchor token giữ thông tin khi condensation cho CLIP zero-shot ảnh (TCA, ICCV'25, training-free); (iv) context refinement sau dropout cho detection (EVAD ICCV'23, L12); (v) gộp thay vì bỏ (ToMe, InTI, VTM NeurIPS'24, vid-TLDR – nhưng vid-TLDR cố ý triệt tiêu token nền).
- **Chưa thấy** [Diễn giải, sau ~20 truy vấn]: công trình dùng **context token liên frame kiểu TC-CLIP** làm kênh mang thông tin của frame bị cắt/gộp trong CLIP-AR, training-free, đánh giá zero-shot. Trong 13 bài trích dẫn TC-CLIP mà OpenAlex liệt kê, không thấy bài nào (xét theo tiêu đề) nhằm giảm chi phí của chính TC-CLIP (độ phủ OpenAlex với bài 2025–2026 thấp).
- **Kết luận G1**: **mới một phần** — ý "giữ thông tin token bị bỏ" đã phổ biến (EViT 2022 → video 2026, TCA 2025), nên đóng góp phải là: (a) cơ chế cụ thể với context token của TC-CLIP, (b) bằng chứng định lượng rằng carry-over qua context *tốt hơn* fused-token/merge thông thường ở cùng FLOPs và cùng throughput thật.

### Câu hỏi then chốt 3 – STA, vid-TLDR, Pollard & Wray báo cáo chính xác gì?

| | STA (ICCV'23) | vid-TLDR (CVPR'24) | Pollard & Wray (CVPRW'25) |
|---|---|---|---|
| Mô hình | VideoMAE ViT-S/B/L/H 16f; VideoSwin-T/S/B 32f | UMT-B/L (retrieval, QA); VideoMAE-B (AR); ViFi-CLIP (B2N) | TimeSformer 8f, Motionformer 16f, VideoMAE 16f, ViViT 32f |
| Dataset/giao thức | K400 5×3 view, SSv2 2×3 view; supervised | UCF101 + SSv2 (AR, giao thức không chi tiết); UCF101 B2N | K400, SSv2, EK-100; **1 view**; checkpoint tự fine-tune cho EK-100/SSv2-ViViT |
| Cơ chế/vị trí | prune r token/lát; 3 tầng (block 1, 1+L/3, 1+2L/3); giảm dần | merge + prune nền; 4 block đầu | ToMe mọi lớp; r = 10%/lớp; lịch hằng/giảm/tăng |
| Con số chính | ViT-B K400 81.2→80.8 @96 GFLOPs (−47%) (Tab.2); ViT-L 85.1→85.0 @308 (Tab.2) | VideoMAE UCF101 91.3→90.1 @56.1 GFLOPs (Tab.5); ViFi-CLIP B2N HM 78.3→74.7 @279 (Tab.6) | ViViT K400 63.43→63.08 @2.46× (Tab.1); TimeSformer SSv2 50.66→25.11 @2.04× (Tab.1) |
| FLOPs | **fvcore** | quy ước **không nêu** | **không báo FLOPs** |
| Throughput thật | **Có**: clips/s, V100 32G, batch 32 (precision không nêu) | **Không** | **Có** FPS/speed-up, nhưng GPU/batch/precision/warm-up **không nêu** |
| Random baseline | Có (Fig. 5, Table 1) | Không | Có (random drop/merge, Table 1–3) |

### Kết luận sơ bộ theo khoảng trống
- **G1**: mới một phần (xem trên). Đe doạ lớn nhất: **EarlyTom** (cơ chế gộp frame training-free trong encoder) + **TCA** (giữ thông tin bằng anchor token cho CLIP zero-shot) + EViT-style fusion; với CLIP-AR có học: **InTI**.
- **G2**: mới một phần — vid-TLDR đã có 1 bảng training-free trên ViFi-CLIP B2N UCF101 (novel −4.5) [Paper, Tab.6]; MaMe/TCA/Patch Ranking chỉ CLIP ảnh. Chưa thấy zero-shot K400→UCF101/HMDB51 với TC-CLIP + giảm temporal token.
- **G3**: mới một phần — phân tích theo độ sâu đã có cho mô hình khác (Pollard & Wray Fig. 7; InTI Table 1 vị trí chèn; EarlyTom Table 3; STA Table 9; vid-TLDR Table 1), chưa có cho CLIP-video zero-shot.

---

## 4. Hướng khả thi phát hiện

> Ước lượng giờ GPU là **[Giả thuyết]**: ViT-B/16 16 frame ~300 GFLOPs/view; UCF101 test split ~3.8k video, HMDB51 ~1.5k video; T4 fp16 ~0.1–0.2 s/video khi frame đã cache ⇒ ~0.3–0.5 GPU-giờ / cấu hình / split UCF101 (chưa tính giải mã video). Cần đo thật ở E00x.

1. **Context-carried temporal reduction cho TC-CLIP (training-free)** — ở lớp ℓ (thử 4–8), gộp/bỏ frame dư thừa (tiêu chí similarity kiểu EarlyTom hoặc điểm STA), nhưng đưa seed token của frame bị loại vào context token của TC-CLIP để các frame còn lại vẫn "nhìn thấy" chúng.
   - Gần nhất: InTI, EarlyTom, TC-CLIP (L01), EViT/From-Pixels-to-Privacy, TCA.
   - Tính mới **3/5**; khả thi T4 **4/5**, ~20–30 GPU-giờ (ZS UCF101/HMDB51 × 3 split × ~8 cấu hình + đo throughput).
   - Rủi ro chính: chọn seed bằng [CLS]-attention cản kernel fused (RepShift) → tăng tốc thật nhỏ; bỏ frame giữa mạng có thể phá thông tin vị trí thời gian của TC; phải chứng minh "carry qua context" hơn "merge frame thường" (ablation bắt buộc).
2. **Benchmark G3/Alt-1: dư thừa theo lớp + giảm token training-free trên CLIP-AR với hiệu năng thật** — đo similarity giữa frame theo lớp trong ViFi-CLIP/TC-CLIP; so ToMe (theo frame), vid-TLDR, STA, gộp frame kiểu EarlyTom, nội suy cố định kiểu InTI-LinearPooling (không train), random drop/merge, uniform frame subsampling ở cùng FLOPs; ZS/FS/B2N.
   - Gần nhất: Pollard & Wray (không CLIP/ZS), LITE (random baseline), MaMe (tốc độ thật).
   - Tính mới **2–3/5**; khả thi T4 **5/5**, ~25–40 GPU-giờ.
   - Rủi ro: bị xem là "chỉ phân tích" → hợp workshop hơn hội nghị chính.
3. **Điểm quan trọng không cần attention map cho CLIP-AR** — thay [CLS]-attention trong chọn seed/cắt token bằng Representation Shift hoặc similarity để chạy được SDPA/FlashAttention; đo throughput thật trên T4.
   - Gần nhất: Representation Shift (ICCV'25), MaMe.
   - Tính mới **2/5**; khả thi **4/5**, ~5–10 GPU-giờ. Rủi ro: đóng góp nhỏ; T4 (Turing) có thể không hỗ trợ kernel FlashAttention-2 của PyTorch SDPA [chưa xác minh] → nên dùng như thành phần của hướng 1.

---

## 5. Điểm reviewer/giám khảo hay tấn công + thí nghiệm phòng thủ

| Điểm tấn công | Bằng chứng | Thí nghiệm phòng thủ |
|---|---|---|
| "FLOPs giảm nhưng tốc độ thật không giảm" | [Forum, ToMe#39, 2024-05-10]: end-to-end không nhanh hơn khi pipeline bị nghẽn dataloader; phải `torch.cuda.synchronize()`. [Paper, MaMe Tab.6]: ToMe r=128 chỉ 13.24→14.06 videos/s trên VideoMAE-B. [Paper, RepShift Tab.1–2]: điểm dựa attention chặn FlashAttention (FA riêng đã 2.7×). | Báo cáo cả FLOPs (fvcore) và throughput: model-only vs end-to-end (có giải mã), batch 1 và batch lớn nhất, fp16, warm-up, sync CUDA; baseline "full model + SDPA/FA". |
| "Không hơn random" | [Paper, LITE ICCV'25 abstract]: đa số phương pháp không hơn bỏ token ngẫu nhiên. [Paper, P&W Tab.1]: VideoMAE random drop chỉ kém merge 1.1 điểm K400. | Random drop/merge + uniform frame subsampling ở cùng FLOPs; nhiều seed, báo độ lệch. |
| "Baseline cấu hình không công bằng" | [Forum, vid-TLDR#3, 2025-02-19]: ToMe dùng lịch khác vid-TLDR. | Cùng lịch/ngân sách theo lớp cho mọi phương pháp; grid search công bằng cho baseline. |
| "Không tái lập được" | [Forum, vid-TLDR#2]: script AR chưa công bố; [Forum, RLT#7/#8]; [Forum, P&W#1]; [Forum, ToMe#37]. | Công bố config, split, checkpoint công khai (TC-CLIP), log; ghi rõ số view (P&W dùng 1 view, STA 5×3). |
| "Hỏng khả năng zero-shot/novel" | [Paper, vid-TLDR Tab.6]: novel 67.7→63.2; [Paper, MaMe Tab.3]: ToMe trên CLIP-L/14 zero-shot −4.3 điểm. | Báo base/novel/HM tách bạch; ZS K400→UCF101/HMDB51 3 split; phân tích theo lớp. |
| "Hỏng mô hình hoá thời gian" | [Paper, P&W Tab.1]: merge trong frame của mô hình divided làm SSv2 giảm ~½. | Kiểm tra trên HMDB51 (nhiều chuyển động hơn UCF101) và tập con nhạy thời gian; ablation có/không context carry. |
| "Đã có rồi" | EarlyTom (CVPR'26), InTI (2024), TCA (ICCV'25), EViT-style fusion trong video (2026). | Related work nêu thẳng; thí nghiệm so trực tiếp với gộp frame kiểu EarlyTom/InTI-fixed ở cùng FLOPs. |

---

## 6. Danh sách [chưa xác minh]
- Code chính thức của STA (không tìm thấy link trong paper/HTML).
- Venue của InTI (một aggregator ghi IJPRAI – chưa mở nguồn chính thức); code InTI.
- From Pixels to Privacy: comment arXiv ghi "CVPR paper" nhưng không có trên CVF CVPR 2026 main.
- STPM (TCSVT): abstract/cơ chế/dataset (IEEE Xplore và ADS chặn bot; chỉ có metadata Crossref).
- vid-TLDR: số frame của ViFi-CLIP B2N (suy đoán 32f từ 563 GFLOPs), lớp/ngân sách merge cho thí nghiệm AR.
- RLT: trạng thái spotlight, số frame, dataset ngoài K400/SSv2.
- STTS: danh sách dataset ngoài K400; repo `wangjk666/STTS` (GitHub API trả rỗng, có thể đổi tên).
- LITE: vị trí chọn token trong mạng.
- MaMe: cấu hình lớp cho VideoMAE; số liệu bản CVPR Findings có thể khác bản mở rộng arXiv (đã dùng bản arXiv); batch của Table 6.
- TCA: cross-dataset benchmark có UCF101 (frame) hay không; lớp áp dụng.
- EVEREST, FluxViT, LMFT, TrajViT: danh sách dataset cụ thể.
- Repo code của Eventful Transformers, How-Can-Objects, VTM, MC-ViT, EVEREST (chưa mở).
- Nhận xét reviewer OpenReview của ToMe (ICLR'23), RLT (NeurIPS'24), VTM (NeurIPS'24): không truy cập được (browser challenge).
- Hỗ trợ kernel FlashAttention/SDPA-flash trên T4 (Turing).
- PO-GUISE+ (T-ITS 2026, gộp token bị bỏ cho driver AR) — chỉ thấy qua snippet tìm kiếm; T-ITS ngoài danh sách uy tín nên không đưa vào CSV.

---

## 7. Trạng thái
- **Paper mới**: 18 dòng (T1-01…T1-18), trong đó **16 có venue uy tín đã xác minh** (CVPR'23 ×2, ICCV'23, NeurIPS'24, ICML'24 ×2, WACV'25, ICCV'25 ×4, TCSVT'25, CVPR'26 ×3, CVPR'26 Findings); 2 không tính vào chỉ tiêu uy tín: InTI (arXiv 2024, venue chưa thấy) và From Pixels to Privacy (arXiv 2026, venue chưa xác minh). → **Đạt ≥12**.
- **Paper cũ xác minh lại**: 9 (L03, L04, L05, L06, L07, L08, L10, L12 + **L09** ngoài danh sách bắt buộc). Cập nhật đáng chú ý: **L10 năm = 2024** (TOMM 20(4), Art. 120, online 11/01/2024; cơ chế thực tế là meta-token có học, cần fine-tune); **L09 LITE venue = ICCV 2025** (matrix đang ghi arXiv); **L05** ICLR 2023 oral top 5%; L06 CVPRW pp. 3372–3381.
- **Full text**: 9 — STA, vid-TLDR, Pollard & Wray (bắt buộc), STTM (cũ), InTI, EarlyTom, MaMe, Representation Shift, From Pixels to Privacy (mới; 3 trong số đó có venue uy tín: EarlyTom, MaMe, RepShift). → **Đạt ≥6, ≥3 mới**.
- **Forum**: 9 dòng (GitHub issues của vid-TLDR, ToMe, RLT, Pollard & Wray). → **Đạt ≥4**.
- **Chưa đạt/hạn chế**: không lấy được OpenReview reviews (ToMe/RLT/VTM) do browser challenge; DBLP và Semantic Scholar API bị 429 nên "cited by" dựa vào OpenAlex (độ phủ thấp với bài 2025–2026); abstract STPM chưa đọc được.
