# Track T3 – Mô hình CLIP-video cho action recognition (ZS / FS / B2N) và chi phí tính toán

> Khảo sát ngày 04/11/2026. File đi kèm: `t3_papers.csv` (34 dòng: 14 paper cũ xác minh lại + 20 paper mới), `t3_forum.csv` (15 dòng).
> Nhãn: **[Paper]** = paper báo cáo (kèm Table/Figure) · **[Forum]** = GitHub/OpenReview (kèm link + ngày) · **[Diễn giải]** = nhận xét của T3 · **[Giả thuyết]** = chưa kiểm chứng.
> Quy ước viết tắt: ZS = zero-shot K400 → (UCF101, HMDB51, K600), mean ± std trên 3 split; WE/WSE = weight-space ensemble với CLIP gốc; LLM = tên lớp/mô tả do LLM sinh; TP = throughput.

---

## 1. Nhật ký tìm kiếm

| # | Truy vấn | Nguồn | Ngày | Đã xem | Qua sàng lọc | Đưa vào CSV |
|---|---|---|---|---|---|---|
| 1 | "TC-CLIP" zero-shot action recognition 2025 K400 UCF101 HMDB51 ViT-B/16 | WebSearch standard | 04/11/2026 | 10 | 2 | 0 mới (TC-CLIP) |
| 2 | open-vocabulary video action recognition CLIP ICCV/CVPR 2025 zero-shot | WebSearch standard | 04/11/2026 | 10 | 3 | 0 (Open-VCLIP++, M2-CLIP → [chưa xác minh]) |
| 3 | 2025 CLIP video AR ZS/B2N/FS outperforms TC-CLIP FROSTER OST | WebSearch extended | 04/11/2026 | 10 | 5 | 4 (IJCAI'25 VidGen, Max-Pooling, TP-CLIP, EV-CLIP) |
| 4 | token pruning/merging CLIP video AR zero-shot UCF101 GFLOPs training-free ViFi-CLIP | WebSearch extended | 04/11/2026 | 9 | 2 | 1 (DyTo; Patch Ranking WACV'25 = ảnh, loại) |
| 5–7 | MoTE NeurIPS 2024 · Open-MeDe · STDD AAAI 2025 | WebSearch standard | 04/11/2026 | 30 | 3 | 3 |
| 8 | `cites:` TC-CLIP (DOI Springer) | OpenAlex API | 04/11/2026 | 13 | 4 | 2 (Max-Pooling, XOV-Action) |
| 9 | `cites:` ViFi-CLIP (CVPR'23), năm 2024–2026 | OpenAlex API | 04/11/2026 | 179 | ~25 | 3 (ALT, VicTR, AP-CLIP) + trùng #3, #8 |
| 10 | `cites:` vid-TLDR | OpenAlex API | 04/11/2026 | 33 | 0 (không có CLIP-AR ở venue uy tín) | 0 |
| 11 | reducing computational cost TC-CLIP / efficient token reduction video CLIP AR 2026 | WebSearch extended | 04/11/2026 | 9 | 1 | 1 (ResidualViT) |
| 12 | efficient CLIP video AR frame/token reduction ZS GFLOPs throughput 2025 | WebSearch extended | 04/11/2026 | 9 | 4 | 1 (T2L/EZ-CLIP) + trùng TP-CLIP |
| 13 | BDC-CLIP · MoTED | WebSearch standard | 04/11/2026 | 20 | 1 | 1 (BDC-CLIP; MoTED không xác định được) |
| 14 | open-vocabulary AR efficient token merging/pruning/frame selection 2025–2026 | WebSearch extended | 04/11/2026 | 9 | 1 | 1 (Video-STAR) |
| 15 | training-free token merging CLIP video ZS UCF101 HMDB51 vid-TLDR 2025 | WebSearch extended | 04/11/2026 | 9 | 1 | 0 |
| 16 | `abs:"zero-shot action recognition" AND abs:CLIP` (sort mới nhất) | arXiv API | 04/11/2026 | 10 | 3 | 0 mới (ICASSP'26, SP-CLIP ngoài tiêu chí) |
| 17 | `abs:"open-vocabulary action recognition"` | arXiv API | 04/11/2026 | 11 | 4 | 2 (SimVA, Video-STAR) |
| 18 | CLIP + "action recognition" + (token OR efficient) + (ZS OR FS OR B2N) | arXiv API | 04/11/2026 | 15 | 4 | 2 (EV-CLIP, MoCLIP-Lite) |
| 19 | XOV-Action | WebSearch standard | 04/11/2026 | 10 | 1 | 1 |
| 20 | Gợi ý từ điều phối: ResidualViT, TCA (ICCV'25), InTI | arXiv / CVF | 04/11/2026 | 3 | 3 | 3 |
| 21 | Issues TC-CLIP (11) + ViFi-CLIP (25); README/docs/config/code TC-CLIP | GitHub (WebFetch) | 04/11/2026 | 36 tiêu đề, 13 chi tiết | 11 | 11 dòng forum |
| 22 | OpenReview: FROSTER, AIM, MoTE (comment AC), EZ-CLIP/T2L, Video-STAR | OpenReview API v2 search | 04/11/2026 | ~40 note | 4 forum | 4 dòng forum |
| 23 | Xác minh venue L47–L59, L01, L49 | Crossref API, CVF, PMLR, proceedings.iclr.cc, NeurIPS, OpenReview | 04/11/2026 | 16 | 16 | 14 dòng cũ |

**Nguồn bị chặn / hạn chế (ảnh hưởng độ phủ):** Semantic Scholar citations API (HTTP 429 suốt phiên → không quét được "cited by" arXiv của TC-CLIP); DBLP (trang chống bot Anubis); AAAI OJS (chống bot → STDD/ViLT-CLIP xác minh qua Crossref DOI); OpenReview API v1 forum (challenge) → dùng API v2 search; GitHub API (rate limit) → kiểm tra trang repo bằng HTTP 200. Một số trang CVF trả 403 với WebFetch nên được mở bằng `curl` (ghi trong cột `verified`). OpenAlex chỉ có 13 citer cho bản DOI của TC-CLIP → **có thể sót công trình chỉ có trên arXiv** [Diễn giải].

---

## 2. Ghi chú full text

### L01 – TC-CLIP (ECCV 2024) — đọc lại PDF v2 (local) + repo
- **Cơ chế context token** [Paper §2.3, Eq. 5–11, App. G.2]: lớp 1 MHSA thường; từ lớp 2: (1) *seed selection* – điểm = attention [CLS]→patch trung bình theo head (Eq. 5), giữ top n_s = α·N patch/frame, α = 0,3 (Table 9b: 0,2→0,6 gần như không đổi, 54,2–54,5 avg FS); (2) *summarization* – gom seed của **mọi** frame, bipartite soft matching kiểu ToMe (chia xen kẽ theo thứ tự CLS-attn, r = 100 cặp/vòng, vòng cuối điều chỉnh để còn k) → k = 96 context token → FFN riêng (Eq. 11); (3) *infusion* – K, V của từng frame nối thêm k context token + bias b_local/b_global học theo lớp & head (Eq. 7–8). **Query vẫn là N+1 token của từng frame** → không token nào bị loại khỏi luồng tính toán; chi phí tăng do attention trên N+1+k key và bước gộp.
- TC-CLIP **đã thử saliency của vid-TLDR** để chọn seed (Table 8a "Patch saliency [6]": 54,2 vs 54,5 avg) và để gộp (Table 8b, Table 1 "Saliency-aware bipartite matching [6]") → không tốt hơn CLS-attn/bipartite [Paper]. Table 1: tham chiếu *toàn bộ* patch mọi frame làm giảm (HMDB 63,3 vs 67,1 baseline 16-shot) [Paper].
- **ZS (Table 2, 16f, 2×1 view):** không WE: HMDB 53,7 ± 0,7 · UCF 80,4 ± 0,9 · K600 72,7 ± 0,5; WE: 54,2 ± 0,7 · 82,9 ± 0,6 · 75,8 ± 0,5; WE + LLM: 56,0 ± 0,3 · 85,4 ± 0,8 · 78,1 ± 1,0 [Paper]. ⚠️ Brief ghi "UCF101 80,4 và HMDB51 54,2" là **trộn 2 dòng** (80,4 = không WE; 54,2 = có WE). Cặp đúng: (53,7; 80,4) không WE · (54,2; 82,9) WE · (56,0; 85,4) WE+LLM. Table 7 dòng (c) WE ghi std khác Table 2 (54,2 ± 1,1 / 82,9 ± 0,9) – lệch nhỏ nội bộ [Paper/Diễn giải]. ViT-L/14 (Table 15): WE 57,1 / 88,9.
- **Table 6 – xác minh** [Paper]: chú thích "Throughput per view (TP) is measured on a single A6000 GPU"; "§ = TC chỉ ở lớp 4, 8, 12". Số: ActionCLIP 143,7M/567/20 · X-CLIP 169,7M/288/36 · Vita-CLIP 161,8M/307/30 · **ViFi-CLIP 124,3M/285 GFLOPs/TP 38** · Open-VCLIP 124,3M/308/29 · **TC-CLIP 127,5M/304/24** · TC-CLIP§ 127,5M/291/34. Cột accuracy là trung bình: TC-CLIP Zero 71,0 (là trung bình **có WE**), Few 54,8, B2N 58,5, Full 85,2. **Không nêu:** batch, precision, đơn vị TP, số frame/view (ngầm định 16f), công cụ đếm FLOPs, có tính text encoder không. Table 14 (App.) bổ sung: vision 301 GFLOPs + text 2,96 + cross-modal 0,06 ≈ 304 → **304 gồm cả text encoder + VP**; latency suy luận 0,045 s (late-fusion 0,042 s), A6000, ZS không WE [Paper]. 1/0,045 ≈ 22 view/s, khớp TP 24 [Diễn giải].
- **Điều kiện đo suy ra từ forum** [Forum, ViFi-CLIP #18, 21/02/2024]: chính tác giả TC-CLIP hỏi và được trả lời: fvcore `FlopCountAnalysis` (⇒ 1 MAC = 1 FLOP), TP = 50 vòng warm-up + 30 vòng đo, 1 cặp video–text, tính **cả hai encoder**, FP32. ⇒ nhiều khả năng Table 6 theo đúng quy trình này [Diễn giải, chưa xác minh trong paper].
- Hạn chế: không có mục Limitations; TC **tăng** FLOPs (+6,7%) và giảm TP 37% (24 vs 38, A6000); các paper khác đo lại: RTX 4090 TC-CLIP 33 vs ViFi-CLIP 46 (−28%, BDC-CLIP Table 5); A6000 Ada TC-CLIP 27 (SimVA) [Paper; % là Diễn giải].
- Liên quan: G1 (context token là "bể chứa" thông tin toàn video); Alt-2 (§ đã giảm còn 291/34).

### L49 – ViFi-CLIP (CVPR 2023) — đọc lại PDF v3 (local)
- Cơ chế: encode từng frame bằng CLIP, mean-pool embedding theo thời gian, fine-tune toàn bộ 2 encoder; không có trao đổi token giữa frame [Paper §3].
- ZS (Table 1, **32 frame, single view**): HMDB 51,3 ± 0,6 · UCF 76,8 ± 0,7 · K600 71,2 ± 1,0 [Paper]. TC-CLIP tái lập ở 16f × 2 view: 52,3 / 78,9 (không WE), 52,2 / 81,0 (WE) [Paper TC-CLIP Table 2] → số ViFi-CLIP phụ thuộc giao thức frame/view.
- Chi phí (Table 6): **281 GFLOPs, TP 71,1 "images/sec" per view, 1× A100**, 124,7M params; Table 4 (sup, 16f, 4×3) cùng 281 GFLOPs [Paper]. TC-CLIP đo lại: 285 GFLOPs / 38 (A6000) [Paper TC-CLIP Table 6]; BDC-CLIP: 285 / 46 (RTX 4090). Chênh 281 vs 285 có thể do text encoder/frames [Diễn giải].
- Hạn chế: không mô hình thời gian; checkpoint ZS K400 lưu trên SharePoint từng hỏng (issue #8, #26) [Forum].

### T3-01 – MoTE (NeurIPS 2024)
- Bài toán: thêm module thời gian làm giảm khả năng ZS; MoTE = mixture of temporal experts (FFN của 4 lớp temporal transformer trên đỉnh CLIP ViT-B/16), mỗi expert học mức fit khác nhau, **gộp trọng số thành 1 expert khi suy luận** + weight-merging regularization + temporal feature modulation lúc test [Paper §3].
- Giao thức: train K400, 8 frame; ZS 3×1 view; FS 1 view; không B2N.
- Số chính: ZS ViT-B/16 **UCF 83,4 ± 0,7 · HMDB 55,8 ± 0,9 · K600 70,2 ± 0,6** (Table 3, không LLM); FS UCF K=16 93,6; closed-set K400 81,8 (1×1) / 83,0 (4×3) (Table 4) [Paper].
- Chi phí: **141 GFLOPs × view ở 8f**, 98,8M params (Table 4); ViFi-CLIP liệt kê 281 × 4 × 3 và 149,6M params (con số params khác TC-CLIP 124,3M) [Paper]; quy ước FLOPs không nêu; không có throughput. Train 3× RTX 4090, 4,35 GPU-ngày (Table 7d).
- Hạn chế: không so TC-CLIP; K600 thua Open-VCLIP; OpenReview AC buộc bổ sung so sánh FROSTER [Forum].
- Liên quan: baseline ZS mạnh không dùng LLM, rẻ (8f) → khi so hiệu quả phải chuẩn hoá frame/view [Diễn giải].

### T3-02 – STDD (AAAI 2025)
- Cơ chế: Space-time Cross Attention **không thêm tham số** trong mỗi block ViT: window-shift masking che 50% patch (cửa sổ 2×2 dịch theo frame) + multi-scale channel mixing với frame t±1, t±2, rồi MHSA, padding khôi phục số token; phía text: knowledge graph ngữ nghĩa hành động do GPT-3.5 sinh; distill từ CLIP đóng băng (theo FROSTER); trung bình trọng số qua epoch [Paper §3].
- Giao thức: train K400 8f; test 3 temporal × 1 spatial view; **chỉ ZS**.
- Số chính (Table 2, ViT-B/16): **UCF 85,2 ± 1,2 · HMDB 55,9 ± 0,2 · K600 75,1 ± 0,7** [Paper]. Bảng **không có TC-CLIP**, trong khi TC-CLIP (WE+LLM) 85,4 / 56,0 / 78,1 cao hơn cả 3 [Diễn giải]. OST trong bảng STDD = 77,9 / 54,9 khác số OST trong TC-CLIP Table 2 (79,7 / 55,9) [Paper; mâu thuẫn chéo].
- Chi phí: chỉ phân tích O(TN²) (bằng attention không gian), **không đo GFLOPs/TP** [Paper].
- Hạn chế (tác giả): ảo giác LLM; augmentation chỉ phía text.
- Liên quan: che 50% patch trong nhánh cross-attention là một dạng giảm token nhưng nhằm chi phí "zero-cost" của mixing, không giảm FLOPs backbone [Diễn giải].

### T3-03 – Open-MeDe (ICCV 2025, Highlight theo arXiv comment)
- Cơ chế: meta-optimization xuyên batch (support/query liên tiếp, xấp xỉ bậc 1), **không dùng regularizer CLIP**, + Gaussian weight average theo quỹ đạo (μ=15, σ²=10 cho cross-dataset); mô hình = VCLIP fine-tune toàn phần kiểu Open-VCLIP; 8f, 3×1 view [Paper §3, App.].
- Số chính: ZS **UCF 83,7 ± 1,3 · HMDB 54,6 ± 1,1 · K600 73,7 ± 0,9** (Table 2); B2N UCF 94,9 / 78,5 / HM 85,9 (Table 1); out-of-context UCF-SCUBA 33,5 vs FROSTER 25,2 (Table 3) [Paper]. Vanilla CLIP trong bảng này = 73,8 / 47,9 (khác 63,2 / 40,8 của TC-CLIP) → **ZS của CLIP gốc rất nhạy với template/tên lớp** [Diễn giải].
- Chi phí (Table 14, train K400, 4× RTX 4090, 8 video/GPU): 149,62M params, **152,11 GFLOPs**, 16,59 GB, 74,33 phút/epoch; tuyên bố "bộ nhớ thấp nhất" sai so với VCLIP 14,14 GB [Paper/Diễn giải]. Không có TP.
- Hạn chế: WE làm giảm out-of-context (33,5 → 29,9); không so TC-CLIP.

### T3-04 – BDC-CLIP (ICML 2025) — PDF PMLR
- Cơ chế: thay cosine giữa token toàn cục bằng **Brownian Distance Covariance** giữa *mọi* patch token (trọng số theo độ giống [CLS], giảm chiều d = 192) của mọi frame và mọi text token + temporal BDC attention; thêm joint space-time attention ở lớp 4/8/12 (theo ViCLIP); text tăng cường bằng GPT-4o [Paper §4, App. A.3].
- Giao thức: ZS/FS/B2N **32 frame, 1×1 view**; sup 16f 4×3; WSE tỉ lệ CLIP 0,3 (tức 0,7 fine-tuned, như TC-CLIP).
- Số chính (Table 1): không WSE **UCF 85,9 ± 0,9 · HMDB 59,4 ± 0,3**; có WSE **86,9 ± 0,9 · 60,7 ± 0,5** (K600 78,9); TC-CLIP† (tái lập, không WSE) 83,0 / 56,8 — cao hơn số trong paper TC-CLIP (80,4 / 53,7), có thể do tên lớp LLM [chưa xác minh]. B2N UCF HM 92,5 vs TC-CLIP 90,5 (Table 3); FS UCF K=16 98,5 (Table 2) [Paper].
- Chi phí (Table 5, **1× RTX 4090**, per view, theo TC-CLIP): ViFi-CLIP 124,3M/285/46 · TC-CLIP 127,5M/304/33 · **BDC-CLIP 126,9M/316/37**; quy ước FLOPs/batch/precision/số frame không nêu [Paper]. Limitations (App. C): GFLOPs cao hơn, TP thấp hơn SOTA "ở mức vừa phải".
- Phát hiện phụ hữu ích: Table 7 – dùng **1/4 visual token** để tính BDC: K600 ZS 73,6 vs 73,8 (4/4) → đầu căn chỉnh chịu được giảm token mạnh (nhưng không giảm FLOPs backbone) [Paper/Diễn giải].
- Liên quan: SOTA uy tín mới nhất cho ZS ViT-B/16 mà vẫn so trực tiếp với TC-CLIP và báo cáo chi phí theo quy trình TC-CLIP.

### T3-05 – TP-CLIP (CVPR 2025 Workshops)
- Cơ chế: CLIP **đóng băng**; temporal encoder (1D conv → FC → ReLU) sinh context vector nối vào embedding từng frame, + adapter + text prompt; 8f, 1 view; 4,4M tham số học [Paper §3].
- Số chính: ZS UCF 81,1 ± 1,2 · HMDB 54,1 ± 1,2 (Table 1); K600 71,1 (Table 2); B2N SSv2 53,9 / 20,5 (Table 4) [Paper].
- Chi phí (Table 7, "TP per view on a single A100"): **TP-CLIP 94 GFLOPs, TP 337,1**; EZ-CLIP 102 / 322,4; ViFi-CLIP 281 / 71,1 (chép từ ViFi-CLIP, 16f) [Paper]. ⚠️ So sánh không cùng frame (8f vs 16f); văn bản nói ViT-B/16 nhưng §4.11.1 nói dùng ViT-H/14 cho "mọi thí nghiệm khác" và Table 9 dòng ViT-H/14 trùng số Table 1 → backbone mơ hồ [Diễn giải]. Không so TC-CLIP. SSv2 B2N ~54% base cùng cỡ với số EZ-CLIP mà reviewer ICLR'24 nghi dùng full train set [Forum].
- Liên quan: ví dụ điển hình "hiệu quả" = ít tham số + ít frame, không phải giảm token → tham chiếu khi viết related work về hiệu quả, nhưng không phải đe doạ G1/G2 [Diễn giải].

### T3-06 – Effectiveness of Max-Pooling for Fine-Tuning CLIP on Videos (CVPR 2025 Workshops, eLVM) — PDF CVF
- Cơ chế: trong **s lớp cuối**, sau self-attention, max-pool N token theo thời gian thành 1 "frame" N token và **nối thêm** vào chuỗi (đầu ra T+s frame) + max-pool đặc trưng video; biến thể của ViFi-CLIP [Paper §3, Fig. 1].
- Số chính: B2N K400 (B/16, s=1) 77,6 / 58,1 / HM 66,5 vs TC-CLIP 78,9 / 63,6 / 70,4; SSv2 HM 15,4 vs TC-CLIP 15,2 (Table 1); FS UCF K=16 93,1 vs TC-CLIP 94,6 (Table 2); sup K400 83,9 (Table 3) [Paper]. Không ZS; **không báo chi phí** (cơ chế làm tăng số token).
- Phát hiện cho G3: pooling xuyên frame hiệu quả nhất khi đặt ở **lớp muộn** (Table 6–7); với mean-pool đặc trưng thì cần đặt ở mọi lớp (Table 5) [Paper]. Kết quả âm tính: novel K400 giảm (61,1 → 58,1) [Paper].

### T3-07 – SimVA (arXiv 2605.23288, v2 03/11/2026, preprint)
- Cơ chế: volume tương đồng 4D patch–text dày + lấy mẫu lớp + tổng hợp không gian + điều biến chuyển động + tổng hợp thời gian bằng Mamba; CLIP ViT-B/16 fine-tune; LLM prompt; 16f, 1×1 view [Paper].
- Số chính (bảng ZS): không WSE **UCF 86,5 ± 0,5 · HMDB 62,2 ± 0,2**; WSE 86,2 / 62,1; dòng TC-CLIP không WSE = 83,0 / 56,8 (giống số tái lập của BDC-CLIP), TC-CLIP WSE = 85,4 / 56,0; BDC-CLIP† (chạy lại 16f) 85,0 / 58,4 và 85,9 / 59,7 [Paper]. B2N UCF HM 88,2 vs TC-CLIP 88,0 [Paper].
- Chi phí: **315 GFLOPs, TP 29** vs TC-CLIP 304 / 27 ("per view", **A6000 Ada**); không nêu batch/độ phân giải [Paper]. Chưa có venue.

### T3-08 – ResidualViT (arXiv 2509.13255, 2025, preprint) — đe doạ gần nhất cho G1
- Cơ chế: CLIP ViT **đóng băng**; cứ mỗi N+1 frame, frame khoá (I-feature) chạy đủ; N frame sau chỉ giữ (1−p) patch có chuyển động lớn nhất (motion vector của luồng nén, p tới 85%) + **1 residual token** học từ I-feature trước; residual tokenizer (1 lớp linear) distill trên WebVid-2.5M; N = 2 [Paper §3]. Thử cả token merging → kém hơn dropping [Paper].
- Số chính: chi phí/feature trên Charades-STA: B/16 16,9 → 7,5 GFLOPs (−56%), L/14 233,4 → 102,6 [Paper]. **ZS K400 (App., ViT-B/32, N=2, p=85%)**: Acc@1 CLIP vs ResidualViT 43,9 / 43,1 (3f; 13,2 vs 8,4 GFLOPs), 48,1 / 44,8 (4f), 47,6 / 44,4 (7f) → mất 0,8–3,3 điểm [Paper].
- Throughput: 1× V100, ViT-L/14, trung bình 100 lượt: ~2,5× nhanh hơn ở batch lớn, **nhưng batch ≤ 8 thì ViT thường kinh tế hơn** (FLOPs giảm ≠ latency giảm) [Paper — kết quả âm tính quan trọng].
- Hạn chế (tác giả): tối ưu cho tác vụ dày đặc, **"kém phù hợp cho sampling thưa như action recognition"**; drop theo chuyển động có thể bỏ sót chuyển động nhỏ [Paper].

---

## 3. Hệ quả tính mới cho G1/G2/G3 (và 3 câu hỏi then chốt)

### 3.1. Câu hỏi 1 – SOTA ZS K400 → UCF101/HMDB51 với CLIP ViT-B/16

| Phương pháp (venue) | Frame × view | WE | Text LLM | UCF101 | HMDB51 | GFLOPs/view (điều kiện) | Nguồn |
|---|---|---|---|---|---|---|---|
| CLIP gốc | – | – | – | 63,2 | 40,8 | – | TC-CLIP Table 2 (Open-MeDe Table 2: 73,8 / 47,9 — template khác) |
| ViFi-CLIP (CVPR'23) | 32×1 | – | – | 76,8 | 51,3 | 281 (A100, TP 71,1) | ViFi-CLIP Table 1, 6 |
| ViFi-CLIP† (repro TC-CLIP) | 16×2 | – / ✓ | – | 78,9 / 81,0 | 52,3 / 52,2 | 285 (A6000, TP 38) | TC-CLIP Table 2, 6 |
| Open-VCLIP (ICML'23) | 8×3 | ✓ | – | 83,4 | 53,9 | 308 (A6000, TP 29) | TC-CLIP Table 2, 6 |
| VicTR (CVPR'24) | ? | – | aux text | 72,4 | 51,0 | – | Open-MeDe/STDD Table 2 (thứ cấp) |
| ALT-B/16 (CVPR'24) | ?×1 | – | corpus LLM | 79,4 | 52,9 | (tổng nhiều view) | ALT Table 3 |
| OST (CVPR'24) | 8/32 | ✓ | ✓ | 79,7 | 55,9 | 287 (RTX 4090, TP 42) | TC-CLIP Table 2; BDC Table 5 |
| FROSTER (ICLR'24) | 8×3 | ✓ | ✓ | 84,8 | 54,8 | – | TC-CLIP Table 2 |
| AP-CLIP (MM'24) | ? | ? | ✓ | 82,4 | 55,4 | – | STDD Table 2 (thứ cấp) |
| **TC-CLIP (ECCV'24)** | 16×2 | – | – | 80,4 | 53,7 | **304 (A6000, TP 24)** | Table 2, 6 |
| TC-CLIP | 16×2 | ✓ | – | 82,9 | 54,2 | 304 | Table 2 |
| TC-CLIP | 16×2 | ✓ | ✓ | 85,4 | 56,0 | 304 (RTX 4090 TP 33) | Table 2; BDC Table 5 |
| MoTE (NeurIPS'24) | 8×3 | (gộp expert) | – | 83,4 | 55,8 | 141 | MoTE Table 3, 4 |
| STDD (AAAI'25) | 8 / 3×1 | TB epoch | GPT-3.5 | 85,2 | 55,9 | không đo | STDD Table 2 |
| Open-MeDe (ICCV'25) | 8×3 | GWA | – | 83,7 | 54,6 | 152,11 (bảng chi phí train) | Table 2, 14 |
| **BDC-CLIP (ICML'25)** | 32×1 | – | GPT-4o | 85,9 | 59,4 | 316 (RTX 4090, TP 37) | Table 1, 5 |
| **BDC-CLIP (ICML'25)** | 32×1 | ✓ | GPT-4o | **86,9** | **60,7** | 316 | Table 1 |
| TP-CLIP (CVPRW'25) | 8×1 | – | ? | 81,1 | 54,1 | 94 (A100, TP 337,1; backbone mơ hồ) | Table 1, 7 |
| T2L/EZ-CLIP (TMLR'25) | 8×1 | – | ✓ | 79,1 | 52,9 | 102 (TP 322,4 theo TP-CLIP Table 7) | rebuttal ICLR'24 / README |
| TC-CLIP + video sinh (IJCAI'25) | 16×2 | ✓ | ✓ + dữ liệu tổng hợp | 86,5 | 61,0 | = TC-CLIP | IJCAI Table 1 |
| SimVA (arXiv'26, preprint) | 16×1 | – / ✓ | ✓ | 86,5 / 86,2 | 62,2 / 62,1 | 315 (A6000 Ada, TP 29) | SimVA bảng ZS |

**Kết luận Q1** [Diễn giải từ số Paper]:
- SOTA bình duyệt (ViT-B/16): **BDC-CLIP 86,9 / 60,7** (WSE + GPT-4o, 32f×1); không LLM: Open-MeDe 83,7 / 54,6, MoTE 83,4 / 55,8 (8f), TC-CLIP-WE 82,9 / 54,2 (16f×2). Preprint 2026 SimVA 86,5 / 62,2. Khoảng cách TC-CLIP(WE+LLM) → SOTA: ~1,5 điểm UCF, ~4,7 điểm HMDB.
- So sánh chéo **không sạch**: frame 8/16/32, view 1×1/2×1/3×1, LLM/WE khác nhau, số tái lập TC-CLIP lệch +2,6/+3,1 điểm so với paper gốc (BDC/SimVA). Bảng của nhóm phải ghi đủ 4 cột frame×view / WE / LLM / backbone.
- **TC-CLIP vẫn là baseline hợp lý** cho đề tài hiệu quả: (i) IJCAI'25 dùng TC-CLIP làm mô hình nền; BDC-CLIP (ICML'25), SimVA, Max-Pooling so trực tiếp và đo lại chi phí của nó; (ii) code + checkpoint mọi giao thức; (iii) context token là chất nền cho G1. Nhưng reviewer sẽ đòi **trích dẫn/thảo luận BDC-CLIP** (code công khai) và ít nhất một mô hình nền thứ hai (ViFi-CLIP) [Diễn giải].

### 3.2. Câu hỏi 2 – Đã có ai giảm chi phí TC-CLIP / giảm token trong CLIP-AR dưới ZS/FS/B2N?

| Công trình | Giống G1/G2 ở đâu | Khác ở đâu | Mức đe doạ |
|---|---|---|---|
| TC-CLIP § (ECCV'24, Table 6) | giảm overhead TC (3 lớp) | không giảm token; 291 GFLOPs/TP 34 | Alt-2 đã bị làm một phần |
| **ResidualViT** (arXiv 2025) | CLIP đóng băng; frame không phải khoá bị drop tới 85% token, **thông tin bù bằng residual token từ frame khoá**; có ZS K400 | cần distill tokenizer (WebVid); chỉ ở input, không tiến trình theo lớp; ViT-B/32, 3–7 frame; tác vụ dày đặc; tác giả nói kém hợp AR sampling thưa; không TC-CLIP/UCF/HMDB/B2N | **Cao cho G1** (nguyên lý "giữ ngữ cảnh khi bỏ token" đã có) |
| TCA (ICCV'25) | training-free, giảm token (prune+merge) cho CLIP ZS, **anchor token** giữ thông tin miền | ảnh đơn (UCF101 ở đây là bộ ảnh), không thời gian | Trung bình cho G2 (ý tưởng) |
| InTI (arXiv 2024) | gộp token frame lân cận **tiến trình** (mỗi lần giảm ½ frame) trong ViT ảnh–văn bản cho AR, −37,5% GFLOPs, K400 87,1% | có huấn luyện, supervised, không ZS | Trung bình (đe doạ "progressive temporal merging" nói chung) |
| vid-TLDR (CVPR'24, L03 – từ matrix) | training-free merging, có 1 thí nghiệm ViFi-CLIP B2N UCF101 | 4 block đầu, không tường minh thời gian | Trung bình cho G2 |
| DyTo (ICCV'25) | training-free chọn frame + bipartite merging, zero-shot | MLLM/QA, không CLIP-AR | Thấp–TB |
| Max-Pooling (CVPRW'25) | token gộp xuyên frame ở lớp muộn | **thêm** token, không giảm | Thấp (hỗ trợ G3) |
| STDD (AAAI'25) | che 50% patch trong nhánh cross-attention | không giảm FLOPs backbone, không đo | Thấp |
| BDC-CLIP (ICML'25) Table 7 | 1/4 token ở đầu căn chỉnh gần không mất ZS | chỉ ở head, không backbone | Thấp (bằng chứng phụ) |

**Kết luận Q2:** chưa tìm thấy công trình bình duyệt nào giảm token/temporal token **bên trong TC-CLIP** hoặc giảm token training-free cho CLIP-AR được đánh giá trên ZS/FS/B2N (UCF101/HMDB51). Nhưng nguyên lý gần nhất đã xuất hiện (ResidualViT 2025; TCA ICCV'25) và độ phủ citation arXiv bị giới hạn (Semantic Scholar 429) [Diễn giải].

### 3.3. Câu hỏi 3 – wise_ft khi eval ZS và môi trường thực tế
- **Code** [Forum: repo naver-ai/tc-clip, đọc 04/11/2026]: `configs/zero_shot.yaml` → `wise_ft: 0.0`; `main.py` sau khi train gọi `main_testing` 2 lần, lần 2 **gán cứng** `config.wise_ft = 0.7` (prefix `test_w0.7`); `utils/tools.py::load_checkpoint` chỉ trộn khi `wise_ft != 0`: `(1−w)·θ_CLIP + w·θ_finetuned`, trừ khoá `local_global_bias`, `prompt_learner`, `prompt_generation` (giữ bản fine-tune). `docs/TRAIN_EVAL.md`: "wise_ft … 0.7 by default" (ngữ cảnh lần gọi thứ 2 sau train) và ví dụ eval truyền `wise_ft=0.7` tường minh.
- **Kết luận** [Diễn giải]: chạy eval-only (`eval=test resume=…`) với config mặc định **không** bật WE ⇒ kỳ vọng dòng không-WE của Table 2 (53,7 / 80,4 / 72,7); muốn khớp README (54,2 / 82,9 / 75,8 = dòng WE) phải thêm `wise_ft=0.7`. Điều này đúng nếu checkpoint phát hành là trọng số fine-tune thô (trộn xảy ra lúc load) — suy từ code, **chưa xác minh** bằng tải checkpoint. Paper App. E (Fig. 8) chọn w = 0,7 [Paper]. Maintainer gợi ý chỉnh `wise_ft` như một núm tổng quát hoá (issue #7, 09/12/2024) [Forum] ⇒ phải cố định và báo cáo w trong mọi bảng.
- **Môi trường** [Forum: INSTALL.md/requirements.txt/main.py]: Python 3.8.13, PyTorch 1.13.0 (torchvision 0.14.0, Docker `nvcr.io/nvidia/pytorch:22.07-py3`), mmcv-full 1.7.0, decord 0.6.0, timm 0.4.12, hydra-core 1.3.2, wandb 0.16.2; **Apex build từ source** + vá `cached_cast`; `from apex import amp` import vô điều kiện (amp chỉ dùng khi `opt_level != O0`). Tác giả dùng 4× V100 (issue #3, 12/09/2024); 1 GPU: `accumulation_steps=64` (chưa ai kiểm, issue #12); tái lập K400 trên 2× RTX 4090 bị treo (issue #8, chưa giải quyết). ViFi-CLIP: "pid killed" khi load video → `num_workers=0, pin_memory=False` (issue #10) [Forum].
- **Checkpoint ViFi-CLIP ZS K400**: link 404 (issue #26, 20/11/2025); chủ repo đưa link SharePoint mới 21/05/2026 — **chưa kiểm thử** (không đăng nhập/tải theo quy tắc) [Forum].

### 3.4. Kết luận sơ bộ G1/G2/G3

| Khoảng trống | Công trình gần nhất | Giống | Khác | Kết luận |
|---|---|---|---|---|
| **G1** – giảm temporal token có giữ ngữ cảnh qua context token TC-CLIP | ResidualViT (arXiv'25, https://arxiv.org/abs/2509.13255); TCA (ICCV'25, https://arxiv.org/abs/2410.14729); TC-CLIP Table 1/8 | bỏ token của frame/patch dư, bù thông tin bằng token ngữ cảnh/anchor | G1 dùng **context token sẵn có** (không module học thêm), áp **tiến trình theo lớp** thay vì chỉ input, video-level context dùng chung, đánh giá ZS/FS/B2N 16f | **Mới một phần** – phải định vị so với ResidualViT/TCA ngay từ abstract |
| **G2** – giảm temporal token training-free cho CLIP-AR dưới ZS/FS/B2N | vid-TLDR (L03); TCA; DyTo | training-free, zero-shot | chưa ai đo trên CLIP-AR video với base/novel | **Còn mới (hẹp)**, rào cản tính mới thấp → cần phần phân tích (novel có bị hại nhiều hơn base không) |
| **G3** – dư thừa giữa frame theo độ sâu lớp | Max-Pooling (CVPRW'25); TC-CLIP §; BDC-CLIP lớp 4/8/12 | chọn lớp muộn cho tương tác thời gian | chưa ai đo dư thừa (similarity/attention) theo lớp gắn với độ rơi ZS khi giảm token | **Còn mới (phân tích)** |

---

## 4. Hướng khả thi phát hiện

Ước lượng giờ GPU [Giả thuyết]: TC-CLIP đạt TP 24 view/s trên A6000 (Table 6); giả định T4 FP32 chậm ~4–5× (theo tỉ lệ TFLOPS spec, chưa đo) → ~5 view/s; 1 cấu hình ZS = UCF101 3 split (~3,8k video × 2 view/split) + HMDB51 3 split (~1,5k × 2/split) ≈ 1,5–2 giờ T4 chưa tính giải mã video (CPU Kaggle có thể là nút cổ chai). Cần đo thật ở E00x.

| # | Hướng | Công trình gần nhất | Tính mới (1–5) | Khả thi T4 (1–5) + giờ GPU | Rủi ro chính |
|---|---|---|---|---|---|
| H1 | **CP-TTR cho TC-CLIP, training-free**: từ lớp l₀, frame không phải "khoá" chỉ giữ seed token top-α (đã có sẵn từ TC) hoặc bị gộp hẳn; thông tin bị bỏ vẫn vào context token (đã tính từ seed mọi frame) → mọi frame còn lại vẫn "thấy" toàn video | ResidualViT, TC-CLIP, TCA | 3 | 4 · ~15–20 h (8–10 cấu hình × ZS 2 dataset) + ~3 h đo latency | ResidualViT bị coi là "đã làm"; độ chính xác ZS rơi > 1 điểm; FLOPs giảm nhưng TP không tăng ở batch nhỏ |
| H2 | **Benchmark có kiểm soát (Alt-1)**: ToMe, vid-TLDR, STA-score, random drop, uniform-frame, ResidualViT-style motion drop (không residual) trên ViFi-CLIP & TC-CLIP (± BDC-CLIP) dưới ZS + B2N; báo GFLOPs (fvcore) **và** latency batch 1/8/32 trên T4 | vid-TLDR, Pollard & Wray (L06), LITE (L09) | 2–3 | 5 · ~20–30 h | bị xem là "chỉ benchmark"; cần thông điệp rõ (vd. "novel classes chịu thiệt nhiều hơn") |
| H3 | **Probe dư thừa theo lớp (G3) + điểm rẻ từ motion vector codec**: đo cosine token giữa frame theo lớp ở ViFi-CLIP vs TC-CLIP, tương quan với độ rơi ZS khi gộp ở lớp đó; thử motion vector (như ResidualViT/MoCLIP-Lite) làm điểm chọn token/frame training-free | Max-Pooling CVPRW'25, ResidualViT, MoCLIP-Lite | 3 | 5 · ~5–8 h (forward trên tập con) | kết quả có thể "hiển nhiên"; motion vector cần giải mã luồng nén (thư viện phụ) |

---

## 5. Điểm reviewer/giám khảo hay tấn công + thí nghiệm phòng thủ

| Điểm tấn công (nguồn) | Thí nghiệm / cách phòng thủ |
|---|---|
| Thiếu so sánh SOTA gần nhất – AC NeurIPS'24 ép MoTE so FROSTER "will influence the final decision" [Forum, 10/08/2024]; reviewer FROSTER đòi Open-VCLIP [Forum, 31/10/2023] | Bảng ZS có BDC-CLIP, MoTE, Open-MeDe, STDD, FROSTER, OST; thảo luận ResidualViT, TCA, InTI, vid-TLDR trong related work |
| Lợi ích đến từ LLM/WE chứ không từ phương pháp – EZ-CLIP (ICLR'24) [Forum, 30/10/2023]; FROSTER thiếu ablation text rephrasing [Forum]; MoTE: K600 của FROSTER nhờ fine-tune text + GPT [Forum] | Báo cáo tách 4 chế độ: không WE/LLM, WE, LLM, WE+LLM; cố định w = 0,7 |
| Giao thức không khớp (frame/view/backbone); nghi dùng sai split B2N SSv2 (EZ-CLIP) [Forum]; backbone mơ hồ (TP-CLIP) [Diễn giải] | Ghi rõ frame × view × backbone × split; chạy cả 16f×2 (giao thức TC-CLIP) và 8f×1 (để so MoTE/Open-MeDe/TP-CLIP); 3 split mean ± std |
| Tuyên bố hiệu quả không có wall-clock – Video-STAR ICLR'26: "computational overhead … not reported" [Forum, 29/10/2025]; ResidualViT: batch ≤ 8 không nhanh hơn [Paper] | Đo TP & latency: GPU, batch 1/8/32, 224², số frame, FP32/FP16, warm-up 50 + đo 30 (quy trình ViFi-CLIP #18), có/không giải mã video; FLOPs bằng fvcore (1 MAC = 1 FLOP) |
| Tính mới chỉ là "ghép thành phần đã biết" – Video-STAR, FROSTER, EZ-CLIP [Forum] | Thí nghiệm chứng minh vai trò context token: (a) cùng mức giảm token trên ViFi-CLIP (không context) vs TC-CLIP; (b) TC-CLIP với context token tính *trước* vs *sau* khi bỏ token; (c) random-drop cùng FLOPs |
| "Open-vocabulary" thật sự? (Video-STAR) / tổng quát hoá miền (XOV-Action) | Báo B2N (base vs novel) và HMDB51 như tổng quát hoá; tuỳ chọn thêm tập out-of-context (UCF-SCUBA, theo Open-MeDe) nếu còn thời gian |

---

## 6. Danh sách [chưa xác minh]
1. Seeing Through Fog: Towards Fog-Invariant Action Recognition (CVPR 2026 Findings track, DOI 10.1109/CVPRF71909.2026.00669) – trích dẫn TC-CLIP theo OpenAlex; **chưa mở trang** → không đưa vào CSV.
2. Enhancing VLMs for Zero-Shot Video Action Recognition via Visual-Textual Refinement… (ICCV 2025 Workshops, Yousaf & Shah) – chỉ có Crossref; chưa mở.
3. M2-CLIP (AAAI 2024) – venue chỉ từ arXiv journal-ref; Crossref bị 429. Open-VCLIP++ – STDD ghi "TPAMI'24" nhưng arXiv không có venue; chưa xác minh.
4. Vision-Semantics-Label (TCSVT, 2026) và Prompt Ensemble Self-Distillation (TCSVT, 2026) – chỉ metadata Crossref.
5. "MoTED (Zhang et al.)" xuất hiện trong bảng BDC-CLIP/SimVA/Max-Pooling (ZS 78,3 / 58,2, frozen) – chưa xác định paper gốc.
6. Checkpoint ZS của TC-CLIP là trọng số fine-tune thô (suy từ code); link SharePoint mới của ViFi-CLIP còn hiệu lực không.
7. TC-CLIP Table 6 đo bằng fvcore/FP32/batch 1 (suy từ ViFi-CLIP issue #18); số frame/view cho GFLOPs của BDC-CLIP Table 5 và SimVA.
8. Lý do TC-CLIP tái lập (BDC-CLIP, SimVA) cao hơn paper gốc 2,6–3,1 điểm (nghi dùng tên lớp LLM).
9. "UCF101" trong TCA là phiên bản ảnh (frame giữa) của benchmark CLIP – chưa kiểm trong supplementary.
10. InTI: vị trí lớp gộp, chi tiết huấn luyện, venue (chỉ đọc abstract).
11. Số liệu thứ cấp: VicTR, AP-CLIP lấy từ bảng của Open-MeDe/STDD; EZ-CLIP GFLOPs/TP lấy từ TP-CLIP Table 7; số liệu vid-TLDR lấy từ matrix (T3 không đọc lại).
12. Ước lượng giờ GPU trên T4 (mục 4) – chưa đo.

---

## 7. Trạng thái
- **Paper mới: 20** (`T3-01`…`T3-20`): 14 bình duyệt thuộc danh sách uy tín (NeurIPS'24, AAAI'25, ICCV'25 ×3, ICML'25, CVPRW'25 ×2, TPAMI'26, CVPR'24 ×2, ACM MM'24, ICLR'26, IJCAI'25) + 4 preprint 2025–2026 liên quan trực tiếp (SimVA, ResidualViT, EV-CLIP, MoCLIP-Lite) + 2 ngoài tiêu chí, giữ để phân tích (T2L – TMLR'25; InTI – arXiv 2024). ✅ (≥10)
- **Paper cũ xác minh lại: 14** (L01, L47–L59); đã chốt venue các dòng "partial": L47 → TNNLS 2025, L51 → NeurIPS 2022, L52 → ICLR 2023, L54 → ICML 2023, L56 → ICLR 2024, L58 → AAAI 2023 (+ bản IJCV).
- **Full text: 10** – TC-CLIP, ViFi-CLIP + 8 mới (MoTE, STDD, Open-MeDe, BDC-CLIP, TP-CLIP, Max-Pooling, SimVA, ResidualViT). ✅ (≥4)
- **Forum: 15** – 7 GitHub/repo TC-CLIP, 4 GitHub ViFi-CLIP, 4 OpenReview (MoTE, FROSTER, EZ-CLIP/T2L, Video-STAR). ✅ (≥3)
- **Chưa làm được:** quét "cited by" đầy đủ (Semantic Scholar 429, Google Scholar không truy cập) → có thể sót preprint 2025–2026 trích dẫn TC-CLIP; không đọc reviews AIM; các mục ở §6.
