# Track T2 — Giảm temporal token trong mô hình CLIP-video và video-text (AR + retrieval)

> Người làm: subagent T2 · Ngày: 04/11/2026 · Phạm vi: giảm/gộp/chọn token hoặc frame bên trong mô hình CLIP cho video (CLIP4Clip và hậu duệ, text-video retrieval hiệu quả, video-text pretraining hiệu quả, CLIP-AR có giảm token).
> File đi kèm: `t2_papers.csv` (23 dòng: 2 cũ L02, L11 + 21 mới), `t2_forum.csv` (6 dòng).
> Quy ước nhãn: **[Paper]** paper báo cáo (kèm Table/Figure) · **[Code]** đọc trực tiếp từ repo chính thức · **[Forum]** thảo luận (link + ngày) · **[Diễn giải]** nhận xét của T2 · **[Giả thuyết]** chưa kiểm chứng.

---

## 1. Nhật ký tìm kiếm

| truy vấn | nguồn | ngày | số kết quả đã xem | số qua sàng lọc | số đưa vào |
|---|---|---|---|---|---|
| Full text TempMe (2409.01156) + mã nguồn `LunarShen/TempMe` (modeling.py, main.py, module_tome_patch.py) | arXiv HTML, GitHub raw | 04/11/2026 | 1 paper + 4 file code | 1 | 1 (L02) |
| "TempMe ... openreview ICLR 2025" → tìm forum id | WebSearch, iclr.cc/virtual/2025/poster/28516 | 04/11/2026 | 10 | 2 | 0 (lấy được id `lVp97zZ5i8`) |
| openreview.net/forum, api2.openreview.net/notes?forum=, api.openreview.net (v1), r.jina.ai, Wayback CDX | OpenReview + mirror | 04/11/2026 (thử lại 16:14 UTC) | 6 lần thử | 0 | 0 — **bị chặn** (ChallengeRequiredError 403; Wayback chỉ có khung client-render) |
| HF Hub `search=iclr2025 / openreview / iclr reviews` → bản sao review ICLR 2025 | HF Hub API + datasets | 04/11/2026 | ~60 dataset | 4 | 3 (smallari/…-RAW, babytreecc/ICLR2025review, QAQqaq/ICLR2025Openreview crawl 20241208) → forum 1–4 |
| GitHub issues `LunarShen/TempMe` (+ thử `casys-kaist/DejaVu`, `RenShuhuai-Andy/TESTA`) | GitHub API | 04/11/2026 | 4 issue TempMe; DejaVu chỉ có PR bot; TESTA 0 | 4 | forum 5–6 |
| Xác minh TESTA | ACL Anthology + arXiv | 04/11/2026 | 2 | 1 | 1 (L11) |
| Cited-by TempMe | Semantic Scholar API (curl + WebFetch) | 04/11/2026 | 0 (HTTP 429 ×4) | 0 | 0 |
| Cited-by TESTA (20), TC-CLIP (13), vid-TLDR (33); OpenAlex fulltext "temporal token merging" (83, xem 50) | OpenAlex API | 04/11/2026 | ~116 | ~8 | dẫn tới TrajViT, FluxViT, Déjà Vu, AllocEmbed (sau đó OpenAlex hết quota 429) |
| WebSearch (7 truy vấn): "efficient text-video retrieval temporal token merging CLIP 2025"; "token pruning text-video retrieval CLIP frame tokens 2025"; "training-free token merging CLIP video AR zero-shot"; "token merging/pruning CLIP-based AR ViFi-CLIP X-CLIP 2025 2026" (extended); "TempMe ... compared 2025" (extended); "MSRVTT GFLOPs token reduction ... 2026 TempMe" (extended); "training-free temporal token merging frozen CLIP ZS UCF101 HMDB51" (extended) | WebSearch | 04/11/2026 | ~67 | ~6 | TP-CLIP (CenterCLIP SIGIR'22 bị loại vì venue ngoài danh sách) |
| arXiv API (7 truy vấn abs: "text-video retrieval"+token/efficient; "video-text retrieval" efficient token; CLIP video "token merging"; "action recognition" CLIP token; "temporal redundancy" CLIP video; "video-language" token merging efficient) | export.arxiv.org | 04/11/2026 | ~72 | ~6 | ProCLIP, ClusterSTM (+ metadata 20 id ứng viên) |
| Grep tiêu đề toàn bộ CVF Open Access: CVPR 2023/2024/2025/2026, ICCV 2023/2025, WACV 2024/2025/2026 | openaccess.thecvf.com `?day=all` | 04/11/2026 | ~31k tiêu đề → ~95 sau lọc từ khoá | ~22 | DyTo, EarlyTom, Patch Ranking, TrajViT, FluxViT, ClusterSTM, SViTT, SMAUG, UMT, DualPath |
| Grep workshop CVF: CVPR 2025 (56 workshop), CVPR 2026 (ECV, MULA, MMFM5, CV4Smalls), ICCV 2025 (ECLR, MMFM, CLVL, SVU, Findings, LongVid, CDEL) | CVF | 04/11/2026 | ~30 tiêu đề liên quan | 2 | TP-CLIP (TCV) |
| Grep ECCV 2022/2024 | ecva.net/papers.php (6166 mục) | 04/11/2026 | ~20 | 4 | TS2-Net, Turbo, ViLA (ZeroI2V loại: không giảm token) |
| Grep NeurIPS 2024 / ICLR 2025 / ICLR 2026 proceedings | papers.nips.cc, proceedings.iclr.cc | 04/11/2026 | 19 + ~33 + ~45 | 5 | 0 mới cho T2 (VTM, VideoLLM-MoD, SURGE, FlashVID… thuộc T1/T5) |
| DBLP search API | dblp.org | 04/11/2026 | 0 (HTTP 429) | 0 | 0 |
| Tham chiếu chéo T1/T4: InTI (2408.06840), ResidualViT (2509.13255), EarlyTom | arXiv API + arXiv HTML full text + CVF | 04/11/2026 | 3 | 3 | 3 (tự xác minh) |

Ghi chú: Semantic Scholar, OpenAlex, DBLP đều bị giới hạn tốc độ do dùng chung IP với các track khác → "Cited by" của TempMe **chưa quét được đầy đủ**; bù bằng quét tiêu đề toàn bộ proceedings CVF/ECVA/NeurIPS/ICLR 2023–2026.

---

## 2. Ghi chú full text (access_level = full)

### 2.1 L02 — TempMe (ICLR 2025) — đọc full text + mã nguồn
- **Bài toán [Paper]:** CLIP cho text-video retrieval mã hoá từng frame độc lập → chi phí cao; các phương pháp nén token kiểu ToMe chỉ khai thác dư thừa *không gian*.
- **Cơ chế [Paper]:** merge · không gian + thời gian · tiến trình. *ImgMe* = ToMe bipartite soft matching trong từng frame (r = 2 cho B/32, r = 10 cho B/16). *ClipMe* = (i) cross-clip merging: gộp token của các frame/clip kề nhau, thêm clip positional embedding trước khi gộp, giữ R_C token (70% B/32, 60% B/16); (ii) intra-clip merging giữ R_I (90% / 80%). Lịch: 12 frame → 6 clip (lớp 9) → 3 (lớp 10) → 1 (lớp 11); video dài 64 → 16 → 4 → 1; lớp cuối bỏ cross-clip.
- **Chi tiết từ code [Code]:** `--merge_layer 8-9-10` ("start from 0") → đúng lớp 9/10/11 theo đánh số 1; `--merge_frame_num 2-2-3`; `--merge_token_proportion 30-10`; `--tome_r 2` ở lớp 0–7. **Token [CLS] của từng frame không bị gộp** (cls_num nhân lên khi gộp frame) và đặc trưng video cuối = **trung bình 12 [CLS] theo frame** sau `ln_post`/`proj` (`modeling.py:get_video_feat`). → [Diễn giải] TempMe vẫn giữ "tóm tắt theo frame" cho mọi frame dù patch token đã gộp thành 1 clip — đây là cơ chế bảo toàn thông tin ngầm mà G1 phải so sánh trực tiếp.
- **Huấn luyện [Paper]:** *không* training-free: CLIP đóng băng + LoRA r = 8 trên QKV ở cả image và text encoder, 0,50M tham số (B/32, gồm clip pos-emb ≈ 0,01M); AdamW lr 6e-4, batch 128, 5 epoch; README: 4× A100-40G, PyTorch 2.2.0. Không có kết quả zero-shot/training-free của TempMe (chỉ CLIP-Straight zero-shot R@1 30,8, Table 8).
- **Dataset/giao thức [Paper]:** MSRVTT, LSMDC (12f), ActivityNet, DiDeMo (64f); MSRVTT-QA với UMT. **Không có action recognition, không UCF101/HMDB51.**
- **Con số chính [Paper]:** Table 1: B/32-12f LoRA 53,0 → TempMe 34,8 GFLOPs (ToMe 40,2; DiffRate 36,8); B/16-12f 211,3 → 121,4 (ToMe 144,4). Table 2 MSRVTT t2v R@1: B/32 46,1 (LoRA 43,7; ToMe 42,9; VoP 44,6; DGL-L 45,8); B/16 49,0. Table 4 (B/16, MSRVTT) throughput videos/s: TempMe 45,1 · LoRA 30,6 · ToMe 40,8 · DiffRate 40,6 · VoP 25,0 · DGL 3,3. Table 5 (full fine-tune B/16): CLIP4Clip 211,3 GFLOPs/R@1 47,3/train mem 70,1 GB → +ToMe 144,4/47,2/61,6 GB → +TempMe 121,4/50,9/52,7 GB.
- **Ablation quan trọng [Paper]:** Table 9: chỉ "Token Reduction" R-Sum 188,8 @34,7 GFLOPs, chỉ "Temporal Modeling" 199,7 @54,3 → **lợi ích accuracy đến từ attention trên clip gộp nhiều frame, không phải từ việc giảm token**. Table 10: tiến trình 12→6→3→1 (A0) R@1 46,1 @34,8 GFLOPs > gộp một lần 12→1 ở lớp 9 (A1) 44,7 @37,0 > biến thể sớm/khoảng cách rộng (A3) 40,8 @18,1. Fig. 5a: bắt đầu gộp sớm hơn lớp 9 làm giảm accuracy (chỉ có trên hình).
- **Quy ước FLOPs/throughput [Paper]:** công cụ đếm FLOPs **không nêu** (paper còn định nghĩa sai GFLOPs là "per second"); GFLOPs chỉ tính video backbone khi suy luận. Throughput "measured on a A100" — **không nêu** batch, precision, warm-up, có tính giải mã video hay không.
- **Hạn chế:** [Paper] chưa tăng tốc text encoder; "less compatible" với CLIP-ViP (xử lý mọi token đồng thời). [Diễn giải] lịch cố định, không thích ứng nội dung; cần huấn luyện; không công bố checkpoint (forum 6).
- **Liên quan:** G2 — lịch 12→6→3→1 (16→8→4→1 cho TC-CLIP) phải là baseline lịch; TempMe chưa từng chạy training-free/ZS → còn chỗ. G1 — phải chứng minh context token tốt hơn việc *chỉ giữ [CLS] từng frame* như TempMe. G3 — Fig. 5a gợi ý lớp sâu dư thừa thời gian hơn (cho retrieval).

### 2.2 T2-01 — TP-CLIP (CVPR 2025 Workshops, TCV)
- **Bài toán [Paper]:** thích ứng CLIP cho AR ít nhãn (ZS/FS/B2N) mà không đổi kiến trúc lõi.
- **Cơ chế [Paper]:** CLIP đóng băng + "temporal visual prompt" (1D conv + FC trên chuỗi embedding frame, Eq. 2–4) nối vào từng frame + adapter + text prompt (4,4M tham số). **Không giảm token/frame** — mỗi frame (8f) vẫn qua đủ image encoder. Vị trí chèn prompt mô tả mâu thuẫn (sau encoder vs "input space", §4.9).
- **Giao thức [Paper]:** ZS train K400 nhưng **loại các lớp trùng test** (kiểu E2E/TruZe) — khác giao thức TC-CLIP (train toàn K400); 8 frame, 1 view; UCF101/HMDB51 trung bình 3 split.
- **Con số [Paper]:** Table 1 ZS: UCF101 81,1 ± 1,2, HMDB51 54,1 ± 1,2 (EZ-CLIP 79,4/52,9). Table 7: GFLOPs TP-CLIP 94 vs ViFi-CLIP 281, X-CLIP 287, EZ-CLIP 102; throughput 337,1 (đơn vị không ghi, 1×A100); công cụ FLOPs không nêu. Table 10: 4/8/16/32 frame → UCF101 77,1/81,1/81,0/81,2.
- **Phản biện [Diễn giải]:** "1/3 GFLOPs" nhiều khả năng do so 8 frame với baseline 32 frame (ViFi-CLIP/X-CLIP ZS dùng 32f) chứ không do cơ chế; paper tự mâu thuẫn ("similar FLOPs" ở §4.9; backbone nói ViT-H/14 nhưng mô tả B/16 — ViT-H/14 × 8 frame không thể chỉ 94 GFLOPs). Few-shot UCF101 thua EZ-CLIP ở K = 2/4/8 (Table 3) dù văn bản nói "outperforms in all scenarios".
- **Liên quan:** G2 — mọi so sánh hiệu quả CLIP-AR phải khớp số frame/view/giao thức; Q3 — prompt thời gian là cơ chế context rẻ, nhưng chưa ai kết hợp với giảm token.

### 2.3 T2-02 — Déjà Vu (PVLDB 18(10) 2025; arXiv 2506.14107)
- **Bài toán [Paper]:** tăng tốc VideoLM dựa trên CLIP ViT bằng tái dùng tính toán giữa các frame liên tiếp.
- **Cơ chế [Paper]:** ReuseViT — mỗi token, mỗi lớp quyết định *tính lại hay dùng lại* QKV/FFN của frame tham chiếu (decision MLP 2 lớp với cos-sim, CLS-attention, loại frame, metadata codec); restoration MLP (hidden 128, ~4% overhead) hiệu chỉnh ΔR; sắp xếp frame I/P/B (tham chiếu quá khứ hoặc tương lai); không tái dùng self-attention. Cần huấn luyện module quyết định/khôi phục (backbone đóng băng, hội tụ "trong khoảng 1 giờ"), Gumbel-Softmax, loss cos-sim + ràng buộc tỉ lệ reuse.
- **Dataset [Paper]:** CLIP4Clip/MSR-VTT (R@5), FrozenBiLM/How2QA, TempCLIP/NExT-GQA; 2 FPS.
- **Con số [Paper]:** throughput ×1,81 (retrieval), ×2,64 (QA), ×2,54 (grounding) trong biên sai số 2% (Fig. 10); baseline tốt nhì Eventful Transformer ×1,32/×2,08/×2,20 (nội suy, không đo thật). Ablation Fig. 13 (QA, reuse 61%): hard gating ×1,25 → + sparse compaction ×1,45 → + memory compaction ×1,62. Phần cứng: RTX 3090 24 GB, PyTorch 2.1; batch/precision không nêu.
- **Bài học then chốt [Paper]:** tiết kiệm FLOPs "do not directly translate into performance gains on GPUs" — cần gom token thành ma trận đặc (stream compaction). → [Diễn giải] cảnh báo trực tiếp cho đề tài: giảm token không đều giữa các frame phải đo latency thật.
- **Hạn chế [Paper]:** chưa thử action recognition; không tái dùng attention (tới 23,5% FLOPs ở chuỗi dài); cần làm mới định kỳ.
- **Liên quan:** G3 (bằng chứng dư thừa giữa frame khai thác được theo từng lớp trong CLIP ViT, nhưng **không có phân tích dư thừa theo độ sâu lớp** — Fig. 5 chỉ là phân bố FLOPs); G2 (AR còn trống).

### 2.4 T2-03 — TS2-Net (ECCV 2022)
- **Cơ chế [Paper]:** token shift (dịch *toàn bộ* token feature qua frame kề, 2 chiều, 25% token, không tham số) ở lớp 11–12 của CLIP ViT-B/32 (Table 1); token selection: MLP chấm điểm có ghép [CLS] frame, top-K khả vi (perturbed maximum), K = 4 token/frame (K = 1 cho LSMDC), trong một selection transformer 4 lớp riêng.
- **Mục tiêu:** accuracy, **không phải hiệu quả** — paper không báo FLOPs/latency/memory.
- **Con số [Paper]:** MSRVTT R@1 47,0 (B/32), 49,4 (B/16) (Table 4); baseline 45,4, chỉ shift 46,2. Table 3: dùng tất cả 50 token 45,8 < **chọn ngẫu nhiên 4 token 46,4** < chọn học được K = 2/4 47,0.
- **Liên quan [Diễn giải]:** (i) bằng chứng "random selection mạnh" → bắt buộc baseline ngẫu nhiên; (ii) shift ở lớp sâu = trao đổi ngữ cảnh thời gian gần như miễn phí, có thể dùng thay context token khi đã gộp frame (G1).

### 2.5 T2-04 — ClusterSTM (CVPR 2026)
- **Cơ chế [Paper]:** video-text pretraining hiệu quả: phân cụm density-peak trong frame, mỗi cụm giữ token có "temporal density" cao nhất (Eq. 2–3), mask 90% token video / 75% token ảnh; mục tiêu tái tạo độ liên quan video-text với teacher SigLIP; student ViT-B/16 khởi tạo từ UMT; WebVid-2M + CC3M, 10 epoch.
- **Con số [Paper]:** ZS t2v R@1 MSRVTT 31,2 / DiDeMo 36,5 / ANet 31,4 / MSVD 40,3 (Table 1); FT MSRVTT 49,7 (Table 2). Table 5: masking **frame-wise 33,9 < random 37,5 < tube 38,1 < cluster-wise-S 39,8 < cluster-wise-ST 41,3** (retrieval).
- **Hạn chế [Diễn giải]:** không có số GPU-giờ/throughput dù tiêu đề "efficient"; không tính chi phí teacher; chỉ hiệu quả ở pretraining (không nói tới suy luận); không có AR.
- **Liên quan [Diễn giải]:** bỏ *nguyên frame* là cách mất thông tin nhiều nhất → ủng hộ gộp/chọn token mức con-frame hơn là xoá frame (G2/G3).

### 2.6 T2-10 — InTI (arXiv 2408.06840, preprint 2024 — không tìm thấy venue)
- **Cơ chế [Paper]:** Inter-frame Token Interpolation: mỗi cặp token cùng vị trí ở 2 frame kề được trộn tuyến tính E_Z = αE_{2j} + βE_{2j+1}, (α, β) = Softmax(FFN([F_token, F_context])) với context 4 mức (token, cube 3D-conv, frame-[CLS], global) (Eq. 6–7) → **số frame giảm một nửa mỗi lần**, áp dụng 2 lần sau block (5,7) của CLIP ViT-B (đã thử (3,5), (7,9)).
- **Huấn luyện [Paper]:** full fine-tuning theo thiết lập ViFi-CLIP (bỏ text encoder); tuỳ chọn thêm module thời gian UniFormerV2. **Không có ZS/FS/B2N, không training-free.**
- **Con số [Paper]:** Table 1 (K400, 16×3×4): ViT-B naive 281 GFLOPs/83,4 → InTI_{5,7} 182 (−35%)/84,1; ViT-L 1297/86,7 → InTI_{5,7} 811 (−37%)/87,1. Table 2: ToMe^temp 192/84,2, STA^temp 192/84,1, InTI^temp 184/84,9. Table 7 (UCF101/HMDB51 supervised, ViT-B): ToMe 95,8/72,7, STA 95,5/72,9, InTI 96,4/74,0. Table 4 (ViT-L, V100): latency naive 235 ms → InTI^temp 153 ms. Công cụ FLOPs không nêu; chi phí mạng context có tính vào GFLOPs hay không — không rõ.
- **Liên quan [Diễn giải]:** đây là công trình **gần nhất với "giảm temporal token tiến trình bên trong CLIP cho AR"** (có cả UCF101/HMDB51) — nhưng có huấn luyện, supervised, không context token, không TC-CLIP. Chưa có venue bình duyệt (không tính vào chỉ tiêu uy tín) nhưng reviewer vẫn có thể trích.

### 2.7 T2-11 — ResidualViT (arXiv 2509.13255, preprint 2025)
- **Cơ chế [Paper]:** CLIP đóng băng; I-frame (mỗi N+1 frame, N = 2 tốt nhất) chạy ViT đầy đủ; P-frame bỏ 85% patch token (theo độ lớn chuyển động) và **thêm 1 "residual token" = ánh xạ tuyến tính của đặc trưng I-frame gần nhất**, nối ở đầu vào; chỉ huấn luyện residual tokenizer bằng chưng cất (WebVid-2.5M, 4 V100). Overhead ≈ 0,1 GFLOPs.
- **Giao thức/dataset [Paper]:** ZS temporal grounding (Charades-STA, ANet-Captions, MAD), audio description, TAL; **ZS action recognition K400** (Table 14, ViT-B/32, frame-mean, prompt CLIP, 1–10 frame).
- **Con số [Paper]:** Table 1 (Charades-STA, L/14, R@1 IoU 0,5/0,7): CLIP 42,9/24,1 @233,4 GFLOPs; chỉ bỏ token 28,5/14,5 @35,7; + xen kẽ N = 2 38,9/22,8 @102,0; + residual token 41,5/23,8 @102,6. Table 11: chiến lược bỏ token random 40,8 / uniform 39,6 / center 38,6 / motion 41,5. Table 14 (K400 ZS): ở cùng số frame thua CLIP 0,8–3,3 Acc@1 (3f: 43,9 vs 43,1; 4f: 48,1 vs 44,8); ở GFLOPs tương đương: ResidualViT 4f 12,8 GFLOPs/44,8 > CLIP 3f 13,2/43,9. Fig. 15: ~2,5× nhanh hơn (V100, ViT-L/14, 100 lần forward, `torch.cuda.synchronize()`), **nhưng với batch ≤ 8 ViT thường lại rẻ hơn**; precision và giải mã video không nêu. Fig. 8b: merging kém hơn dropping cho grounding (không có số).
- **Hạn chế [Paper]:** tác giả tự nói có thể kém hiệu quả với lấy mẫu thưa như **action recognition / video retrieval**; motion-based drop bỏ sót chuyển động nhỏ.
- **Liên quan [Diễn giải]:** tiền lệ trực tiếp nhất cho G1 (một token bổ sung mang thông tin từ frame xử lý đầy đủ sang frame bị giảm token, trên CLIP đóng băng) và cho G2 (đã có ZS AR K400 với CLIP + giảm token, nhưng cần huấn luyện tokenizer, chỉ K400, không UCF101/HMDB51/FS/B2N, không TC-CLIP).

---

## 3. Hệ quả tính mới cho G1 / G2 / G3

### G1 — tương tác giảm temporal token × context token của TC-CLIP
- **Công trình gần nhất:** ResidualViT ([2509.13255](https://arxiv.org/abs/2509.13255)) · TempMe ([2409.01156](https://arxiv.org/abs/2409.01156)) · InTI ([2408.06840](https://arxiv.org/abs/2408.06840)) · TS2-Net (token shift) · EVAD (L12, context refinement).
- **Giống:** ResidualViT đã dùng *một token bổ sung* để bù thông tin bị bỏ ở frame giảm token, trên CLIP đóng băng [Paper]; TempMe giữ [CLS] của mọi frame khi gộp patch thành clip [Code]; InTI dùng "context" (đa mức) để quyết định trọng số gộp frame [Paper].
- **Khác:** chưa thấy công trình nào (i) giảm/gộp frame *bên trong* mô hình có context token toàn cục kiểu TC-CLIP, (ii) đo xem context token xây từ mọi frame có bù được frame bị gộp/cắt hay không, (iii) đánh giá dưới ZS/FS/B2N UCF101/HMDB51. Hướng thông tin cũng ngược: ResidualViT đẩy thông tin key-frame → frame giảm; G1 muốn context (tóm tắt mọi frame, tính trước khi giảm) bù cho phần bị loại.
- **Kết luận sơ bộ:** **mới một phần** [Diễn giải]. Ý tưởng "bù thông tin bằng token tóm tắt" đã có (ResidualViT, EViT, EVAD); đóng góp phải nằm ở phân tích/khai thác tương tác cụ thể với TC-CLIP + bằng chứng định lượng (context vs giữ [CLS] vs residual token).

### G2 — giảm temporal token training-free cho CLIP-AR dưới ZS/FS/B2N
- **Công trình gần nhất:** InTI (trong CLIP ViT, AR, có huấn luyện, supervised) · ResidualViT (CLIP đóng băng, ZS K400, huấn luyện tokenizer) · EarlyTom (CVPR'26, training-free trong encoder, nhưng Video-LLM) · DyTo (ICCV'25, training-free ZS nhưng MLLM QA) · vid-TLDR (L03, training-free, có ViFi-CLIP B2N) · TempMe (LoRA, retrieval).
- **Khác:** chưa thấy công trình nào kết hợp đủ 4 yếu tố: *training-free* + *trục thời gian bên trong CLIP-AR* + *ZS/FS/B2N* + *UCF101/HMDB51*.
- **Kết luận sơ bộ:** **mới một phần, khoảng trống hẹp** [Diễn giải]. Rủi ro reviewer: "đây là TempMe/EarlyTom/InTI không huấn luyện áp cho CLIP-AR". Cần đóng góp phương pháp luận (vd. phân tích ảnh hưởng lên novel classes) hoặc cơ chế khác biệt (G1).

### G3 — dư thừa giữa frame theo độ sâu lớp trong CLIP-video
- **Công trình gần nhất:** Déjà Vu (reuse token theo lớp trong CLIP ViT, không có phân tích theo độ sâu, chưa AR) · TempMe Fig. 5a (gộp sớm hại, retrieval) · InTI Table 1 (chèn muộn giảm FLOPs ít hơn nhưng accuracy cao hơn) · L06 Pollard & Wray (lịch gộp, không CLIP).
- **Kết luận sơ bộ:** **còn mới cho CLIP-AR zero-shot** (dạng phân tích) [Diễn giải]; giá trị chủ yếu là empirical, hợp workshop hoặc làm phần motivation cho G1.

---

## 4. Hướng khả thi phát hiện

| # | Mô tả (1–2 câu) | Công trình gần nhất | Tính mới (1–5) | Khả thi T4 miễn phí (1–5) + giờ GPU | Rủi ro chính |
|---|---|---|---|---|---|
| H1 | **Context-compensated temporal merging cho TC-CLIP (training-free):** gộp frame→clip ở lớp sâu theo lịch kiểu TempMe (16→8→4) trên checkpoint TC-CLIP, nhưng context token được tính *trước* khi gộp (hoặc giữ seed token của frame bị gộp trong context); so với 3 cách bù: không bù, giữ [CLS] từng frame (kiểu TempMe), residual token (kiểu ResidualViT, không huấn luyện = copy đặc trưng). | ResidualViT, TempMe, TC-CLIP, InTI | 3 | 4 — chỉ suy luận; ~1 GPU-giờ/cấu hình cho UCF101+HMDB51 ZS 3 split (≈ 16k video, 2 view) nếu cache frame đã giải mã → lưới 8–10 cấu hình ≈ 8–12 GPU-giờ [Giả thuyết, cần đo] | Overhead context của TC-CLIP (+19 GFLOPs so với ViFi-CLIP, L01) ăn mất phần tiết kiệm; gộp frame phá giả định "query theo từng frame" của TC-CLIP |
| H2 | **Benchmark có kiểm soát (Alt-1 + G3):** so lịch TempMe-style, gộp cặp kiểu InTI không huấn luyện (α = β = 0,5), gộp kề theo độ tương đồng kiểu EarlyTom, ToMe nội frame, random, bỏ frame đầu vào — trên ViFi-CLIP và TC-CLIP, ZS/FS/B2N, UCF101+HMDB51; đo FLOPs (fvcore) **và** latency/throughput thật. | Pollard & Wray (L06), LITE (L09), Empirical frame selection TVR (T2-17) | 2–3 | 5 — ~6–10 GPU-giờ cho ZS; FS/B2N chỉ eval checkpoint có sẵn | Đóng góp "phân tích" bị xem nhẹ ở hội nghị lớn |
| H3 | **Reuse training-free cho CLIP-AR:** tái dùng QKV/FFN của frame trước cho token có cos-sim > τ ở lớp sâu (không học decision layer như Déjà Vu), kèm compaction đơn giản; đo cả FLOPs và latency. | Déjà Vu, Eventful Transformers (T1/T6), ResidualViT | 3 | 3 — triển khai phức tạp; ~5 GPU-giờ thí nghiệm nhưng nhiều giờ kỹ thuật | Không có compaction thì FLOPs giảm mà latency không giảm (Déjà Vu, Fig. 13) |
| H4 | **"More frames + reduction" vs "fewer frames":** ở GFLOPs cố định, so 32f + gộp thời gian với 8/16f không gộp cho ZS CLIP-AR. | AllocEmbed (coverage > resolution), TempMe Table 16, ResidualViT Table 14 | 2 | 5 — ~3–5 GPU-giờ | Kết quả có thể chỉ xác nhận điều đã biết; UCF101 ít nhạy thời gian |

---

## 5. Điểm reviewer/giám khảo hay tấn công + thí nghiệm phòng thủ

| Điểm tấn công | Nguồn | Thí nghiệm / cách phòng thủ |
|---|---|---|
| "Đã có rất nhiều token merging/pruning cho video; khác gì?" | [Forum] TempMe R1 (OpenReview lVp97zZ5i8, 2024-11) | Bảng định vị rõ vs TempMe, InTI, ResidualViT, EarlyTom, STA, vid-TLDR; so sánh trực tiếp với lịch TempMe tái hiện training-free |
| "Phần gộp trong clip giống hệt ToMe; chỉ cross-clip là mới" | [Forum] TempMe R2 | Ablation tách phần mới (context compensation) khỏi phần ToMe; báo cáo riêng đóng góp của từng thành phần |
| "Hiệu quả không chỉ là GFLOPs — memory?" | [Forum] TempMe R2; [Paper] Déjà Vu (FLOPs ≠ GPU speedup) | Báo cáo GFLOPs (fvcore, 1 MAC = 1 FLOP), peak memory, throughput & latency (GPU T4/P100, batch 1 và 8–32, fp16, warm-up, có/không giải mã) |
| "Gộp chỉ ở 3 lớp cuối; thử nhiều frame hơn ở cùng GFLOPs" | [Forum] TempMe R2 | Sweep lớp bắt đầu gộp + H4 (32f + gộp vs 16f) |
| "Số frame chọn tuỳ tiện" | [Forum] TempMe R3 | Sweep 8/16/32 frame, báo cáo đường cong accuracy–FLOPs |
| "Có tổng quát sang tác vụ/dataset khác?" | [Forum] TempMe R3 | UCF101 + HMDB51 (+ SSv2 nếu đủ giờ GPU) và cả ZS/FS/B2N |
| "Ngẫu nhiên cũng được" | [Paper] TS2-Net Table 3 (random 4 token > tất cả); ResidualViT Table 11 (random gần motion); L09 LITE | Baseline random + uniform bắt buộc, cùng ngân sách token |
| "So FLOPs không công bằng (khác số frame/view/giao thức)" | [Paper]/[Diễn giải] TP-CLIP Table 7 (8f vs baseline 32f; giao thức ZS loại lớp trùng) | Khớp frame × view × giao thức với TC-CLIP; nêu rõ khi số liệu lấy từ paper khác |
| "Mức cải thiện nhỏ" | [Forum] TempMe R2 | Mean ± std trên 3 split; kiểm định ý nghĩa khi chênh < 1 điểm |
| "Không tái lập được / không có checkpoint" | [Forum] TempMe issues #1, #2, #4 | Công bố code + config; dùng checkpoint TC-CLIP công khai |

---

## 6. Danh sách [chưa xác minh]

1. Nội dung **rebuttal và meta-review** của TempMe trên OpenReview (bị chặn browser challenge; chỉ có review qua bản sao HF). Việc R2 đổi điểm 5 → 6 do rebuttal về memory là suy luận.
2. Ngày đăng chính xác từng review TempMe (ghi 2024-11 theo lịch ICLR 2025; chưa mở được trang).
3. Ngày crawl của dataset `babytreecc/ICLR2025review` (cho thấy điểm 5;6;6).
4. Danh sách đầy đủ 5 dataset và số frame của TESTA (L11) — mới đọc abstract.
5. Chi tiết lớp áp dụng node sparsity và benchmark của SViTT; chi tiết SMAUG, UMT, DualPath, RTQ, TrajViT, FluxViT, Turbo (mức abstract).
6. Cơ chế chi tiết của EarlyTom (lấy theo abstract; mô tả "EMA-similarity, gộp frame kề" của T1 chưa tự đọc).
7. Venue bình duyệt của InTI (không tìm thấy; T1/T6 cũng ghi chưa xác minh).
8. TP-CLIP thực sự dùng backbone nào cho Table 7 (paper mâu thuẫn).
9. "Cited by" đầy đủ của TempMe (Semantic Scholar/OpenAlex/DBLP bị 429) — có thể còn công trình 2025–2026 áp TempMe cho AR mà T2 chưa thấy.
10. Ước lượng giờ GPU ở mục 4 là [Giả thuyết], cần đo trên T4.

---

## 7. Trạng thái

- **Paper mới:** 21 dòng mới (T2-01 … T2-21); trong đó **20 tính vào chỉ tiêu uy tín** (16 venue trong danh sách: CVPR/ICCV/ECCV/WACV/CVPRW/ACM MM/EMNLP-F; 4 arXiv 2025–2026 liên quan trực tiếp: Déjà Vu, ResidualViT, ProCLIP, AllocEmbed). InTI (arXiv 2024) ghi để cảnh báo, không tính.
- **Trùng track khác (đã tự xác minh lại):** EarlyTom (T1/T5), Patch Ranking, TrajViT, FluxViT, InTI (T1), DyTo (T5), TP-CLIP (T3/T6), Empirical frame selection TVR (T6), ResidualViT (T4). Paper chỉ có ở T2: TS2-Net, SViTT, SMAUG, UMT, DualPath, RTQ, ClusterSTM, Déjà Vu, ProCLIP, AllocEmbed, Turbo, ViLA.
- **Paper cũ xác minh lại:** 2 (L02 TempMe — full text + code; L11 TESTA — ACL Anthology + abstract).
- **Full text:** 7 (TempMe + TP-CLIP, Déjà Vu, TS2-Net, ClusterSTM, InTI, ResidualViT) → đạt (≥ 5).
- **Forum:** 6 dòng (3 review OpenReview TempMe qua bản sao, 1 dòng quyết định/điểm, 2 dòng GitHub issues TempMe) → đạt (≥ 4).
- **Chưa đạt / hạn chế:** không lấy được rebuttal/meta-review TempMe (OpenReview + API bị chặn); chưa quét đủ "Cited by" TempMe/TESTA trên Semantic Scholar/Google Scholar do rate limit; ACM MM 2024/2025, AAAI 2025/2026, TCSVT/TMM/TIP chưa quét có hệ thống (chỉ qua OpenAlex/WebSearch trước khi hết quota) → có thể sót công trình CLIP-TVR hiệu quả đăng ở các venue này.
