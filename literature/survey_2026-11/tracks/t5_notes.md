# T5 – Nén visual token cho Video-LLM (2024–2026) · ghi chú khảo sát

> Track T5 · 04/11/2026 · phạm vi: cắt/gộp visual token cho Video-LLM (trong vision encoder / giữa encoder–LLM / trong LLM), ưu tiên training-free và theo trục thời gian. Mục đích: tìm ý tưởng chuyển được sang **vision encoder của CLIP-AR** (TC-CLIP, ViT-B/16, 16 frame) và kiểm tra đe doạ tính mới cho **G1**.
> File kèm: `t5_papers.csv` (44 dòng: 37 mới + 7 cũ), `t5_forum.csv` (8 dòng).
> Nhãn: **[Paper]** paper báo cáo · **[Forum]** thảo luận · **[Diễn giải]** nhận xét của T5 · **[Giả thuyết]** chưa kiểm chứng.

---

## 1. Nhật ký tìm kiếm

| Truy vấn | Nguồn | Ngày | Số kết quả đã xem | Qua sàng lọc | Đưa vào |
|---|---|---|---|---|---|
| "FrameFusion … ICCV 2025", "HoliTom … NeurIPS 2025", "FastVID … NeurIPS 2025 openreview" | WebSearch (standard) | 04/11/2026 | 30 | 3 | 3 (L13, L17, L18 xác minh lại) |
| Danh sách toàn bộ paper CVPR 2025, ICCV 2025, CVPR 2026, WACV 2026; grep tiêu đề `token` ∧ (video/LLM/VLM/frame…) và `compress/prun/merg/redundan` | CVF Open Access (curl) | 04/11/2026 | ~165 tiêu đề | 27 abstract | 16 mới + L13/L14/L15 |
| 10 volume ACL/EMNLP/NAACL/EACL 2025–2026 (main + Findings); grep `token/compress/prun/merg` ∧ (video/visual/MLLM…) | ACL Anthology (curl) | 04/11/2026 | ~95 tiêu đề | 16 abstract | 10 mới + L16 |
| NeurIPS 2025 Main Conference (5.823 tiêu đề) | papers.nips.cc | 04/11/2026 | ~70 tiêu đề | 5 abstract | 2 mới + L17/L18 |
| ICLR 2025 (3.827) + ICLR 2026 (5.468 tiêu đề) | iclr.cc virtual | 04/11/2026 | ~95 tiêu đề | 4 abstract | 3 mới (+ VisionTrim qua arXiv) |
| ICML 2025 (PMLR v267, 3.330) + ICML 2026 (PMLR v306, 6.552) | proceedings.mlr.press | 04/11/2026 | ~85 tiêu đề | 2 abstract | 2 mới |
| ECVA (ECCV) – chỉ có đến ECCV 2024, chưa có ECCV 2026 | ecva.net | 04/11/2026 | 1 | 1 | xác minh L19 (FastV) |
| Tra arXiv ID/comment theo tiêu đề (~20 truy vấn) | arXiv API | 04/11/2026 | ~30 | – | dùng để lấy URL/venue comment |
| "2026 arXiv video LLM token compression inside vision encoder temporal merging training-free summary token…" | WebSearch (extended) | 04/11/2026 | 9 | 4 | 3 preprint (SimpleCluster, EchoPrune, Codec-guided) |
| Issue list + thread của FastV, VisionZip, FastVID, DyCoke, HoliTom | GitHub (WebFetch) | 04/11/2026 | ~110 tiêu đề issue, 9 thread | 8 | 8 dòng forum |
| OpenReview forum/API (HoliTom 6hvaQTKkpF) | OpenReview | 04/11/2026 | 0 (bị chặn bởi challenge) | – | 0 |
| DBLP search API | DBLP | 04/11/2026 | 0 (bot-check + HTTP 429) | – | 0 |
| HF Papers 2505.21334 | huggingface.co | 04/11/2026 | 0 (không lấy được thảo luận) | – | 0 |

Ghi chú phương pháp: trang CVF trả 403 với WebFetch nên mở bằng curl (cùng nội dung trang chính thức); full text đọc qua `arxiv.org/html/<id>` bằng WebFetch (giới hạn 100k ký tự/lần – AOT và VisionZip chưa đọc hết phần cuối).

---

## 2. Ghi chú full text (5 paper)

### T5-01 · EarlyTom (CVPR 2026) – nén token ngay trong vision encoder · arXiv 2605.30010
- **Bài toán [Paper]:** nén sau encoder bỏ ngỏ chi phí encoder; encoder chiếm **36.3% TTFT** của LLaVA-OV-7B gốc, tăng lên **55.8%** với HoliTom và **68.4%** với VisionZip vì các phương pháp này không giảm encoder (Fig. 3, A100, giữ 10%).
- **Cơ chế [Paper]:** *Stage I – gộp frame theo thời gian BÊN TRONG SigLIP*: phân đoạn trực tuyến bằng cosine similarity trung bình theo vị trí + EMA (Eq. 1); frame giữa đoạn được gộp nếu vượt τ_merge và lớn hơn cặp kế (Eq. 2); frame gộp = trung bình có trọng số similarity (Eq. 3). Bắt đầu ở lớp 6 cân bằng nhất (Table 3: lớp 4 nhanh nhất nhưng avg 58.6 so với 58.9), gộp ở nhiều lớp (Table 8, ví dụ [6,14,20]). *Stage II – sau encoder*: frame "động" (đầu/cuối đoạn) chọn top-K toàn cục theo attention (Eq. 4–5); frame "tĩnh" lấy token max trong từng cửa sổ cục bộ (Eq. 6). Kèm merge trong LLM của HoliTom. Training-free, nhưng ngưỡng đặt riêng theo model/tỉ lệ (Table 8), không mô tả cách chọn.
- **Dataset/giao thức [Paper]:** MVBench, EgoSchema, LongVideoBench, VideoMME (lmms-eval); LLaVA-OV-7B/0.5B 32 frame; phụ lục LLaVA-Video-7B, Qwen2.5-VL-7B. Không có AR (K400/UCF/HMDB/SSv2).
- **Con số [Paper, Table 1, LLaVA-OV-7B]:** gốc 82.6 TFLOPs · TTFT 889.9 ms · 24.4 tok/s · avg 58.4. EarlyTom giữ 10%: 32.2 T · 336.2 ms · 31.6 tok/s · 56.2 (96.2%). HoliTom 10%: 44.6 T · 556.6 ms · 57.9 (99.1%). EarlyTom 25%: 36.5 T · 426.3 ms · 58.2 (99.7%) so với HoliTom 25%: 49.0 T · 661.3 ms · 58.8.
- **Kết quả âm tính [Paper]:** HoliTom chính xác hơn EarlyTom ở mọi mức giữ (Table 1); chỉ Stage I → VideoMME 57.0 so với 58.5 (Table 5); Qwen2.5-VL-7B giữ 15%: 62.2 so với 66.4 (~93.7%, Table 7).
- **FLOPs / đo đạc [Paper]:** công thức giải tích Eq. 8 = 4LD² + 2L²D + 2LDM, cộng cả lớp encoder và LLM prefill → thực chất đếm MAC, tương đương quy ước fvcore 1 MAC = 1 FLOP [Diễn giải]. TTFT đo bằng NVIDIA Nsight Systems; throughput = trung bình 10 lần chạy sau 2 lần warm-up; A100 (một số thí nghiệm RTX 4090); có kernel Triton riêng; batch, precision, độ phân giải, có tính giải mã video hay không: **không nêu**.
- **Hạn chế [Diễn giải]:** không có mục Limitations; ablation chỉ trên 3 benchmark; không có đánh giá chuyển động/AR dù tuyên bố giữ token "motion-sensitive".
- **Liên quan:** đe doạ trực tiếp ý tưởng gốc "gộp temporal tiến trình training-free trong encoder" (thêm vào TempMe/STA/vid-TLDR/Pollard). Với **G1**: frame bị gộp chỉ bị *trộn trung bình*, không có kênh context để frame còn lại attend → G1 vẫn còn điểm khác [Diễn giải]. Với **G3**: lớp bắt đầu gộp ảnh hưởng mạnh tới tốc độ/độ chính xác (Table 3).

### T5-02 · AOT – Token Reduction via Local and Global Contexts Optimization (CVPR 2026) · arXiv 2603.01400
- **Bài toán [Paper]:** các phương pháp pre-LLM/inner-LLM "bỏ mất ngữ cảnh tinh tế từ token bị gộp/cắt".
- **Cơ chế [Paper]:** anchor toàn cục = top-K theo [CLS]-attn trung bình head ở lớp ra (Eq. 6–7; mô hình không có [CLS] như SigLIP/Qwen2.5-VL dùng attention trung bình nhận được); anchor cục bộ theo cửa sổ (Eq. 8). OT entropic (Sinkhorn, 100 vòng), cost = 1 − cos (Eq. 9); cập nhật anchor x̃_j = (x_j + λΣ_i T_ij x_i)/(1 + λ m_j) (Eq. 10–11). Liên frame: frame đầu mỗi clip làm anchor, frame sau khớp OT; token có q_i ≥ τ gộp vào anchor (Eq. 16), token q_i < τ giữ nguyên như token "khác biệt". Vị trí: sau encoder, trước LLM. Training-free.
- **Dataset [Paper]:** MVBench, EgoSchema, LongVideoBench, VideoMME; LLaVA-OV-7B (32 frame × 196 token), LLaVA-Video-7B (64 × 169).
- **Con số [Paper]:** Table 1 (LLaVA-OV, avg): giữ 10% → AOT 57.0 (97.6%) so với VisionZip 53.5, PruneVid 56.6; giữ 25% → 58.5 (100%). **Ablation Table 4 (10%): không gộp 56.4 · gộp có trọng số cosine 52.4 · OT 57.0**; Table 5: bỏ intra 56.3, bỏ inter 56.4; anchor ngẫu nhiên 55.1.
- **FLOPs / đo đạc [Paper]:** chỉ FLOPs LLM giải tích (Eq. 17, cùng dạng công thức trên); overhead OT 2.11 ms (Table 3, 1 A100, 32 frame); **không có TTFT/end-to-end latency**, không nêu batch/precision. Có lỗi nhãn bảng (Table 1 dòng 10%/15%; Table 2 VisionZip lặp số) [Diễn giải].
- **Hạn chế [Paper, Sec. 11]:** module liên frame "còn heuristic", ranh giới thời gian nhiễu. HoliTom, FrameFusion không có trong bảng so sánh [Diễn giải].
- **Liên quan G1:** gần G1 nhất về ý niệm (giữ ngữ cảnh token/frame bị loại trong anchor), nhưng ở pre-LLM và không có attention chéo frame ở các lớp sau. Bài học quan trọng: **cách gộp quyết định**, gộp ngây thơ còn tệ hơn không gộp; lợi ích OT chỉ +0.6 điểm, 1 lần chạy, không có phương sai [Diễn giải].

### T5-03 · STC – Hierarchical Token Compression cho streaming Video-LLM (CVPR 2026) · arXiv 2512.00891
- **Bài toán [Paper]:** streaming VideoLLM nghẽn ở ViT encoding (frame liên tiếp giống nhau) và prefill.
- **Cơ chế [Paper]:** *STC-Cacher* (Sec. 3.3, Eq. 1–7, Alg. 1): cứ N = 4 frame có 1 frame tham chiếu tính đủ; frame khác, **ở mỗi lớp ViT**, so cosine của Key với tham chiếu, chọn top-k token ít giống nhất (k = ⌊T·r⌋, không dùng ngưỡng) để tính lại, phần còn lại dùng lại đầu ra attention/MLP đã cache (scatter); R_Cacher = 75% dùng lại. *STC-Pruner* (Sec. 3.4): điểm "mới lạ" = khoảng cách cosine tới anchor thời gian (trung bình buffer W frame) + anchor không gian (trung bình frame hiện tại); giữ top-k, token bị cắt bỏ hẳn. Không cần huấn luyện lại.
- **Dataset [Paper]:** OVO-Bench, StreamingBench, EgoSchema, MLVU-dev, VideoMME; Dispider, LiveCC, StreamForest, ReKV (LLaVA-OV-7B); 0.5 fps (phụ lục ghi 1 fps – mâu thuẫn).
- **Con số [Paper, Table 1–3]:** ReKV: ViT latency 103.7 → 78.3 (−24.5%), prefill 482.4 → 263.7 (−45.3%) (đơn vị như paper); OVO-Bench 52.6 → 52.0; StreamingBench 69.1 → 65.2. ToMe giảm ViT latency 32% nhưng OVO-Bench chỉ 46.4. Cacher làm giảm độ chính xác với Dispider 40.4→39.2, LiveCC 59.7→57.3, StreamForest 54.3→52.3 (Table 1).
- **Sub-task hành động [Paper]:** OVO-Bench ACR (action recognition) 56.0 → 57.8, ASI 57.4 → 55.4; StreamingBench ACP 62.2 → 58.9 → ảnh hưởng lên tác vụ hành động **không nhất quán**.
- **Ablation [Paper]:** chỉ dùng lại attention → sập (EPM 2.7 ở R = 85%, Table 4); khoảng tham chiếu N = 1: 43.7, N = 4: 39.9, N = ∞: 33.5 (Table 8). Không có số latency theo N.
- **Đo đạc:** ViT latency = thời gian mã hoá 16 frame; GPU/batch/precision không thấy trong phần đã đọc; không có FLOPs.
- **Liên quan:** cơ chế phía encoder **chuyển trực tiếp** sang CLIP-AR (giảm tính toán theo thời gian mà không loại token, nên số token/frame và context tokens của TC-CLIP giữ nguyên cấu trúc) [Diễn giải]; gợi ý cho G3 (dùng lại theo lớp).

### T5-25 · iLLaVA (ICLR 2026) – gộp trong image encoder + "tái chế" token bị bỏ · arXiv 2412.06263
- **Bài toán [Paper]:** chỉ giảm token trước/trong LLM thì bỏ qua encoder; encoder chiếm tới **45%** thời gian suy luận trong một số cấu hình (Fig. 1b).
- **Cơ chế [Paper]:** module gộp chèn sau MHA, trước FFN ở lớp encoder 5, 9, 13 (~40% lượng gộp) và sau lớp LLM 2, 8, 14 (~60%) (Sec. 3.2.1, 4.1); điểm quan trọng = attention trung bình theo head mà token nhận (Eq. 3); token "recycled" (hạng kế tiếp) làm tâm cụm, hút M = 5 token giống nhất và gộp bằng tổng có trọng số attention (Sec. 3.2.2). Training-free (Sec. 2.2). Với FlashAttention: lấy `return_attn_probs` của `flash_attn_varlen_func` (Sec. 3.3).
- **Video [Paper, Table 2]:** chỉ Qwen2.5-VL-7B trên VideoMME, MVBench, EgoSchema, MLVU: giảm 90% → 68.2 (97.8%) so với VisionZip 67.0; giảm 95% → 66.9 so với 65.5. Không nêu số frame; không rõ gộp liên frame hay chỉ trong frame.
- **Hiệu năng [Paper, Table 4, giảm 88.9%]:** gốc 65.3 · 1.86 thpt · 32.1G; chỉ LLM 62.1 · 3.46 · 23.1G; encoder + LLM 62.8 · 3.94 · 20.6G. GPU/batch/precision/quy ước FLOPs: không nêu.
- **Kết quả âm tính [Paper]:** giảm ở encoder vượt ~40% → hiệu năng tụt mạnh (Sec. 4.9); không có ablation tắt recycling; thua VisionZip ở vài mức (MMBench 66.7%/77.8%). Hạn chế tác giả nêu (App. A.1): DocVQA/InfoVQA/ChartQA và vật thể nhỏ.
- **Liên quan:** "tái chế" thông tin token bị bỏ ngay trong encoder = dạng G1 theo không gian; giới hạn ~40% ở encoder là cảnh báo cho mức cắt trong CLIP-AR [Diễn giải].

### T5-09 · VisionZip (CVPR 2025) – dominant + contextual tokens · arXiv 2412.04467
- **Cơ chế [Paper]:** dominant tokens = top-K theo [CLS]-attn ở **lớp −2** (Alg. 1; SigLIP: attention trung bình nhận được, Alg. 3); token còn lại chia đều thành target/merge, gán theo dot-product của key và **lấy trung bình thành contextual tokens** (Sec. 2.3, Alg. 2); ví dụ 64 = 54 dominant + 10 contextual (Table 8). Training-free; biến thể VisionZip‡ chỉ fine-tune projector (1/10 dữ liệu LLaVA-1.5, ~30 phút 8×A800).
- **Video [Paper]:** Video-LLaVA, 8 frame × 256 → 17 token/frame (136 tổng); TGIF/MSVD/MSRVTT/ActivityNet-QA trung bình 93.2% so với FastV 52.1%, SparseVLM 86.5%.
- **Hiệu năng [Paper, Table 4, LLaVA-NeXT-7B, POPE, 1×A800-80GB]:** prefill 218 → 27.8 ms (7.8×), tổng 2293 → 756 s (3.0×); batch/precision/có tính encoder: không nêu; FLOPs chỉ là công thức T×(4nd²+2n²d+2ndm).
- **Phân tích theo lớp [Paper, Sec. 4.1]:** lớp đầu attention trải rộng, lớp giữa hội tụ vào ít token (đỉnh gần lớp 23 của encoder), lớp cuối phân tán hơn.
- **Hạn chế:** cần attention tường minh → mất FlashAttention, có báo cáo không tăng tốc trên Qwen2.5-VL [Forum, VisionZip #29, 2025-07]; trùng ý tưởng với LLaVA-PruMerge, tác giả thừa nhận [Forum, #15, 2025-02]; ablation contextual tokens nằm ở phần bị cắt, chưa đọc.
- **Liên quan:** cấu trúc tương đồng TC-CLIP (seed theo [CLS]-attn + gộp thành context) nhưng VisionZip *loại* token khỏi luồng và chỉ trong từng frame; G1 khác ở chỗ context *liên frame* tiếp tục được frame còn lại attend trong encoder [Diễn giải].

---

## 3. Hệ quả tính mới cho G1/G2/G3 (trả lời 3 câu hỏi then chốt)

### 3.1 Câu hỏi 1 – Phân loại theo vị trí và khả năng chuyển sang CLIP-AR encoder

| Vị trí | Phương pháp (id) | Cơ chế chính | Chuyển sang CLIP-AR? | Lý do [Diễn giải] |
|---|---|---|---|---|
| **Trong vision encoder** | EarlyTom (T5-01) | gộp frame theo similarity từ lớp 6 của SigLIP | **Có, trực tiếp** | Không phụ thuộc LLM/văn bản; 16 frame CLIP-AR đủ để phân đoạn; là baseline/đối thủ bắt buộc |
| | STC-Cacher (T5-03) | dùng lại attention/MLP của frame tham chiếu cho token ít thay đổi, ở mọi lớp | **Có** | Giữ nguyên số token → không phá cấu trúc context tokens của TC-CLIP; cần đo chi phí gather/scatter thật trên T4 |
| | iLLaVA – phần encoder (T5-25) | gộp có "tái chế" ở lớp 5/9/13 | **Có** | Training-free, dùng attention nội bộ; giới hạn ~40% |
| | DyMU – DToMe (T5-23) | gộp token theo độ phức tạp nội dung trong ViT | **Có** | Ngân sách thích ứng theo video; bỏ phần virtual unmerging (chỉ cần cho LLM) |
| | QuietPrune (T5-08) | cắt sớm trong ViT theo [Q-CLS], gộp phần bị cắt thành 1 token | **Một phần** | Cần truy vấn văn bản + adapter; với zero-shot AR có thể thay bằng embedding tên lớp [Giả thuyết] |
| | METok (T5-18), MeToM (T5-06) | nén theo sự kiện trong lúc encode; gộp theo metadata codec lúc tokenization | **Có thể** | Tín hiệu rẻ (codec, sự kiện) cho phân bổ theo frame; cần đọc full text |
| | HTTM (T5-33) | gộp temporal theo từng head (VGGT) | **Ý tưởng** | Gộp per-head giữ tính độc nhất token, áp dụng được cho gộp frame trong ViT |
| | PVC (T5-15) | nén tiến trình, frame sau bổ sung phần mới | Không (cần huấn luyện) | Trái giao thức training-free |
| **Đầu ra encoder / giữa encoder–LLM** | VisionZip (T5-09), PruMerge (T5-10), HiPrune (T5-20) | chọn theo attention của encoder (+ gộp phần còn lại) | **Chỉ tiêu chí** | Ở Video-LLM đây là bước *sau* encoder nên không giảm chi phí encoder; với CLIP-AR phải đặt ở **lớp giữa** mới có lợi |
| | AOT (T5-02), Unified ST (T5-04), SimpleCluster (T5-34) | tóm tắt token bị loại (OT / cluster + nạp lại / trung bình cụm) | **Chỉ cách gộp** | Quy tắc gộp dùng được khi giảm frame ở lớp giữa; AOT cho thấy cách gộp quyết định kết quả |
| | SURGE (T5-26), EchoPrune (T5-35), StreamingTOM (T5-05), VidCom2 (T5-16), MoPrune (T5-21) | tiêu chí thời gian: lỗi dự đoán/tái tạo từ frame trước, thay đổi so với frame kề, độ độc nhất frame, chuyển động | **Có (tiêu chí)** | Không cần LLM; tính được trên đặc trưng CLIP ở lớp giữa |
| | FastVID (L17), HoliTom-outer (L18), DyCoke-temporal (L15), PruneVid-merge (L16), DyTo (T5-11), FlashVID (T5-22), STTM (L14), KVTP (T5-13) | phân đoạn thời gian + gộp/cắt | **Chỉ quy tắc** | Là baseline Video-LLM; vị trí phải dời vào trong encoder |
| **Trong LLM** | FastV (L19), FrameFusion (L13), AIM-progressive (T5-12), PruneVid-query (L16), HoliTom-inner, DyCoke-KV, Feather (T5-14), AdaTP (T5-30), Unified ST text-merge | dùng attention text→visual / KV cache của decoder | **Không** | CLIP-AR không có decoder; lợi ích của các phương pháp này đến từ prefill/KV cache của LLM |

**Kết luận câu 1 [Diễn giải]:** ở Video-LLM, phần lớn lợi ích đến từ việc *giảm số token đưa vào LLM*; với CLIP-AR toàn bộ chi phí (TC-CLIP 304 GFLOPs theo brief) nằm ở encoder nên **chỉ nhóm "trong encoder" mang lại tiết kiệm thật**. Nhóm pre-LLM chỉ cho *tiêu chí chọn/gộp*. Bằng chứng định lượng: EarlyTom Fig. 3, encoder là 36.3% TTFT ở mô hình gốc, lên 55.8–68.4% sau khi nén kiểu pre-LLM [Paper]. Lưu ý CLIP khác SigLIP: CLIP có [CLS], SigLIP không (VisionZip/AOT phải dùng attention trung bình); attention của SigLIP hội tụ về vị trí giống nhau giữa các ảnh [Forum, VisionZip #28, mức tin cậy thấp].

### 3.2 Câu hỏi 2 – Có phương pháp nào giữ thông tin token/frame bị loại qua token tóm tắt (gần G1)?
Có, và **khá nhiều**, nhưng đều thuộc dạng "gộp vào token giữ lại / anchor / vài contextual token", không có dạng "context dùng chung mà frame còn lại tiếp tục attend trong encoder" như TC-CLIP:
- *Không gian, ở đầu ra encoder:* VisionZip, contextual tokens trung bình (T5-09) [Paper]; LLaVA-PruMerge, gộp vào token giữ lại (T5-10) [Paper, abstract].
- *Không gian, trong encoder:* iLLaVA, recycled tokens (T5-25) [Paper]; QuietPrune, gộp phần bị cắt thành 1 token (T5-08) [Paper, abstract].
- *Không–thời gian, pre-LLM:* AOT, OT vào anchor + keyframe anchor (T5-02) [Paper]; Unified ST, cluster + nạp lại (T5-04) [Paper, abstract]; SimpleCluster, trung bình cụm liên frame (T5-34) [Paper, abstract, preprint].
- *Thời gian, trong encoder:* EarlyTom, frame bị gộp = trung bình có trọng số (T5-01) [Paper].
- *Có huấn luyện:* ViLAMP (non-keyframe nén còn đặc trưng nổi bật, T5-28), PVC (frame sau mã hoá phần mới, T5-15) [Paper, abstract].

**Kết luận G1: "mới một phần"** [Diễn giải]. Ý tưởng chung "giữ thông tin phần bị cắt bằng token tóm tắt" đã phổ biến (≥8 paper 2025–2026). Phần còn lại *có thể* mới: **(i)** frame bị cắt ở lớp l vẫn đóng góp seed vào context tokens và được các frame giữ lại attend ở các lớp sau *bên trong* encoder; **(ii)** đo xem context tokens thực sự mang thông tin gì của frame bị cắt; **(iii)** trong CLIP-AR zero-shot. Phạm vi kiểm tra: tiêu đề CVF/ACL/NeurIPS/ICLR/ICML 2025–2026 + các abstract đã mở; chưa quét AAAI 2026, ACM MM 2025, ECCV 2026.
- **Đe doạ lớn nhất cho G1:** cặp **EarlyTom (T5-01, gộp temporal training-free trong encoder) + AOT (T5-02, giữ ngữ cảnh token/frame bị loại)**. Reviewer có thể coi G1 là "EarlyTom + AOT/VisionZip áp lên TC-CLIP". Cần khác biệt ở cơ chế (kênh context liên frame, có ablation) và bằng chứng (zero-shot AR).
- **Cảnh báo thực nghiệm [Paper, AOT Table 4]:** gộp ngây thơ (cosine) 52.4 < không gộp 56.4 → G1 phải ablate cách đưa thông tin vào context (trung bình / có trọng số attention / không gộp). TC-CLIP Table 7 (theo brief/note nhóm): thêm TC không WE ở zero-shot 78.6 so với baseline 78.9 → lợi ích context ở ZS vốn nhỏ [Diễn giải, rủi ro G1].

### 3.3 Câu hỏi 3 – Đánh giá trên AR / benchmark nhạy thời gian; latency thật
- **Không** paper Video-LLM nào trong tập đã mở đánh giá trên Kinetics/UCF101/HMDB51/SSv2 [Diễn giải, trong phạm vi đã mở]. Benchmark phổ biến: MVBench, EgoSchema, LongVideoBench, VideoMME, MLVU (QA). Thành phần tác vụ hành động của MVBench: [chưa xác minh] trong phiên này.
- Gần AR nhất: STC báo cáo sub-task **OVO-Bench ACR 56.0 → 57.8 nhưng ASI 57.4 → 55.4, StreamingBench ACP 62.2 → 58.9** [Paper, Table 1–2] → nén có thể hại tác vụ hành động. LGTTP (T5-31): Charades-STA giữ 99.6% R@1, QVHighlights +9.5 HIT@1 [Paper, abstract]. VisionZip: TGIF/MSVD/MSRVTT/ActivityNet-QA [Paper].
- **Latency thật (điều kiện):** EarlyTom: TTFT bằng Nsight Systems, A100, 32 frame, 889.9 → 336.2 ms; throughput trung bình 10 lần sau 2 warm-up; batch/precision không nêu [Paper]. VisionZip: 1×A800-80GB, prefill 218 → 27.8 ms [Paper]. STC: ViT latency trên 16 frame −24.5%, GPU không thấy [Paper]. iLLaVA: throughput 1.86 → 3.94, không nêu GPU [Paper]. AOT: chỉ overhead OT 2.11 ms [Paper]. HoliTom TTFT 2.28×, FastVID prefill 7.1×, VidCom2 −70.8% latency sinh của LLM, FrameFusion 1.6–3.6× end-to-end [Paper, abstract].
- **Quy ước FLOPs:** đa số dùng công thức giải tích T×(4nd² + 2n²d + 2ndm) (VisionZip Sec. 2.1, AOT Eq. 17, EarlyTom Eq. 8), tức đếm MAC ≈ quy ước fvcore [Diễn giải]; HoliTom/DyCoke tính tay, **chỉ LLM, không gồm vision encoder** [Forum, HoliTom #2, 2025-08-17] → con số "FLOPs còn 6.9%/8.3%" của Video-LLM **không so được** với GFLOPs của CLIP-AR.

### 3.4 G2, G3 và ý tưởng gốc
- **G2 (training-free cho CLIP-AR dưới ZS/FS/B2N): còn mới cho CLIP-AR** [Diễn giải]. Mọi phương pháp Video-LLM ở đây đều training-free nên "training-free" tự nó không còn là điểm khác; nhưng chưa ai đo trên K400→UCF/HMDB ZS/FS/B2N. "Zero-shot" của DyTo (T5-11) nghĩa là MLLM huấn luyện ảnh dùng cho video, khác nghĩa ZS của CLIP-AR.
- **G3 (dư thừa theo độ sâu): mới một phần** [Diễn giải]. Đã có phân tích theo lớp cho encoder VLM và LLM: similarity frame kề giảm theo độ sâu (FrameFusion, abstract); attention CLIP hội tụ ở lớp giữa–cuối (VisionZip Sec. 4.1); lớp giữa nhìn vật thể, lớp sâu mang thông tin toàn cục (HiPrune, abstract); "information horizon" trong LLM (T5-07); lớp bắt đầu gộp tối ưu ~6 (EarlyTom Table 3); giảm >40% ở encoder thì sập (iLLaVA Sec. 4.9). Chưa có cho dư thừa *thời gian* trong CLIP-AR zero-shot.
- **Ý tưởng gốc (gộp temporal tiến trình training-free trong encoder): đã bị làm thêm một lần** bởi EarlyTom (CVPR 2026, cho Video-LLM/SigLIP). Phải trích dẫn và so sánh.

---

## 4. Hướng khả thi phát hiện

| # | Mô tả | Công trình gần nhất | Tính mới (1–5) | Khả thi T4 (1–5) · giờ GPU | Rủi ro chính |
|---|---|---|---|---|---|
| H1 | **Gộp frame trong encoder có bảo toàn ngữ cảnh cho TC-CLIP:** gộp/bỏ frame dư thừa từ lớp l (kiểu EarlyTom), nhưng seed token của frame bị loại vẫn vào context summarization để frame còn lại attend ở lớp sau; ablate cách đưa vào (trung bình / theo attention / không). | EarlyTom (T5-01), AOT (T5-02), TC-CLIP (L01) | 3 | 4 · ~20 giờ (≈10 cấu hình × UCF101 + HMDB51) [Giả thuyết] | Context tokens có thể mang ít thông tin frame bị cắt (TC-CLIP Table 7 theo note nhóm: chỉ TC, không WE, ở ZS 78.6 so với baseline 78.9); gộp ngây thơ có thể hại (AOT Table 4) |
| H2 | **Dùng lại tính toán theo thời gian trong encoder CLIP-AR (kiểu STC-Cacher):** frame tham chiếu mỗi N frame; token ít thay đổi dùng lại attention/MLP ở từng lớp; so với gộp kiểu EarlyTom và ToMe ở cùng throughput **đo thật**. | STC (T5-03), EarlyTom (T5-01) | 2–3 | 4 · ~10–15 giờ [Giả thuyết] | Overhead gather/scatter ăn hết lợi ích ở quy mô 16 × 197 token; STC cho thấy chỉ dùng lại attention thì sập |
| H3 | **Benchmark có kiểm soát (Alt-1/G3):** đưa tiêu chí Video-LLM (surprise/echo, uniqueness, dominant + contextual, cluster mean, random, uniform frame, hạ độ phân giải) vào CLIP-AR ở nhiều độ sâu, zero-shot + few-shot, đo FLOPs (fvcore) **và** latency T4. | Pollard & Wray (L06), "Are We Using the Right Benchmark" (T5-27), SimpleCluster (T5-34) | 2 | 5 · ~15–25 giờ [Giả thuyết] | Đóng góp thiên về phân tích (workshop) |

Cơ sở ước lượng giờ GPU [Giả thuyết]: training-free nên chỉ suy luận; một cấu hình × UCF101 (3 split, 2 view) ≈ 1–1.5 giờ T4 và HMDB51 ≈ 0.5 giờ nếu frame đã giải mã sẵn (giả định ~6–8 view/s ở FP16; số video test theo split chuẩn chưa đối chiếu với `project/dataset.md`). Giải mã video trên CPU Kaggle có thể là nút thắt → nên trích frame một lần rồi tái dùng.

---

## 5. Điểm reviewer/giám khảo hay tấn công + thí nghiệm phòng thủ

| Điểm tấn công | Nguồn | Thí nghiệm phòng thủ |
|---|---|---|
| FLOPs giảm nhưng latency/bộ nhớ không giảm (chọn token cần attention tường minh nên mất FlashAttention/SDPA) | [Forum] VisionZip #29 (2025-07-02), FastV #31 (2024-10-12) | Báo cáo wall-clock T4 có/không SDPA; chỉ tính attention tường minh ở lớp cần điểm (như cách sửa ở #31); đo cả pipeline gồm giải mã (quy tắc 7) |
| Không hơn random / không hơn hạ độ phân giải | [Paper] T5-07, T5-19, T5-27, L09 | Baseline bắt buộc: random token/frame drop cùng lớp, uniform 8 frame, giảm độ phân giải đầu vào, pooling; cùng FLOPs **và** cùng latency |
| Trùng ý tưởng / thiếu related work | [Forum] VisionZip #15 (2025-02-14) | Trích dẫn và so sánh EarlyTom, AOT, iLLaVA, VisionZip, PruMerge, STC; nêu rõ cơ chế khác |
| Quy ước FLOPs không thống nhất (chỉ LLM, tính tay) | [Forum] HoliTom #2 (2025-07-06), DyCoke #2 (2025-01-12) | Báo GFLOPs fvcore toàn encoder + context, ghi rõ 1 MAC = 1 FLOP |
| Tái lập chênh lệch do môi trường | [Forum] HoliTom #8 (2025-10-30, −2 điểm VideoMME); FastVID #3 (link code hỏng) | Tái lập baseline trước (E00x), cố định phiên bản/seed, báo mean ± std trên 3 split |
| Benchmark dễ che giấu lỗi cắt token | [Paper] Feather (T5-14), T5-27 | Thêm tập nhạy thời gian/chuyển động (HMDB51; phân tích theo lớp hành động) [Giả thuyết] |
| Attention thiên vị vị trí giữa các frame | [Paper] AdaTP (T5-30), Feather (T5-14) | Thống kê vị trí token được giữ; thêm thành phần đa dạng/độ phủ (HoloV T5-24, SimpleCluster T5-34) |
| Gộp ngây thơ tệ hơn không gộp | [Paper] AOT Table 4 | Ablation cách gộp (trung bình / theo attention / OT / không gộp) |
| Giảm quá mạnh trong encoder thì sập | [Paper] iLLaVA Sec. 4.9 | Quét tỉ lệ giảm × lớp bắt đầu, vẽ đường Pareto |

---

## 6. Danh sách [chưa xác minh]
- STTM (L14): vị trí gộp chính xác (trước LLM hay lớp LLM sớm).
- Trạng thái training-free: LLaVA-PruMerge (T5-10), KVTP (T5-13), LGTTP (T5-31), QuietPrune (T5-08, adapter có cần huấn luyện không).
- Vị trí cắt: DART (T5-17), HoloV (T5-24), HiPrune (T5-20, cắt ở đầu ra encoder hay không), VisionTrim (T5-37).
- Chi tiết dataset: DyTo (T5-11), Unified ST (T5-04), MeToM (T5-06), Right Problem (T5-19).
- Repo code chính thức: EarlyTom (chỉ có project page viridisgreen.github.io/EarlyTom), AOT (tyroneli.github.io/AOT), StreamingTOM (yige24.github.io/StreamingTOM), PruneVid.
- Điều kiện đo: STC (GPU, batch, precision), AOT (độ dài clip L, τ), EarlyTom (batch, precision, có tính giải mã không), iLLaVA (số frame, GPU).
- VisionZip: ablation có/không contextual tokens (phần bị cắt khi đọc); AOT: 35k ký tự cuối chưa đọc.
- Thành phần tác vụ hành động của MVBench.
- Review OpenReview của HoliTom, FlashVID, iLLaVA, SURGE, FLoC, LongVU, ViLAMP: không đọc được (challenge).
- Chưa quét: AAAI 2026, ACM MM 2025 (ví dụ các phương pháp streaming), ECCV 2026 (ECVA chưa có).
- 3 preprint (T5-34/35/36) chưa bình duyệt.

---

## 7. Trạng thái
- **Paper mới:** 37 (34 có venue bình duyệt đã mở trang chính thức: CVPR 2025/2026, ICCV 2025, NeurIPS 2025, ICLR 2026, ICML 2025, ACL/EMNLP 2025–2026; 3 preprint arXiv 2026). Chỉ tiêu ≥12: **đạt**.
- **Paper cũ xác minh lại:** 7/7 (L13–L19). **L18 HoliTom chốt venue = NeurIPS 2025 (Main Conference Track)**; L17 FastVID = NeurIPS 2025 (DOI 10.52202/085713-4118); L19 FastV = ECCV 2024 (DOI 10.1007/978-3-031-73004-7_2); L16 PruneVid = Findings ACL 2025.
- **Full text:** 5 (EarlyTom, AOT, STC, iLLaVA, VisionZip). Chỉ tiêu ≥3: **đạt**.
- **Forum:** 8 dòng (đều là GitHub issues). Chỉ tiêu ≥3: **đạt**; **chưa đa dạng nguồn**: OpenReview bị chặn bởi challenge, DBLP bị bot-check/429, HF Papers không lấy được thảo luận.
- **Ghi chú cho điều phối (ngoài phạm vi T5):** L09 LITE ("Principles of Visual Tokens for Efficient Video Understanding") đã có trên CVF là **ICCV 2025** (pp. 21254–21264), trong matrix đang ghi arXiv 2024.
