# Khảo sát toàn diện các hướng cho đề tài và cuộc thi (04/11/2026)

> **Đề tài:** Efficient Temporal Information Selection for Video Action Recognition (Progressive Temporal Token Pruning/Merging, đang thu hẹp về CLIP-video).
> **Cách làm:** 8 track khảo sát song song, mỗi track do một subagent thực hiện theo brief chung [`_brief_for_agents.md`](_brief_for_agents.md). Điều phối viên gộp, khử trùng, kiểm chứng tự động (arXiv API, Crossref, tải trang) và kiểm tra tay một số con số then chốt.
> **Nhãn:** **[Paper]** = paper gốc báo cáo (kèm Table/Fig) · **[Forum]** = thảo luận (link + ngày nằm trong `forum_insights.csv`) · **[Diễn giải]** = nhận xét của người tổng hợp · **[Giả thuyết]** = chưa kiểm chứng · `[chưa xác minh]` = chưa mở được nguồn gốc.
> **Mã L-id** trỏ tới dòng trong [`literature_additions.csv`](literature_additions.csv). Chi tiết từng track (nhật ký truy vấn, ghi chú full text, số liệu kèm Table) nằm ở `tracks/tN_notes.md`.
> **Lưu ý:** phần lớn nội dung do subagent đọc và ghi lại. Điều phối viên đã kiểm chứng tự động mọi URL (§2.3) và kiểm tra tay một số con số. Mọi số liệu vẫn phải được kiểm tra lại trước khi đưa vào báo cáo GVHD hoặc paper, theo quy tắc 1 và 3 trong `CLAUDE.md`.

---

## 1. Tóm tắt điều hành

**Quy mô:** 194 paper duy nhất, gồm 131 mới và 63 cũ đã xác minh lại; 188 paper đạt chuẩn uy tín. Có 53 paper đọc full text và 58 thảo luận forum. Máy đã đối chiếu 184/194 link khớp tiêu đề.

**Đe doạ tính mới lớn nhất:**
- Gộp frame tiến trình, training-free, bên trong encoder đã có ở **EarlyTom** (L67, CVPR'26, cho Video-LLM).
- **InTI** (L65, preprint) đã làm cho CLIP-AR nhưng có huấn luyện.
- Cơ chế bù thông tin của phần bị loại bằng token tóm tắt cũng đã phổ biến: **ResidualViT** (L66), **AOT** (L68), EViT, TCA.

**G1: mới một phần.**
- Phần chưa thấy ai làm: frame bị cắt ở lớp sâu vẫn góp seed vào context token dùng chung của TC-CLIP; training-free; đánh giá ZS/FS/B2N.
- Rủi ro 1, lợi ích nhỏ: fused token của EViT chỉ chênh ±0,1–0,2 điểm.
- Rủi ro 2, khó đo trên UCF101: CLIP chỉ với 1 frame đã đạt 69,8% ZS, và ActionCLIP 8 frame ≈ 16 frame.

**Top-3 [Diễn giải]:**
1. **G1 trong khung đánh giá kiểm soát static bias:** ngân sách ≤ 4 frame tương đương, thêm HMDB51 và temporal subset K400. So trực tiếp với EarlyTom, TempMe, ResidualViT, EViT.
2. **Benchmark training-free cho CLIP-AR** (ZS, B2N), kèm phân tích theo lớp và wall-clock thật. Rủi ro thấp, dùng chung hạ tầng với #1, là phương án dự phòng.
3. **Thoát sớm theo frame, training-free, cho CLIP ZS AR:** rẻ (≈ 3–6 giờ T4), chưa thấy ai làm.

**Cần sửa ngay:**
- Tiêu chí H2 gần như không đạt được trên UCF101.
- Tham chiếu của E011 (54,2) là số có WiSE-FT, trong khi config chạy wise_ft = 0. Số đúng là 53,7.

---

## 2. Quy trình tìm kiếm

### 2.1 Phạm vi, nguồn, thời gian
- **Ngày:** 04/11/2026. Đợt 1 chạy 13:10–13:46. Đợt 2 chạy 23:13–23:30 vì 4 track bị ngắt do hết quota API và phải tiếp tục sau.
- **Nguồn paper:**
  - Đã dùng: arXiv (abs/HTML/API), CVF Open Access, ACL Anthology, PMLR, NeurIPS proceedings, ECVA, iclr.cc, Crossref, OpenAlex, GitHub, Hugging Face (bản sao review).
  - Bị chặn: OpenReview (browser challenge, API trả 403/429). Semantic Scholar và DBLP trả 429.
- **Diễn đàn:** OpenReview (qua API tìm kiếm hoặc bản sao), GitHub issues, Reddit (bản snapshot). Không lấy được Zhihu.
- **Truy vấn:** mỗi track ghi đủ truy vấn, nguồn, ngày và số kết quả ở mục 1 của `tracks/tN_notes.md`.

### 2.2 Phễu sàng lọc theo track

| Track | Phạm vi | Số truy vấn | Kết quả đã xem (≈) | Qua sàng lọc (≈) | Dòng CSV | Mới | Full text | Forum |
|---|---|---|---|---|---|---|---|---|
| T1 | Token pruning/merging cho video transformer (AR) | 20 | 441 | 67 | 27 | 18 | 9 | 9 |
| T2 | Giảm temporal token trong CLIP-video / video-text | 16 | 441 | 68 | 23 | 21 | 7 | 6 |
| T3 | Mô hình CLIP-video cho AR (ZS/FS/B2N) + chi phí | 21 | 491 | 98 | 34 | 20 | 10 | 15 |
| T4 | Token reduction cho image ViT, giữ thông tin token bị loại | 32 | 315 | 38 | 29 | 23 | 4 | 11 |
| T5 | Nén visual token cho Video-LLM | 13 | 690 | 70 | 44 | 37 | 5 | 8 |
| T6 | Chọn frame, early exit, adaptive computation | 34 | 423 | 48 | 28 | 21 | 8 | 7 |
| T7 | Phương pháp luận đánh giá; xác minh backbone/dataset | 29 | 176 | 53 | 36 | 15 | 12 | 11 |
| T8 | Cuộc thi & venue | ~6 nhóm | ~275 trang web | – | – | – | – | 5 |
| **Tổng** | | **165 (+T8)** | **≈ 2.980** | **≈ 440** | **221** | **155 (thô)** | **55 (thô)** | **72 (thô)** |

```mermaid
flowchart LR
    A["≈ 2.980 kết quả đã xem<br/>165 truy vấn, 7 track"] --> B["≈ 440 qua sàng lọc"]
    B --> C["221 dòng CSV"]
    C --> D["194 paper duy nhất<br/>(21 nhóm trùng giữa track)"]
    D --> E["188 đạt chuẩn uy tín"]
    D --> F["131 mới · 63 cũ xác minh lại"]
    D --> G["53 đọc full text"]
```

Cách tính các con số [Diễn giải]:
- Cột "đã xem" và "qua sàng lọc" là tổng từ nhật ký của từng track. Một số track ghi số xấp xỉ (~), nên đây là con số gần đúng.
- Số paper duy nhất và số đạt chuẩn được tính bằng script gộp, khử trùng theo arXiv ID và tiêu đề chuẩn hoá.

### 2.3 Kiểm chứng tự động của điều phối viên
| Kiểm tra | Kết quả |
|---|---|
| Tiêu đề qua arXiv API (86 dòng có arXiv ID) | **84/86 khớp**. 2 dòng lệch là do đổi tên chính thức: L47 ActionCLIP (bản TNNLS đổi tên) và L120 EZ-CLIP → T2L |
| Tải trang và tìm tiêu đề trong HTML (108 dòng không phải arXiv) | 84 khớp. 24 dòng không đọc được tự động: 14 DOI (Springer/IEEE/ACM chặn bot) và 10 OpenReview (render bằng JS/challenge) |
| 14 DOI qua Crossref | **14/14 khớp** tiêu đề và venue |
| 10 link OpenReview | Không kiểm được bằng máy. Cột `verified` ghi agent đã đối chiếu qua iclr.cc, NeurIPS hoặc PMLR. Riêng SURGE (L102, ICLR 2026), điều phối viên đã tự xác nhận trên proceedings.iclr.cc |
| Kiểm tra tay | SLLM (L64) Table 4 khớp nguyên văn: ActionCLIP ZS UCF101 70,75 (8f) và 70,44 (16f); HMDB51 48,80 và 48,96. EarlyTom (L67) được xác nhận là CVPR 2026 (có supplemental trên CVF) |
| Schema CSV / forum | Không lỗi schema. 58/58 dòng forum có URL và ngày |

### 2.4 Giới hạn độ phủ (thành thật)
- Phần lớn **review OpenReview không đọc được**: rebuttal và meta-review của TempMe, review của ToMe, RLT, VTM, EViT (chỉ có phản hồi tác giả).
- **"Cited by" chưa quét đủ** vì Semantic Scholar, OpenAlex và DBLP trả 429. Có thể còn sót preprint 2025–2026 trích dẫn TC-CLIP, TempMe hoặc vid-TLDR.
- **Chưa quét có hệ thống** AAAI 2026, ACM MM 2025, ECCV 2026; TCSVT/TMM/TIP chỉ quét rải rác.
- Diễn đàn **lệch về GitHub** (37/58 dòng). Chỉ có 2 dòng Reddit và không có Zhihu.

---

## 3. `literature_additions.csv`

- **File:** [`literature_additions.csv`](literature_additions.csv). Cột đúng thứ tự brief; 194 dòng gồm:
  - L01–L63: 63 dòng cũ, giữ id, cập nhật cột `verified`, venue và năm.
  - L64–L194: 131 dòng mới.
- **Truy vết:** [`_merge_audit.csv`](_merge_audit.csv) map id cuối về id tạm của từng track (TN-xx). Số liệu gộp nằm ở `_merge_stats.json`, kết quả kiểm arXiv ở `_arxiv_check.json`.
- **131 paper mới:**
  - Theo năm: 2026: 31 · 2025: 44 · 2024: 20 · 2023: 20 · ≤ 2022: 16.
  - Theo nhóm: C-videoLLM 26 · C-merge 22 · E-eval 18 (+5 dòng ghép) · A-VLM 17 · C-prune 15 · C-select 11 · B-frame 8 · C-adaptive 7 · A-transformer 2.
  - Theo ưu tiên: P0 5 · P1 49 · P2 50 · P3 27.
- **Chuẩn uy tín:**
  - Paper mới: 115 bình duyệt + 13 preprint 2025–2026 = 128 đạt.
  - 3 paper mới không tính: InTI (L65) và VidTFS (L143) là arXiv 2024; T2L (L120) đăng ở TMLR, ngoài danh sách. Vẫn giữ cả 3 vì liên quan trực tiếp.
  - 63 paper cũ có 60 đạt. Không tính L25 PPT (chỉ có bản arXiv) và 2 báo cáo dataset L60, L61.
- **P0 mới:** SLLM (L64), InTI (L65), ResidualViT (L66), EarlyTom (L67), AOT (L68), cùng với các P0 cũ L01–L06, L49, L60.

**Đính chính cho `literature_matrix.csv`.** Mình chưa ghi đè file này; nhóm duyệt rồi gộp.

| id | Hiện ghi | Đính chính | Nguồn |
|---|---|---|---|
| L09 LITE | arXiv 2024 | **ICCV 2025** (pp. 21254–21264) | CVF (T1, T5, T7) |
| L10 STTM | 2023/2024, training-free | **2024** (TOMM 20(4), Art. 120). Thực tế là meta-token **có học, cần fine-tune** | Crossref + PDF tác giả (T1) |
| L16 PruneVid | ACL Findings | Findings of ACL 2025 (xác nhận) | T5 |
| L17 FastVID | NeurIPS | NeurIPS 2025 (DOI 10.52202/085713-4118) | T5 |
| L18 HoliTom | arXiv | **NeurIPS 2025** (Main) | T5 |
| L19 FastV | ECCV | ECCV 2024 (DOI 10.1007/978-3-031-73004-7_2) | T5 |
| L22 AdaViT | chưa xác minh | **CVPR 2022** (pp. 12309–12318) | CVF (T4) |
| L25 PPT | arXiv | **Không tìm thấy venue bình duyệt** (chỉ arXiv 2023) | T4 |
| L32 AR-Net | chưa xác minh | **ECCV 2020** (DOI 10.1007/978-3-030-58571-6_6) | ECVA + Crossref (T6) |
| L34 TSN / L39 TimeSformer / L44 VideoMAE / L45 UniFormer | partial | ECCV 2016 / ICML 2021 / NeurIPS 2022 / ICLR 2022 | T7 |
| L47 ActionCLIP / L51 / L52 / L54 / L56 / L58 | partial | TNNLS 2025 / NeurIPS 2022 / ICLR 2023 / ICML 2023 / ICLR 2024 / AAAI 2023 | T3 |
| L62 HMDB | partial (số clip) | Trang chính thức ghi **6.849** clip; nhiều paper dùng **6.766**. Vẫn partial vì chưa mở PDF ICCV 2011 | T7 |

---

## 4. `forum_insights.csv`

- **File:** [`forum_insights.csv`](forum_insights.csv), gồm 58 dòng duy nhất.
  - Theo nguồn: GitHub 37 · OpenReview 14 · Reddit 2 · khác 5 (iclr.cc, NeurIPS, báo chí về cuộc thi).
  - Theo loại: reproduction_issue 21 · reviewer_critique 15 · practitioner_tip 14 · other 8.
- **Các insight tác động trực tiếp tới thiết kế thí nghiệm:**

| Insight | Nguồn [Forum] | Hệ quả cho nhóm |
|---|---|---|
| Tính cả nạp/tiền xử lý dữ liệu thì ToMe không làm tổng thời gian nhanh hơn. Đo sai nếu không gọi `torch.cuda.synchronize()` | ToMe #39 (2024-05-10), #35 | Báo cáo cả model-only lẫn end-to-end (có giải mã) |
| Ở batch 1, EViT và DynamicViT chậm hơn ViT; tốc độ do số phép tính tuần tự quyết định chứ không phải FLOPs | EViT #5 (2022-03-20), DynamicViT #30 (2023-03-13) | Đo ở batch 1 **và** batch lớn |
| Chọn token bằng attention tường minh làm mất FlashAttention/SDPA, có trường hợp không tăng tốc thật | VisionZip #29 (2025-07-02), FastV #31 (2024-10-12) | Seed của TC-CLIP chọn bằng [CLS]-attention, nên phải kiểm backend attention |
| Script AR của vid-TLDR chưa công bố; baseline ToMe trong paper dùng lịch khác. Chạy cùng lịch, ToMe đạt R@1 49,9 so với 47,0 trong paper | vid-TLDR #2 (2025-03-03), #3 (2025-02-19) | Tự cài lại vid-TLDR; mọi phương pháp dùng cùng lịch và cùng GFLOPs |
| TempMe bị chấm 6/6/6 (một reviewer nâng 5→6). Phê bình: tính mới so với ToMe, chỉ báo GFLOPs, số frame tuỳ tiện, chưa chứng minh tổng quát ngoài retrieval | OpenReview TempMe (qua bản sao HF, 2024-11) | Chuẩn bị sẵn các phản biện này cho G1 |
| ViFi-CLIP đo FLOPs bằng fvcore; TP = 50 lượt warm-up + 30 lượt đo, FP32, tính cả hai encoder | ViFi-CLIP #18 (2024-02-21; người hỏi là tác giả TC-CLIP) | Dùng đúng quy trình này để so khớp TC-CLIP Table 6 |
| Link checkpoint ZS K400 của ViFi-CLIP từng 404; link SharePoint mới (21/05/2026) chưa kiểm | ViFi-CLIP #26 | Rủi ro cho E012 |
| TC-CLIP: tác giả dùng 4×V100; tái lập trên 2×RTX 4090 bị treo; Apex là import bắt buộc | TC-CLIP #3, #8, INSTALL | Rủi ro môi trường cho E001 |
| Reviewer đòi so với "cấu hình uniform tốt nhất", không chỉ uniform cùng số frame | Frame-Voyager review (2024-11-01) | Vẽ cả đường uniform-K trên trục GFLOPs |
| AC buộc MoTE so với FROSTER: "will influence the final decision" | MoTE (NeurIPS'24) AC (2024-08-10) | Bảng ZS phải có BDC-CLIP, MoTE, Open-MeDe |
| HoliTom/DyCoke chỉ tính FLOPs của LLM, không tính vision encoder | HoliTom #2, DyCoke #2 | Không so con số FLOPs của Video-LLM với GFLOPs của CLIP-AR |
| Tái lập AKS thấp hơn paper, có người thấp hơn cả uniform | AKS #29 (2025-08-20) | Bộ chọn frame phức tạp chưa chắc thắng uniform |

---

## 5. Phân tích tính mới G1 / G2 / G3

**Ý tưởng gốc** (progressive temporal token pruning/merging): **đã bị làm nhiều lần** [Diễn giải].
- STA (L04): cắt tiến trình cho AR.
- TempMe (L02): gộp frame→clip ở lớp 9–11 CLIP, cho retrieval, có LoRA.
- InTI (L65): gộp cặp frame kề sau block 5 và 7 của CLIP ViT-B (16→8→4 frame), cho AR, có huấn luyện. Kết quả: −35% GFLOPs, K400 83,4 → 84,1 [Paper, Table 1].
- EarlyTom (L67): gộp frame training-free trong encoder SigLIP, từ lớp ~6 [Paper, Table 3].

### 5.1 G1: giảm temporal token có tương tác với context token của TC-CLIP

| Công trình gần nhất | Giống G1 | Khác G1 |
|---|---|---|
| [ResidualViT](https://arxiv.org/abs/2509.13255) (L66, preprint 2025) | CLIP đóng băng. Frame không phải khoá bỏ tới 85% token, **1 residual token** từ frame khoá bù phần bị loại. Có ZS K400 [Paper] | Giảm ở **đầu vào**, theo cặp I→P, phải distill tokenizer. ViT-B/32, 3–7 frame. Ở cùng số frame thua CLIP 0,8–3,3 điểm (Table 14). Batch ≤ 8 không nhanh hơn ViT thường (Fig. 15). Tác giả nói "kém phù hợp cho AR lấy mẫu thưa" [Paper] |
| [EarlyTom](https://arxiv.org/abs/2605.30010) (L67, CVPR'26) | Gộp frame **training-free bên trong encoder**, phân đoạn thích ứng theo độ tương đồng [Paper] | Cho Video-LLM (SigLIP); không có context token liên frame; không AR [Paper] |
| [AOT](https://arxiv.org/abs/2603.01400) (L68, CVPR'26) | Giữ ngữ cảnh của token/frame bị loại vào anchor bằng optimal transport [Paper] | Đặt trước LLM, không trong encoder. Table 4: gộp ngây thơ 52,4 **tệ hơn** không gộp 56,4 [Paper] |
| [TempMe](https://arxiv.org/abs/2409.01156) (L02, ICLR'25) | Khi gộp patch thành clip vẫn **giữ [CLS] của từng frame**, đặc trưng video = trung bình 12 [CLS] [Code, đọc bởi T2] | LoRA; retrieval; lớp 9–11 cố định [Paper] |
| [MC-ViT](https://arxiv.org/abs/2402.05861) (L84, ICML'24) | Memory k-means từ đoạn trước được nối vào K,V, giống context infusion [Paper] | Xử lý mọi frame theo đoạn, không cắt theo lớp; cần fine-tune [Paper] |
| EViT (L21), SPViT (L132), Evo-ViT (L24), Frequency-aware (L87), Token Cropr (L95) | Gom token bị loại vào token tóm tắt / package / DC token, hoặc tái kích hoạt ở lớp sau [Paper] | Chỉ ảnh, trục không gian, tạo token mới, cần train. EViT Table 2: fusion so với bỏ thẳng chỉ +0,1 / −0,2 / +0,1 [Paper] |

**Kết luận: mới một phần** [Diễn giải; T1, T2, T3, T4, T5 đều đi tới cùng kết luận].
- Khái niệm "giữ thông tin phần bị loại" **không mới**.
- Phần chưa thấy ai làm trong phạm vi khảo sát gồm ba điểm:
  - (a) Đơn vị là **cả frame**, cắt ở **lớp sâu** trong CLIP-video.
  - (b) Kênh giữ thông tin là **context token đã có sẵn, dùng chung, được tính lại ở mỗi lớp** của TC-CLIP; các frame còn lại tiếp tục attend tới kênh này.
  - (c) Training-free, đánh giá trên ZS/FS/B2N UCF101/HMDB51.

**Cách phát biểu đóng góp an toàn** [Diễn giải]: *"Chúng tôi nghiên cứu liệu các context token dùng chung của TC-CLIP có giúp mô hình CLIP-video chịu được việc cắt/gộp frame ở lớp sâu mà không cần huấn luyện hay không. Chúng tôi đề xuất context-carried frame reduction, trong đó seed token của frame bị loại vẫn ở lại trong bể context, và so sánh có kiểm soát với các cách bù khác (giữ [CLS], residual token, fused token, chèn lại ở block cuối) ở cùng GFLOPs và cùng throughput đo thật."*
- Không dùng cụm "đầu tiên" trừ khi đã quét đủ "cited by".
- Phải trích dẫn EarlyTom, AOT, ResidualViT, InTI, TempMe, MC-ViT, EViT, SPViT ngay ở phần mở đầu.

### 5.2 G2: giảm temporal token training-free cho CLIP-AR dưới ZS/FS/B2N

| Công trình gần nhất | Giống | Khác |
|---|---|---|
| [vid-TLDR](https://arxiv.org/abs/2403.13347) (L03, CVPR'24) | Training-free. Có 1 bảng ViFi-CLIP B2N UCF101: HM 78,3 → 74,7 ở 279 GFLOPs; novel 67,7 → 63,2 [Paper, Table 6, theo T1] | Gộp trong 4 block đầu, không tường minh theo thời gian; không ZS K400→UCF/HMDB; script AR chưa công bố [Forum] |
| [TCA](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_Is_Less_More_Exploring_Token_Condensation_as_Training-free_Test-time_Adaptation_ICCV_2025_paper.html) (L88, ICCV'25) | Training-free; cắt và gộp token cho CLIP zero-shot; dùng anchor token [Paper] | Chỉ ảnh đơn. "UCF101" trong TCA nhiều khả năng là bản ảnh `[chưa xác minh]` |
| [DyTo](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Beyond_Training_Dynamic_Token_Merging_for_Zero-Shot_Video_Understanding_ICCV_2025_paper.html) (L150, ICCV'25) | Chọn frame + bipartite merging training-free, "zero-shot" [Paper] | MLLM/QA; "zero-shot" ở đây khác nghĩa ZS của CLIP-AR [Diễn giải] |
| InTI (L65), ResidualViT (L66) | Giảm temporal token trong CLIP cho AR / ZS K400 [Paper] | InTI có huấn luyện, supervised; ResidualViT phải distill, chỉ K400 [Paper] |
| MaMe (L92, CVPR'26 Findings) | Training-free, có đo tốc độ thật [Paper] | Table 3: ToMe trên CLIP-L/14 zero-shot (ảnh) mất 4,3 điểm [Paper] |

**Kết luận: mới một phần, khoảng trống hẹp ở mức giao thức** [Diễn giải].
- Chưa thấy công trình nào kết hợp đủ: training-free + trục thời gian bên trong CLIP-AR + ZS/FS/B2N + UCF101/HMDB51.
- Rào cản tính mới thấp, nên phải có insight đi kèm. Ví dụ: lớp novel bị hại nhiều hơn base hay không; xếp hạng phương pháp có đảo khi đổi từ FLOPs sang wall-clock hay không.

**Phát biểu an toàn:** *"Đánh giá có kiểm soát ảnh hưởng của giảm temporal token training-free lên khả năng zero-shot và tổng quát sang lớp novel của CLIP-AR, có đối chứng static bias và throughput đo thật."*

### 5.3 G3: dư thừa giữa frame theo độ sâu lớp trong CLIP-video

| Công trình gần nhất | Nội dung liên quan |
|---|---|
| Pollard & Wray (L06, CVPRW'25) | Lịch gộp hằng/giảm/tăng theo lớp trên TimeSformer, Motionformer, VideoMAE, ViViT (không CLIP, 1 view). Gộp trong frame ở mô hình divided làm SSv2 giảm từ 50,66 xuống 25,11 [Paper, Table 1] |
| Kowal et al. (L163, CVPR'22) | Đếm static/dynamic theo lớp cho TimeSformer/MViT (không CLIP, không pruning) [Paper] |
| Max-Pooling (L118, CVPRW'25) | Pooling xuyên frame hiệu quả nhất ở **lớp muộn** trong CLIP [Paper, Table 6–7] |
| EarlyTom (L67) Table 3 · InTI (L65) Table 1 · TempMe (L02) Fig. 5a | Lớp bắt đầu gộp tốt nhất ~6 (Video-LLM); gộp muộn ít hại hơn; gộp sớm hơn lớp 9 hại retrieval [Paper] |
| PPT (L25) và ToFu (L85) | Kết luận **ngược nhau** về thứ tự cắt/gộp theo độ sâu (trên ảnh) [Paper] |
| Test-time registers (L111, NeurIPS'25) | OpenCLIP B/16: outlier sau MLP lớp 6, attention sink sau đó [Paper, Fig. 2]. Chưa xác minh cho OpenAI CLIP B/16 fine-tune K400 |

**Kết luận: mới một phần** cho dạng phân tích trên CLIP-AR ZS, chưa ai đo [Diễn giải]. Giá trị chính là làm động lực cho G1 và ra quy tắc chọn lớp; đứng riêng thì hợp workshop.

**Phát biểu an toàn:** *"Đo dư thừa giữa frame theo độ sâu trong CLIP-AR (có và không có context token) và liên hệ với mức rơi ZS khi giảm frame ở lớp đó."*

---

## 6. Ma trận mọi hướng khả thi

**Thang chấm** [Diễn giải]:
- **Tính mới (1–5):**
  - 1 = đã có công trình gần như y hệt;
  - 2 = chỉ khác domain hoặc giao thức nhỏ;
  - 3 = mới một phần (tổ hợp hoặc kênh mới, có công trình gần);
  - 4 = cơ chế mới, công trình gần chỉ chung ý tưởng;
  - 5 = chưa thấy công trình gần.
- **Khả thi trên GPU miễn phí (1–5):**
  - 5 = chỉ suy luận, ≤ 10 giờ GPU, sửa code ít;
  - 4 = chỉ suy luận, 10–30 giờ, hoặc sửa forward vừa phải;
  - 3 = sửa sâu forward TC-CLIP, hoặc 30–60 giờ;
  - 2 = cần fine-tune nhẹ;
  - 1 = cần train trên K400.
- **Phù hợp cuộc thi (1–5):** chấm theo rubric Euréka (tính mới 30, ứng dụng 15) và giải Bộ (kết quả 40, công bố 10), xem §8.
- **Giờ GPU T4 [Giả thuyết]:** suy từ `project/compute_budget.md` (TC-CLIP ZS UCF101 split 1 × 2 view ≈ 0,5–1 giờ). Từ đó:
  - 1 cấu hình chạy đủ UCF101 + HMDB51 × 3 split ≈ 2–4 giờ;
  - 1 cấu hình trên dev1000, 1 view ≈ 4–8 phút.
  - Chưa đo.
- **"Thời gian tới kết quả đầu tiên"** tính từ lúc đã tái lập baseline (E002/E012), vì theo quy tắc 5 chưa được viết code phương pháp trước đó.

| # | Hướng | Mô tả (1–2 câu) | Công trình gần nhất | Tính mới | Khả thi (giờ T4) | Rủi ro chính | Tới kết quả đầu | Hợp cuộc thi |
|---|---|---|---|---|---|---|---|---|
| 0 | Ý tưởng gốc | Cắt/gộp temporal token tiến trình, phát biểu nguyên trạng | STA, TempMe, InTI, EarlyTom | 1 | 4 | Bị coi là đã có | – | 1 |
| 1 | **G1** – context-carried frame reduction (A+) | Cắt/gộp frame từ lớp l ∈ {4,6,8,10} trong TC-CLIP, seed của frame bị loại vẫn ở bể context; so với 6 cách bù khác | ResidualViT, EarlyTom, AOT, TempMe, EViT | 3 | 3 (≈ 15–45 h) | Lợi ích trong nhiễu; context cũ lệch phân phối; overhead TC ăn mất tốc độ (TC-CLIP đã chậm hơn ViFi-CLIP 37%) | 2–3 tuần | 4 |
| 2 | **G2** – training-free trên CLIP-AR ZS/FS/B2N | Áp các phương pháp giảm temporal token có sẵn lên checkpoint CLIP-AR, đo tác động lên base/novel | vid-TLDR, TCA, DyTo | 3 | 5 (≈ 10–20 h) | Bị xem là "áp dụng"; cần insight | 1–2 tuần | 3 |
| 3 | **G3** – phân tích dư thừa theo lớp | Cosine CLS/patch giữa frame kề theo từng lớp (ViFi-CLIP vs TC-CLIP), tương quan với mức rơi ZS khi giảm ở lớp đó | Pollard & Wray, Kowal, Max-Pooling | 3 | 5 (≈ 3–8 h) | Kết quả "hiển nhiên" | ~1 tuần (E004 đã có trong roadmap) | 2 |
| 4 | **Alt-1** – benchmark có kiểm soát, wall-clock trung thực | Mọi phương pháp ở cùng GFLOPs; đo FLOPs bằng fvcore + FlopCounterMode; throughput batch 1/max, model-only và end-to-end | LITE, Haurum ICCVW'23, Efficiency Misnomer | 2 | 4 (≈ 20–35 h) | Tính mới thấp, hợp workshop | 2–3 tuần | 3 |
| 5 | **Alt-2** – giảm overhead của TC-CLIP | Chọn seed không dùng attention (kiểu Representation Shift) để chạy được SDPA; ít lớp TC hơn; k thích ứng | Representation Shift, TC-CLIP§ (291 GFLOPs/TP 34) | 2 | 4 (≈ 5–12 h) | TC-CLIP§ đã làm một phần; T4 (Turing) có thể không có kernel FlashAttention-2 `[chưa xác minh]` | 1–2 tuần | 2 |
| 6 | **Alt-3** – chọn frame đầu vào, tính cả chi phí bộ chọn | Uniform / random / k-medoids [CLS] / MaxInfo / text–frame top-K trên đường Top-1–GFLOPs–throughput, cộng cả chi phí bộ chọn | SOSampler, BOLT, MaxInfo, EMNLP-F'23 | 2 | 5 (≈ 2–5 h) | Uniform thắng (vẫn là kết quả cho H0) | ~1 tuần | 3 |
| 7 | **N1** – thoát sớm theo frame, training-free | Xử lý 1→2→4→8→16 frame lồng nhau, dừng khi margin/entropy zero-shot vượt ngưỡng (hiệu chỉnh trên dev, không trên test) | FrameExit (có học), AdaFocus V2 conditional-exit | 3 | 5 (≈ 3–6 h) | UCF101 thoát ở 1–2 frame, dễ bị quy cho static bias | 3–5 ngày | 3 |
| 8 | **N2** – frame bị bỏ chỉ chạy lớp nông để nuôi context | Frame bị bỏ chạy L lớp đầu để sinh seed cho context rồi dừng; frame giữ lại chạy đủ 12 lớp (biến thể của G1) | TC-CLIP, SLLM, Eventful, InTI | 3–4 | 3 (≈ 6–10 h + code) | Lệch phân phối train/test (Eventful-ViViT −10% khi không fine-tune) | 2–3 tuần | 4 |
| 9 | **N3** – giao thức kiểm soát static bias | UCF101-hard (mẫu mà CLIP 1 frame đoán sai), temporal subset K400 (32 lớp), tập con UCF không trùng lớp K400 | Only Time Can Tell, RESOUND, Brattoli CVPR'20 | 3 | 4 (≈ 10–20 h) | Video K400 val có thể đã mất; tập hard quá nhỏ | 1–2 tuần | 3 |
| 10 | **N4** – tái dùng tính toán theo thời gian, training-free | Token ít thay đổi dùng lại QKV/FFN của frame tham chiếu (kiểu STC-Cacher/Déjà Vu), có compaction | STC (L100), Déjà Vu (L81), Eventful | 2–3 | 3 (≈ 10–15 h + nhiều giờ kỹ thuật) | Không compaction thì FLOPs giảm mà latency không giảm | 3–4 tuần | 2 |
| 11 | **N5** – kiểm tra attention sink trong TC-CLIP | Đo norm token và attention [CLS] theo lớp; nếu có outlier thì loại khỏi seed selection | Registers (L109), test-time registers (L111) | 2 | 5 (≈ 3–5 h) | Có thể không có outlier, chỉ ra kết quả âm tính | 2–3 ngày | 1 |
| 12 | **N6** – nhiều frame + giảm vs ít frame ở cùng GFLOPs | 32f + gộp thời gian so với 8/16f không gộp, cho ZS CLIP-AR | TempMe Table 16, ResidualViT Table 14 | 2 | 5 (≈ 3–5 h) | Chỉ xác nhận điều đã biết | 3–5 ngày | 2 |
| 13 | **N7** – chọn theo codec/motion vector, training-free | Dùng motion vector của luồng nén làm điểm rẻ để chọn frame/token | ResidualViT, codec-guided (L192, preprint 2026), MeToM | 2 | 3 (≈ 5–8 h + thư viện giải mã) | Đã có cho Video-LLM; phụ thuộc thư viện | ~2 tuần | 3 |

```mermaid
quadrantChart
    title Tính mới so với khả thi trên GPU miễn phí
    x-axis Khả thi thấp --> Khả thi cao
    y-axis Tính mới thấp --> Tính mới cao
    quadrant-1 Ưu tiên
    quadrant-2 Mới nhưng tốn công
    quadrant-3 Tránh
    quadrant-4 Nhanh, ít mới
    G1: [0.50, 0.52]
    N2: [0.52, 0.64]
    G2: [0.96, 0.50]
    G3: [0.90, 0.45]
    N1: [0.84, 0.55]
    N3: [0.74, 0.48]
    Alt1: [0.74, 0.27]
    Alt2: [0.70, 0.22]
    Alt3: [0.95, 0.24]
    N4: [0.48, 0.37]
    N5: [0.88, 0.18]
    N6: [0.92, 0.30]
    N7: [0.44, 0.25]
    Goc: [0.75, 0.04]
```

---

## 7. Những điểm giám khảo/reviewer sẽ tấn công và thí nghiệm phòng thủ

| # | Điểm tấn công | Bằng chứng | Thí nghiệm phòng thủ |
|---|---|---|---|
| 1 | **FLOPs giảm nhưng không nhanh hơn** | [Paper] Chính TC-CLIP tăng 6,7% FLOPs nhưng giảm 37% throughput (Table 6). Cropr Table 1: K-Medoids 0,31k và ATS 0,49k so với 0,86k im/s của mô hình không cắt. MaMe Table 6: ToMe chỉ tăng 13,24 → 14,06 video/s. Wen et al. (L115) Table 7: nhiều hơn 2,8% FLOPs nhưng chậm hơn 26,8%. ResidualViT Fig. 15: batch ≤ 8 không nhanh hơn. [Forum] ToMe #39, DynamicViT #30 | Checklist đo ở §9.4: batch 1 và batch tối đa, model-only và end-to-end, warm-up, synchronize, backend attention |
| 2 | **Không hơn random** | [Paper] LITE (L09) abstract: *"most methods do not outperform the baseline of randomly discarding tokens"* (SSv2/VideoMAE); Table 4: random ngang STA/ToMe. TS2-Net (L140) Table 3: chọn ngẫu nhiên 4 token 46,4 > dùng tất cả 50 token 45,8. Haurum (L108): Top-K là baseline rất mạnh | Random frame/token drop cùng lịch, ≥ 3 seed, báo mean ± std |
| 3 | **Không hơn dùng ít frame hơn (H0)** | [Paper] SLLM (L64) Table 4: ActionCLIP ZS UCF101 70,75 (8f) và 70,44 (16f). TP-CLIP (L72) Table 10: UCF101 77,1 / 81,1 / 81,0 / 81,2 ở 4/8/16/32 frame (backbone mơ hồ). SMS (L77) Table 2: UCF101 supervised (TSN), 3 frame 90,65 so với 8 frame 90,70 mAP | Đường uniform-K (K ∈ {1,2,4,6,8,12,16}) trên trục GFLOPs; so ở ngân sách ≤ 4 frame tương đương |
| 4 | **UCF101 thiên ngoại cảnh** | [Paper] RESOUND (L116) Table 1: UCF101 thiên mạnh nhất về biểu diễn ngoại cảnh. Choi et al. (L105): đặc trưng Places365 + linear đạt 59,7%. CLIP (L74) Table 11: ViT-B/16 với 1 frame giữa đạt 69,8% ZS | HMDB51 + temporal subset K400 (TC-CLIP supp. Table 16 đã dùng) + mốc CLIP 1 frame |
| 5 | **"Đã có rồi"** | EarlyTom, InTI, ResidualViT, AOT, TempMe, EViT (§5.1). [Forum] Reviewer TempMe phê bình "tính mới so với ToMe" | Bảng định vị trong related work; so trực tiếp với các cách bù khác ở cùng GFLOPs |
| 6 | **Baseline không công bằng** | [Forum] vid-TLDR #3: ToMe chạy cùng lịch đạt R@1 49,9 so với 47,0 trong paper | Cùng lịch/ngân sách theo lớp; chọn siêu tham số trên dev1000, không chọn trên test |
| 7 | **Lợi ích đến từ LLM/WE chứ không từ phương pháp** | [Forum] reviewer EZ-CLIP, FROSTER. [Paper] TC-CLIP Table 2: không WE 80,4 / WE 82,9 / WE+LLM 85,4 (UCF101) | Cố định và báo cáo `wise_ft`; tách các chế độ không WE / WE / LLM |
| 8 | **Giao thức không khớp** | [Paper] BDC-CLIP (L70) và SimVA (L73) tái lập TC-CLIP được 83,0 / 56,8, cao hơn paper gốc 80,4 / 53,7. Cùng ViFi-CLIP mà TP là 71,1 trên A100 (paper gốc) và 38 trên A6000 (TC-CLIP) | Ghi đủ frame × view × WE × LLM × backbone; tự đo lại mọi baseline trên cùng GPU |
| 9 | **"Zero-shot" nhưng trùng lớp K400 → UCF101** | [Paper] Brattoli et al. (L162, CVPR'20) | Báo cáo thêm tập con UCF/HMDB không trùng lớp với K400 |
| 10 | **Mức cải thiện nằm trong nhiễu** | [Forum] reviewer EViT (2021-11-21), reviewer TempMe. [Paper] EViT Table 2 ±0,1–0,2 | 3 split mean ± std; kiểm định cặp theo video |
| 11 | **Gộp ngây thơ có hại; giảm mạnh trong encoder thì sập** | [Paper] AOT (L68) Table 4: 52,4 < 56,4. iLLaVA (L91) §4.9: giảm > 40% trong encoder thì sập | Ablation quy tắc gộp (trung bình / theo attention / không gộp); quét tỉ lệ × lớp, vẽ đường Pareto |
| 12 | **Quy ước FLOPs mơ hồ / đếm thiếu** | [Paper: mã nguồn fvcore] fvcore đếm 1 fused multiply-add = 1 FLOP và **không có handler cho SDPA**. PyTorch FlopCounterMode = 2 × fvcore | Ghi rõ "fvcore, 1 MAC = 1 FLOP"; in `unsupported_ops()`; đối chiếu bằng FlopCounterMode |
| 13 | **Không tái lập được** | [Forum] vid-TLDR #2, TempMe #1/#2/#4, TC-CLIP #8 | Công bố code, config, file dự đoán thô (quy tắc 3); checkpoint công khai |
| 14 | **Thiếu SOTA gần nhất** | [Forum] AC của MoTE. [Paper] BDC-CLIP ZS 86,9 / 60,7 | Bảng ZS có BDC-CLIP, MoTE, Open-MeDe, STDD, FROSTER, OST |
| 15 | **(Giám khảo Euréka) không thấy giá trị của "token"** | [Diễn giải từ T8] Giải Nhất CNTT Euréka 2022–2025 chủ yếu là hệ thống chạy được, có bối cảnh ứng dụng | Demo tốc độ trên T4 / video giao thông Việt Nam; nêu rõ "chạy trên GPU phổ thông, không cần huấn luyện lại" |

---

## 8. Cuộc thi

Nguồn: [`tracks/t8_competition.md`](tracks/t8_competition.md). Mọi URL trong file đó truy cập ngày 04/11/2026; mốc 2027 là **[Giả thuyết]** suy từ chu kỳ 2026.

**Cuộc thi và venue khả thi, theo thứ tự thời gian:**

| Mốc | Cuộc thi / venue | Trạng thái | Ghi chú |
|---|---|---|---|
| **15/12/2026** | **Đề tài NCKH-SV cấp trường UIT, đợt 2/2026** | **Còn mở** [Nguồn: khcn.uit.edu.vn, 13/08/2026] | ≤ 2 SV/đề tài, 1.000.000 đ, làm 6 tháng. Là "cửa vào" để trường đề cử đi Euréka hoặc giải Bộ. Đề cương ~1 tháng dùng được làm hồ sơ |
| ~4/2027 [Giả thuyết] | MAPR 2027 (UIT đăng cai, IEEE Xplore, ≤ 6 trang) | Chưa công bố. MAPR 2026 có hạn 30/04/2026 | 2025: nhận 67/135 bài; có giải Best Student Paper. Venue đầu tay tốt nhất [Diễn giải] |
| sau 22/12/2026 | Workshop CVPR 2027 | Danh sách workshop chưa công bố; bài archival nộp metadata trước 29/03/2027 | Theo dõi workshop efficient video / video-language |
| ~9/2027 [Giả thuyết] | Euréka lần 29 (2027) | Chưa công bố. Năm 2026 nhận hồ sơ 01–25/09 | Cần đề tài được Hội đồng trường xét duyệt và đề cử |
| ~9/2027 [Giả thuyết] | SoICT 2027 (Springer CCIS) | Chưa công bố. SoICT 2026 có hạn 20/09/2026 | Bài thứ hai |
| trước 30/6 hằng năm | Giải KH&CN cho SV của Bộ GD&ĐT (TT 45/2020) | Điều kiện "công bố/ứng dụng ít nhất 01 năm" câu chữ mơ hồ `[chưa xác minh]` | Thực tế nhất là năm **2028** [Diễn giải] |
| Không khả thi | ACIIDS 2027 (hạn 14/11/2026), CVPR 2027 main (16/11/2026), ICME 2027 (30/12/2026) | Còn mở nhưng nhóm chưa có kết quả | – |

**Tiêu chí chấm** [Nguồn: Thể lệ Euréka 2026 Điều 3; TT 45/2020 Điều 13]:
- **Euréka** (thang 100):
  - Mục đích, ý nghĩa: 15.
  - Nội dung, phương pháp, trình bày: 30.
  - **Tính mới, sáng tạo: 30.** Mức 25–30 yêu cầu "giải pháp mới **hoặc cải tiến các giải pháp hiện có**".
  - **Khả năng ứng dụng: 15.**
  - Trích dẫn: 10.
  - Chấm ẩn danh, nộp poster 0,8 × 1,3 m, chung kết có thuyết trình và chất vấn.
- **Giải Bộ** (thang 100): tổng quan 10, nội dung 20, phương pháp 15, **kết quả 40**, hình thức 5, **công bố 10** (kỷ yếu có phản biện ≤ 5 điểm). Cần ≥ 85 điểm mới vào chung khảo. Khóa luận/đồ án tốt nghiệp không được dự giải.

**Bẫy hồ sơ:**
- Ẩn danh tuyệt đối: không tên, trường, GVHD, logo hay lời cảm ơn.
- Giải Bộ yêu cầu đề tài "chưa gửi giải cấp Bộ hoặc tương đương"; Euréka có bị tính là tương đương không thì `[chưa xác minh]`.
- Phải ghi đơn vị đúng mẫu ĐHQG-HCM thì UIT mới hỗ trợ công bố. Mức hỗ trợ theo QĐ 1387/QĐ-ĐHCNTT: CORE A\* 25 tr.đ, A 20, B 5, C 4, hội nghị Scopus 2.

**Ánh xạ hướng sang tiêu chí** [Diễn giải]:
- G1 hợp tiêu chí tính mới nhưng cần demo tốc độ.
- G2 và Alt-1 hợp giải Bộ (kết quả + công bố).
- Alt-3 dễ ghi điểm ứng dụng nhưng tính mới thấp.
- Chưa tìm thấy đề tài nhận dạng hành động / video hiệu quả nào từng đoạt giải. Đây vừa là ít cạnh tranh trực tiếp, vừa là rủi ro vì giám khảo ít quen chủ đề.
- Ái Trâm có thể xét Giải Nữ sinh KH&CN sau khi đề tài cấp trường được nghiệm thu, nếu đang học năm 3 trở lên và GPA ≥ 3,2 `[chưa xác minh]`.

```mermaid
gantt
    title Lộ trình đề xuất (mốc 2027 là giả thuyết)
    dateFormat YYYY-MM-DD
    axisFormat %m/%Y
    section Nghiên cứu
    Tái lập baseline E001–E012           :a1, 2026-11-04, 2026-11-15
    Báo cáo #02 + Go/Pivot               :milestone, a2, 2026-11-29, 0d
    Đề xuất A/B/C (hướng §9)             :a3, 2026-12-01, 2027-02-28
    section Cuộc thi / venue
    Đăng ký NCKH-SV UIT đợt 2            :crit, milestone, b1, 2026-12-15, 0d
    Đề tài cấp trường 6 tháng (giả thuyết) :b2, 2027-01-15, 180d
    MAPR 2027 (giả thuyết)               :milestone, b3, 2027-04-30, 0d
    Euréka 2027 (giả thuyết)             :b4, 2027-09-01, 2027-09-25
```

---

## 9. Đề xuất top-3 chi tiết

> Cả ba đề xuất đều training-free, chỉ cần suy luận, dùng checkpoint công khai. Chúng dùng chung hạ tầng: hook giảm frame, script đo FLOPs/throughput, các split. Chi phí giờ GPU là **[Giả thuyết]** (cơ sở ở §6), chưa đo.

### 9.1 Đề xuất A: Context-carried frame reduction cho TC-CLIP (G1 + N2), đánh giá có kiểm soát static bias
- **Đóng góp (1 câu):** chứng minh (hoặc bác bỏ) rằng context token dùng chung của TC-CLIP có thể mang thông tin của frame bị cắt ở lớp sâu, giúp giảm GFLOPs encoder mà không cần huấn luyện; so sánh có kiểm soát với các cách bù đã biết.
- **Mô hình:**
  - TC-CLIP, checkpoint ZS K400, 16f × 2 view. Cố định `wise_ft` và báo cả 0 lẫn 0,7.
  - ViFi-CLIP làm đối chứng frame-wise không có context, trả lời RQ6.
- **Biến thể so sánh, ở cùng ngân sách frame-lớp (−50% và −75%) và lớp l ∈ {4, 6, 8, 10}:**
  - (a) cắt frame, không bù;
  - (b) **A+:** seed của frame bị cắt ở lại bể context;
  - (c) giữ [CLS] của frame bị cắt (kiểu TempMe);
  - (d) residual copy (kiểu ResidualViT, không huấn luyện);
  - (e) fused token (kiểu EViT);
  - (f) gộp frame kề theo độ tương đồng (kiểu EarlyTom);
  - (g) chèn lại frame ở block cuối (kiểu LLF của Cropr);
  - (h) N2: frame bị bỏ chỉ chạy L lớp đầu.
- **Baseline bắt buộc:**
  - uniform-input ở cùng GFLOPs (T ∈ {4, 6, 8, 12, 16});
  - random frame drop cùng lịch, ≥ 3 seed;
  - ToMe;
  - mô hình đầy đủ.
- **Dataset:**
  - UCF101 và HMDB51, 3 split.
  - Temporal subset K400 (32 lớp; khả năng tải video `[chưa xác minh]`).
  - Mốc CLIP 1 frame.
  - Lưu ý lỗi nhãn HMDB51 trong repo: 120/1.530 video mỗi split, theo `project/dataset.md`.
- **Metric:**
  - Top-1/Top-5 mean ± std;
  - GFLOPs (fvcore, 1 MAC = 1 FLOP, tính cả text encoder và các op chọn/gộp);
  - throughput và latency trên T4, đo theo §9.4;
  - bộ nhớ đỉnh; số temporal token giữ lại.
- **Giờ GPU [Giả thuyết]:**
  - Sweep trên dev1000, 1 view: ~56 cấu hình × 4–8 phút ≈ 4–7,5 giờ.
  - Eval đầy đủ ~6–8 cấu hình: ≈ 12–30 giờ.
  - Phần ViFi-CLIP: ≈ 3–6 giờ.
  - **Tổng ≈ 20–45 giờ.**
  - Bản tối thiểu (ablation chỉ trên split 1, chạy 3 split cho 2–3 cấu hình chính) ≈ 15–25 giờ, tức ~1 tuần quota Kaggle (≈ 30 giờ/tuần `[chưa xác minh]`).
- **Go/no-go** (đề xuất, cần thống nhất với GVHD):
  - **GO** khi đồng thời thoả:
    1. (b) hơn (a) ≥ 1,0 điểm trên HMDB51 **hoặc** temporal subset, ở cùng GFLOPs (−50%), trung bình 3 split, chênh lệch > 2 × std của random-seed;
    2. (b) không kém uniform-input ở cùng GFLOPs;
    3. throughput T4 đo thật của (b) ≥ 1,2 × TC-CLIP đầy đủ.
  - **NO-GO:** chuyển sang Đề xuất B, dùng lại toàn bộ số liệu; kết quả âm tính vẫn được báo cáo.

### 9.2 Đề xuất B: Benchmark giảm temporal token training-free cho CLIP-AR (G2 + G3 + Alt-1 + N3)
- **Đóng góp (1 câu):** benchmark có kiểm soát về tác động của giảm temporal token training-free lên ZS/B2N của CLIP-AR, có đối chứng static bias và wall-clock thật, kèm quy tắc chọn lớp rút ra từ phân tích dư thừa theo độ sâu.
- **Phương pháp đưa vào so sánh:**
  - random; uniform-input; ToMe (theo frame và theo thời gian); điểm của STA;
  - vid-TLDR (tự cài lại vì script AR chưa công bố);
  - gộp kiểu EarlyTom; nội suy cố định kiểu InTI (α = β = 0,5);
  - lịch kiểu TempMe 16 → 8 → 4, không huấn luyện.
- **Mô hình:** ViFi-CLIP và TC-CLIP.
- **Đo lường:**
  - ZS: UCF101 và HMDB51, 3 split.
  - B2N: split 1, báo base / novel / HM riêng.
  - Phân tích theo lớp: E004, cosine CLS/patch giữa frame kề, tương quan với mức rơi ZS khi giảm ở lớp đó.
- **Metric:** như Đề xuất A, thêm Pareto accuracy–GFLOPs và accuracy–throughput ở ≥ 3 tỉ lệ giữ.
- **Giờ GPU [Giả thuyết]:**
  - ~32 cấu hình split 1 (UCF + HMDB, 1 view): ≈ 11–22 giờ.
  - B2N: ≈ 4–8 giờ.
  - Throughput + probe: ≈ 2–3 giờ.
  - **Tổng ≈ 15–35 giờ.**
- **Go/no-go:**
  - Luôn ra được báo cáo, vì kết quả âm tính vẫn có giá trị.
  - Đủ điều kiện viết bài MAPR/workshop khi có ≥ 1 phát hiện không hiển nhiên. Ví dụ:
    - novel rơi ≥ 1,5 × base;
    - xếp hạng phương pháp đảo khi đổi từ FLOPs sang wall-clock;
    - hoặc một quy tắc chọn lớp thắng uniform-input trên HMDB51.

### 9.3 Đề xuất C: Thoát sớm theo frame, training-free, cho CLIP zero-shot AR (N1)
- **Đóng góp (1 câu):** suy luận anytime cho CLIP-AR. Xử lý frame theo thứ tự thô → mịn (1 → 2 → 4 → 8 → 16, uniform lồng nhau) và dừng khi độ tự tin zero-shot đủ. Mục tiêu là giảm số frame trung bình mà giữ Top-1.
- **Thiết kế:**
  - ViFi-CLIP (mean-pool): cache đặc trưng từng frame một lần, rồi mô phỏng mọi chính sách dừng offline trên CPU.
  - TC-CLIP: forward lại ở từng mức, chỉ split 1.
  - Ngưỡng margin/entropy hiệu chỉnh trên dev1000 hoặc tập con K400 val, không trên test.
- **Baseline:** uniform-K cố định ở cùng số frame trung bình / GFLOPs; điểm uniform tốt nhất.
- **Metric:** Top-1, số frame trung bình, GFLOPs, throughput; phân tích theo lớp temporal; HMDB51.
- **Giờ GPU [Giả thuyết]:** cache ViFi-CLIP UCF101 + HMDB51 (3 split, 32 frame) ≈ 2–4 giờ; TC-CLIP split 1 ≈ 1–2 giờ. **Tổng ≈ 3–6 giờ.**
- **Go/no-go:**
  - **GO** nếu ở cùng GFLOPs trung bình, thoát sớm hơn uniform-K tốt nhất ≥ 1 điểm trên HMDB51, **hoặc** giảm ≥ 40% số frame trung bình mà mất ≤ 0,5 điểm so với 16f trên cả hai dataset.
  - Nếu không đạt, báo cáo như kết quả âm tính ủng hộ H0.

### 9.4 Checklist đo lường chung (từ T7 §5, ViFi-CLIP #18, ToMe `benchmark`)
- **FLOPs:**
  - fvcore `FlopCountAnalysis` (1 fused MAC = 1 FLOP);
  - in `unsupported_ops()`; nếu có SDPA thì thêm handler hoặc đối chiếu bằng `torch.utils.flop_counter` (2 FLOP/MAC);
  - tính cả op chọn/gộp và text encoder.
- **Throughput/latency:**
  - Điều kiện: T4 16 GB (ghi driver, CUDA, PyTorch); 224²; 16 frame; số view; batch 1 và batch tối đa vừa bộ nhớ; ghi precision (fp32/fp16) và backend attention.
  - Lặp: ≥ 10 lượt warm-up (ViFi-CLIP dùng 50), ≥ 30 lượt đo, có `torch.cuda.synchronize()`; lặp 3 lần, báo median.
  - Báo cả model-only và end-to-end (gồm giải mã video).
- **Độ chính xác:** mean ± std trên 3 split; cố định prompt template và `wise_ft`; random ≥ 3 seed.
- **Siêu tham số:** chọn trên dev1000 (`experiments/configs/ucf101_dev1000.txt`), không chọn trên test.

### 9.5 Việc cần làm ngay (không phụ thuộc hướng)
1. **Sửa tham chiếu E011:** 54,2 là số HMDB51 **có** WiSE-FT, trong khi E011 chạy `wise_ft 0`, nên tham chiếu đúng là **53,7 ± 0,7** [Paper, TC-CLIP Table 2, theo T3]. Các chỗ cần sửa:
   - `experiments/experiment_log.csv` dòng E011;
   - `experiments/notebooks/E011_E012_hmdb51_vificlip_kaggle.ipynb` (ô mô tả và dict tham chiếu);
   - `research/06_research_roadmap.md` (bảng E011);
   - `project/dataset.md` §2.
   - E002 (80,4 với `wise_ft=0.0`) đã đúng.
2. **Xem lại H2:** "−40% GFLOPs, hơn uniform-input ≥ 1 điểm" gần như không đạt được trên UCF101 (§7 #3). Đề xuất đổi điểm so sánh sang ngân sách ≤ 4 frame tương đương và HMDB51 / temporal subset, chờ GVHD đồng ý.
3. **Gộp đính chính** ở §3 vào `literature_matrix.csv` sau khi duyệt. Viết `paper_notes/` cho 5 P0 mới: L64–L68.
4. **Đăng ký đề tài NCKH-SV UIT đợt 2** trước **15/12/2026**; cần GVHD đồng ý.

---

## 10. Danh sách [chưa xác minh] và câu hỏi cho GVHD

### 10.1 Chưa xác minh
**Venue và nội dung paper:**
- Venue của InTI (L65), From Pixels to Privacy (L139), ResidualViT (L66), ToFe, Token Transforming. Hiện đều chỉ có bản arXiv.
- "UCF101" trong TCA là bản ảnh hay video.
- Cơ chế chi tiết của STPM (L138): IEEE chặn bot, mới có metadata Crossref.
- Backbone trong Table 7 và Table 10 của TP-CLIP (paper tự mâu thuẫn).

**Review và độ phủ:**
- Rebuttal và meta-review của TempMe; review của ToMe, RLT, VTM, EViT (OpenReview chặn).
- "Cited by" đầy đủ của TC-CLIP, TempMe, vid-TLDR.
- AAAI 2026, ACM MM 2025, ECCV 2026 chưa quét có hệ thống.

**Kỹ thuật:**
- OpenAI CLIP B/16 (fine-tune K400) có outlier / attention sink như OpenCLIP B/16 không.
- Kernel FlashAttention/SDPA nào chạy được trên T4 (Turing).
- TC-CLIP có cộng attention bias (Eq. 8), có thể chặn fused kernel.
- TC-CLIP Table 6 có đo bằng fvcore, FP32, 50 + 30 lượt không: mới suy ra từ ViFi-CLIP #18, paper không ghi.
- Checkpoint ZS của TC-CLIP có phải trọng số fine-tune thô không (suy từ code).
- Link SharePoint mới (21/05/2026) của checkpoint ViFi-CLIP.

**Dữ liệu và tài nguyên:**
- HMDB51: 6.849 hay 6.766 clip (split 1.530 video/split đã kiểm local).
- Số lớp K400 trùng UCF101/HMDB51.
- Video K400 val cho temporal subset còn tải được không.
- Quota Kaggle 30 giờ/tuần và dung lượng đĩa cho cache đặc trưng.
- Mọi ước lượng giờ GPU trong báo cáo này.

**Cuộc thi:**
- Rubric đề tài cấp trường UIT.
- Lịch 2027 của Euréka, MAPR, SoICT.
- Cách hiểu cụm "ít nhất 01 năm" trong TT 45/2020.
- Euréka có bị tính là giải "tương đương cấp Bộ" không.
- Hạng CORE của MAPR, SoICT, WACV, BMVC.
- Năm học và GPA của Ái Trâm (cho Giải Nữ sinh KH&CN).

### 10.2 Câu hỏi mới cho GVHD (bổ sung `reports/supervisor_feedback/2026-11_questions.md`)
1. Cô có đồng ý **đổi tiêu chí H2** cho UCF101 không? Đề xuất: so ở ngân sách ≤ 4 frame tương đương, đánh giá chính trên HMDB51 và temporal subset K400.
2. Cô có chấp nhận **G1 ở mức "mới một phần"**, với Đề xuất B làm dự phòng có sẵn số liệu, không? Hay cô muốn B là hướng chính ngay từ đầu?
3. Có nên thêm **temporal subset K400** (32 lớp, cần tải video K400 val) làm đối chứng nhạy thời gian không?
4. **Lộ trình cuộc thi:** NCKH-SV UIT đợt 2 (15/12/2026) → MAPR 2027 → Euréka 2027 có phù hợp không? Đề cương nộp trường có trùng với proposal 30/11 không?
5. Báo cáo **`wise_ft` = 0 và 0,7** song song, hay chọn một?
6. Với **lỗi nhãn HMDB51** trong file nhãn của TC-CLIP/ViFi-CLIP (120/1.530 video mỗi split, xem `project/dataset.md`): báo cả số đã sửa lẫn số theo nhãn gốc?
7. Có cần đưa **BDC-CLIP** (ICML'25, SOTA ZS ViT-B/16, có code) vào làm mô hình tham chiếu thứ ba không?
8. **GPU lab** (câu Q2 cũ): Đề xuất A bản đầy đủ cần ≈ 20–45 giờ T4 `[Giả thuyết]`.

---

## Phụ lục: đối chiếu tiêu chí "Hoàn thành khi"

| Tiêu chí | Kết quả | Đạt? |
|---|---|---|
| CSV paper ≥ 100 dòng duy nhất | 194 (188 đạt chuẩn uy tín) | ✅ |
| ≥ 40 dòng mới | 131 (128 đạt chuẩn) | ✅ |
| ≥ 25 dòng `access_level = full` | 53 | ✅ |
| Mọi URL là link gốc (arXiv / CVF / OpenReview / DOI) | 168/194 thuộc 4 loại này (arXiv 86, CVF 58, DOI 14, OpenReview 10). 26 dòng còn lại là trang proceedings chính thức khác: ACL Anthology 14, PMLR 5, NeurIPS 5, ECVA 2. Không có link Semantic Scholar/Scholar | ⚠️ Đạt về tinh thần (đều là nguồn gốc chính thức), chưa đạt theo nghĩa đen của 4 loại |
| CSV forum ≥ 20 dòng có URL + ngày | 58/58 | ✅ |
| Mục 1–10 đầy đủ; số có nguồn; khẳng định có nhãn | Đủ 10 mục. Số liệu dẫn L-id + Table; chi tiết trong `tracks/` | ✅ |
| Hạn chế còn lại | Review OpenReview phần lớn không đọc được; "cited by" chưa đủ; Reddit/Zhihu gần như không có; 10 link OpenReview chưa kiểm bằng máy | Ghi ở §2.4, §10.1 |

**File trong thư mục này:**
- `report.md` (file này).
- `literature_additions.csv`, `forum_insights.csv`.
- `_merge_audit.csv`, `_merge_stats.json`, `_arxiv_check.json`.
- `_brief_for_agents.md`.
- `tracks/` gồm `t1…t7_papers.csv`, `t1…t8_forum.csv`, `t1…t7_notes.md`, `t8_competition.md`.
