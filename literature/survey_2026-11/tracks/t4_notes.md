# T4 – Token reduction cho image ViT chuyển được sang trục thời gian · trọng tâm: cơ chế GIỮ THÔNG TIN của token bị loại

> Track T4 · khảo sát 04/11/2026 · trạng thái: **xong vòng 1** (xem §7).
> Nhãn: **[Paper]** paper báo cáo (kèm Table/Figure) · **[Forum]** thảo luận (link + ngày) · **[Diễn giải]** nhận xét của agent T4 · **[Giả thuyết]** chưa kiểm chứng.
> Ghi chú truy cập: trang forum OpenReview và API `notes?forum=` đòi "challenge verification" (HTTP 403), nên không vượt qua. Các review/reply chỉ đọc được qua API tìm kiếm công khai (`api.openreview.net/notes/search?source=reply` cho ICLR ≤2023; `api2.openreview.net/notes/search` cho 2024+). Với ICLR 2022 (EViT) API không trả về chính review, chỉ có phản hồi tác giả (có trích ý reviewer); ICLR 2024 (Registers) thì trả về cả review. Trang AAAI OJS chặn bot, nên venue Evo-ViT được xác minh qua Crossref DOI. CVF/ECVA đọc bằng HTTP GET từ script trong scratchpad (không lưu file).
> Bối cảnh TC-CLIP lấy từ `literature/paper_notes/2024_ECCV_TC-CLIP.md`: từ lớp 2 đến 12, mỗi lớp chọn top-30% token theo attention [CLS] của mọi frame, gộp bipartite thành 96 context token, rồi nối vào K,V của từng frame. Query vẫn đi theo từng frame (197 token).

## 1. Nhật ký tìm kiếm

| truy vấn | nguồn | ngày | số kết quả đã xem | số qua sàng lọc | số đưa vào |
|---|---|---|---|---|---|
| "PPT: Token Pruning and Pooling ... accepted venue" | WebSearch + arXiv abs + GitHub README | 04/11/2026 | 10 | 1 | 1 (L25) |
| "Token Pruning and Pooling ... 2024 OR 2025 journal conference" (extended) | WebSearch | 04/11/2026 | 10 | 0 venue mới (lead: ToFe, Block-based Symmetric Pruning & Fusion, SAINT) | 0 |
| "AdaViT ... CVPR 2022 openaccess" | WebSearch + CVF | 04/11/2026 | 10 | 2 | 2 (L22, L23) |
| "Not All Patches are What You Need EViT openreview" | WebSearch + OpenReview search API | 04/11/2026 | 10 + 15 reply | 1 | 1 (L21) + 3 forum |
| "DynamicViT ... proceedings.neurips.cc" | WebSearch + neurips.cc | 04/11/2026 | 10 | 1 | 1 (L20) |
| "Evo-ViT ... AAAI 2022 ojs" | WebSearch + Crossref + arXiv PDF | 04/11/2026 | 10 | 1 | 1 (L24) |
| "Token Fusion: Bridging the Gap ... WACV 2024" | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 (T4-01) |
| "Joint Token Pruning and Squeezing ... CVPR 2023" | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 (T4-02) |
| "SPViT latency-aware soft token pruning package token" | WebSearch + ECVA | 04/11/2026 | 10 | 1 | 1 (T4-03) |
| "IdleViT ... token idle and re-use IJCAI 2023" | WebSearch | 04/11/2026 | 10 | 1 (venue LNAI 14471, ngoài danh sách uy tín) | 0 (chỉ ghi chú) |
| "Zero-TPrune ... CVPR 2024" | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 (T4-04) |
| "Beyond Attentive Tokens ... CVPR 2023" | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 (T4-05) |
| "Token Cropr ... last layer feature reactivation" | WebSearch + CVF + arXiv HTML | 04/11/2026 | 10 | 1 | 1 (T4-06) |
| "Revisiting Token Pruning for Object Detection ... reactivation" | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 (T4-07) |
| "Vision Transformers Don't Need Trained Registers ... NeurIPS 2025" | WebSearch + neurips.cc + OpenReview v2 + arXiv HTML | 04/11/2026 | 10 | 1 | 1 (T4-12) |
| "Adaptive Token Sampling ... ECCV 2022 Kinetics" | WebSearch + ECVA | 04/11/2026 | 10 | 1 | 1 (T4-08) |
| "DiffRate ... ICCV 2023" | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 (T4-09) |
| "PiToMe Spectrum-Preserving Token Merging NeurIPS 2024" | WebSearch + neurips.cc | 04/11/2026 | 10 | 1 | 1 (T4-10) |
| "Vision Transformers Need Registers" / "Darcet ... registers" | OpenReview API v2 search | 04/11/2026 | 6 + 6 | 2 (ICLR'24 gốc + TMLR reproducibility) | 1 (T4-11) + 3 forum |
| `repo:facebookresearch/ToMe speed`, `... flash`, `repo:youweiliang/evit speed`, `repo:raoyongming/DynamicViT speed` | GitHub search API | 04/11/2026 | 9 + 2 + 3 + 2 issue | 6 | 5 forum |
| "Representation Shift ... FlashAttention ICCV 2025" | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 (T4-13) |
| "ToFe Lagged Token Freezing and Reusing" | WebSearch + arXiv abs | 04/11/2026 | 10 | 1 | 1 (T4-15, preprint) |
| "Frequency-aware token reduction ... NeurIPS 2025 DC token" | WebSearch + papers.nips.cc + arXiv HTML | 04/11/2026 | 10 | 1 | 1 (T4-14) |
| "Token Transforming ... training-free many-to-many" | WebSearch + arXiv abs | 04/11/2026 | 10 | 1 | 1 (T4-16, preprint) |
| "LookupViT ... ECCV 2024" | WebSearch + ECCV virtual | 04/11/2026 | 10 | 1 | 1 (T4-17) |
| "Memory Consolidation ... MC-ViT ICML 2024" | WebSearch + icml.cc + arXiv HTML | 04/11/2026 | 10 | 1 | 1 (T4-18) |
| "Which Tokens to Use? ... ICCV 2023 workshop" | WebSearch + CVF + project page | 04/11/2026 | 10 | 1 | 1 (T4-19) |
| "Token Pooling in Vision Transformers ... WACV 2023" | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 (T4-20) |
| "drop frames intermediate layers ... summary token context token CLIP action recognition 2025" (extended) | WebSearch | 04/11/2026 | 10 | 2 (ResidualViT; EVAD đã là L12) | 1 (T4-21, preprint) |
| "temporal token pruning pruned frames fused into global token ... action recognition" (extended) | WebSearch | 04/11/2026 | 10 | 0 mới (STA/STTM đã có L04/L10; STPM để track video) | 0 |
| "Multi-criteria Token Fusion ... CVPR 2024" | WebSearch + CVF | 04/11/2026 | 10 | 1 | 1 (T4-22) |
| "Agglomerative Token Clustering ... ECCV 2024" | WebSearch + ECVA | 04/11/2026 | 10 | 1 | 1 (T4-23) |

## 2. Ghi chú full text

### L21 – EViT (ICLR 2022 Spotlight) · đọc arXiv PDF v2 + thread OpenReview
- **Bài toán, dữ liệu**: tăng tốc ViT ảnh bằng cách giảm token trong mạng; ImageNet-1K, DeiT-S/B, LV-ViT-S. [Paper]
- **Cơ chế**: giữa MHSA và FFN, lấy attention [CLS]→token trung bình theo head, giữ top-k (keep rate κ). Mọi token "inattentive" được **gộp thành 1 fused token** bằng tổng có trọng số theo chính attention [CLS] (`x_fused = Σ a_i x_i`, §3.3), nối vào sau các token được giữ. Cắt theo không gian, tiến trình ở lớp 4/7/10 của DeiT-S. [Paper]
- **Training-free?** Bài chỉ có một thí nghiệm "cắt thẳng" không train (Table 1, *không* có fused token): κ 0,9/0,8/0,7/0,6/0,5 cho 79,7/79,2/78,5/76,8/73,8 (DeiT-S gốc 79,8). Mọi kết quả chính đều train 300 epoch từ đầu. [Paper, Table 1]
- **Fusion có đáng không?** Table 2 (trung bình 3 lần train): κ=0,7 bỏ thẳng 79,4±0,1, fusion 79,5±0,0; κ=0,6 là 79,1 và **78,9**; κ=0,5 là 78,4 và 78,5. Trả lời 2 reviewer, tác giả thừa nhận "the improvement ... is small". [Paper, Table 2] [Forum, OpenReview 21/11/2021]
- **Không khôi phục được**: token đã gộp/loại không bao giờ được dùng lại ở lớp sau; tập token bị loại lồng nhau qua các lớp. [Forum, phản hồi reviewer SSye 21/11/2021]
- **Vị trí**: đặt module ở lớp 1–2 làm độ chính xác giảm mạnh; từ lớp 3 trở đi ít khác biệt (Table 13 phụ lục, theo phản hồi tác giả). [Forum]
- **Chi phí**: MACs đo bằng torchprofile (báo là "MACs", không đổi sang FLOPs). Throughput đo trên 1×A100, batch 128 (Table 2) hoặc batch lớn nhất (Fig. 4, Table 7); precision không nêu. Cùng MACs mà throughput có/không fusion lệch tới ~5% theo cả hai chiều (κ=0,6: 4722 so với 4967 img/s; κ=0,7: 4385 so với 4249). [Paper, Table 2] Chênh lệch cỡ này nằm trong nhiễu đo và overhead concat. [Diễn giải]
- **Hạn chế**: chỉ cho ảnh có [CLS]; cần train; không dùng thẳng cho dense task (tác giả tự nói). [Forum]
- **Liên quan G1**: fused token là "1 token tóm tắt phần bị loại", cùng ý tưởng gốc với "giữ thông tin frame bị cắt qua token tóm tắt". Khác G1 ở ba điểm: (i) cắt không gian trong 1 ảnh; (ii) token tóm tắt được tạo mới, không phải token ngữ cảnh có sẵn và dùng chung giữa các đơn vị; (iii) cần train. [Diễn giải]

### L25 – PPT (arXiv 2023, chưa thấy venue bình duyệt) · đọc arXiv HTML v3
- **Bài toán, dữ liệu**: ImageNet-1K; DeiT-T/S/B, LV-ViT-S. [Paper]
- **Cơ chế**: với mỗi lớp và mỗi ảnh, chọn 1 trong 2 chính sách. Nếu phương sai điểm quan trọng kiểu ATS (attention [CLS] × ‖V‖) > τ thì **cắt top-K (bỏ hẳn, không có fused token)**. Ngược lại thì **pooling, tức ToMe bipartite matching** có vector kích thước s và proportional attention (log s). Không thêm tham số. [Paper, §3.2–3.4, Eq. 1–3]
- **Quan sát**: phương sai điểm quan trọng tăng theo độ sâu, nên pooling hợp lớp nông, pruning hợp lớp sâu (Fig. 3). Table 3 (DeiT-S), ở 2,5/2,7/2,9 GFLOPs: Random 77,5/78,2/79,0; Rule-based 78,4/78,8/79,2; Adaptive 78,8/79,1/79,5; **Inversion (cắt nông, gộp sâu) 76,5/77,6/78,6**, tệ nhất. Fig. 9: chỉ pooling tốt hơn chỉ pruning. [Paper]
- **Training-free**: off-the-shelf DeiT-S đạt 79,5 (−0,3) ở 2,9 GFLOPs (−37%), 1448 img/s (+45,8%); fine-tune đạt 79,8. DeiT-B off-the-shelf 80,3 (−1,5), fine-tune 81,4. τ = 7e-5 (DeiT), 5e-4 (LV-ViT-S). [Paper, Table 1]
- **Chi phí**: "FLOPs" không nêu quy ước; DeiT-S = 4,6G, trùng số MACs EViT báo, nên thực chất là đếm MAC. [Diễn giải] Throughput đo trên 1×V100, batch 256, 224²; precision không nêu. README ghi throughput "significantly impacted by hardware". [Paper; GitHub README]
- **Hạn chế**: chỉ ImageNet; τ chỉnh tay; venue chưa bình duyệt (HTML dùng template ICML), nên **không tính là "uy tín"** theo brief. [Diễn giải]
- **Liên quan**: là bằng chứng cho "gộp ở nông, cắt ở sâu", ủng hộ thiết kế G1 *cắt frame ở lớp sâu*; nhưng PPT không giữ lại gì của token bị cắt. [Diễn giải]

### T4-01 – ToFu (WACV 2024) · đọc CVF PDF
- **Bài toán, dữ liệu**: giảm token training-free cho ViT pretrained; ImageNet-1K (ViT-B, ViT-L theo setting ToMe; ViT-S so với SOTA ở Table 4) và Stable Diffusion. [Paper]
- **Cơ chế**: dựa trên bipartite matching của ToMe. Ở d=6 lớp đầu dùng **"pruned merge"** (giữ 1 token của cặp, bỏ token kia); các lớp sau dùng **MLERP merge** (trung bình hướng rồi chuẩn hoá về norm lớn nhất trong nhóm) để norm không bị co như khi lấy trung bình thường. Lý do: lớp nông có "functional linearity" thấp, nên nội suy (lấy trung bình) đẩy đầu ra lệch phân phối. [Paper, §1, Fig. 1–2]
- **Số chính**: Table 1 (ViT-B, gốc 83,74% / 323,6 img/s / 17,58 GFLOPs): ở 7,14 GFLOPs ToMe 67,54, ToFu-AVG 72,19, ToFu-MLERP 74,06. Table 2 (ViT-L 24 lớp, r=16): ToMe 13,52, ToFu-MLERP 27,71, tức gộp mạnh off-the-shelf thì sụp đổ. Table 3 (ViT-B): PPPPPPAAAAAA 80,17 > AAAAAAPPPPPP 77,85. [Paper]
- **Chi phí**: FLOPs đo bằng fvcore (1 MAC = 1 FLOP); throughput đo trên V100, FP32 (setting ToMe). Cùng FLOPs, MLERP chậm hơn AVG một chút (vd 610,4 so với 615,5 img/s). [Paper, §4, Table 1]
- **Hạn chế**: chỉ ảnh/sinh ảnh; ViT sâu với r lớn vẫn sụp; d chọn tay (d=6 cho mọi mô hình). [Paper + Diễn giải]
- **Mâu thuẫn đáng chú ý**: ToFu kết luận *cắt (bỏ bản gần-trùng) ở nông, gộp ở sâu*; PPT kết luận *gộp ở nông, cắt (theo quan trọng) ở sâu*. Hai chữ "cắt" khác bản chất: ToFu bỏ token gần trùng nên mất ít thông tin, PPT bỏ token ít quan trọng. [Diễn giải] Vì vậy, thứ tự cắt/gộp theo độ sâu trên trục thời gian phải đo lại trên CLIP-video, không suy từ ảnh. [Giả thuyết]
- **Liên quan G1**: nếu gộp token của frame bị cắt vào context token thì lấy trung bình làm co norm; MLERP là lựa chọn rẻ để thử. [Giả thuyết]

### T4-06 – Token Cropr (CVPR 2025) · đọc arXiv HTML v1
- **Bài toán, dữ liệu**: cắt token nhanh cho nhiều nhiệm vụ: ImageNet-1K, ADE20k, COCO (det/inst-seg); ViT-B/L/H, EVA-02. [Paper]
- **Cơ chế**: module cross-attention (router), aggregator và auxiliary head được train để chấm điểm token theo nhiệm vụ. Lúc suy luận bỏ aggregator và head, router chỉ còn 1 query gộp sẵn, nên chi phí chọn token gần bằng random pruner (Fig. 3b). **Last Layer Fusion (LLF)**: mọi token bị cắt ở mọi module được **chèn lại** đúng vị trí không gian trước block cuối; block cuối xử lý cả chuỗi nên token bị cắt attend được tới đặc trưng sâu của token được giữ. Không thêm tham số; cần train. [Paper, §3.1–3.4]
- **So LLF với các cách "giữ thông tin" khác** (ADE20k, ViT-L, median 5 seed, Table 5): không cắt 56,7 mIoU / 311 GFLOPs; Cross-Attn (không tái kích hoạt) 49,3; Token Concat (nối sau lớp cuối, không attention) 51,8; Cross-Attn+Concat 51,1; MHSA+Concat (block mới train từ đầu) 55,2; DToP (gộp logit) 50,1; **LLF 56,6 / 183 GFLOPs**. Tức là tái kích hoạt chỉ hiệu quả khi *có self-attention giữa token bị cắt và token được giữ*. [Paper, Table 5]
- **Phân loại ảnh** (ImageNet-1k, ViT-L MAE fine-tune; Table 1; A100, AMP, batch tối ưu): không cắt 85,8 / 0,86k im/s; Cropr+LLF 85,3 / 1,48k; Cropr không LLF 85,1 / 1,61k (LLF chỉ +0,2 điểm nhưng −8% throughput); Random+LLF 83,8; Attn Top-K+LLF 84,7; EViT 84,5 / 1,57k; ToMe 85,0 / 1,55k. **K-Medoids (Token Pooling) 84,5 / 0,31k (0,4×) và ATS 83,9 / 0,49k (0,6×) chậm hơn cả mô hình không cắt.** Quy ước FLOPs không nêu. [Paper, Table 1]
- **Hạn chế** (App. B): tốc độ phụ thuộc phần cứng vì dùng gather/concat; vẫn còn khoảng cách với mô hình không cắt, nhất là ViT nhỏ; lịch cắt thiết kế tay. App. E: số token giữ lại nên là bội số của 8 để throughput tốt; có thí nghiệm về precision/FlashAttention. [Paper]
- **Liên quan G1**: LLF là "recycling" token bị cắt ở lớp cuối, gần nhất với ý "frame bị cắt vẫn đóng góp ở cuối". Khác G1: cắt không gian, cần train, tái kích hoạt toàn bộ token (không qua token tóm tắt có sẵn). Bài học thiết kế: kênh giữ thông tin phải cho token được giữ *attend* tới phần bị cắt; context infusion vào K,V của TC-CLIP đúng là kiểu này, nhưng chỉ một chiều. [Diễn giải] **"Chèn lại frame bị cắt ở block cuối" là baseline G1 bắt buộc phải thắng.** [Diễn giải]

## 3. Hệ quả tính mới cho G1/G2/G3

### 3.1 Câu hỏi 1 – Bảng cơ chế giữ thông tin token bị loại

| Họ cơ chế | Paper (id) | Làm gì | Ở đâu | Training-free? | Kết quả (nguồn) |
|---|---|---|---|---|---|
| **1 token tóm tắt** | EViT (L21) | gộp token có attention [CLS] thấp thành 1 fused token, trọng số = attention [CLS] | lớp 4/7/10 DeiT-S | không (bản cắt thẳng không train ở Table 1 không có fusion) | fusion so với bỏ thẳng: +0,1 / −0,2 / +0,1 ở κ 0,7/0,6/0,5 [Paper, Table 2] |
| | SPViT (T4-03) | "package token" gom token bị loại; selector đa-head; huấn luyện theo latency | nhiều lớp, DeiT/Swin | không | DeiT-T 26 ms trên mobile, top-1 cao hơn công trình trước 0,25–4% [Paper, abstract] |
| | Frequency-aware (T4-14) | token tần số thấp gom vào DC token (cục bộ ở lớp nông, toàn cục về sau); hệ số ω2 bù việc DC token nhận attention thấp hơn tổng attention các token gốc (bất đẳng thức Jensen) | lớp 4/7/10, −30% mỗi lớp | không (fine-tune 30 epoch) | DeiT-S 79,8 @3,0 GMACs; EViT 79,5, ToMe 79,5 [Paper, Table 1] |
| **Token tóm tắt + cập nhật ngược** | Evo-ViT (L24) | token placeholder **được giữ**, tóm tắt thành 1 representative token đi qua block đầy đủ; cập nhật của nó được phát ngược về placeholder | mọi lớp từ nông | không | DeiT-S throughput +60%, −0,4% [Paper, abstract] |
| **Nhiều token tóm tắt / phân cụm** | BAT (T4-05) | gộp các token inattentive giống nhau thành nhiều token (giữ đa dạng) | nhiều lớp | không | DeiT-S −35% FLOPs, −0,2% [Paper, abstract] |
| | Token Pooling (T4-20) | K-medoids / weighted clustering xấp xỉ "tín hiệu" token | sau một số block | tuỳ chọn | DeiT-Ti giữ nguyên acc với −42% tính toán [Paper, abstract]; nhưng chỉ 0,4× throughput của mô hình không cắt [Cropr, Table 1] |
| | ATC (T4-23) | phân cụm agglomerative | một số lớp | tuỳ chọn | off-the-shelf ngang SOTA trước đó; mạnh nhất ở keep rate thấp [Paper, abstract] |
| | PiToMe (T4-10) | energy score bảo vệ token cô lập, gộp cụm dày | mọi lớp | có | tiết kiệm 40–60% FLOPs; off-the-shelf trên **CLIP** truy hồi ảnh-văn bản Flickr30k chỉ tụt 0,3% so với 4,5% của baseline [Paper, abstract] |
| | MC-ViT (T4-18) | hoạt hoá của đoạn video trước được gom (random/coreset/k-means 5 vòng) thành memory nối vào **K,V** của đoạn hiện tại | mọi lớp, theo đoạn thời gian | không (fine-tune) | Diving48: 128 memory/đoạn (nén 16×) thắng các baseline; ít hơn 10× bộ nhớ và FLOPs so với joint space-time attention [Paper, Fig. 4–5] |
| | *TC-CLIP (L01, để đối chiếu)* | top-30% theo attention [CLS] rồi bipartite thành 96 context token, nối vào K,V mọi frame | lớp 2–12 | – | ablation: bipartite 90,2 > K-means 89,7 > ngẫu nhiên 87,1 > không gộp 85,6 [Paper, Table 8b, theo ghi chép nhóm] |
| **Ép vào token được giữ** | TPS (T4-02) | mỗi token bị cắt được ép vào token giữ lại gần nhất (NN một chiều + trộn theo độ tương đồng) | các tầng cắt | không | ở 35% ngân sách tính toán, +1–6% so với baseline cho DeiT-T/S [Paper, abstract] |
| | ToFu (T4-01) | bỏ bản trùng ở nông, MLERP (giữ norm) ở sâu | mọi lớp | có | xem §2 [Paper, Table 1–3] |
| | MCTF (T4-22) | gộp theo độ tương đồng + mức thông tin (one-step-ahead attention) + kích thước | mọi lớp | tuỳ chọn | DeiT-T/S −44% FLOPs, +0,5/+0,3 [Paper, abstract] |
| | Token Transforming (T4-16) | ma trận biến đổi many-to-many (1 token gốc góp vào nhiều token giữ lại) | trong lớp | có | số liệu chưa đọc [chưa xác minh] |
| **Giữ/đóng băng rồi dùng lại (recycling)** | Revisiting Token Pruning (T4-07) | token bị cắt giữ trong feature map, có thể tái kích hoạt ở lớp sau | nhiều lớp | không | COCO: mức tụt giảm từ 1,5 xuống 0,3 mAP [Paper, abstract] |
| | Token Cropr LLF (T4-06) | chèn lại mọi token bị cắt trước block cuối | block cuối | không | ADE20k 56,6 so với 56,7 không cắt; Token Concat 51,8 [Paper, Table 5] |
| | ToFe (T4-15) | đóng băng token không quan trọng, dùng lại ở giai đoạn sau | sớm → muộn | không | LV-ViT −50% chi phí, tụt <2% [Paper, abstract; preprint] |
| | LookupViT (T4-17) | giữ mọi token; token "lookup" đi đường rẻ, ít token nén đi block đầy đủ; cross-attention hai chiều | mọi block (kiến trúc) | không | khoảng 2× ít FLOPs ở ảnh và video (K400, SSv2) [Paper, abstract] |
| **Register / token phụ giữ thông tin toàn cục** | Registers (T4-11) | token học được hấp thụ vai trò "kho thông tin toàn cục" của các token nền có norm cao | thêm ở đầu vào | không (train lại) | +2–6% tính toán cho 4–16 register [Forum, reviewer GGy7]; OpenCLIP+reg không tốt hơn ở object discovery [Forum] |
| | Test-time registers (T4-12) | tìm "register neurons", tạo register lúc suy luận | sửa neuron ở MLP lớp đầu-giữa | **có** | OpenCLIP B/16: outlier xuất hiện sau MLP lớp 6, attention sink của [CLS] xuất hiện sau đó [Paper, Fig. 2] |
| | ResidualViT (T4-21) | frame P bị giảm token ở đầu vào; 1 residual token tính từ I-feature gần nhất bù phần bị loại (CLIP đóng băng) | đầu vào frame P | không (chỉ distill residual tokenizer) | giảm chi phí tới 60%, nhanh tới 2,5× [Paper, abstract]; K400 zero-shot ở Table 14 |

**So sánh có kiểm soát** (Which Tokens to Use?, T4-19, ICCVW'23; 10 phương pháp, 4 dataset): Top-K pruning là baseline "rất mạnh", **chỉ thua EViT** (Top-K + gộp mọi token bị cắt vào 1 token phụ). Nhìn chung pruning thắng merging; một mẫu cố định hình tròn tâm ảnh (static radial) còn thắng mọi soft-merging được thử. [Paper, abstract + project page] Hệ quả: (i) 1 token tóm tắt có giá trị *nhất quán dù nhỏ*; (ii) G1 phải so với Top-K/uniform đơn giản trước khi so với phương pháp phức tạp. [Diễn giải]

### 3.2 Câu hỏi 2 – G1 khác các cơ chế trên ở đâu?

| Khoảng trống | Công trình gần nhất (link) | Giống | Khác | Kết luận sơ bộ |
|---|---|---|---|---|
| G1 | [ResidualViT](https://arxiv.org/abs/2509.13255) (preprint 2025) | CLIP-video; bù thông tin cho frame bị giảm token bằng 1 token lấy từ frame khác | giảm token ở đầu vào, theo cặp I→P, cần distill residual tokenizer; tác giả nói ít hợp AR lấy mẫu thưa | mới một phần |
| G1 | [MC-ViT](https://arxiv.org/abs/2402.05861) (ICML'24) | bản tóm tắt phân cụm của token nằm ngoài tập query, đọc qua K,V (y như context infusion) | xử lý mọi frame theo đoạn, không cắt theo lớp; cần fine-tune; không UCF/HMDB | mới một phần |
| G1 | [EViT](https://openreview.net/forum?id=BjyvwnXXVn_), [Evo-ViT](https://doi.org/10.1609/aaai.v36i3.20202), [Frequency-aware](https://arxiv.org/abs/2511.21477), [Cropr LLF](https://openaccess.thecvf.com/content/CVPR2025/html/Bergner_Token_Cropr_Faster_ViTs_for_Quite_a_Few_Tasks_CVPR_2025_paper.html) | token tóm tắt / cập nhật ngược / tái kích hoạt phần bị loại | cắt không gian trên ảnh, tạo token mới, cần train | khái niệm đã bị làm |
| G2 | [Representation Shift](https://openaccess.thecvf.com/content/ICCV2025/html/Choi_Representation_Shift_Unifying_Token_Compression_with_FlashAttention_ICCV_2025_paper.html) (ICCV'25), [PiToMe](https://arxiv.org/abs/2405.16148), [ATS](https://doi.org/10.1007/978-3-031-20083-0_24) | training-free; có video (retrieval/QA; K400/K600) hoặc CLIP (retrieval) | không có zero-shot AR trên UCF/HMDB, không có kênh context | còn mới ở mức giao thức (chờ các track video kiểm tra vid-TLDR, TempMe) |
| G3 | [PPT](https://arxiv.org/abs/2310.01812), [ToFu](https://openaccess.thecvf.com/content/WACV2024/html/Kim_Token_Fusion_Bridging_the_Gap_Between_Token_Pruning_and_Token_WACV_2024_paper.html), [DiffRate](https://openaccess.thecvf.com/content/ICCV2023/html/Chen_DiffRate__Differentiable_Compression_Rate_for_Efficient_Vision_Transformers_ICCV_2023_paper.html) | thứ tự cắt/gộp theo độ sâu | ảnh, không gian; PPT và ToFu cho kết luận ngược nhau | mới một phần |

**Đã bị làm (ở mức cơ chế):**
1. *Tóm tắt phần bị loại vào token còn lại trong mạng*: EViT, SPViT, Evo-ViT, BAT, Frequency-aware (2021–2025). Bản thân khái niệm này **không mới**. [Paper]
2. *Phần còn lại đọc bản tóm tắt qua K,V*: MC-ViT nối memory k-means vào K,V, đúng như context infusion của TC-CLIP, nhưng trên trục thời gian theo đoạn. LookupViT dùng cross-attention hai chiều. [Paper]
3. *Bù thông tin cho frame bị giảm token bằng token lấy từ frame khác, trong CLIP-video*: ResidualViT (preprint 09/2025, distill nhẹ, giảm token ở đầu vào). [Paper]
4. *Tái kích hoạt token bị cắt ở lớp sau*: Cropr LLF, Revisiting (WACV'24), ToFe, Evo-ViT. [Paper]
5. *Gộp training-free có trọng số kích thước*: ToMe, PPT, ToFu, PiToMe, ATC. [Paper]

**Phần có vẻ còn mới (chưa thấy trong 29 paper của T4; các track video cần kiểm tra chéo):**
- (a) **Đơn vị và kênh**: cắt *cả frame* ở *lớp sâu* trong mô hình CLIP-video, và kênh giữ thông tin là *context token có sẵn, dùng chung cho mọi frame, được tính lại mỗi lớp* (TC-CLIP). Các paper ảnh đều *tạo token tóm tắt mới*. MC-ViT không cắt theo lớp và cần fine-tune. ResidualViT cắt ở đầu vào, theo cặp I→P, cần distill. [Diễn giải]
- (b) **Giao thức**: training-free kèm zero-shot K400 → UCF101/HMDB51. Không paper nào trong T4 đánh giá cơ chế giữ thông tin theo giao thức này. ResidualViT có K400 zero-shot nhưng có distill. [Diễn giải]
- (c) **Câu hỏi phân tích (RQ6)**: "context token có làm TC-CLIP chịu được việc cắt frame tốt hơn mô hình frame-wise như ViFi-CLIP không?" Chưa thấy ai đo. [Diễn giải]

**Rủi ro kỹ thuật làm G1 khó đứng:**
- Lợi ích của fused token trên ảnh rất nhỏ (EViT Table 2: ±0,1–0,2). Token tóm tắt còn bị "thiệt" attention theo bất đẳng thức Jensen (Frequency-aware phải thêm ω2; ToMe/PPT phải dùng log-size). Vì vậy, nếu không chỉnh trọng số context (TC-CLIP đã có bias local/global học được, Eq. 8), lợi ích G1 có thể nằm trong nhiễu. [Paper + Giả thuyết]
- Context của TC-CLIP được **tính lại ở mỗi lớp** từ token hiện tại của mọi frame. Sau khi cắt ở lớp l, frame bị cắt không còn được cập nhật. Phải chọn: (i) đóng băng seed token lớp l của frame bị cắt và đưa vào pool context ở các lớp sau (dùng lại biểu diễn cũ, kiểu ToFe/Evo-ViT); hoặc (ii) giữ nguyên context lớp l. Lệch phân phối giữa biểu diễn lớp l và lớp sâu hơn có thể gây hại (ToFu: functional linearity khác nhau theo độ sâu). [Giả thuyết]
- Attention sink và outlier norm cao trong CLIP xuất hiện ở các lớp giữa-sâu (test-time registers, Fig. 2; đo trên OpenCLIP B/16). Điều này có thể làm lệch cả việc chọn seed của TC-CLIP lẫn việc chấm điểm frame bằng attention [CLS]. Chưa xác minh cho OpenAI CLIP B/16 sau fine-tune K400. [Paper + Giả thuyết]
- Nếu "chèn lại frame bị cắt ở block cuối" (kiểu LLF, training-free hoá) đạt ngang G1 thì đóng góp G1 yếu. [Giả thuyết]

**Kết luận sơ bộ: G1 = mới một phần.** Không được trình bày G1 như "ý tưởng giữ thông tin token bị loại". Đóng góp phải đặt ở: (1) cắt frame theo thời gian có tận dụng kênh context *đã có* của CLIP-video, training-free; (2) bằng chứng thực nghiệm về việc context có (hay không) giảm tổn thất khi cắt frame, so với fused-token/LLF/không-context. Bắt buộc trích EViT, SPViT, Evo-ViT, BAT, Frequency-aware, MC-ViT, ResidualViT, Cropr LLF. [Diễn giải]

**G2** (training-free, zero-shot cho CLIP-AR): các phương pháp training-free của T4 (ToFu, PPT off-the-shelf, Zero-TPrune, ATS, PiToMe, ATC, DiffRate, Representation Shift) đều đánh giá trên ảnh hoặc video-text retrieval/QA. ATS có K400/K600 có giám sát; Representation Shift có retrieval/QA video. Chưa thấy zero-shot UCF/HMDB, nên G2 **còn mới ở mức giao thức**, nhưng các track video cần kiểm tra vid-TLDR (L03) và TempMe (L02). [Diễn giải]
**G3** (dư thừa theo độ sâu): PPT (Fig. 3; Table 3) và ToFu (Table 3) cho bằng chứng *mâu thuẫn* về thứ tự cắt/gộp theo độ sâu trên ảnh. Đo lại trên trục thời gian trong CLIP-video là câu hỏi hợp lệ, **mới một phần**. [Diễn giải]

### 3.3 Câu hỏi 3 – FLOPs giảm nhưng tốc độ thực không tăng tương ứng
1. **Cropr, Table 1** (A100, AMP, batch tối ưu, ViT-L): K-Medoids 0,31k im/s và ATS 0,49k im/s, **chậm hơn** mô hình không cắt (0,86k) dù FLOPs thấp hơn. DPC-KNN chỉ đạt 1,2×. [Paper]
2. **Batch 1**: EViT chậm hơn ViT vì `topk`/`gather` phải launch thêm kernel (GitHub youweiliang/evit#5, 20/03/2022). DynamicViT cũng chậm hơn ViT; tác giả: ở bs=1 tốc độ do số phép tính tuần tự quyết định chứ không phải FLOPs (raoyongming/DynamicViT#30, 13/03/2023). [Forum]
3. **End-to-end**: ToMe không làm tổng thời gian đánh giá nhanh hơn khi tính cả nạp/tiền xử lý dữ liệu (facebookresearch/ToMe#39, 10/05/2024); ToMe trên video: suy luận nhanh 2× nhưng huấn luyện không nhanh hơn vì nghẽn ở dataloader (#35, 22/09/2023). Với video, giải mã có thể lấn át. [Forum]
4. **Fused kernel**: proportional attention (bias log-size) cản FlashAttention (ToMe PR #33, 05/09/2023). Phần lớn các phương pháp nén token training-free chấm điểm bằng attention map nên không tương thích với fused kernel như FlashAttention; đây là động lực của Representation Shift (ICCV 2025). [Forum; Paper, abstract] TC-CLIP cũng cộng bias vào attention (Eq. 8), nên cần kiểm tra kernel SDPA nào được dùng. [Diễn giải]
5. **Gộp chậm hơn cắt ở cùng MACs**: Frequency-aware, App. I, Table 5 (RTX 4090, FP32, ViT-S): EViT 3742, ToMe 3555, DiffRate 3538 img/s. ToFu: MLERP 610 so với AVG 615 img/s ở cùng FLOPs (Table 1). EViT: fusion so với không fusion lệch ±5% ở cùng MACs (Table 2). [Paper]
6. **Phụ thuộc phần cứng**: Cropr App. B (gather) và App. E (số token là bội số của 8); README của PPT. [Paper; README]
7. **Chính TC-CLIP**: 304 so với 285 GFLOPs (+6,7%) nhưng throughput 24 so với 38 (−37%) [Paper, TC-CLIP Table 6, theo ghi chép nhóm]. Overhead không nằm ở FLOPs (sort, bipartite, gather mỗi lớp) đã rất lớn. G1 có thể giảm FLOPs mà throughput vẫn không vượt ViFi-CLIP. [Diễn giải]

## 4. Hướng khả thi phát hiện

| # | Mô tả (1–2 câu) | Công trình gần nhất | Tính mới (1–5) | Khả thi T4 (1–5) + giờ GPU | Rủi ro chính |
|---|---|---|---|---|---|
| H1 | **Context-buffered frame dropping, training-free**: trong TC-CLIP, ở lớp l ∈ {6, 8, 10}, cắt/gộp các frame dư thừa (dựa trên cosine giữa frame kề), còn seed token lớp l của chúng được đóng băng vào pool context ở các lớp sau (kèm bias log-size). So với: không-context, fused-token/frame (kiểu EViT), chèn lại ở block cuối (kiểu LLF), ít frame đầu vào. | EViT, Evo-ViT, MC-ViT, ResidualViT, Cropr LLF | 3 | 4; ≈ 20–30 giờ (sweep trên dev1000 ≈ 3 giờ; ~6 cấu hình × UCF101 3 split ≈ 9–18 giờ; HMDB51 3 split ≈ 4–7 giờ; theo giả định 0,5–1 giờ/split trong `project/compute_budget.md`) [Giả thuyết] | Lợi ích nằm trong nhiễu (EViT Table 2); context cũ lệch phân phối; throughput không tăng do overhead của TC (xem §3.3-7) |
| H2 | **Chấm điểm frame không dùng attention** (đổi biểu diễn qua MLP kiểu Representation Shift, hoặc mức thay đổi đặc trưng giữa các frame) cho CLIP-video zero-shot; tương thích SDPA, tránh attention sink. Báo cả throughput có/không giải mã. | Representation Shift (T4-13), Zero-TPrune, STA (L04) | 2–3 | 5; ≈ 8–12 giờ [Giả thuyết] | Representation Shift đã có video retrieval/QA; phải chứng minh khác biệt ở AR zero-shot |
| H3 | **Thứ tự cắt/gộp frame theo độ sâu** (G3): kiểm tra mâu thuẫn PPT và ToFu trên trục thời gian, có và không có context (TC-CLIP so với ViFi-CLIP). | PPT, ToFu, Pollard & Wray (L06), DiffRate | 2–3 | 4; ≈ 10–15 giờ [Giả thuyết] | Đóng góp "phân tích" (hợp workshop / Alt-1) |
| H4 | **Kiểm tra outlier/attention sink trong TC-CLIP**: đo norm token và attention [CLS] theo lớp; nếu có outlier thì loại chúng khỏi seed selection hoặc dùng test-time register. | Registers (T4-11), test-time registers (T4-12) | 2 | 4; ≈ 3–5 giờ [Giả thuyết] | OpenAI CLIP B/16 sau fine-tune K400 có thể không có outlier, khi đó chỉ còn là kết quả âm tính (vẫn báo cáo) |

Tuỳ chọn tiết kiệm GPU: cache đặc trưng lớp l (training-free, các lớp < l giống nhau giữa các cấu hình). Ước lượng 16×197×768 fp16 ≈ 4,8 MB/view, nên dev1000 (2.000 view) ≈ 9,7 GB, cần kiểm tra hạn mức đĩa Kaggle [chưa xác minh]. [Diễn giải]

## 5. Điểm reviewer/giám khảo hay tấn công + thí nghiệm phòng thủ

| Điểm tấn công (nguồn) | Thí nghiệm phòng thủ |
|---|---|
| "Lợi ích của fusion rất nhỏ, có thể là nhiễu" (EViT, reviewer WtKh và soMj; [Forum, OpenReview 21/11/2021]) | Báo mean ± std trên 3 split UCF101 và 3 split HMDB51, kiểm định cặp (paired test) theo video giữa context-buffered và drop thẳng; báo kết quả âm tính nếu có |
| "Token bị loại không khôi phục được, kênh tóm tắt chứa gì?" (EViT, reviewer SSye) | Probe: dùng context token để phân loại / truy hồi nội dung frame bị cắt; so với LLF-style re-insertion |
| "Thiếu công trình liên quan" (AC chỉ ra TokenLearner cho EViT) | Trích đủ EViT, SPViT, Evo-ViT, BAT, Frequency-aware, MC-ViT, ResidualViT, Cropr, TempMe, vid-TLDR, STA |
| "FLOPs không phản ánh tốc độ" (GitHub EViT#5, DynamicViT#30, ToMe#39; reviewer GGy7 hỏi chi phí register) | Báo throughput ở batch 1 và batch tối đa, có/không giải mã, số vòng warm-up, precision, GPU (T4), dùng `torch.cuda.synchronize()`; báo cả latency |
| "Kết luận không tổng quát cho mọi mô hình" (Registers: claim với OpenCLIP bị rút lại; [Forum 22/11/2023]) | Chạy trên cả TC-CLIP và ViFi-CLIP, 2 dataset; nêu rõ giới hạn |
| "Vị trí và tỉ lệ cắt chọn tuỳ tiện" (EViT, reviewer SSye/y9ec/soMj) | Sweep l × keep rate trên dev1000 (không chọn trên test); báo độ nhạy |
| "So với baseline mạnh" (EViT phải bổ sung DynamicViT train từ đầu theo reviewer WtKh) | So với ToMe, vid-TLDR, STA-score, random, uniform-input (ít frame), LLF re-insertion, fused-token |

## 6. Danh sách [chưa xác minh]
- IdleViT / "No Token Left Behind: Efficient Vision Transformer via Dynamic Token Idling" (Xu et al.): venue theo kho UTS là LNAI 14471 (2024), chưa mở trang Springer; ngoài danh sách uy tín nên không đưa vào CSV.
- DynamicViT bản tạp chí TPAMI.
- ATS là Oral ở ECCV 2022 (chỉ có từ snippet tìm kiếm; trang ECVA không ghi).
- Danh sách 10 phương pháp và keep rate của "Which Tokens to Use?" (project page không liệt kê; chưa đọc full text).
- OpenAI CLIP ViT-B/16 (backbone TC-CLIP) có outlier norm cao / attention sink như OpenCLIP B/16 hay không.
- Representation Shift có đánh giá UCF101/HMDB51 hay không; số liệu Table của Token Transforming, TPS, BAT, SPViT, MCTF (mới đọc abstract).
- Venue của ToFe, Token Transforming, ResidualViT (chỉ arXiv tính đến 04/11/2026); PPT không có venue bình duyệt.
- Code URL chính thức của A-ViT, ToFu, Zero-TPrune, BAT, LookupViT, MC-ViT (để trống trong CSV).
- Đơn vị throughput trong TC-CLIP Table 6 (ghi chép nhóm ghi "đơn vị không ghi").
- Hạn mức đĩa output của Kaggle cho phương án cache đặc trưng.

## 7. Trạng thái
- **Paper mới**: 23 (T4-01 → T4-23), gồm 20 bình duyệt (CVPR ×5, ECCV ×4, NeurIPS ×3, WACV ×3, ICCV ×2, ICLR ×1, ICML ×1, ICCV Workshop ×1) và 3 preprint arXiv 2025 liên quan trực tiếp (ToFe, Token Transforming, ResidualViT).
- **Paper cũ xác minh lại**: 6 (L20 NeurIPS'21; L21 ICLR'22 Spotlight; **L22 chốt CVPR 2022**, pp. 12309–12318; L23 CVPR'22; L24 AAAI'22 qua Crossref DOI; **L25 PPT: không tìm thấy venue bình duyệt**, chỉ arXiv 2023).
- **Full text**: 4 (EViT, PPT, ToFu, Token Cropr). Đọc một phần phương pháp: Evo-ViT, MC-ViT, test-time registers, Frequency-aware (App. I), ResidualViT.
- **Forum**: 11 dòng: 5 OpenReview (3 ICLR'22 EViT, gồm cả comment của AC; 2 ICLR'24 Registers), 1 TMLR reproducibility, 5 GitHub (EViT#5, DynamicViT#30, ToMe#39, ToMe#35, ToMe PR#33).
- **Chỉ tiêu**: đạt hết (≥12 mới, ≥3 full text gồm EViT + PPT + ≥1 paper fusion/recycling (ToFu, Cropr), ≥3 forum).
- **Hạn chế**: không đọc được nguyên văn review ICLR 2022 của EViT (chỉ có phản hồi tác giả); NeurIPS/ICLR 2025 forum của PiToMe/Frequency-aware chưa quét review; tìm đe doạ G1 phía video mới làm 2 truy vấn extended, nên cần các track video kiểm tra chéo (đặc biệt ResidualViT, MC-ViT, EVAD L12, TempMe L02).
