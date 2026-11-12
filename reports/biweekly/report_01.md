# Báo cáo tiến độ NCKH – Số 01

**Đề tài:** Efficient Temporal Information Selection for Video Action Recognition
**Kỳ báo cáo:** 02/11/2026 – 15/11/2026 (Tuần 1–2)
**Thành viên:** Trương Đức Mạnh, Nguyễn Thị Ái Trâm · **GVHD:** TS. Dương Việt Hằng
**Ngày gửi:** 15/11/2026

> Quy ước: **[Paper]** = số liệu/khẳng định của paper gốc · **[Diễn giải]** = nhận xét của nhóm · **[Giả thuyết]** = chưa kiểm chứng.
> Mọi số liệu thí nghiệm có mã `Exxx` tra được trong `experiments/experiment_log.csv`.
> Ô ghi **[nhóm điền]** là thông tin chưa có trong repo – nhóm bổ sung trước khi gửi.

## Tóm tắt (đọc trong 1 phút)
1. **Đã tái lập baseline:** TC-CLIP zero-shot K400 → UCF101 split 1 đạt **81,15%** (2 view), lệch +0,75 điểm so với 80,4% (TB 3 split) [Paper] → đạt tiêu chí ≤ 2 điểm (E002).
2. **Chi phí:** GFLOPs phần ảnh 300,3/view, khớp 304 [Paper] (−1,2%). Text encoder của TC-CLIP chạy lại **cho từng video**, tốn cố định 121,9 GFLOPs (29% tổng ở 16 frame) mà giảm frame không giảm được (E003).
3. **Kết quả quan trọng nhất:** chỉ đưa **6–8 frame** vào từ đầu (38–50% GFLOPs phần ảnh) đã cho Top-1 **ngang 16 frame** trong phạm vi nhiễu; chỉ 4 frame mới thấp hơn có ý nghĩa (−1,2 điểm) (E005). **[Diễn giải]** Trên UCF101 zero-shot gần như không còn khoảng trống để phương pháp giảm frame *bên trong mạng* hơn baseline "ít frame từ đầu" ≥ 1 điểm như H2 yêu cầu → cần cô góp ý về hướng đi (mục 10) **trước** khi làm E006.
4. **H1 bị bác bỏ** theo thước đo đã đăng ký (cosine CLS giữa frame liền kề **giảm** theo độ sâu); thước đo hiệu chỉnh (centred) cho xu hướng tăng nhưng không đơn điệu (E004).
5. **Phát hiện kỹ thuật:** suy luận TC-CLIP trên GPU **không tái lập** giữa các lần chạy (5,7% dự đoán đổi, cùng cấu hình). Nhóm đã chuyển sang chế độ tất định cho mọi thí nghiệm.

## 1. Mục tiêu của kỳ này
Kỳ đầu tiên – mục tiêu lấy từ `research/06_research_roadmap.md` (Tuần 1–2).

| Mục tiêu | Người phụ trách | Trạng thái | Ghi chú |
|---|---|---|---|
| Gặp cô, chốt giao thức đánh giá, GPU, venue | M + T | [nhóm điền] | Câu hỏi ở `reports/supervisor_feedback/2026-11_questions.md`; chưa có biên bản trong repo |
| Đọc full text 10 paper lõi, viết paper notes | M, T | Đạt một phần [nhóm điền] | 6 note ở `literature/paper_notes/` mới ở lượt 1 (abstract/HTML), trừ TC-CLIP đã đọc paper + repo. Lượt 2–3 do nhóm đọc: [nhóm điền] |
| Hoàn thiện `literature_matrix.csv` | T | Đạt một phần | 63 dòng; cột `verified`: 20 `yes`, 25 `yes (abstract)`, 12 `partial`, còn lại abstract/HTML hoặc paper+repo – chưa xác minh lại từ full text |
| E001 – môi trường + toàn vẹn UCF101 | M, T | **Đạt** | 13.320 video, 101 lớp, split 1 test 3.783/3.783 decode được |
| E002 – tái lập zero-shot | M | **Đạt** | 81,15% (≤ 2 điểm so với 80,4) |
| E003 – GFLOPs, throughput, bộ nhớ | M | **Đạt** | Phần ảnh trong ±5% của 304 |
| E004 – dư thừa theo lớp (H1) | T | **Đạt** (đã chạy) | H1 bị bác bỏ theo thước đo đăng ký |
| E005 – đường "ít frame từ đầu" | T | **Đạt** | 5 mức frame × uniform + random 3 seed, thêm dev1000 |
| E011/E012 – HMDB51 + ViFi-CLIP | M | Chưa đạt | Notebook đã sẵn sàng, chưa chạy (ViFi-CLIP cần tải checkpoint thủ công) |

## 2. Công việc đã hoàn thành

| Việc | Người làm | Sản phẩm (đường dẫn file) | Tiêu chí nghiệm thu đạt? |
|---|---|---|---|
| Dựng môi trường TC-CLIP trên Kaggle T4 (không Apex, mmcv 1.7.2 bản lite, patch tối thiểu) | M [nhóm xác nhận] | `experiments/scripts/patch_tcclip_kaggle.py`, `project/environment.md` | Có – forward checkpoint + eval chạy được |
| Notebook E001+E002 | M | `experiments/notebooks/E001_E002_tcclip_zeroshot_kaggle.ipynb` | Có |
| Notebook E003 (đo chi phí) + script | M | `experiments/notebooks/E003_tcclip_cost_kaggle.ipynb`, `experiments/scripts/tcclip_cost.py` | Có – fvcore và `torch` FlopCounter lệch nhau < 0,2% |
| Notebook E004+E005, script eval 1 view có hook theo lớp, script kiểm tra đầu vào | T [nhóm xác nhận] | `experiments/notebooks/E004_E005_tcclip_layers_frames_kaggle.ipynb`, `experiments/scripts/tcclip_eval.py`, `tcclip_eval_check.py` | Có – clip đầu vào trùng từng bit với pipeline gốc (`E005/check/check_inputs.json`) |
| Dev set 1.000 video (từ train split 1, phân tầng theo lớp) | T | `experiments/configs/ucf101_dev1000.txt` | Có – sha256 khớp khi tạo lại trên Kaggle |
| Phân tích ghép cặp E005 (bootstrap + McNemar, theo lớp) | M + T | `experiments/scripts/analyze_e005_paired.py` → `E005/paired_vs_uniform_T16.csv`, `per_class_T4_vs_T16.csv` | Có |
| Notebook E011+E012 (HMDB51, ViFi-CLIP, CLIP gốc) | M | `experiments/notebooks/E011_E012_hmdb51_vificlip_kaggle.ipynb` | Chưa chạy |

## 3. Tài liệu đã đọc

| Paper | Venue, năm | Người đọc | Ghi chú (`literature/paper_notes/...`) | Ý chính liên quan đề tài |
|---|---|---|---|---|
| TC-CLIP | ECCV 2024 | [nhóm điền] | `2024_ECCV_TC-CLIP.md` (paper + repo) | Baseline chính; context token tăng chi phí: 304 vs 285 GFLOPs, throughput 24 vs 38 [Paper, Table 6] |
| TempMe | ICLR 2025 | [nhóm điền] | `2025_ICLR_TempMe.md` (lượt 1) | Gộp temporal token tiến trình trong CLIP (retrieval); gộp sớm hại [Paper] – trùng ý tưởng gốc của đề tài |
| STA | ICCV 2023 | [nhóm điền] | `2023_ICCV_STA.md` (lượt 1) | Cắt token tiến trình theo dư thừa thời gian, training-free [Paper] |
| vid-TLDR | CVPR 2024 | [nhóm điền] | `2024_CVPR_vid-TLDR.md` (lượt 1) | Gộp token training-free, đã thử trên ViFi-CLIP [Paper] |
| ToMe | ICLR 2023 | [nhóm điền] | `2023_ICLR_ToMe.md` (lượt 1) | Bipartite soft matching – TC-CLIP dùng lại để tạo context token |
| Video, How Do Your Tokens Merge? (Pollard & Wray) | CVPRW 2025 | [nhóm điền] | `2025_CVPRW_Video-How-Do-Your-Tokens-Merge.md` (lượt 1) | Khảo sát ToMe training-free cho video, lịch gộp theo lớp [Paper] |

## 4. Kết quả thí nghiệm

| Exp ID | Câu hỏi (RQ) | Cấu hình chính | Top-1 (%) | GFLOPs/view | Throughput (view/s) | So với baseline |
|---|---|---|---|---|---|---|
| E002 | Tái lập | 16f, 2×1 view, split 1, `wise_ft=0` | **81,15** (Top-5 96,85) | – | – (chỉ có thời gian eval, gồm giải mã) | +0,75 so với 80,4 [Paper, TB 3 split] |
| E003 | RQ5 | TC-CLIP 16f, phần ảnh / cả model (101 lớp) | – | **300,32** / 422,25 | 10,02 / 7,85 | Paper 304 → phần ảnh lệch −1,2% |
| E003 | RQ5 | CLIP frame-mean 16f, phần ảnh | – | 281,32 | 18,38 | ViFi-CLIP 285 [Paper] → −1,3%; TC-CLIP chậm hơn 45% (paper: −37%) |
| E004 | RQ1 | 16f uniform, 1 view, split 1 (3.783 video) | 80,70 | 300,32 | – | Xem mục 5–6 |
| E005 | RQ5 | 4 / 6 / 8 / 12 / 16 frame, uniform, 1 view | 79,54 / 80,91 / 80,99 / 80,33 / 80,70 | 78,5 / 114,6 / 151,0 / 224,7 / 300,3 (phần ảnh) | 49,45 / 29,78 / 21,18 / 13,72 / 10,02 (phần ảnh, E003) | Chỉ 4f thấp hơn 16f có ý nghĩa: −1,16 [CI95 −2,04; −0,34], McNemar p = 0,009 |
| E005 | RQ5 | Như trên, random (TB ± std, 3 seed) | 79,29±0,30 / 80,12±0,32 / 80,57±0,05 / 80,71±0,19 / 81,05±0,24 | như trên | như trên | 4f: −1,08 đến −1,67 (p ≤ 0,013); 6–12f: CI95 chứa 0 |
| E005 | – | Dev1000, uniform, 4–16f | 77,6 / 76,6 / 78,5 / 79,1 / 79,9 | như trên | – | Dùng để chọn cấu hình E006, không dùng test |

**Điều kiện đo:**
- Top-1 (E002, E004, E005): Kaggle Tesla T4, batch 8, fp16 `torch.autocast` (model fp32), 224 px, checkpoint `zero_shot_k400` (sha256 đã kiểm tra), split 1 test (3.783 video). E004/E005 dùng 1 view và **chế độ tất định**; E002 dùng 2 view, chế độ mặc định.
- GFLOPs: fvcore, 1 MAC = 1 FLOP, 1 view, 101 tên lớp UCF101.
- Throughput (E003): T4, fp16 autocast, batch 8 view, input ngẫu nhiên đã nằm trên GPU (**không** tính giải mã), 20 vòng warm-up + 100 vòng đo, 3 lần lặp, chế độ GPU mặc định.

## 5. Hình và bảng

**Hình 1 – E005:** Top-1 theo GFLOPs/view khi đưa ít frame vào từ đầu (trái: phần ảnh; phải: cả model).
![E005](../../experiments/results/results_E004_E005/results/E005/top1_vs_gflops.png)

**Hình 2 – E004:** cosine giữa 2 frame liền kề theo lớp, mean ± std qua 3.783 video (hàng trên: raw; hàng dưới: centred).
![E004](../../experiments/results/results_E004_E005/results/E004/layer_cosine.png)

**Bảng 1 – E004, lớp 1 → lớp 12** (`E004/summary.json`):

| Thước đo | Lớp 1 | Lớp 12 | Hiệu (CI95) | % video tăng | Số bước tăng / 11 |
|---|---|---|---|---|---|
| CLS raw (đã đăng ký cho H1) | 0,9998 | 0,9768 | −0,023 (−0,024; −0,022) | 0% | 4 |
| CLS centred | 0,957 | 0,978 | +0,021 (0,020; 0,022) | 77,7% | 6 |
| Patch cùng vị trí, raw | 0,756 | 0,827 | +0,071 (0,069; 0,074) | 83,1% | 6 |
| Patch cùng vị trí, centred | 0,623 | 0,709 | +0,086 (0,083; 0,089) | 78,1% | 7 |

## 6. Nhận xét kỹ thuật
- **UCF101 zero-shot gần như không nhạy với số frame từ 6 trở lên.** Từ 6 đến 12 frame, Top-1 nằm trong ±0,4 điểm so với 16 frame, và mọi khoảng tin cậy đều chứa 0. Đổi số frame làm đổi 8–11% dự đoán, cùng bậc với nhiễu số học (5,7%). **[Diễn giải]** Phù hợp với rủi ro "UCF101 thiên về ngoại cảnh" đã nêu trong `03_research_hypotheses.md`.
- **Hệ quả cho H2 [Diễn giải]:** H2 yêu cầu phương pháp giảm trong mạng hơn uniform-input ≥ 1 điểm ở cùng GFLOPs. Từ khoảng 115 GFLOPs phần ảnh trở lên, uniform-input đã bằng model 16 frame; để hơn 1 điểm, phương pháp phải *vượt* model đầy đủ – khó xảy ra với cách training-free. Khoảng trống chỉ còn ở ngân sách quanh mức 4 frame (≈ 26% GFLOPs phần ảnh), nơi model 16 frame hơn 1,2–1,7 điểm – vừa sát ngưỡng.
- **Ngân sách GFLOPs cần định nghĩa lại:** text encoder của TC-CLIP tốn cố định 121,9 GFLOPs/video (29% ở 16 frame, 61% ở 4 frame). Giảm 50% phần ảnh chỉ giảm 35% tổng (422 → 273). Paper báo 304, tức chỉ tính phần ảnh **[Diễn giải]**. H2 cần ghi rõ "≈ 40% GFLOPs" là của phần ảnh hay của cả model.
- **Throughput theo kịp FLOPs:** phần ảnh 4 frame nhanh gấp 4,9 lần 16 frame (FLOPs 26%) – bước tạo context token (ToMe) chiếm tỉ trọng lớn hơn khi nhiều frame **[Diễn giải]**. TC-CLIP chậm hơn CLIP frame-mean 45% dù FLOPs chỉ hơn 6,8%, cùng chiều với paper (−37%) [Paper].
- **H1:** cosine CLS raw rất cao (0,98–1,00) ở mọi lớp vì CLS đầu vào giống hệt nhau ở mọi frame và một kênh của residual stream chiếm gần hết chuẩn vector – thước đo raw bị bão hoà. Sau khi trừ vector trung bình theo lớp (centred), độ tương đồng tăng từ lớp 1 đến 12 nhưng không đơn điệu: đỉnh ở lớp 3, giảm ở lớp 6–8, cao lại ở lớp 10–11. **[Diễn giải]** Gợi ý lớp 9–11 là vị trí giảm frame ít rủi ro nhất – cùng chiều với lịch của TempMe [Paper], nhưng bằng chứng yếu.
- **Lớp bị ảnh hưởng nhiều nhất khi chỉ dùng 4 frame** (`per_class_T4_vs_T16.csv`): Lunges 95 → 73%, Fencing 91 → 74%, PizzaTossing 70 → 52%, Nunchucks 26 → 11%. Chỉ 8/101 lớp đổi ≥ 10 điểm. Có thể dùng làm "tập con nhạy thời gian" cho phân tích sau **[Giả thuyết]**.
- **1 view so với 2 view:** uniform 16 frame 1 view đạt 80,70, so với 81,15 của E002 (2 view). Hai lần chạy khác cả số view lẫn chế độ tính, nên không tách được nguyên nhân.
- **Dev1000 thấp hơn test 1,9–4,3 điểm** và xếp hạng các mức frame không giống test (dev gần đơn điệu hơn, trừ điểm 6 frame). **[Diễn giải]** Trên test, khoảng tin cậy của hiệu ghép cặp đã rộng khoảng ±0,7 điểm; dev chỉ có 1.000 video nên nhiễu lớn hơn khoảng $\sqrt{3783/1000} \approx 2$ lần. Khi chọn cấu hình E006 trên dev cần dùng kiểm định ghép cặp, không so Top-1 trần.

## 7. Khó khăn gặp phải
| Khó khăn | Ảnh hưởng | Đã thử | Cần hỗ trợ? |
|---|---|---|---|
| Suy luận TC-CLIP trên GPU không tái lập: `scatter_reduce` trong ToMe (`tome/merge.py:78`) dùng atomic, sai số ~1e-6 bị bipartite matching khuếch đại; kết quả còn phụ thuộc bố cục bộ nhớ của batch | Cùng cấu hình đổi 5,7% dự đoán (`nondet_probe.json`); E002 chỉ là 1 lần rút từ quá trình có nhiễu | Bật `torch.use_deterministic_algorithms` + đưa batch về contiguous → trùng từng bit giữa các lần chạy; đổi lại phần model chậm hơn 39% | Không |
| `mmcv 1.7.2` không build được trên Python 3.13 của Kaggle | Mất thời gian dựng môi trường | Vá 1 dòng `setup.py` khi build (chi tiết `project/environment.md`) | Không |
| File nhãn HMDB51 của repo lệch ở 2 cặp lớp (kick/kick ball, sword/sword exercise) – 7,84% video split 1 | Số HMDB51 đã công bố có thể chịu lỗi này **[Diễn giải]** | Báo cáo cả `top1` (nhãn gốc) và `top1_labels_fixed` (`project/dataset.md`) | Không |
| Checkpoint ViFi-CLIP chỉ có link SharePoint | E012 phải tải thủ công | Notebook nhận file qua Kaggle Input | Không |
| GPU miễn phí: tổng đã dùng ≥ 3,5 giờ T4 (E002 0,35 + E003 0,66 + E004/E005 2,46; chưa tính cài đặt) | Còn trong hạn mức | Ablation 1 view, split 1 | Chờ cô trả lời câu hỏi về GPU lab |

## 8. Các quyết định đã đưa ra
| Ngày | Quyết định | Lý do / bằng chứng | Phương án thay thế đã loại |
|---|---|---|---|
| 03/11 | Giao thức chính: zero-shot với checkpoint công bố + phương pháp training-free (**chờ cô xác nhận**) | Không train lại được trên K400 với GPU miễn phí (`project/compute_budget.md`) | Supervised trên UCF101 (TC-CLIP không báo số để so) |
| 03/11 | Chọn cấu hình trên dev1000 (1.000 video từ train split 1), test split 1 chỉ dùng cho cấu hình đã chốt | Tránh overfit siêu tham số trên test | Chọn trực tiếp trên test |
| 12/11 | Mọi thí nghiệm dùng chế độ tất định + batch contiguous | `nondet_probe.json`: 214/3.783 dự đoán đổi khi chạy lại cùng cấu hình | Chạy nhiều lần rồi lấy trung bình (tốn GPU gấp nhiều lần) |
| 12/11 | Thêm thước đo cosine **centred** cho E004 (sau khi đã đặt H1); vẫn báo cáo thước đo raw đã đăng ký, H1 kết luận theo raw | Cosine raw bão hoà (0,98–1,00 ở mọi lớp) nên ít phân biệt | Chỉ dùng LayerNorm (đã thử local: vẫn bão hoà) |
| 12/11 | GFLOPs báo cáo tách 2 phần: `vision` và `full` | Text encoder cố định 121,9 GFLOPs; paper chỉ tính phần ảnh | Chỉ báo 1 con số |

## 9. Kế hoạch 2 tuần tới (16/11 – 29/11)
Phụ thuộc góp ý của cô ở mục 10. Kế hoạch dưới đây giữ được cho cả nhánh Go lẫn Pivot.

| Việc | Người phụ trách | Sản phẩm | Tiêu chí nghiệm thu | Hạn |
|---|---|---|---|---|
| Chạy E011 + E012 (HMDB51 TC-CLIP; ViFi-CLIP và CLIP gốc trên UCF101/HMDB51) | M | `results/E011`, `results/E012` | E011 lệch ≤ 2 điểm so với 54,2 [Paper]; E012 lệch ≤ 2 điểm so với README ViFi-CLIP | 20/11 |
| Đường "ít frame từ đầu" trên HMDB51 (như E005, mã mới đề xuất E013) | T | `results/E013` | ≥ 5 mức frame, random 3 seed; kiểm định ghép cặp như E005 | 22/11 |
| Hook giảm frame dùng chung + self-check | M | `experiments/scripts/temporal_reduce.py` | Với $\rho = 1$ trùng từng bit với `E005/test_uniform_T16`; GFLOPs khớp công thức | 22/11 |
| E006 (Candidate A) – chỉ quét ở ngân sách thấp (≤ ≈ 35% GFLOPs phần ảnh), trên dev1000 | M | Bảng + điểm trên Hình 1 | ≥ 12 cấu hình; random 3 seed; so với uniform-input cùng GFLOPs | 27/11 |
| Đọc lượt 2–3 các paper P0, cập nhật `literature_matrix.csv` | M + T | paper notes | Mỗi note có ≥ 1 bảng số chép kèm số Table | 27/11 |
| Báo cáo #02 + quyết định Go/Pivot | M + T | `reports/biweekly/report_02.md` | Có mục quyết định theo cổng ở `06_research_roadmap.md` §3 | 29/11 |

## 10. Câu hỏi cần cô góp ý
1. **Hướng đi sau E005.** Trên UCF101 zero-shot, 6–8 frame đầu vào đã ngang 16 frame, nên phương pháp giảm frame trong mạng khó hơn baseline ≥ 1 điểm như H2 đặt ra. Nhóm đề xuất 3 phương án, cô thấy hướng nào phù hợp?
   (a) giữ UCF101 nhưng tập trung vào ngân sách thấp (≈ 4 frame), nơi còn khoảng trống 1,2–1,7 điểm;
   (b) chuyển trọng tâm sang dataset nhạy thời gian hơn – HMDB51 trước, sau đó dataset có checkpoint TC-CLIP (SSv2 few-shot: **[chưa xác minh]** có checkpoint công bố);
   (c) chuyển sang hướng phân tích thực nghiệm có kiểm soát (Alt-1), trong đó kết quả "ít frame từ đầu là baseline rất mạnh trên UCF101" là một phát hiện.
2. **Ngân sách trong H2:** nên tính theo GFLOPs phần ảnh (như paper) hay cả model (gồm text encoder chạy theo từng video)?
3. **Thước đo cho H1:** cô có chấp nhận dùng cosine centred làm thước đo chính cho các phân tích sau (vẫn báo cáo raw), hay giữ nguyên raw?
4. **Tính tái lập:** nhóm có nên báo cáo trong bài báo rằng TC-CLIP gốc không tái lập trên GPU (5,7% dự đoán đổi), và chạy lại E002 ở chế độ tất định cho bảng cuối không?
5. **Các câu hỏi của buổi gặp Tuần 1** (giao thức, GPU lab, venue – `reports/supervisor_feedback/2026-11_questions.md`): [nhóm điền – xoá nếu cô đã trả lời].
