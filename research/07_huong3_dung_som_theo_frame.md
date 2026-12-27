# 07 – Hướng 3: Dừng sớm theo frame, training-free (đặc tả chi tiết)

> Trạng thái: **đặc tả, chưa chạy thí nghiệm nào**. Ngày viết: 14/11/2026. Tên trong khảo sát: ứng viên **N1** (`literature/survey_2026-11/report.md` §bảng ứng viên, dòng 7) / **D1** (`literature/survey_2026-11/tracks/t6_notes.md` §4).
> Quy ước nhãn: **[Paper]** paper/code gốc báo cáo · **[Diễn giải]** nhận xét của nhóm · **[Giả thuyết]** chưa kiểm chứng · **[chưa xác minh]** chưa mở nguồn kiểm tra.
> Mọi con số có nguồn trong ngoặc. "(E003)" = dòng E003 trong `experiments/experiment_log.csv` hoặc file trong `results_path` của dòng đó.

---

## 1. Tóm tắt

Hướng này cho mô hình zero-shot xem frame theo thứ tự lồng nhau 1 → 2 → 4 → 8 → 16 và dừng ngay khi độ tự tin của phân phối lớp đủ cao, đo bằng margin top-1 − top-2 hoặc entropy. Nhờ vậy video "dễ" chỉ tốn vài frame, còn video "khó" mới phải xem đủ 16 frame. Phương pháp **training-free** vì chỉ dùng checkpoint công bố và một ngưỡng chọn trên tập dev, không cập nhật trọng số. Với ViFi-CLIP, đặc trưng video chỉ là trung bình đặc trưng các frame, nên chỉ cần cache 1 lần trên GPU rồi mô phỏng mọi chính sách trên CPU [Paper, code ViFi-CLIP – xem §3.2]. Câu hỏi nghiên cứu gắn với **RQ5** (trade-off Top-1 – GFLOPs) và **RQ7** (tổng quát sang HMDB51), đồng thời là biến thể "early exit" của Candidate D trong `05_methodology.md`. Đề xuất giả thuyết mới **H8** [Giả thuyết]: ở cùng GFLOPs trung bình trên HMDB51, chính sách dừng sớm theo margin cho Top-1 cao hơn đường uniform-K cố định (nội suy) ít nhất 1 điểm.

| ID đề xuất | RQ | Giả thuyết | Bác bỏ nếu | Thí nghiệm |
|---|---|---|---|---|
| H8 | RQ5, RQ7 | [Giả thuyết] Dừng sớm theo margin (ViFi-CLIP, zero-shot) hơn baseline K-đều cùng E[GFLOPs] ≥ 1 điểm Top-1 trên HMDB51 | Chênh < 1 điểm hoặc CI95 chứa 0 | E019 |
| H8-0 (giả thuyết không) | – | Dừng sớm không hơn một hỗn hợp ngẫu nhiên các K cố định có cùng chi phí trung bình | – | E019 |

> Đề xuất thêm H8 vào `03_research_hypotheses.md` (xem "Đề xuất cập nhật" ở cuối câu trả lời; file này **không** sửa file đó).

---

## 2. Liên hệ tài liệu

| Công trình | Cơ chế | Có học? | Dataset | Nguồn |
|---|---|---|---|---|
| FrameExit (Ghodrati et al., CVPR 2021) | Lấy mẫu tất định + chuỗi gate có học quyết định frame sớm nhất để thoát | Có (gate) | ActivityNet1.3, mini-Kinetics, HVU; không có UCF101. Abstract báo 1,3× / 2,1× ít GFLOPs hơn SOTA hiệu quả trên ActivityNet / mini-Kinetics | [Paper, abstract] (literature_matrix L28; literature_additions L28) |
| AdaFocus V2 (Wang et al., CVPR 2022) | Chọn patch không gian; có **conditional-exit** theo frame, áp dụng **không cần train thêm** trên mô hình đã train | Backbone/policy có học; luật thoát post-hoc | ActivityNet, FCVID, Mini-Kinetics, SSv1/v2, Jester; không có UCF101/HMDB51 | [Paper, abstract] (literature_matrix L30; literature_additions L30) |
| Uni-AdaFocus (TPAMI 2025) | Exit theo mẫu (video dễ thoát sớm), end-to-end | Có | 7 benchmark; UCF101/HMDB51 [chưa xác minh] | [Paper, abstract] (literature_additions L125) |
| FrameExit issue #3 | Baseline uniform của paper early-exit không tái lập độc lập được (backbone fine-tune, không có checkpoint baseline riêng) | – | – | [Forum] (forum_insights dòng 50) |

**Điểm khác biệt** [Diễn giải]:
1. Không có gate học, chỉ dùng độ tự tin zero-shot giữa video và text embedding. Vì vậy áp dụng được cho checkpoint CLIP-AR công bố mà không cần dữ liệu train có nhãn của dataset đích.
2. Mô hình là **zero-shot CLIP-AR** (ViFi-CLIP, TC-CLIP). Khảo sát T6 chưa thấy early exit training-free nào cho CLIP zero-shot AR (t6_notes Q3). Hạn chế đã biết: quét "Cited by" của FrameExit/AdaFocus thất bại (HTTP 429), nên có thể đã bỏ sót công trình (t6_notes, mục "Chỉ tiêu chưa đạt / hạn chế").
3. Baseline uniform tự tái lập từ cùng checkpoint và cùng cache, nên tránh được vấn đề FrameExit #3.
4. Độ mới đánh giá **3/5** (report.md, dòng N1). Rủi ro bị xem là "áp dụng AdaFocus V2 conditional-exit cho CLIP" [Diễn giải].

---

## 3. Hình thức hoá

### 3.1 Lưới 32 frame của cache

Video có $N$ frame giải mã được. ViFi-CLIP ở chế độ test lấy `SampleFrames(clip_len=1, frame_interval=1, num_clips=32, test_mode=True)`, tức là offset tại tâm đoạn [Paper, code ViFi-CLIP @ c3a33eb, `datasets/build.py` dòng 287 + `datasets/pipeline.py::_get_test_clips`; đã đọc 14/11/2026]:

$$p_j = \left\lfloor \left(j + \tfrac12\right)\frac{N}{32} \right\rfloor,\qquad j = 0,\dots,31 .$$

Gọi $\mathcal G_{32} = \{p_0,\dots,p_{31}\}$. Đặc trưng frame $f_j = \text{CLIP-visual}(x_{p_j}) \in \mathbb R^{512}$ là đầu ra của `image_encoder` (sau projection, **chưa** chuẩn hoá L2).

### 3.2 Đặc trưng video và logits (đã kiểm tra trong code chính thức)

[Paper, code `trainers/vificlip.py::ViFiCLIP.forward` @ c3a33eb, dòng 173–195, đọc 14/11/2026]: code lấy trung bình theo thời gian của embedding ảnh **chưa chuẩn hoá** (`image_features.view(b,t,-1).mean(dim=1)`), sau đó chuẩn hoá L2 cả đặc trưng video lẫn text, rồi nhân `logit_scale.exp()`. Code chính thức chạy lại text encoder ở **mỗi** lần forward. Ở zero-shot, prompt cố định nên text embedding không đổi giữa các video, và cache 1 lần cho kết quả tương đương [Diễn giải]. Giá trị $\exp(\text{logit\_scale})$ trong checkpoint `vifi_clip_10_epochs_k400_full_finetuned.pth`: [chưa xác minh], đọc và ghi lại ở E017.

Với tập chỉ số $S \subseteq \{0,\dots,31\}$, $|S| = K$:

$$v_S = \frac1K\sum_{j\in S} f_j,\qquad z_S = s\cdot \frac{v_S}{\lVert v_S\rVert}\,\hat T^{\top},\qquad p_S = \operatorname{softmax}(z_S),$$

trong đó $\hat T \in \mathbb R^{C\times 512}$ là text embedding đã chuẩn hoá (C = 101 cho UCF101, 51 cho HMDB51) và $s = \exp(\text{logit\_scale})$.

### 3.3 Tập lồng nhau $S_1 \subset S_2 \subset \dots \subset S_{16}$

Định nghĩa bằng **chia đôi bước nhảy** với offset vòng $c$ cố định:

$$S_K(c) = \left\{ (c + i\cdot\tfrac{32}{K}) \bmod 32 \;:\; i = 0,\dots,K-1 \right\},\qquad K \in \{1,2,4,8,16\}.$$

Tính lồng nhau: $i\cdot\frac{32}{K} = 2i\cdot\frac{32}{2K}$, nên $S_K \subset S_{2K}$ với mọi $c$. Định nghĩa này tương đương lấy $K$ phần tử đầu của thứ tự bit-reversal 5 bit, cộng thêm $c$ [Diễn giải]. Các frame mới ở mức $2K$ là $S_{2K}\setminus S_K$, đúng $K$ frame.

Không thể vừa lồng nhau vừa nằm đúng tâm đoạn ở mọi mức. Độ lệch so với tâm lý tưởng $(s_K-1)/2$ (đơn vị: ô lưới 32, $s_K = 32/K$) được tính bằng script, 14/11/2026 [Diễn giải]:

| $c$ | lệch ở K=1 / 2 / 4 / 8 / 16 | tổng | max |
|---|---|---|---|
| 0 | 15,5 / 7,5 / 3,5 / 1,5 / 0,5 | 28,5 | 15,5 |
| 8 | 7,5 / 0,5 / 3,5 / 1,5 / 0,5 | 13,5 | 7,5 |
| **11** | 4,5 / 3,5 / 0,5 / 1,5 / 0,5 | 10,5 | **4,5** |
| 12 | 3,5 / 4,5 / 0,5 / 1,5 / 0,5 | 10,5 | 4,5 |

**Mặc định $c = 11$** (tổng và max lệch nhỏ nhất). Khi đó $S_1=\{11\}$, $S_2=\{11,27\}$, $S_4=\{3,11,19,27\}$, $S_8=\{3,7,\dots,31\}$, $S_{16}=\{1,3,\dots,31\}$. $c$ chốt **trước** khi xem kết quả. Ablation duy nhất về offset: $c = 20$ (đối xứng gương của 11) để kiểm tra độ nhạy theo vị trí.

### 3.4 Độ tự tin và quy tắc dừng

Với $p = p_{S_K}$ đã sắp giảm dần $p_{(1)} \ge p_{(2)} \ge \dots$:

$$m_K = p_{(1)} - p_{(2)},\qquad \tilde H_K = -\frac{1}{\log C}\sum_{c=1}^{C} p_c \log p_c \in [0,1].$$

Entropy được chuẩn hoá theo $\log C$ để so sánh được UCF101 (C = 101) với HMDB51 (C = 51) [Diễn giải].

Chính sách $\pi_\tau$ có các mức $\mathcal K = (1,2,4,8,16)$:

$$K^\star(x) = \min\left\{K\in\mathcal K : m_K(x) \ge \tau_m\right\}\ \ (\text{hoặc } \tilde H_K(x) \le \tau_H),\qquad K^\star(x) = 16 \text{ nếu không mức nào đạt}.$$

Dự đoán là $\hat y(x) = \arg\max z_{S_{K^\star(x)}}$. **Tiêu chí chính được đăng ký trước: margin.** Entropy là tiêu chí phụ.

### 3.5 Chi phí kỳ vọng

$$\mathbb E[K] = \frac{1}{|D|}\sum_{x\in D} K^\star(x).$$

**ViFi-CLIP (cache lồng nhau, frame tính 1 lần, trung bình cập nhật tăng dần):**

$$\mathbb E[G_\text{ViFi}] = a_\text{ViFi}\cdot\mathbb E[K] + b_\text{ViFi} + \frac{G_\text{text}(C)}{|D|} + G_\text{policy},$$

với $a_\text{ViFi}=17{,}583$, $b_\text{ViFi}=-0{,}003$ GFLOPs (E003, summary.json). $G_\text{policy}$ là mỗi mức 1 phép nhân $512\times C$, khoảng $5\cdot 10^{-5}$ GFLOPs với C = 101, coi như bằng 0 [Diễn giải]. Phần text xem §6.

**TC-CLIP (không tái dùng được):** context token ghép các frame với nhau, nên thêm frame thì phải forward lại toàn bộ [Diễn giải]. Dừng ở mức $K^\star$ nghĩa là đã chạy mọi mức $\le K^\star$:

$$G_\text{TC}(K^\star) = \sum_{K\in\mathcal K,\,K\le K^\star}\left(a_\text{TC}K + b_\text{TC} + \mathbb 1_\text{full}\,G^\text{TC}_\text{text}\right),$$

với $a_\text{TC}=18{,}484$, $b_\text{TC}=3{,}774$ (E003, summary.json) và $G^\text{TC}_\text{text}=121{,}93$ GFLOPs mỗi view (101 lớp, E003). Ví dụ phần vision: dừng ở 16 tốn $18{,}484\cdot31 + 5\cdot3{,}774 \approx 591{,}9$ GFLOPs, gần gấp đôi 16 frame cố định (300,32, E003) [Diễn giải, tính từ hệ số E003]. **Hệ quả** [Giả thuyết]: với TC-CLIP, dừng sớm chỉ có lợi về GFLOPs khi phần lớn video dừng ở 1–2 frame. Vì vậy TC-CLIP ở đây dùng để kiểm tra *tiêu chí dừng có chuyển sang mô hình khác được không*, không phải nơi quyết định go/no-go.

---

## 4. Sơ đồ pipeline

```mermaid
flowchart LR
    subgraph GPU["GPU – chạy 1 lần (E017)"]
        V[Video UCF101 / HMDB51] --> D[Giải mã theo pipeline test ViFi-CLIP<br/>lưới G32 + lưới tâm U_K]
        D --> F[CLIP visual → f_j ∈ R^512<br/>fp16, chưa chuẩn hoá]
        L[Tên lớp + prompt] --> TX[Text encoder → T̂<br/>2 bộ nhãn HMDB51]
        F --> C[(Cache .npz<br/>+ manifest sha256)]
        TX --> C
    end
    subgraph CPU["CPU – mô phỏng (E018, E019)"]
        C --> B[Baseline K cố định<br/>S_K và U_K, K ∈ 1..32]
        C --> P[Chính sách dừng π_τ<br/>margin / entropy]
    end
    subgraph DEV["Chọn ngưỡng – chỉ dev"]
        P --> G[Lưới τ trên dev] --> OP[Chốt OP-A, OP-B<br/>ghi vào config trước khi mở test]
    end
    subgraph TEST["Đánh giá – test, 1 lần"]
        OP --> E[Top-1, E-K, E-GFLOPs<br/>trên test 3 split]
        B --> E
        E --> S[Bootstrap ghép cặp + kiểm định<br/>→ Go / No-go]
    end
    TC["TC-CLIP forward lại<br/>K ∈ 1,2,4,8,16, split 1 (E021)"] --> P
```

---

## 5. Giao thức thí nghiệm

Mã mới bắt đầu từ **E017** (số lớn nhất hiện có trong log là E016). Ước lượng giờ GPU dùng T4 Kaggle, không gồm cài đặt/tải dữ liệu, trừ khi ghi khác.

**Cơ sở ước lượng** [Giả thuyết]:
- E002 mất 1.275,7 s cho 3.783 video × 2 view × 16 frame (gồm giải mã), tức ≈ 0,34 s/video cho 32 frame (E002; `compute_budget.md` §2).
- CLIP vision ở 16 frame chạy 18,38 view/s, tức ≈ 294 frame/s khi chỉ tính model (E003).

### 5.1 Thí nghiệm tiên quyết (quy tắc 5 – tái lập baseline trước)

| ID | Trạng thái hiện tại | Mục tiêu cho Hướng 3 | GPU T4 | Nguồn |
|---|---|---|---|---|
| E002v | Có kết quả (`results_E001_E002/results/E002/vifi_clip_seed1024_3split/split_summary.json`: UCF101 32f 77,53 / 76,73 / 76,00, TB 76,75) nhưng **chưa có dòng trong `experiment_log.csv`** | Mốc tham chiếu ViFi-CLIP UCF101, dùng cho self-check cache | 0 (đã chạy) | split_summary.json |
| **E014** | planned | ViFi-CLIP zero-shot HMDB51 3 split, 32f: kiểm tra pipeline HMDB + checkpoint (giả thuyết: trong 2 điểm của 51,3 ± 0,6) | ≈ 0,43 h [Giả định, ghi trong E014] | E014 |
| **E013** (ít nhất split 1) | planned | TC-CLIP zero-shot HMDB51: mốc cho E021 | ≈ 0,43 h cho 3 split [Giả định, ghi trong E013] | E013 |
| E020 (mới) | – | Đo GFLOPs TC-CLIP ở T = 1, 2 (ngoài miền 4–16 của E003) và kiểm tra TC-CLIP **chạy được** với T = 1, 2 [chưa xác minh] | < 0,1 h [Giả thuyết] | – |

### 5.2 Thí nghiệm chính

| ID | Mục tiêu | Mô hình | Dataset / split | Biến độc lập | Biến cố định | GPU T4 | Đầu ra |
|---|---|---|---|---|---|---|---|
| **E017** | Cache đặc trưng frame + text embedding; self-check | ViFi-CLIP `vifi_clip_10_epochs_k400_full_finetuned.pth` (code c3a33eb + `patch_vificlip_kaggle.py`) | (a) Lõi: lưới $\mathcal G_{32}$ cho toàn bộ 13.320 video UCF101 + mọi video HMDB51 có trong 3 file split (≤ 4.590 test + dev, xem §7). (b) Lưới tâm $U_K$, K ∈ {1,2,4,8,16}: chỉ test split 1 + dev | – | Pipeline test chính thức (resize/crop: [chưa xác minh], đọc từ `val_pipeline`), 1 view, 224 px, fp16, chế độ tất định, **không drop_last** | (a) ≈ 1,3–2,0 h; (b) ≈ 0,5 h [Giả thuyết]. Trên 1 h với số frame tăng gấp đôi | `experiments/results/E017/{ucf101,hmdb51}_feats.npz`, `text_{ucf101,hmdb51_official,hmdb51_fixed}.npy`, `manifest.json` (sha256, N frame mỗi video, logit_scale) |
| **E018** | Đường baseline K cố định | ViFi-CLIP (từ cache) | UCF101 + HMDB51, test 3 split + dev | K ∈ {1,2,4,8,16,32}; cách lấy mẫu $S_K(c{=}11)$ / $U_K$ / $S_K(c{=}20)$ | Cache E017 | 0 (CPU) | `experiments/results/E018/fixedK.csv` + preds.pkl mỗi cấu hình |
| **E019** | Mô phỏng dừng sớm, chọn ngưỡng trên dev, đánh giá test, go/no-go | ViFi-CLIP (từ cache) | Như E018 | Tiêu chí (margin / entropy); τ (lưới §7) | $\mathcal K=(1,2,4,8,16)$, $c=11$, cache E017 | 0 (CPU) | `experiments/results/E019/{dev_grid.csv, op_locked.json, test_eval.csv, paired.csv, stop_hist.csv}` |
| **E021** | Kiểm tra tiêu chí dừng trên TC-CLIP (mô hình có context token) | TC-CLIP zero_shot_k400 (code 8728fe4 + `patch_tcclip_kaggle.py`) | UCF101 split 1 test (3.783) + dev UCF; HMDB51 split 1 test (1.530) + dev HMDB | K ∈ {1,2,4,8,16} với frame $S_K(c{=}11)$ lấy từ lưới 32 | 1 view, 224 px, fp16, wise_ft 0, chế độ tất định; giải mã 16 frame 1 lần rồi lấy tập con | ≈ 1,0–1,5 h [Giả thuyết: tổng thời gian model mỗi video ≤ 0,34 s theo throughput full 21,34 / 13,37 / 7,85 view/s ở 4/8/16f (E003), cộng giải mã, +39% do chế độ tất định (E005)] | `experiments/results/E021/<dataset>_<split>_K<K>/preds.pkl` + `ee_sim.csv` |
| E022 (tuỳ chọn, RQ5) | Đo thời gian chạy thật của pipeline dừng sớm ViFi-CLIP (batch co lại khi video thoát) so với K cố định | ViFi-CLIP | Input giả + 1 lần chạy UCF split 1 | Chính sách OP-A / OP-B vs K cố định | Theo CLAUDE.md mục 7: ghi GPU, batch, 224 px, số frame, fp16, có/không tính giải mã, 20 warm-up + 100 iter × 3 (như E003) | ≤ 0,3 h [Giả thuyết] | `experiments/results/E022/` |

**Self-check của E017 (nghiệm thu bắt buộc trước E018/E019):**
- Logits tính lại từ cache với $S = \{0..31\}$ phải khớp kết quả chạy chính thức: Top-1 UCF101 split 1 lệch ≤ 0,3 điểm so với 77,53 (E002v), và ≥ 95% video có cùng dự đoán.
- Kiểm tra tương tự cho HMDB51 so với E014.
- Ngưỡng 0,3 điểm / 95% là **đề xuất, cần nhóm chốt trước khi chạy**. Lý do: ở TC-CLIP, nhiễu fp16 ở chế độ không tất định làm đổi 5,66% dự đoán (E005).
- E002v chạy với val batch 2 drop_last, nên split 1 (3.783 video, số lẻ) có thể bị thiếu 1 video [Diễn giải]. Khi so sánh chỉ dùng phần giao.

---

## 6. Baseline và tính công bằng

### 6.1 Hai họ baseline K cố định (cùng checkpoint, cùng cache)
1. **$S_K$ lồng nhau** ($c = 11$): đúng các frame mà chính sách dừng sớm nhìn thấy ở mức K. So sánh này cô lập *lợi ích của việc chọn K theo từng video*.
2. **$U_K$ uniform chuẩn ở tâm đoạn**: $q_i = \lfloor (i+\frac12)N/K\rfloor$, giống `SampleFrames(num_clips=K, test_mode=True)`. Các vị trí này nói chung **không** nằm trên lưới 32 (với $K<32$, tâm đoạn ứng với chỉ số lưới không nguyên), nên phải cache riêng ở E017(b) [Diễn giải].
3. Ở mỗi K, "baseline tốt nhất" là $\max(S_K, U_K)$ trên chính tập được đánh giá. Cách chọn này thiên vị baseline, tức là bảo thủ cho phương pháp [Diễn giải].
4. Mốc trên: 32 frame (lưới $\mathcal G_{32}$ đầy đủ, đúng cấu hình chính thức của ViFi-CLIP).

### 6.2 So sánh ở cùng chi phí: nội suy bằng hỗn hợp ngẫu nhiên
E[K] của chính sách dừng sớm không phải số nguyên. Ta có thể gán ngẫu nhiên tỉ lệ $w$ video chạy $K_\text{hi}$ và phần còn lại chạy $K_\text{lo}$ để đạt bất kỳ chi phí trung bình nào giữa hai mức, với Top-1 kỳ vọng nội suy tuyến tính. Vì vậy baseline công bằng là **đường nội suy tuyến tính giữa các điểm K cố định liền kề**, không phải K nguyên gần nhất [Diễn giải; tương ứng yêu cầu so với "best uniform configuration" của reviewer, t6_notes].

$$B(g) = (1-w)\,\text{Acc}(K_\text{lo}) + w\,\text{Acc}(K_\text{hi}),\quad w = \frac{g - G(K_\text{lo})}{G(K_\text{hi})-G(K_\text{lo})}.$$

### 6.3 Quy ước chi phí (CLAUDE.md mục 7)
FLOPs đếm bằng **fvcore, 1 MAC = 1 FLOP**, mỗi view 1 × K × 3 × 224 × 224 (E003 summary.json, `flops_convention`). Các hệ số dưới đây là **xấp xỉ tuyến tính** theo số frame, fit trên T ∈ {4,6,8,12,16}.

| Mô hình | Vision: GFLOPs/frame (slope) | Intercept | R² | Text encoder | Cách tính text cho Hướng 3 | Nguồn |
|---|---|---|---|---|---|---|
| ViFi-CLIP (= CLIP frame-mean về FLOPs) | 17,583 | −0,003 | 1,0 | 115,71 GFLOPs mỗi lần forward với 101 lớp (= full 397,03 − vision 281,32 ở 16f) [Diễn giải, tính hiệu] | Cache 1 lần cho mỗi dataset → chia đều: 115,71 / 3.783 ≈ 0,03 GFLOPs/video (UCF split 1); **≈ 0** | E003 cost_table.csv, summary.json |
| TC-CLIP | 18,484 | 3,774 | 0,999923 | 121,93 GFLOPs mỗi view (101 lớp), chạy theo từng video (text phụ thuộc video) | Không cache được; dừng sớm phải chạy lại ở **mỗi** mức (§3.5) | E003 summary.json |

Lưu ý:
- Ở K = 1, 2 là **ngoại suy** ra ngoài miền đo. Với ViFi-CLIP, mỗi frame được tính độc lập nên tuyến tính là hợp lý [Diễn giải]. Với TC-CLIP phải đo lại ở E020.
- HMDB51 có 51 lớp. Phần text của TC-CLIP với 51 lớp chưa đo; ước lượng tỉ lệ theo số lớp ≈ 61,6 GFLOPs là [Giả thuyết], cần đo ở E020.
- **Go/no-go dùng GFLOPs "vision"** cho ViFi-CLIP. Vì text được cache, vision ≈ full (chênh ≈ 0,03 GFLOPs/video), nên chọn cách nào cũng không đổi kết luận. Với TC-CLIP luôn báo **cả hai** cột vision và full, tính luỹ kế theo §3.5.
- Throughput không suy ra từ GFLOPs. Nếu cần thì đo ở E022.

---

## 7. Chọn ngưỡng

### 7.1 Lưới ngưỡng
- Margin: $\tau_m \in \{0{,}00; 0{,}01; \dots; 1{,}00\}$, 101 giá trị. $\tau_m = 0$ nghĩa là luôn dừng ở K = 1; $\tau_m > 1$ nghĩa là luôn chạy tới 16.
- Entropy chuẩn hoá: $\tau_H \in \{0{,}00; 0{,}01; \dots; 1{,}00\}$.
- Nhiệt độ softmax giữ đúng $s$ của checkpoint, không tinh chỉnh. Mọi biến đổi đơn điệu của độ tự tin đều được lưới ngưỡng hấp thụ [Diễn giải].

### 7.2 Hai điểm vận hành được đăng ký trước (chốt trên dev, ghi vào `op_locked.json` + commit **trước** khi chạy test)
- **OP-A (ngân sách thấp):** τ có E[K] trên dev gần 4 frame nhất. Lý do: ở UCF101, uniform chỉ tụt có ý nghĩa thống kê tại T = 4 (−1,16 điểm, CI95 [−2,04; −0,34], E005), nên khoảng trống để thắng chỉ có ở ngân sách thấp (E005 conclusion) [Diễn giải]. Dùng cho tiêu chí go (a).
- **OP-B (giữ độ chính xác):** τ nhỏ nhất (E[K] nhỏ nhất) sao cho Top-1 trên dev ≥ Top-1 trên dev của $S_{16}$ − 0,5 điểm. Dùng cho tiêu chí go (b).
- Chọn riêng cho từng dataset theo phương án dev ở §7.3. Ghi lại E[K] và Top-1 trên dev của cả hai OP.

### 7.3 Tập dev: hai vấn đề và các phương án (**cần nhóm quyết định**)

**(i) UCF101 – dev1000 rò rỉ sang test split 2 và 3.** `ucf101_dev1000.txt` được lấy từ `trainlist01` (nhóm g08–g25). Đếm ngày 14/11/2026: 415 video thuộc g08–g14 (là test của split 2), 367 thuộc g15–g21 (test của split 3), và chỉ 218 thuộc g22–g25. Nếu chọn ngưỡng trên dev1000 rồi báo cáo split 2/3 thì 78,2% dev nằm trong test. Điểm này không có trong 4 điểm lệch ban đầu.

| Phương án | Mô tả | Ưu | Nhược |
|---|---|---|---|
| U-1 | Giữ dev1000, chỉ báo cáo split 1 cho kết quả có chọn ngưỡng | Không đổi gì | Không báo được TB 3 split; UCF101 thường báo TB 3 split (dataset.md §1) |
| **U-2 (đề xuất)** | Tạo `ucf101_devG22-25.txt` từ các nhóm g22–g25, không bao giờ là test ở split nào. Có 13.320 − (3.783 + 3.734 + 3.696) = 2.107 video (tính từ dataset.md §1); lấy toàn bộ hoặc 1.000 video phân tầng theo lớp, seed 0 | Không rò rỉ cho cả 3 split | Cần kiểm tra mọi lớp đều có video ở g22–g25 [chưa xác minh]; khác dev của E005/E006 |

**(ii) HMDB51 chưa có dev.** HMDB51 có 1.530 video test mỗi split (51 lớp × 30, dataset.md §2).

| Phương án | Mô tả | Ưu | Nhược |
|---|---|---|---|
| H-A | Chuyển ngưỡng chọn trên dev UCF sang HMDB51 | Không dùng dữ liệu HMDB để chọn; đơn giản | Margin/entropy phụ thuộc số lớp (51 vs 101) và độ khó, nên E[K] trên HMDB không kiểm soát được; entropy chuẩn hoá chỉ bù một phần [Diễn giải] |
| H-B | `hmdb51_dev` từ train split 1 (ví dụ 10 video/lớp = 510, seed 0), loại trùng với test split 1 | Hiệu chỉnh đúng miền; giống logic dev1000 | Video train split 1 có thể là test của split 2/3, nên rò rỉ giống (i) [chưa xác minh mức trùng] |
| **H-C (đề xuất)** | Dev từ các video **không là test ở split nào** (nhãn 1 = train hoặc 0 = không dùng trong cả 3 file split chính thức) | Không rò rỉ cho cả 3 split | Số video đủ dùng không: [chưa xác minh] (tổng clip 6.766 hay 6.849, dataset.md §2); nếu < ≈ 300 thì quay về H-B và chỉ báo cáo split 1 |

Dù chọn phương án nào, **luôn báo H-A làm phân tích độ nhạy**: ngưỡng có chuyển giữa các dataset được không cũng là một kết quả có giá trị [Diễn giải].

**(iii) Nhãn HMDB51.** `val*.txt` và CSV nhãn của TC-CLIP/ViFi-CLIP lệch nhau ở 2 cặp lớp (kick/kick_ball, sword/sword_exercise), ảnh hưởng 120/1.530 video mỗi split (7,84%) (dataset.md §2). E017 cache text cho cả 2 bộ nhãn. Đề xuất: **bộ đã sửa là kết quả chính**, bộ gốc để so được với E014/paper. Cần nhóm chốt.

### 7.4 Đường cong accuracy theo E[GFLOPs]
- Trục x là E[GFLOPs vision] theo §3.5 / §6.3; trục y là Top-1. Mỗi dataset 1 hình, trung bình 3 split, kèm thanh lỗi giữa các split.
- Vẽ: đường K cố định $S_K$ và $U_K$ (điểm và đường nội suy), đường dừng sớm (mọi τ), 2 điểm OP-A/OP-B đánh dấu riêng. Thêm TC-CLIP split 1 (E021) ở hình phụ, gồm 2 trục chi phí vision luỹ kế và full luỹ kế, cùng các điểm E005 làm tham chiếu.
- **Đường dừng sớm trên test chỉ để mô tả.** Mọi kết luận go/no-go dùng OP-A/OP-B đã chốt trên dev.

---

## 8. Go / No-go

### 8.1 Tiêu chí nguyên văn (bản nháp của nhóm)
> "Go nếu ở cùng GFLOPs trung bình, dừng sớm hơn cách dùng K frame đều nhau tốt nhất ≥ 1 điểm trên HMDB51; hoặc giảm ≥ 40% số frame mà mất ≤ 0,5 điểm trên cả 2 dataset."

### 8.2 Làm rõ để kiểm tra được (cách hiểu đề xuất, **cần nhóm chốt trước khi mở test**)
| | (a) | (b) |
|---|---|---|
| Mô hình | ViFi-CLIP (E019) | ViFi-CLIP (E019) |
| Điểm vận hành | OP-A | OP-B |
| Chi phí | GFLOPs **vision** (= full khi text cache) | Số frame trung bình E[K] |
| So với | $B(\mathbb E[G])$: nội suy K cố định tốt nhất (§6.2) | $S_{16}$ cố định |
| Ngưỡng | Top-1(EE) − B ≥ +1,0 điểm trên HMDB51 | E[K] ≤ 9,6 (giảm ≥ 40% so với 16) **và** Top-1(EE) − Top-1($S_{16}$) ≥ −0,5 điểm, trên **cả** UCF101 và HMDB51 |
| Tập báo cáo | TB 3 split nếu dev không rò rỉ (U-2/H-C); nếu không thì split 1 | Như (a) |

**Vấn đề của tiêu chí (b)** [Diễn giải]: với TC-CLIP trên UCF101, uniform 6–8 frame đã ngang 16 frame trong phạm vi nhiễu (E005). Như vậy chính baseline K = 8 cố định (giảm 50%) cũng có thể đạt (b) mà không cần dừng sớm. **Đề xuất** bổ sung (b'): ở OP-B, dừng sớm còn phải **không thua** $B(\mathbb E[G])$, tức chênh ≥ 0 và CI95 không nằm hẳn dưới 0. Nếu nhóm không thêm (b') thì báo cáo vẫn phải đặt (b) cạnh baseline K cố định cùng E[K] để tránh diễn giải sai.

### 8.3 Kiểm định thống kê (ghép cặp theo video)
- **So EE với $S_{16}$ (nhị phân, giống `analyze_e005_paired.py`):** hiệu Top-1 kèm bootstrap ghép cặp CI95 (2.000 lần lấy mẫu lại, seed 0), McNemar chính xác hai phía, % video đổi dự đoán, số video mất/được.
- **So EE với baseline nội suy (b_i không nhị phân):** với từng video, $b_i = (1-w)\mathbb 1[\text{đúng ở }K_\text{lo}] + w\,\mathbb 1[\text{đúng ở }K_\text{hi}]$, $d_i = \mathbb 1[\text{EE đúng}] - b_i$. Báo $\bar d$, bootstrap CI95 (2.000 lần, seed 0) và kiểm định hoán vị đảo dấu ghép cặp (10.000 lần, seed 0).
- **3 split:** bootstrap trong từng split rồi báo TB và độ lệch giữa các split. Quyết định dựa trên TB 3 split, kèm điều kiện cả 3 split cùng dấu.
- **Quy tắc ra quyết định đề xuất:** đạt ngưỡng ở ước lượng điểm **và** CI95 của (a) không chứa 0. Với (b), ước lượng điểm ≥ −0,5. Cần nhóm chốt.
- **So sánh bội:** 2 điểm vận hành × 2 dataset, cộng tiêu chí phụ (entropy) chỉ để mô tả. Ghi rõ là chưa hiệu chỉnh bội; nếu cần thì dùng Holm trên 2 kiểm định chính.

---

## 9. Rủi ro và kết quả âm tính

| Rủi ro | Mức | Cách phát hiện / giảm thiểu |
|---|---|---|
| **Static bias trên UCF101**: phần lớn video dừng ở K = 1–2 nên trông có vẻ tiết kiệm lớn, nhưng chỉ phản ánh dataset dễ (Huang et al. CVPR'18: ảnh hưởng của chuyển động giảm còn 6% trên UCF101 [Paper, abstract, t6_notes Q2]) | Cao | HMDB51 là nơi quyết định; báo histogram $K^\star$ theo dataset; so với $S_1$ cố định (nếu $S_1$ đã gần $S_{16}$ thì "tiết kiệm" là của dataset, không phải của chính sách) |
| Dừng sớm nhưng sai, do độ tự tin zero-shot bị lệch (miscalibration) | Trung bình | Báo tỉ lệ lỗi trong nhóm video dừng ở mỗi mức; báo ECE trên dev [Diễn giải: chỉ mô tả] |
| Ngưỡng không chuyển được giữa các dataset (số lớp khác nhau) | Trung bình | Entropy chuẩn hoá; phân tích độ nhạy H-A |
| Vị trí frame ở mức thấp lệch khỏi tâm (lồng nhau buộc lệch, §3.3) | Thấp–TB | So $S_K$ với $U_K$ ở cùng K; ablation $c = 20$ |
| TC-CLIP: chi phí luỹ kế khiến dừng sớm thua về GFLOPs (§3.5); TC-CLIP train ở 16 frame có thể tụt giả tạo khi test với ít frame (FFN "Temporal Frequency Deviation" [Paper, abstract, t6_notes]) | Cao | Báo trung thực; coi TC-CLIP là kiểm tra khả năng chuyển của tiêu chí, không phải hướng chính |
| GFLOPs giảm nhưng thời gian không giảm (batch có số frame khác nhau; giải mã vẫn chiếm phần lớn) | Trung bình | E022; ghi rõ có/không tính giải mã; 05_methodology Candidate D đã cảnh báo |
| Nhiễu fp16 làm cache khác lần chạy chính thức | Thấp | Self-check E017; chạy chế độ tất định |
| Tính mới bị xem là "áp dụng AdaFocus V2 conditional-exit cho CLIP" | Trung bình | Nhấn mạnh zero-shot, không dùng nhãn đích, có phân tích static bias; quét lại "Cited by" khi API hết giới hạn |

**Phân tích phụ bắt buộc báo cáo (mô tả, không dùng để chọn cấu hình):**
1. Histogram $K^\star$ trên test, theo dataset và split.
2. E[K] theo lớp: 10 lớp dừng sớm nhất và 10 lớp dừng muộn nhất trên mỗi dataset. Đối chiếu định tính với ý "nhiều lớp nhận ra được từ 1 frame" (Only Time Can Tell [Paper, abstract, t6_notes]).
3. Top-1 của từng nhóm video theo mức dừng, so với Top-1 của chính các video đó ở $S_{16}$.
4. Tương quan giữa $K^\star$ và độ khác nhau giữa các frame (ví dụ cosine trung bình của $f_j$ trong $\mathcal G_{32}$) [Giả thuyết: video ít thay đổi thì dừng sớm].

**Cam kết:** nếu No-go (ví dụ H8-0 đứng vững trên HMDB51), kết quả vẫn được ghi vào `experiment_log.csv`, vào báo cáo 2 tuần và đưa vào hướng "phân tích thực nghiệm" (`06_research_roadmap.md` §3) theo quy tắc 4 của CLAUDE.md.

---

## 10. Ngân sách GPU

| Bước | GPU T4 | Ghi chú |
|---|---|---|
| E014 (ViFi-CLIP HMDB51 3 split) | ≈ 0,43 h [Giả định, dòng E014] | Có thể chạy chung session với E017 |
| E013 split 1 (TC-CLIP HMDB51) | ≈ 0,15 h [Giả thuyết: 1/3 của 0,43 h ghi trong E013] | Cả 3 split ≈ 0,43 h |
| E020 (GFLOPs TC-CLIP T = 1, 2) | < 0,1 h [Giả thuyết] | Input giả, giống E003 (0,66 h cho 20 cấu hình × đo throughput) |
| E017(a) cache lõi $\mathcal G_{32}$ | ≈ 1,3–2,0 h [Giả thuyết] | ≈ 0,34 s/video × (13.320 UCF + ≤ 5.600 HMDB); số video HMDB [chưa xác minh] |
| E017(b) lưới tâm $U_K$ | ≈ 0,5 h [Giả thuyết] | 31 frame thêm × (3.783 + 1.530 + dev) video |
| E018, E019 | 0 | CPU |
| E021 (TC-CLIP, split 1) | ≈ 1,0–1,5 h [Giả thuyết] | §5.2 |
| E022 (tuỳ chọn) | ≤ 0,3 h [Giả thuyết] | – |
| Cài đặt/tải (2 session) | ≈ 0,5–1,0 h [Giả thuyết] | `compute_budget.md` §2 ước lượng ≈ 0,5 h mỗi notebook E013–E016 |
| **Tổng Hướng 3** | **≈ 4,0–6,0 h** (≈ 3,5–5,0 h nếu E014/E013 đã chạy trong lô E013–E016) | Khớp ước lượng 3–6 h của bản nháp |

So với `project/compute_budget.md`:
- Đã dùng ≥ 3,47 h (0,35 + 0,66 + 2,46; §3).
- Lô E013–E016 đã lên kế hoạch ≈ 4,5 h [Giả định, §2].
- Hạn mức Kaggle ≈ 30 h/tuần [chưa xác minh, §1].

Hướng 3 vừa trong 1 tuần hạn mức cùng với lô E013–E016. Tuy nhiên E006–E008 (≈ 8–12 h theo roadmap §1) sẽ phải dời sang tuần sau nếu chạy song song.

---

## 11. Câu hỏi mở cần nhóm / GVHD quyết định

1. **Dev UCF101 cho split 2/3:** 782/1.000 video dev1000 là test của split 2/3. Chọn U-1 (chỉ split 1) hay U-2 (tạo dev từ g22–g25)? Nếu chọn U-2 thì E006/E007 có cần đổi theo không?
2. **Dev HMDB51:** H-A, H-B hay H-C (§7.3)? Trước hết cần đếm số video không thuộc test ở split nào.
3. **Bộ nhãn HMDB51:** dùng bộ đã sửa (kick/kick_ball, sword/sword_exercise) làm kết quả chính, bộ gốc để so sánh?
4. **Tiêu chí go (b):** có thêm (b') "không thua baseline nội suy ở cùng E[GFLOPs]" không? Nếu không thì (b) có thể đạt ngay bằng K = 8 cố định.
5. **Quy tắc thống kê** cho go: ước lượng điểm + CI95 không chứa 0 (đề xuất), hay chỉ ước lượng điểm?
6. **Tập báo cáo go/no-go:** TB 3 split (cần dev không rò rỉ) hay chỉ split 1?
7. **Đăng ký trước:** tiêu chí chính là margin, $c = 11$, $\mathcal K = (1,2,4,8,16)$, OP-A ≈ 4 frame, OP-B = −0,5 điểm trên dev. Đồng ý không? Có thêm mức 32 vào $\mathcal K$ không?
8. **Phạm vi TC-CLIP:** chi phí luỹ kế (§3.5) làm TC-CLIP gần như chắc thua về GFLOPs. Giữ E021 (≈ 1–1,5 h) như kiểm tra khả năng chuyển của tiêu chí, hay bỏ để tiết kiệm GPU?
9. **Ngưỡng self-check E017** (≤ 0,3 điểm, ≥ 95% trùng dự đoán): chấp nhận hay đặt khác?
10. **Phạm vi cache:** chỉ E017(a) hay cả (a)+(b)? Không có (b) thì không có baseline $U_K$ chuẩn.
11. **E002v chưa có dòng log:** cần thêm dòng E002v (ViFi-CLIP UCF101 3 split, TB 76,75) để số tham chiếu của self-check truy được theo quy tắc 3.
12. **Thứ tự ưu tiên** so với E006–E008 (Candidate A/B/A+). Hướng 3 rẻ (≈ 4–6 h) và cho kết quả nhanh (3–5 ngày, report.md N1). Có chạy trước để có kết quả cho báo cáo #02 (29/11) không?
