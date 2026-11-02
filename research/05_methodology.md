# 05 – Phương pháp: các ứng viên

> Tất cả là **thiết kế đề xuất [Giả thuyết]**, chưa cài đặt. Ký hiệu theo `01_problem_definition.md`. **Không cài đặt ứng viên nào trước khi E002 (tái lập baseline) đạt tiêu chí.**
> Thứ tự triển khai đề xuất: A (rẻ nhất, cần cho mọi so sánh) → B → A+ (đóng góp tiềm năng) → C, D (chỉ khi A/B cho tín hiệu tốt).

Ký hiệu chung: ở lớp $l$ có $T_l$ temporal token; $c_t^{(l)} \in \mathbb{R}^D$ = CLS của token $t$; $P_t^{(l)} \in \mathbb{R}^{196 \times D}$ = patch tokens; $m_t$ = kích thước. Tập lớp giảm $\mathcal{S} \subset \{2..L\}$ (ví dụ $\{5, 9\}$), tỉ lệ giữ $\rho$ (ví dụ 0,5).

## Hàm điểm quan trọng dùng chung (cho RQ3)

| Ký hiệu | Công thức | Chi phí | Ghi chú |
|---|---|---|---|
| $s^\text{rand}$ | ngẫu nhiên | 0 | Baseline bắt buộc, ≥ 3 seed |
| $s^\text{unif}$ | giữ frame theo bước đều | 0 | Baseline bắt buộc |
| $s^\text{red}_t$ | $1 - \max_{t' \in \mathcal{N}(t)} \cos(c_t, c_{t'})$, $\mathcal{N}(t)$ = frame liền kề | $O(T_l D)$ | Dư thừa thời gian (tinh thần STA, đơn giản hoá ở mức frame) |
| $s^\text{dev}_t$ | $1 - \cos(c_t, \bar c)$, $\bar c = \sum m_t c_t / T$ | $O(T_l D)$ | Frame khác trung bình video = nhiều thông tin |
| $s^\text{attn}_t$ | tổng attention [CLS]→patch của các seed token của frame $t$ (TC-CLIP đã tính, Eq. 5) | ≈ 0 (tái dùng) | Chỉ có với TC-CLIP |
| $s^\text{ctx}_t$ | số seed token của frame $t$ còn "sống" độc lập (không bị gộp) sau bipartite matching tạo context | ≈ 0 (tái dùng) | Frame có nội dung riêng → ít bị gộp |

---

## Candidate A – Progressive Temporal Token Pruning

**1. Công thức.** Tại $l \in \mathcal{S}$: $T_{l} = \lceil \rho \, T_{l-1} \rceil$, giữ tập $K_l = \operatorname{TopK}_{T_l}(s^{(l)})$, các lớp sau chỉ xử lý $X^{(l)}[K_l]$. Ngoài $\mathcal{S}$: $T_l = T_{l-1}$. Kích thước: frame giữ lại có $m_t$ không đổi (đặc trưng video $v$ = trung bình các frame còn lại) – hoặc biến thể "absorb": phân bổ $m$ của frame bị cắt cho frame giữ lại gần nhất theo thời gian.

**2. Thuật toán.**
```
for l in 1..L:
    if l in S:
        s = score(X, l)                  # một trong các hàm điểm ở trên
        keep = topk(s, ceil(rho * T_cur)); keep.sort()   # giữ thứ tự thời gian
        X = X[keep]; m = m[keep]
    X = block_l(X)                        # với TC-CLIP: context tạo từ các frame còn lại
v = weighted_mean(cls(X), m)
```

**3. Tích hợp.** Hook vào vòng lặp các block của image encoder TC-CLIP (forward của visual transformer). Training-free trên checkpoint `zero_shot_k400`; sau đó tuỳ chọn fine-tune few-shot.

**4. Độ phức tạp.** $C \approx C_\text{layer}\sum_l T_l + O(|\mathcal{S}| T D)$. Với $\mathcal{S}=\{5,9\}, \rho=0{,}5, T=16$: $\sum T_l = 112$ → ≈ 58% chi phí encoder ảnh.

**5. Ưu.** Đơn giản nhất; FLOPs giảm thật; tensor đều (cùng $T_l$ cho mọi video trong batch) → throughput tăng thật.
**6. Hạn chế.** Mất hẳn thông tin frame bị cắt; với UCF101 có thể "dễ" nên random cũng tốt.
**7. Độ khó cài đặt.** Thấp (≈ 50–100 dòng, phần lớn là hook).
**8. Hành vi kỳ vọng.** Giảm muộn ($\mathcal{S}$ ở lớp sâu) hại ít; $s^\text{red}$/$s^\text{dev}$ hơn random ít ở $\rho$ lớn, rõ hơn ở $\rho$ nhỏ. [Giả thuyết H3, H4]
**9. Ablation.** $\mathcal{S}$ (vị trí), $\rho$, hàm điểm, có/không absorb $m$, số frame đầu vào $T \in \{8, 16\}$.

### Candidate A+ – Context-preserving pruning (chỉ với TC-CLIP) – ứng viên đóng góp (G1, RQ6)
Khi frame $t$ bị cắt ở lớp $l$, **giữ seed token** của nó (≈ 59 token, từ lớp $l-1$) trong bộ đệm $\mathcal{M}$; ở các lớp sau, context tokens được tạo từ seed của frame đang hoạt động **∪ $\mathcal{M}$** (bộ đệm cố định, không cập nhật qua block nữa – hoặc chỉ cập nhật bằng FFN của context).
- Chi phí thêm: bipartite matching trên nhiều seed hơn ($O((|\text{seed}| + |\mathcal{M}|)^2 D)$ – cần đo), **không** thêm query → phần lớn tiết kiệm của A được giữ.
- Kiểm tra: A+ vs A ở cùng lịch; TC-CLIP vs ViFi-CLIP dưới cùng lịch (H6).
- Rủi ro: seed token "cũ" (từ lớp nông) lệch phân phối với lớp sâu → có thể cần chiếu tuyến tính nhỏ + fine-tune few-shot. Đây là chỗ có thể cần train.

---

## Candidate B – Progressive Temporal Token Merging

**1. Công thức.** Tại $l \in \mathcal{S}$, ghép cặp frame **liền kề** (ràng buộc thời gian): tập chẵn $\mathcal{A}$, tập lẻ $\mathcal{B}$; với mỗi $a \in \mathcal{A}$, đối tác $b(a) \in \{a-1, a+1\}$ có độ tương đồng
$$\text{sim}(a,b) = \tfrac{1}{N}\sum_{i=1}^{N} \cos\big(X_a[i], X_b[i]\big) \quad\text{(theo vị trí)}\quad \text{hoặc}\quad \cos(c_a, c_b)$$
Gộp $r = T_{l-1} - T_l$ cặp có sim cao nhất:
$$X_{ab} = \frac{m_a X_a + m_b X_b}{m_a + m_b}, \qquad m_{ab} = m_a + m_b$$
Biến thể *token-level*: thay trung bình theo vị trí bằng bipartite matching giữa $2N$ token của cặp → giữ $N$ token (tránh nhoè khi vật/camera chuyển động; đắt hơn: $O(N^2 D)$/cặp).
Đặc trưng cuối: $v = \sum_t m_t c_t^{(L)} / T$. Với ViFi/TC-CLIP có thể thêm *proportional attention* ($\log m$ cộng vào logit attention của context) như ToMe.

**2. Thuật toán.** như A, thay bước `topk` bằng `merge_adjacent(X, m, r)`.
**3. Tích hợp.** Như A. Thuật toán bipartite có sẵn trong code TC-CLIP (ToMe) → tái dùng, đổi không gian ghép từ "token" sang "frame".
**4. Độ phức tạp.** Như A + $O(T_l N D)$ để tính sim theo vị trí (nhỏ so với $C_\text{layer}$).
**5. Ưu.** Không bỏ hẳn thông tin; phù hợp đoạn video tĩnh (UCF101).
**6. Hạn chế.** Trung bình theo vị trí làm nhoè chuyển động; chỉ gộp liền kề có thể bỏ lỡ frame giống nhau ở xa.
**7. Độ khó.** Trung bình (thấp với bản theo vị trí; trung bình–cao với bản token-level).
**8. Kỳ vọng.** Hơn A ở mức giảm mạnh (H5); gần A ở mức giảm nhẹ.
**9. Ablation.** sim theo CLS vs theo vị trí vs token-level; liền kề vs toàn cục; có/không trọng số $m$; lịch kiểu TempMe (lớp 9–11) vs lịch sớm.

---

## Candidate C – Hybrid (gộp + cắt)

**Công thức.** Tại mỗi $l \in \mathcal{S}$: (1) gộp $r_m$ cặp liền kề có sim > ngưỡng (dư thừa); (2) trong phần còn lại, cắt $r_p$ frame có $s^\text{dev}$ thấp nhất (ít thông tin), tuỳ chọn gộp tất cả frame bị cắt thành 1 "fused frame" (kiểu EViT fuse inattentive tokens). $T_l = T_{l-1} - r_m - r_p$.
**Ưu.** Tách hai loại "thừa": giống nhau (gộp) và không liên quan (cắt).
**Hạn chế.** Thêm siêu tham số ($r_m$, $r_p$, ngưỡng) → rủi ro overfit cấu hình trên tập test. **Bắt buộc** chọn siêu tham số trên tập validation tách từ train split, không trên test.
**Độ khó.** Trung bình. **Chỉ làm nếu** A và B cho thấy hai cơ chế mạnh ở các vùng khác nhau.
**Ablation.** Tỉ lệ $r_m : r_p$; có/không fused frame.

---

## Candidate D – Adaptive Temporal Selection (theo nội dung)

**Công thức.** Thay $\rho$ cố định bằng ngưỡng: tại $l \in \mathcal{S}$ gộp mọi cặp liền kề có $\text{sim} > \tau_l$ → $T_l$ phụ thuộc video. Ngân sách trung bình điều khiển bằng $\tau$. Biến thể: dừng sớm (early exit) khi phân phối lớp (so với text embedding) đủ chắc chắn – liên quan FrameExit.
**Ưu.** Video tĩnh tiết kiệm nhiều, video nhiều chuyển động giữ nhiều.
**Hạn chế.** Số token khác nhau trong batch → phải padding + mask, hoặc batch = 1 → **FLOPs giảm nhưng throughput có thể không tăng**. Báo cáo cần cả FLOPs trung bình và phân phối $T_l$.
**Độ khó.** Cao (batching). Làm sau cùng, có thể chỉ phân tích offline (đo bao nhiêu video có thể giảm bao nhiêu) mà chưa cần tối ưu tốc độ.
**Ablation.** $\tau$; phân phối $\sum T_l$ theo lớp hành động; tương quan với mức chuyển động.

---

## Ablation tổng hợp (Tuần 4 trở đi)

| Nhóm | Biến độc lập | Giữ cố định |
|---|---|---|
| Tỉ lệ giữ | $\rho \in \{0{,}75; 0{,}5; 0{,}25\}$ | $\mathcal{S}$, hàm điểm, checkpoint, split, view |
| Vị trí giảm | $\mathcal{S} \in \{\{3\},\{5\},\{7\},\{9\},\{5,9\},\{4,7,10\}\}$ ở cùng $\sum T_l$ | $\rho$ điều chỉnh để cùng GFLOPs |
| Hàm điểm | rand / unif / red / dev / attn / ctx | lịch |
| Cơ chế | A / B (3 biến thể sim) / A+ / C | lịch, GFLOPs |
| Số frame đầu vào | $T \in \{8, 16\}$ (32 nếu bộ nhớ cho phép) | lịch tương đối |
| Mô hình | TC-CLIP / ViFi-CLIP / CLIP frame-mean | lịch |

Mọi điểm phải đặt lên **cùng một biểu đồ Top-1 vs GFLOPs** với đường uniform-input (E005).
