# 01 – Định nghĩa bài toán

## 1. Bối cảnh
Mô hình nhận dạng hành động dựa trên CLIP (ViFi-CLIP, X-CLIP, TC-CLIP) mã hoá **từng frame** bằng ViT ảnh, rồi gộp đặc trưng các frame thành đặc trưng video và so với embedding văn bản của tên lớp. Các frame liền kề thường rất giống nhau → phần lớn tính toán ở các lớp sâu có thể dư thừa. [Diễn giải]

TC-CLIP (ECCV 2024) thêm *context tokens* để chia sẻ thông tin giữa các frame, nhưng **tăng** chi phí: 304 so với 285 GFLOPs/view, throughput 24 so với 38 (ViFi-CLIP) [Paper, Table 6]. Mỗi frame vẫn đi đủ 12 lớp với đủ 197 token.

## 2. Ký hiệu
- Video được lấy mẫu thành $T$ frame (mặc định $T=16$), mỗi frame $N = 1 + 196$ token (CLS + patch 16×16 ở 224²), chiều $D = 768$, $L = 12$ lớp (ViT-B/16).
- $X^{(l)} \in \mathbb{R}^{T_l \times N \times D}$: token ở đầu lớp $l$; $T_l$ = số "temporal token" (frame hoặc frame đã gộp) còn lại ở lớp $l$, $T_1 = T$.
- Mỗi temporal token $t$ có *kích thước* $m_t \ge 1$ = số frame gốc mà nó đại diện ($\sum_t m_t = T$).
- Đặc trưng video: $v = \sum_t m_t \, c_t^{(L)} / T$, với $c_t^{(L)}$ là CLS sau projection của token $t$ (trung bình có trọng số, để gộp frame không làm lệch phép trung bình gốc).

**Định nghĩa làm việc của "temporal token"** (cần chốt với GVHD): đơn vị theo trục thời gian = *toàn bộ 197 token của một frame* (hoặc của một nhóm frame đã gộp). Đây khác với gộp token không gian–thời gian kiểu ToMe/vid-TLDR (đơn vị là patch).

## 3. Chi phí tính toán
Một lớp ViT trên 1 frame (đếm MAC, quy ước fvcore):
$$C_\text{layer} \approx \underbrace{12 N D^2}_{\text{QKV, proj, MLP}} + \underbrace{2 N^2 D}_{\text{attention}} \approx 1{,}39 + 0{,}06 \approx 1{,}45\ \text{GMAC}$$
→ 12 lớp ≈ 17,4 GMAC/frame → 16 frame ≈ 279 GMAC, khớp bậc độ lớn với 285 GFLOPs của ViFi-CLIP [Paper] (phần còn lại: patch embedding, text encoder). [Tính toán của nhóm, cần đối chiếu bằng fvcore ở E003]

Với $T_l$ thay đổi theo lớp:
$$C_\text{visual} \approx C_\text{layer} \sum_{l=1}^{L} T_l \;+\; C_\text{select}$$
Ví dụ lịch $T_l = 16$ (lớp 1–4), 8 (5–8), 4 (9–12): $\sum T_l = 112$ so với 192 → còn **≈ 58%** chi phí encoder ảnh (chưa tính overhead chọn/gộp và TC). Lịch kiểu TempMe (giữ 16 tới lớp 8, sau đó 8/4/2/1): $\sum T_l = 143$ → ≈ 74%. [Tính toán của nhóm]

Với TC-CLIP, attention của mỗi frame còn có thêm $k = 96$ context token ở K/V → chi phí attention $2N(N+k)D$/frame/lớp, cộng chi phí bipartite matching trên $\approx 0{,}3 \cdot 196 \cdot T_l$ seed token. Giảm $T_l$ cũng giảm chi phí tạo context. [Diễn giải từ mô tả Paper]

## 4. Phát biểu bài toán
Cho một mô hình CLIP-video đã huấn luyện $f$ và ngân sách $B$ (GFLOPs/view, hoặc $\sum_l T_l$), tìm **lịch giảm** $\{T_l\}$ và **quy tắc chọn/gộp** $g$ (frame nào bị cắt hoặc gộp ở mỗi lớp) sao cho:
$$\max_{g,\{T_l\}} \ \text{Top-1}(f_{g}) \quad \text{s.t.}\quad \text{GFLOPs}(f_g) \le B$$
với ràng buộc thực tế: (1) **không train lại trên K400** (giới hạn GPU) – ưu tiên training-free hoặc fine-tune nhẹ; (2) chi phí của $g$ phải được cộng vào GFLOPs; (3) throughput đo thật phải tăng tương ứng.

## 5. Điều kiện so sánh công bằng (bắt buộc)
Phương pháp giảm *bên trong mạng* chỉ có ý nghĩa nếu tốt hơn cách đơn giản nhất: **đưa ít frame hơn vào từ đầu** (uniform $T' < T$) ở cùng GFLOPs. Mọi kết quả phải so với đường cong Accuracy–GFLOPs của baseline này (E005) và với **cắt ngẫu nhiên** cùng lịch (vì có bằng chứng cắt ngẫu nhiên là baseline mạnh – LITE, arXiv 2411.13626 [Paper, chưa đọc full text]).

## 6. Phạm vi
- Trong phạm vi: ViT-B/16, TC-CLIP (chính) và ViFi-CLIP/CLIP frame-mean (đối chứng), UCF101 (chính), HMDB51 (tổng quát hoá, cùng checkpoint zero-shot).
- Ngoài phạm vi (giai đoạn đầu): train từ đầu, ViT-L, SSv2 fully-supervised, video dài.
