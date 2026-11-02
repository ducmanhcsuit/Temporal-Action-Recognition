# Related Work – bản nháp 0 (03/11/2026)

> Bản nháp dựa trên abstract/trang HTML đã xác minh. Phải đọc full text trước khi chuyển vào proposal. Mã `Lxx` tra trong `literature_matrix.csv`.

## 1. Nhận dạng hành động trong video
- **CNN 2D/3D:** Two-Stream (L33), TSN (L34 – lấy mẫu thưa theo đoạn, TC-CLIP dùng kiểu lấy mẫu này), TSM (L35), I3D (L36), SlowFast (L37), X3D (L38).
- **Video Transformer:** TimeSformer (L39), ViViT (L40), Video Swin (L41), MViT/MViTv2 (L42–43 – giảm token theo tầng bằng pooling attention, một dạng giảm token "theo thiết kế"), VideoMAE (L44), UniFormer/V2 (L45–46).
- **Mô hình thị giác–ngôn ngữ cho video:** ActionCLIP (L47), X-CLIP (L48), ViFi-CLIP (L49 – CLIP fine-tune + trung bình frame; codebase gốc của TC-CLIP), EVL, ST-Adapter, AIM, Vita-CLIP, Open-VCLIP, OST, FROSTER, MAXI, Text4Vis, ATM (L50–59). **TC-CLIP (L01)** đạt SOTA trên zero-shot/few-shot/base-to-novel bằng context tokens nhưng tốn hơn ViFi-CLIP (304 vs 285 GFLOPs, throughput 24 vs 38).

## 2. Mô hình hoá và chọn thông tin thời gian
- **Chọn frame/clip ở đầu vào:** AdaFrame (L26), SCSampler (L27), FrameExit (L28), AdaFocus/V2 (L29–30), OCSampler (L31), AR-Net (L32). Đặc điểm chung: quyết định trước hoặc song song với backbone, thường cần mạng policy được train.
- **Context thời gian trong CLIP:** TC-CLIP chọn 30% token theo attention [CLS] và gộp bằng bipartite matching thành 96 context tokens mỗi lớp – *chọn + gộp để thêm thông tin*, không để giảm chi phí.

## 3. Video hiệu quả: cắt và gộp token
- **Ảnh (nền tảng):** DynamicViT (L20), EViT (L21), AdaViT (L22), A-ViT (L23), Evo-ViT (L24), PPT (L25), ToMe (L05).
- **Video, nhận dạng hành động:** STTS (L08 – chọn có học), STA (L04 – cắt tiến trình 3 lần, training-free, điểm dư thừa thời gian), STTM (L10 – gộp trong frame rồi giữa frame), RLT (L07 – bỏ patch lặp ở đầu vào), vid-TLDR (L03 – training-free, có UCF101 và ViFi-CLIP), Pollard & Wray (L06 – lịch gộp theo lớp), LITE (L09 – đa số phương pháp không hơn bỏ token ngẫu nhiên).
- **Video–ngôn ngữ / Video-LLM:** TempMe (L02 – gộp thời gian tiến trình trong CLIP cho retrieval), TESTA (L11), FrameFusion (L13), STTM-ICCV'25 (L14), DyCoke (L15), PruneVid (L16), FastVID (L17), HoliTom (L18), FastV (L19).

## 4. Định vị đề tài (nháp)
Các công trình gần nhất hoặc (a) giảm token trong mô hình video không phải CLIP (STA, Pollard & Wray), (b) giảm token CLIP cho retrieval (TempMe), hoặc (c) gộp theo độ nổi bật ở lớp đầu (vid-TLDR). Chưa thấy công trình nào nghiên cứu giảm temporal token **trong mô hình CLIP-AR có cơ chế context thời gian** và tác động lên tổng quát hoá zero-shot. → Xem `research/04_research_gaps.md`.
