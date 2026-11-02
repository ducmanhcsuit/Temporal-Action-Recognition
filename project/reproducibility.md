# Quy trình tái lập

## 1. Mỗi lần chạy phải có
1. **Exp ID** `Exxx` + 1 dòng trong `experiments/experiment_log.csv` (tạo dòng *trước* khi chạy với `status=planned`, cập nhật sau khi chạy).
2. File cấu hình `experiments/configs/Exxx.yaml` (hoặc lệnh đầy đủ ghi trong cột `command`).
3. Seed cố định (`torch`, `numpy`, `random`); phương pháp có yếu tố ngẫu nhiên: ≥ 3 seed, báo mean ± std.
4. Commit/phiên bản code: hash của repo TC-CLIP + hash/ngày của script của nhóm.
5. Kết quả thô: `experiments/results/Exxx/` gồm `preds.pkl` (logit từng video), `metrics.json`, log console. Có logit thì tính lại metric không cần GPU.

## 2. Quy ước đo Top-1
- Ghi rõ giao thức (zero-shot / few-shot K / base-to-novel / supervised), split, số frame, số view (clip × crop), có WE/LLM-names hay không.
- So với paper: ablation dùng split 1, 1 view; bảng cuối dùng đúng giao thức paper (3 split, 2×1 view).

## 3. Quy ước đo FLOPs
- Công cụ chính: `fvcore.nn.FlopCountAnalysis` (đếm 1 MAC = 1 FLOP, cùng quy ước đa số paper video). Nếu dùng `torch.utils.flop_counter` (đếm 2 FLOP/MAC) phải chia 2 hoặc ghi rõ.
- Báo GFLOPs **mỗi view** và **mỗi video** (= mỗi view × số view). Cộng cả chi phí của bước tính điểm quan trọng / gộp token.
- Kiểm tra các op fvcore bỏ qua (`unsupported ops` warning) và ghi lại.
- FLOPs lý thuyết ≠ thời gian chạy: luôn báo kèm throughput đo thật.

## 4. Quy ước đo throughput
| Biến kiểm soát | Giá trị mặc định |
|---|---|
| GPU | ghi tên + VRAM (ví dụ T4 16GB); mọi so sánh trong 1 bảng phải cùng GPU |
| Precision | fp16 autocast |
| Batch size | 8 view (giảm nếu OOM, ghi lại) |
| Input | tensor ngẫu nhiên đã nằm sẵn trên GPU (**không** tính giải mã) |
| Warm-up | 20 vòng, sau đó đo 100 vòng, `torch.cuda.synchronize()` trước/sau |
| Lặp lại | 3 lần, báo trung bình |
| Đơn vị | view/giây (và video/giây = view/giây ÷ số view) |
| Bộ nhớ đỉnh | `torch.cuda.max_memory_allocated()` sau khi `reset_peak_memory_stats()` |

## 5. Phân biệt khi báo cáo
- **Theoretical**: GFLOPs, số token giữ lại, tham số.
- **Measured**: throughput, latency, peak memory – phụ thuộc phần cứng.
