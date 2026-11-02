# CLAUDE.md – Quy tắc làm việc cho dự án NCKH

Đề tài: **Efficient Temporal Information Selection for Video Action Recognition** (hướng: Progressive Temporal Token Pruning / Merging).
Nhóm: Trương Đức Mạnh, Nguyễn Thị Ái Trâm · GVHD: TS. Dương Việt Hằng (UIT – ĐHQG-HCM).

## Quy tắc bắt buộc

1. **Không bịa** kết quả, trích dẫn, DOI, venue, chi tiết kỹ thuật. Thông tin chưa mở nguồn kiểm tra → ghi `[chưa xác minh]`.
2. Mỗi khẳng định kỹ thuật ghi rõ loại: **[Paper]** (paper gốc báo cáo), **[Diễn giải]** (nhận xét của mình), **[Giả thuyết]** (giả thuyết của nhóm, chưa kiểm chứng).
3. Mọi con số trong báo cáo/paper phải truy được về 1 dòng trong `experiments/experiment_log.csv` hoặc 1 nguồn trong `literature/literature_matrix.csv`.
4. Thí nghiệm chưa chạy **không** được ghi là đã xong. Kết quả âm tính vẫn phải báo cáo.
5. Chưa tái lập baseline (E00x trong roadmap) thì **không** viết code phương pháp mới.
6. Giới hạn tài nguyên: mặc định GPU miễn phí (Kaggle T4/P100, Colab) cho đến khi GVHD xác nhận có GPU lab → mọi kế hoạch phải ghi ước lượng giờ GPU.
7. FLOPs: ghi rõ quy ước (fvcore = 1 MAC tính là 1 FLOP). Throughput: ghi GPU, batch, độ phân giải, số frame, precision, có/không tính giải mã video, số vòng warm-up.
8. Không dùng Artifact / Claude Docs; mọi tài liệu là file `.md`/`.csv`/`.bib` trong thư mục này. Sơ đồ dùng Mermaid.
9. Ngôn ngữ: tài liệu nội bộ và báo cáo GVHD viết tiếng Việt (giữ thuật ngữ tiếng Anh); `paper/` viết tiếng Anh.

## Bản đồ thư mục

- `research/` – định nghĩa bài toán, RQ, giả thuyết, khoảng trống, phương pháp, roadmap (nguồn sự thật cho kế hoạch).
- `literature/` – `literature_matrix.csv` (1 dòng/paper), `paper_notes/` (1 file/paper), `bibliography.bib`.
- `experiments/` – `experiment_log.csv` (1 dòng/lần chạy), `configs/`, `scripts/`, `results/` (file dự đoán thô + json metric).
- `reports/biweekly/report_XX.md` – báo cáo 2 tuần/lần theo `report_template.md`.
- `project/` – dataset, môi trường, quy trình tái lập, ngân sách GPU.
- `../docs/` – khảo sát chọn hướng trước đây (Hướng 1 chọn frame / Hướng 2 độ bền vững); chỉ tham khảo.
