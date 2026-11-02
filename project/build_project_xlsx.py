"""Sinh project/project_management.xlsx (chạy 1 lần).

Dữ liệu lấy từ research/06_research_roadmap.md, research/00_research_overview.md,
experiments/experiment_log.csv, literature/literature_matrix.csv.
Không bao giờ ghi đè: nếu file .xlsx đã tồn tại, script dừng.

    python project/build_project_xlsx.py
"""
import csv
import sys
from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.table import Table, TableStyleInfo

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "project" / "project_management.xlsx"
MAX_ROW = 300  # vùng áp validation/định dạng cho các dòng người dùng thêm sau
DATE_FMT = "dd/mm/yyyy"
STATUSES = ["Chưa bắt đầu", "Đang làm", "Xong", "Bị chặn"]
OWNERS = ["M", "T", "M+T"]


def d(day, month=11, year=2026):
    return date(year, month, day)


# (ID, Tuần, Việc, Người, Bắt đầu, Hạn, Sản phẩm, Tiêu chí nghiệm thu, Ghi chú)
# Gộp 06 §2 (việc + tiêu chí) với 00 §9 (ngày cụ thể). "Ngày giả định" = nguồn không ghi ngày.
TASKS = [
    ("W1-01", 1, "Gửi câu hỏi + gặp cô, chốt giao thức/GPU/venue", "M+T", d(3), d(5),
     "reports/supervisor_feedback/2026-11_questions.md",
     "Đã chốt: giao thức đánh giá, GPU, venue mục tiêu, ngôn ngữ báo cáo", ""),
    ("W1-02", 1, "Đọc TC-CLIP lượt 3 + đọc code visual encoder, vẽ luồng tensor", "M", d(3), d(8),
     "literature/paper_notes/2024_ECCV_TC-CLIP.md",
     "Vẽ được luồng tensor từ input [B,T,3,224,224] đến logit; chỉ đúng chỗ chèn hook giảm frame", ""),
    ("W1-03", 1, "Đọc full text TempMe, STA, Pollard & Wray", "M", d(7), d(8),
     "literature/paper_notes/", "3 note đủ 12 mục, mỗi note có ≥ 1 bảng số kèm số Table", ""),
    ("W1-04", 1, "Đọc ToMe, vid-TLDR (lượt 2)", "T", d(3), d(4),
     "literature/paper_notes/", "Note đủ 12 mục, có bảng số kèm số Table; ghi rõ code có công bố không", ""),
    ("W1-05", 1, "Đọc RLT, LITE, STTS, ViFi-CLIP", "T", d(7), d(8),
     "literature/paper_notes/", "Như W1-04", ""),
    ("W1-06", 1, "Tìm kiếm bổ sung theo 00 §4", "T", d(7), d(8),
     "literature/literature_matrix.csv", "Ghi số kết quả mỗi truy vấn + ngày tìm", ""),
    ("W1-07", 1, "Hoàn thiện literature_matrix.csv + bibliography.bib", "T", d(7), d(8),
     "literature/literature_matrix.csv; literature/bibliography.bib",
     "Mọi dòng P0/P1 xác minh lại từ full text; cột verified ghi rõ mức xác minh", ""),
    ("W1-08", 1, "E001 – môi trường TC-CLIP trên Kaggle", "M", d(5), d(6),
     "project/environment.md §3; pip freeze",
     "Import chạy được; forward 1 batch giả qua TC-CLIP không lỗi", "Giới hạn 4 ngày, quá hạn → baseline ViFi-CLIP"),
    ("W1-09", 1, "E001 – tải/kiểm tra UCF101, tạo ucf101_dev1000.txt", "T", d(5), d(6),
     "project/dataset.md §4; experiments/configs/ucf101_dev1000.txt",
     "Đếm đúng 13.320 video, 101 lớp; split 1 test 3.783 khớp val1.txt", ""),
    ("W2-01", 2, "E002 – tái lập TC-CLIP zero-shot split 1", "M", d(9), d(11),
     "experiments/results/E002/",
     "Top-1 lệch ≤ 2 điểm so với 80,4 hoặc giải thích được nguyên nhân", ""),
    ("W2-02", 2, "Script trích CLS/patch theo lớp (hook) trên CLIP gốc", "T", d(9), d(11),
     "experiments/scripts/", "Chạy được trên vài video, xuất tensor đúng shape", "Tiêu chí: giả định"),
    ("W2-03", 2, "E003 – GFLOPs/throughput/peak memory", "M", d(11), d(13),
     "experiments/results/E003/",
     "fvcore GFLOPs TC-CLIP trong ±5% của 304; ghi đủ điều kiện đo", ""),
    ("W2-04", 2, "E004 – phân tích dư thừa theo lớp", "T", d(11), d(13),
     "experiments/results/E004/",
     "Biểu đồ cosine TB ± std theo lớp; kết luận H1", ""),
    ("W2-05", 2, "E005 – đường uniform/random-input", "T", d(12), d(14),
     "experiments/results/E005/", "≥ 5 điểm; random-input 3 seed", ""),
    ("W2-06", 2, "Hỗ trợ E005; chuẩn bị hook giảm frame (chưa chạy)", "M", d(12), d(14),
     "experiments/scripts/", "", ""),
    ("W2-07", 2, "Báo cáo #01", "M+T", d(15), d(15),
     "reports/biweekly/report_01.md", "Theo template; mọi số có Exp ID", ""),
    ("W3-01", 3, "Hook giảm frame dùng chung + self-check", "M", d(16), d(17),
     "experiments/scripts/temporal_reduce.py",
     "ρ = 1 trùng kết quả E002 (sai khác < 0,1 điểm); GFLOPs khớp công thức 01 §3", "Ngày giả định"),
    ("W3-02", 3, "E006 – Candidate A (dev → test)", "M", d(16), d(20),
     "experiments/results/E006/", "Lưới ≥ 12 cấu hình; random ≥ 3 seed", ""),
    ("W3-03", 3, "E007 – Candidate B", "T", d(18), d(22),
     "experiments/results/E007/", "≥ 6 cấu hình", ""),
    ("W3-04", 3, "Cập nhật 05_methodology theo code", "M+T", d(21), d(22),
     "research/05_methodology.md", "Công thức trong doc = code", "Ngày giả định"),
    ("W4-01", 4, "E008 – A+ và ViFi-CLIP", "M", d(23), d(26),
     "experiments/results/E008/", "Cùng lịch, cùng GFLOPs", ""),
    ("W4-02", 4, "E009 – throughput cấu hình tốt nhất", "M", d(25), d(26),
     "experiments/results/E009/", "3 lần đo, std < 5%", ""),
    ("W4-03", 4, "E010 – HMDB51 zero-shot", "T", d(25), d(27),
     "experiments/results/E010/", "Cùng cấu hình tốt nhất E006–E008", ""),
    ("W4-04", 4, "Cập nhật 04_research_gaps bằng số đo", "T", d(26), d(28),
     "research/04_research_gaps.md",
     "Mỗi ô Potential Improvement có bằng chứng hoặc ghi 'chưa có'", "Ngày giả định"),
    ("W4-05", 4, "Báo cáo #02 + dàn ý proposal + quyết định Go/Pivot", "M+T", d(27), d(29),
     "reports/biweekly/report_02.md; proposal/outline.md",
     "Có mục Quyết định Go/Pivot theo 06 §3", "Ngày bắt đầu giả định"),
]

# Mục đích + tuần theo 06 §1 (owner/RQ/results lấy từ experiment_log.csv)
EXP_INFO = {
    "E001": ("Môi trường + toàn vẹn dữ liệu", "1"),
    "E002": ("Tái lập TC-CLIP zero-shot K400→UCF101 split 1", "2"),
    "E003": ("GFLOPs, params, throughput, peak memory", "2"),
    "E004": ("Cosine CLS/patch giữa frame liền kề theo lớp", "2"),
    "E005": ("Đường Top-1–GFLOPs khi đưa ít frame từ đầu", "2"),
    "E006": ("Candidate A training-free (dev → test)", "3"),
    "E007": ("Candidate B (sim theo CLS / vị trí)", "3–4"),
    "E008": ("A+ vs A; cùng lịch trên ViFi-CLIP", "4"),
    "E009": ("Throughput đo thật cấu hình tốt nhất", "4"),
    "E010": ("HMDB51 zero-shot cấu hình tốt nhất", "4 (hoặc 5)"),
}

# Người đọc theo 06 §2 Tuần 1
READERS = {"L01": "M", "L02": "M", "L04": "M", "L06": "M",
           "L03": "T", "L05": "T", "L07": "T", "L08": "T", "L09": "T", "L49": "T"}

MILESTONES = [
    ("Họp GVHD chốt giao thức, GPU, tính mới", d(5), "reports/supervisor_feedback/2026-11_questions.md",
     "Ngày giả định (Tuần 1)"),
    ("Báo cáo #01", d(15), "reports/biweekly/report_01.md", ""),
    ("Báo cáo #02 + quyết định Go/Pivot", d(29), "reports/biweekly/report_02.md", ""),
    ("Bắt đầu proposal", d(30), "proposal/outline.md", ""),
]

# 06 §5
RISKS = [
    ("Không dựng được môi trường TC-CLIP (mmcv-full 1.7, Apex, PyTorch 1.13) trên Kaggle", "Trung bình", "Cao",
     "Thay Apex bằng torch.cuda.amp; thay pipeline mmcv bằng decord + torchvision; giới hạn 4 ngày, quá hạn → ViFi-CLIP/CLIP"),
    ("Hết hạn mức GPU miễn phí", "Cao", "Trung bình",
     "1 view, split 1, lưới thu gọn; cache frame đã giải mã; hỏi GPU lab"),
    ("Tính mới không đủ (TempMe/STA/vid-TLDR)", "Cao", "Cao",
     "RQ6/A+ là điểm khác biệt; dự phòng Alt-1; tìm 'cited by' định kỳ"),
    ("UCF101 quá dễ → mọi phương pháp, kể cả random, đều tốt", "Cao", "Cao",
     "Đối chứng uniform/random bắt buộc; thêm HMDB51; SSv2 few-shot nếu có checkpoint"),
    ("FLOPs giảm nhưng throughput không tăng", "Trung bình", "Trung bình",
     "Lịch tĩnh (A, B) trước; đo E009 sớm; báo cáo trung thực"),
    ("Overfit siêu tham số trên tập test", "Trung bình", "Cao",
     "Chọn cấu hình trên dev set 1.000 video từ train split 1; test chỉ cho cấu hình đã chốt"),
    ("Lệch kết quả tái lập", "Trung bình", "Trung bình",
     "Kiểm tra wise_ft, số view, decode; ghi rõ trong báo cáo"),
    ("Trùng lịch học/thi", "Trung bình", "Trung bình",
     "Báo trước trong báo cáo 2 tuần; giảm phạm vi thay vì trễ báo cáo"),
]

DECISIONS = [
    (d(3), "Giao thức chính tạm thời: zero-shot K400→UCF101 + phương pháp training-free",
     "TC-CLIP không có số supervised UCF101; không đủ GPU train lại K400", "Supervised UCF101 (chờ GVHD xác nhận)"),
    (d(3), "Thu hẹp hướng: giảm temporal token có bảo toàn context (A+, RQ6); dự phòng Alt-1",
     "Ý tưởng gốc trùng TempMe, STA, vid-TLDR, Pollard & Wray (04 §3)", "Áp dụng nguyên trạng progressive merging"),
    (d(3), "Chọn cấu hình trên dev set 1.000 video từ train split 1",
     "Tránh overfit trên test", "Chọn trên test split 1"),
    (d(3), "Temporal token = toàn bộ token của 1 frame (đề xuất)",
     "Phân biệt với gộp patch kiểu ToMe", "Mức patch (chờ GVHD)"),
]

# reports/supervisor_feedback/2026-11_questions.md (rút gọn)
QUESTIONS = [
    ("A", "Giao thức UCF101: zero-shot + training-free (chính), few-shot nhẹ (phụ) – hay cần supervised?"),
    ("A", "Lab có GPU/cloud cho nhóm không (loại, giờ/tuần)?"),
    ("A", "Mức tính mới: hướng A+ (context-preserving) hay bài phân tích thực nghiệm?"),
    ("B", "Venue mục tiêu và ngày tốt nghiệp/bảo vệ dự kiến?"),
    ("B", "Dataset thứ hai: HMDB51 zero-shot đủ chưa, hay cần SSv2?"),
    ("B", "Nếu TC-CLIP không chạy được trên GPU miễn phí, chuyển baseline sang ViFi-CLIP?"),
    ("B", "Định nghĩa temporal token = toàn bộ token của frame; có cần xét mức patch?"),
    ("C", "Báo cáo 2 tuần: email hay họp? Tiếng Việt hay Anh? Template có phù hợp?"),
    ("C", "Phân công và thứ tự tác giả cho bài báo – thống nhất từ bây giờ?"),
    ("C", "Có anh/chị trong lab làm token pruning/CLIP-video để hỏi kinh nghiệm?"),
]

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
WRAP = Alignment(wrap_text=True, vertical="top")


def read_csv(rel):
    with open(ROOT / rel, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def add_table(ws, name, headers, rows, top=1, left=1, widths=None):
    """Ghi bảng headers+rows tại (top, left) và tạo Excel Table. Trả về dòng cuối."""
    for j, h in enumerate(headers):
        c = ws.cell(top, left + j, h)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = HEADER_FILL
        c.alignment = Alignment(wrap_text=True, vertical="center")
    rows = rows or [[None] * len(headers)]  # Excel Table cần ≥ 1 dòng dữ liệu
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            c = ws.cell(top + i, left + j, v)
            c.alignment = WRAP
            if isinstance(v, date):
                c.number_format = DATE_FMT
    last = top + len(rows)
    ref = f"{get_column_letter(left)}{top}:{get_column_letter(left + len(headers) - 1)}{last}"
    t = Table(displayName=name, ref=ref)
    t.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    ws.add_table(t)
    for j, h in enumerate(headers):
        col = get_column_letter(left + j)
        if widths and j < len(widths) and widths[j]:
            w = widths[j]
        else:
            longest = max([len(str(h))] + [len(str(r[j])) for r in rows if r[j] is not None])
            w = min(max(longest + 2, 10), 60)
        ws.column_dimensions[col].width = max(ws.column_dimensions[col].width or 0, w)
    return last


def list_validation(ws, rng, options):
    dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(rng)


def date_format(ws, col, first, last=MAX_ROW):
    for r in range(first, last + 1):
        ws[f"{col}{r}"].number_format = DATE_FMT


def sheet_tasks(wb):
    ws = wb.create_sheet("Công việc")
    headers = ["ID", "Tuần", "Việc", "Người phụ trách", "Bắt đầu", "Hạn", "Trạng thái",
               "% hoàn thành", "Sản phẩm", "Tiêu chí nghiệm thu", "Ghi chú"]
    rows = [[i, w, task, o, s, e, "Chưa bắt đầu", 0, prod, crit, note]
            for i, w, task, o, s, e, prod, crit, note in TASKS]
    add_table(ws, "tblCongViec", headers, rows, widths=[8, 7, 45, 10, 12, 12, 14, 10, 38, 50, 25])
    ws.freeze_panes = "A2"
    date_format(ws, "E", 2)
    date_format(ws, "F", 2)
    list_validation(ws, f"D2:D{MAX_ROW}", OWNERS)
    list_validation(ws, f"G2:G{MAX_ROW}", STATUSES)
    pct = DataValidation(type="whole", operator="between", formula1="0", formula2="100", allow_blank=True)
    ws.add_data_validation(pct)
    pct.add(f"H2:H{MAX_ROW}")
    rng = f"A2:K{MAX_ROW}"
    ws.conditional_formatting.add(rng, FormulaRule(
        formula=['AND($F2<>"",$F2<TODAY(),$G2<>"Xong")'],
        fill=PatternFill("solid", fgColor="F8CBAD"), font=Font(color="9C0006"), stopIfTrue=True))
    ws.conditional_formatting.add(rng, FormulaRule(
        formula=['$G2="Xong"'], fill=PatternFill("solid", fgColor="C6EFCE")))
    return len(rows)


def sheet_overview(ws):
    ws["A1"] = "Efficient Temporal Information Selection for Video Action Recognition"
    ws["A1"].font = Font(bold=True, size=14)
    ws.freeze_panes = "A2"
    tasks = "'Công việc'!"
    n = MAX_ROW
    info = [
        ["Nhóm", "Trương Đức Mạnh (M), Nguyễn Thị Ái Trâm (T)"],
        ["GVHD", "TS. Dương Việt Hằng – UIT, ĐHQG-HCM"],
        ["Baseline / dataset", "TC-CLIP (ECCV 2024) · UCF101, HMDB51"],
        ["Tổng số việc", f'=COUNTA({tasks}$A$2:$A${n})'],
        ["% hoàn thành chung", f'=IFERROR(AVERAGE({tasks}$H$2:$H${n}),0)'],
        ["Kế hoạch chi tiết", "research/00_research_overview.md · research/06_research_roadmap.md"],
    ]
    add_table(ws, "tblThongTin", ["Mục", "Nội dung"], info, top=3, left=1, widths=[22, 60])

    top = 11
    by_status = [[s, f'=COUNTIFS({tasks}$G$2:$G${n},"{s}")'] for s in STATUSES]
    add_table(ws, "tblTheoTrangThai", ["Trạng thái", "Số việc"], by_status, top=top, left=1)

    by_owner = [[o, f'=COUNTIFS({tasks}$D$2:$D${n},"{o}")',
                 f'=COUNTIFS({tasks}$D$2:$D${n},"{o}",{tasks}$G$2:$G${n},"Xong")'] for o in OWNERS]
    add_table(ws, "tblTheoNguoi", ["Người phụ trách", "Số việc", "Đã xong"], by_owner, top=top, left=4,
              widths=[16, 10, 10])

    by_week = [[w, f'=IFERROR(AVERAGEIFS({tasks}$H$2:$H${n},{tasks}$B$2:$B${n},{w}),0)'] for w in range(1, 5)]
    add_table(ws, "tblTheoTuan", ["Tuần", "% hoàn thành TB"], by_week, top=top, left=8, widths=[8, 16])

    # 5 hạn gần nhất chưa xong: khoá = Hạn*1000 + số dòng → SMALL bỏ qua lỗi chia 0 (AGGREGATE 15, option 6)
    top = 18
    ws.cell(top - 1, 1, "5 hạn gần nhất chưa xong").font = Font(bold=True)
    key = (f"({tasks}$F$2:$F${n}*1000+ROW({tasks}$F$2:$F${n}))"
           f"/(({tasks}$G$2:$G${n}<>\"Xong\")*({tasks}$F$2:$F${n}<>\"\"))")
    rows = []
    for k in range(1, 6):
        r = top + k
        rows.append([
            k,
            f'=IFERROR(_xlfn.AGGREGATE(15,6,{key},{k}),"")',
            f'=IF(B{r}="","",INDEX({tasks}$A:$A,MOD(B{r},1000)))',
            f'=IF(B{r}="","",INDEX({tasks}$C:$C,MOD(B{r},1000)))',
            f'=IF(B{r}="","",INDEX({tasks}$D:$D,MOD(B{r},1000)))',
            f'=IF(B{r}="","",INT(B{r}/1000))',
        ])
    add_table(ws, "tblHanGan", ["#", "Khoá (ẩn)", "ID", "Việc", "Người", "Hạn"], rows, top=top, left=1,
              widths=[5, 12, 8, 45, 8, 12])
    for r in range(top + 1, top + 6):
        ws[f"F{r}"].number_format = DATE_FMT
        ws[f"B{r}"].number_format = ";;;"  # che giá trị khoá (cột B dùng chung với bảng Thông tin)
    ws["B8"].number_format = '0.0"%"'  # % hoàn thành chung
    for r in range(12, 16):
        ws[f"I{r}"].number_format = '0.0"%"'  # % theo tuần


def sheet_experiments(wb):
    ws = wb.create_sheet("Thí nghiệm")
    ws["A1"] = ("Chỉ theo dõi tiến độ. Số liệu kết quả (Top-1, GFLOPs, throughput…) chỉ ghi trong "
                "experiments/experiment_log.csv – nguồn duy nhất.")
    ws["A1"].font = Font(italic=True, color="9C0006")
    headers = ["exp_id", "RQ", "Mục đích", "Người phụ trách", "Tuần", "Trạng thái", "Giờ GPU", "Đường dẫn results"]
    rows = []
    for r in read_csv("experiments/experiment_log.csv"):
        purpose, week = EXP_INFO.get(r["exp_id"], ("", ""))
        rows.append([r["exp_id"], r["rq"], purpose, r["owner"], week, r["status"], None, r["results_path"]])
    add_table(ws, "tblThiNghiem", headers, rows, top=2, widths=[8, 10, 45, 12, 10, 12, 9, 30])
    ws.freeze_panes = "A3"
    list_validation(ws, f"F3:F{MAX_ROW}", ["planned", "running", "done", "failed"])
    list_validation(ws, f"D3:D{MAX_ROW}", OWNERS)
    return len(rows)


def sheet_literature(wb):
    ws = wb.create_sheet("Tài liệu")
    headers = ["id", "title", "year", "venue", "priority", "Người đọc", "Lượt đọc", "Ngày đọc", "note_file"]
    rows = [[r["id"], r["title"], r["year"], r["venue"], r["priority"], READERS.get(r["id"]), 0, None,
             r["note_file"] or None] for r in read_csv("literature/literature_matrix.csv")]
    add_table(ws, "tblTaiLieu", headers, rows, widths=[6, 60, 10, 16, 8, 10, 9, 12, 45])
    ws.freeze_panes = "A2"
    list_validation(ws, f"F2:F{MAX_ROW}", ["M", "T"])
    passes = DataValidation(type="whole", operator="between", formula1="0", formula2="3", allow_blank=True)
    ws.add_data_validation(passes)
    passes.add(f"G2:G{MAX_ROW}")
    date_format(ws, "H", 2)
    return len(rows)


def sheet_milestones(wb):
    ws = wb.create_sheet("Mốc & báo cáo")
    rows = [[m, day, "Chưa bắt đầu", link, note] for m, day, link, note in MILESTONES]
    add_table(ws, "tblMoc", ["Mốc", "Ngày", "Trạng thái", "Link file", "Ghi chú"], rows,
              widths=[42, 12, 14, 50, 25])
    ws.freeze_panes = "A2"
    date_format(ws, "B", 2)
    list_validation(ws, f"C2:C{MAX_ROW}", STATUSES)
    return len(rows)


def sheet_risks(wb):
    ws = wb.create_sheet("Rủi ro")
    rows = [[r, p, i, m, None, "Mở"] for r, p, i, m in RISKS]
    add_table(ws, "tblRuiRo", ["Rủi ro", "Khả năng", "Ảnh hưởng", "Giảm thiểu", "Người theo dõi", "Trạng thái"],
              rows, widths=[50, 11, 11, 60, 14, 12])
    ws.freeze_panes = "A2"
    list_validation(ws, f"B2:C{MAX_ROW}", ["Thấp", "Trung bình", "Cao"])
    list_validation(ws, f"E2:E{MAX_ROW}", OWNERS)
    list_validation(ws, f"F2:F{MAX_ROW}", ["Mở", "Đang xử lý", "Đã đóng"])
    return len(rows)


def sheet_gpu(wb):
    ws = wb.create_sheet("GPU")
    add_table(ws, "tblGPU", ["Ngày", "Nền tảng", "GPU", "Giờ dùng", "exp_id", "Ghi chú"], [],
              widths=[12, 12, 12, 10, 10, 40])
    ws.freeze_panes = "A2"
    date_format(ws, "A", 2)
    list_validation(ws, f"B2:B{MAX_ROW}", ["Kaggle", "Colab", "Lab", "Khác"])
    weeks = []
    for w in range(1, 5):
        r = w + 1
        weeks.append([w, d(2 + 7 * (w - 1)), d(8 + 7 * (w - 1)),
                      f'=SUMIFS($D$2:$D${MAX_ROW},$A$2:$A${MAX_ROW},">="&I{r},$A$2:$A${MAX_ROW},"<="&J{r})'])
    add_table(ws, "tblGPUTuan", ["Tuần", "Từ ngày", "Đến ngày", "Tổng giờ GPU"], weeks, top=1, left=8,
              widths=[8, 12, 12, 13])
    for r in range(2, 6):
        ws[f"I{r}"].number_format = DATE_FMT
        ws[f"J{r}"].number_format = DATE_FMT
    return 0


def sheet_decisions(wb):
    ws = wb.create_sheet("Quyết định & câu hỏi")
    last = add_table(ws, "tblQuyetDinh", ["Ngày", "Quyết định", "Lý do / bằng chứng", "Phương án đã loại"],
                     [list(x) for x in DECISIONS], widths=[12, 55, 50, 40])
    ws.freeze_panes = "A2"
    date_format(ws, "A", 2, last)
    top = last + 3
    ws.cell(top - 1, 1, "Câu hỏi cho GVHD (chi tiết: reports/supervisor_feedback/2026-11_questions.md)").font = \
        Font(bold=True)
    rows = [[i, g, q, None] for i, (g, q) in enumerate(QUESTIONS, start=1)]
    add_table(ws, "tblCauHoi", ["#", "Nhóm", "Câu hỏi", "Trả lời"], rows, top=top)
    return len(DECISIONS), len(rows)


def main():
    if OUT.exists():
        sys.exit(f"Dừng: {OUT} đã tồn tại. Không ghi đè dữ liệu đã nhập – đổi tên/xoá file cũ nếu thật sự muốn sinh lại.")
    wb = Workbook()
    overview = wb.active
    overview.title = "Tổng quan"
    sheet_tasks(wb)
    sheet_overview(overview)
    sheet_experiments(wb)
    sheet_literature(wb)
    sheet_milestones(wb)
    sheet_risks(wb)
    sheet_gpu(wb)
    sheet_decisions(wb)
    wb.save(OUT)
    print(f"Đã tạo {OUT}")


if __name__ == "__main__":
    main()
