# Hướng dẫn dùng chung dự án qua GitHub

Dành cho Mạnh và Trâm, người mới dùng Git trên Windows. Thư mục gốc của repo = `Temporal-Action-Recognition/` (thư mục chứa file `README.md` này ở cấp trên).

---

## 1. Nguyên tắc

- **Repo phải để PRIVATE.** Repo có PDF paper (bản quyền thuộc tác giả/nhà xuất bản), và checkpoint TC-CLIP theo giấy phép CC BY-NC 4.0. Kết quả chưa công bố cũng không nên lộ trước khi nộp bài.
- **Không commit:** dataset, video, checkpoint, token/mật khẩu. File `.gitignore` đã chặn sẵn các loại này (xem §6).
- **Giới hạn của GitHub:** file > 50 MB bị cảnh báo, file > 100 MB bị từ chối. Trước mỗi commit, xem danh sách file sẽ được commit.

---

## 2. Cài đặt (mỗi người làm 1 lần)

1. Cài **Git for Windows**: <https://git-scm.com/download/win>. Để mặc định các tuỳ chọn; bộ cài có kèm *Git Credential Manager* để đăng nhập GitHub qua trình duyệt.
2. (Khuyến nghị cho người mới) Cài **GitHub Desktop**: <https://desktop.github.com/>, rồi đăng nhập tài khoản GitHub.
3. Mở PowerShell và khai báo tên, email (dùng đúng email của tài khoản GitHub):

```powershell
git config --global user.name "[TÊN]"
git config --global user.email "[EMAIL]"
git config --global init.defaultBranch main
git config --global pull.rebase false   # pull theo kiểu merge, dễ hiểu hơn cho người mới
```

---

## 3. Mạnh: đưa dự án lên GitHub (làm 1 lần)

### Cách A – GitHub Desktop (dễ)

1. *File → Add local repository…* → chọn `C:\Users\LOQ\Documents\NCKH\Temporal-Action-Recognition`.
2. Desktop báo thư mục chưa phải repo → bấm **create a repository** → *Create repository*. Không tạo thêm `.gitignore`, vì đã có sẵn.
3. Tab *Changes*: kiểm tra danh sách file, không được có `.avi`/`.rar`/`.pth`. Ghi summary `init: workspace NCKH` → *Commit to main*.
4. Bấm **Publish repository**, **giữ dấu tích "Keep this code private"** → *Publish*.

### Cách B – Dòng lệnh

```powershell
cd C:\Users\LOQ\Documents\NCKH\Temporal-Action-Recognition
git init
git add .
git status                      # KIỂM TRA: không có dataset/checkpoint/token
git commit -m "init: workspace NCKH"
```

Tiếp theo:

1. Trên <https://github.com/new>, đặt tên repo là `Temporal-Action-Recognition`, chọn **Private**. **Không** tích *Add README / .gitignore / license*, vì repo phải trống để tránh xung đột.
2. Chạy:

```powershell
git remote add origin https://github.com/[TÀI_KHOẢN]/Temporal-Action-Recognition.git
git push -u origin main         # lần đầu sẽ mở trình duyệt để đăng nhập
```

### Thêm Trâm làm collaborator

Trên repo: *Settings → Collaborators → Add people* → nhập tài khoản GitHub của Trâm. Trâm mở email hoặc thông báo GitHub và bấm **Accept invitation**.

---

## 4. Trâm: lấy repo về máy (làm 1 lần)

- **GitHub Desktop:** *File → Clone repository…* → tab *GitHub.com* → chọn `Temporal-Action-Recognition` → chọn thư mục → *Clone*.
- **Dòng lệnh:**

```powershell
cd C:\Users\[USER]\Documents
git clone https://github.com/[TÀI_KHOẢN_MẠNH]/Temporal-Action-Recognition.git
```

---

## 5. Quy trình hằng ngày

```text
pull  →  sửa  →  add  →  commit  →  push
```

| Bước | GitHub Desktop | Dòng lệnh |
|---|---|---|
| 1. Lấy bản mới nhất **trước khi làm** | *Fetch origin* → *Pull origin* | `git pull` |
| 2. Sửa file | – | – |
| 3. Xem thay đổi | tab *Changes* | `git status`, `git diff` |
| 4. Commit | ghi summary → *Commit to main* | `git add <file>` → `git commit -m "..."` |
| 5. Đẩy lên | *Push origin* | `git push` |

**Quy ước commit message**: `loại: mô tả ngắn`.

| Loại | Dùng khi | Ví dụ |
|---|---|---|
| `lit` | Ghi chú paper, matrix, bib | `lit: note TempMe lượt 2` |
| `exp` | Thí nghiệm, script, config, log | `exp: E002 zero-shot split1` |
| `docs` | Tài liệu `research/`, `project/` | `docs: cập nhật 04_research_gaps` |
| `report` | Báo cáo 2 tuần | `report: báo cáo #01` |
| `pm` | File Excel quản lý | `pm: cập nhật trạng thái tuần 2` |

Commit nhỏ, thường xuyên (mỗi việc 1 commit). Đừng gom cả tuần vào 1 commit.

### Xử lý xung đột (conflict) với file văn bản (.md, .csv, .py)

Khi `git pull` báo `CONFLICT`, mở file đó ra sẽ thấy:

```text
<<<<<<< HEAD
nội dung của bạn
=======
nội dung của người kia
>>>>>>> origin/main
```

1. Sửa thành nội dung đúng, xoá 3 dòng đánh dấu `<<<<<<<`, `=======`, `>>>>>>>`.
2. Chạy `git add <file>` → `git commit` → `git push`.

GitHub Desktop và VS Code cũng có nút *Accept Current / Incoming / Both* để chọn nhanh.

**Mẹo tránh conflict:** hai người không cùng sửa một file một lúc. Ví dụ: Mạnh sửa `experiment_log.csv` ở các dòng E002/E003, Trâm sửa các dòng E004/E005, và pull ngay trước khi sửa.

---

## 6. File Excel `project/project_management.xlsx` – lưu ý riêng

File `.xlsx` là file **nhị phân**: Git không gộp (merge) được thay đổi của 2 người. Nếu cả hai cùng sửa rồi push, một bên phải chọn giữ 1 bản và nhập lại thay đổi của bên kia bằng tay.

**Quy ước bắt buộc:**

1. **Pull trước khi mở** file Excel.
2. **Chỉ 1 người sửa 1 lúc.** Nhắn nhóm "đang sửa Excel" trước khi mở.
3. Sửa xong: **đóng Excel → commit (`pm: ...`) → push ngay** → nhắn nhóm "xong".
4. Nếu vẫn bị conflict ở file Excel, chọn giữ một bản:
   - giữ bản của mình: `git checkout --ours project/project_management.xlsx`
   - giữ bản trên GitHub: `git checkout --theirs project/project_management.xlsx`

   Sau đó chạy `git add` → `git commit`, rồi nhập lại phần thay đổi bị mất.

Số liệu thí nghiệm (Top-1, GFLOPs…) **chỉ** ghi trong `experiments/experiment_log.csv`. CSV là file văn bản nên Git gộp được. Excel chỉ dùng để theo dõi tiến độ.

**Phương án thay thế:** đưa file Excel lên OneDrive (Excel Online) hoặc Google Sheets.

- **Ưu:** hai người sửa cùng lúc, không bị conflict.
- **Nhược:**
  - file nằm ngoài lịch sử Git, nên phải dán link vào `README.md`;
  - một số công thức, data validation hoặc định dạng điều kiện có thể hiển thị khác, cần kiểm tra lại sau khi tải lên;
  - có thêm một nơi phải nhớ cập nhật.
- **Gợi ý:** nếu thấy hay bị chặn vì phải chờ nhau, chuyển Excel lên OneDrive và giữ mọi thứ khác trên GitHub.

---

## 7. `.gitignore` và các file lớn

`.gitignore` (ở gốc repo) đang loại:

| Nhóm | Mẫu | Lý do |
|---|---|---|
| Dataset/video | `*.avi`, `*.mp4`, `*.rar`, `*.zip`, `data/`, `datasets/` | Rất nặng (UCF101 ≈ 6,9 GB); tải lại từ nguồn chính thức |
| Checkpoint | `*.pth`, `*.pt`, `*.ckpt`, `*.bin`, `*.safetensors` | Nặng; tải lại từ Hugging Face / Google Drive |
| Kết quả lớn | `experiments/results/**/*.pkl` (trừ `preds.pkl`), `*.npy`, `*.npz`, `*.h5` | Đặc trưng trung gian có thể hàng GB. `preds.pkl` (logit, ~1–2 MB) **được giữ** để tính lại metric không cần GPU |
| Python/Jupyter | `__pycache__/`, `.ipynb_checkpoints/`, `.venv/`, `wandb/` | File sinh tự động |
| File tạm Office | `~$*` | Xuất hiện khi đang mở Excel/Word |
| Bí mật | `.env`, `kaggle.json`, `*.token` | Không bao giờ được lên GitHub |

**Các file lớn cần lưu chung** (đặc trưng đã cache, frame đã giải mã): đưa lên **Kaggle Dataset (private)** hoặc Google Drive, rồi ghi link + ngày tạo vào `project/dataset.md`.

**Khi nào dùng Git LFS cho PDF (`literature/papers/`):** hiện có 2 PDF (~12 MB), commit bình thường là được. Cân nhắc [Git LFS](https://git-lfs.com/) khi:

- tổng PDF vượt vài trăm MB, hoặc
- có PDF > 50 MB, hoặc
- clone repo bắt đầu chậm.

LFS có hạn mức dung lượng và băng thông miễn phí (xem trang Billing của GitHub). Cách đơn giản hơn: chỉ lưu link arXiv trong `literature_matrix.csv` và không commit PDF (thêm `literature/papers/*.pdf` vào `.gitignore`).

---

## 8. Dùng repo trên Kaggle / Colab (repo private)

**Bước 1 – Tạo token chỉ đọc (mỗi người 1 lần):**

1. Vào GitHub → *Settings → Developer settings → Personal access tokens → Fine-grained tokens* → *Generate new token*.
2. Chọn:
   - *Repository access*: **Only select repositories** → `Temporal-Action-Recognition`.
   - *Permissions → Contents*: **Read-only**.
   - Đặt hạn dùng (ví dụ 90 ngày).
3. Copy token và **không dán vào bất kỳ đâu khác** ngoài các bước sau.

**Bước 2 – Lưu token làm secret:**

- **Kaggle:** trong notebook → *Add-ons → Secrets* → thêm tên `GITHUB_TOKEN`, bật cho notebook đó.
- **Colab:** biểu tượng 🔑 (*Secrets*) bên trái → thêm `GITHUB_TOKEN`, bật *Notebook access*.

**Bước 3 – Clone trong notebook** (token không bị in ra, và bị xoá khỏi remote sau khi clone):

```python
import subprocess

REPO = "github.com/[TÀI_KHOẢN_MẠNH]/Temporal-Action-Recognition.git"
DEST = "/kaggle/working/repo"          # Colab: "/content/repo"

# Kaggle:
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
# Colab: from google.colab import userdata; token = userdata.get("GITHUB_TOKEN")

r = subprocess.run(["git", "clone", "--depth", "1", f"https://{token}@{REPO}", DEST],
                   capture_output=True, text=True)
print("clone OK" if r.returncode == 0 else r.stderr.replace(token, "***"))
subprocess.run(["git", "-C", DEST, "remote", "set-url", "origin", f"https://{REPO}"])
del token
```

**Quy tắc:**

- **Không bao giờ** gõ token trực tiếp vào cell, in token ra, hay commit token.
- Notebook Kaggle có thể được để public, nên kiểm tra output trước khi lưu version.
- Token chỉ có quyền đọc → notebook **không push** được. Kết quả chạy trên Kaggle (log, `preds.pkl`, `metrics.json`) thì tải về máy rồi commit từ máy như §5.
- Nếu lộ token: vào *Developer settings* → **Revoke** ngay, rồi tạo token mới.

---

## 9. (Tuỳ chọn) Đưa khảo sát cũ `../docs/` vào repo

Thư mục `C:\Users\LOQ\Documents\NCKH\docs\` (khảo sát chọn hướng trước đây) đang nằm **ngoài** repo. Nếu nhóm muốn lưu chung, chép (không di chuyển) vào `archive/`:

```powershell
cd C:\Users\LOQ\Documents\NCKH\Temporal-Action-Recognition
New-Item -ItemType Directory -Force archive | Out-Null
Copy-Item ..\docs archive\docs-khao-sat-chon-huong -Recurse -Exclude *.pdf
git add archive
git commit -m "docs: lưu khảo sát chọn hướng cũ"
git push
```

`-Exclude *.pdf` bỏ qua PDF vì TC-CLIP và ViFi-CLIP đã có trong `literature/papers/`. Sau khi chép, sửa link `../docs/` trong `README.md` và `CLAUDE.md` thành `archive/docs-khao-sat-chon-huong/`.

---

## 10. Checklist nhanh

- [ ] Repo **Private**, Trâm đã accept lời mời.
- [ ] Commit đầu không chứa dataset/checkpoint/token (`git status` đã kiểm tra).
- [ ] Hai người đều clone được và push thử 1 commit nhỏ.
- [ ] Đã thống nhất quy ước sửa Excel (§6).
- [ ] Token Kaggle/Colab chỉ đọc, lưu trong Secrets.
