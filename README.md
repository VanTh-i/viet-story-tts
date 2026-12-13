# Việt Story TTS — Hệ Thống Đọc Truyện Tiếng Việt (Online & Offline GPU)

Hệ thống Text-to-Speech (TTS) tiếng Việt hoàn chỉnh dùng để đọc truyện dài, chạy web UI tại local, phát trực tiếp ra loa máy tính hoặc trên trình duyệt, **không sử dụng API thương mại**.

## Các bộ máy giọng đọc (TTS Engines)

1. **Edge TTS (`edge` — Online Miễn phí):**
   * Giọng neural tiếng Việt tự nhiên (`vi-VN-HoaiMyNeural`, `vi-VN-NamMinhNeural`).
   * Hỗ trợ chỉnh tốc độ (`speed`) và cao độ (`pitch`). Cần Internet.
2. **Piper TTS (`piper` — Offline Nhanh):**
   * Chạy 100% offline trên CPU qua ONNX Runtime, phản hồi rất nhanh.
   * Tự động tải model `vi_VN-vais1000-medium` (~60 MB) từ Hugging Face ở lần sử dụng đầu tiên.
3. **VieNeu-TTS v3 Turbo (`vieneu` — Offline AI GPU / CPU):**
   * Giọng AI tiếng Việt 48 kHz tự nhiên, chạy offline trên **GPU NVIDIA (PyTorch CUDA)** hoặc **CPU (ONNX Runtime)**.
   * Có sẵn 25 giọng preset, hỗ trợ thẻ cảm xúc (`[cười]`, `[thở dài]`, `[hắng giọng]`) và **nhân bản giọng nói (Voice Cloning)** từ file audio mẫu 3–8 giây.

## Tính năng chính

* **Phát cuốn chiếu (Lookahead Streaming) ra loa máy tính:** Tạo sẵn câu tiếp theo trong khi đang phát câu hiện tại, giúp đọc chương truyện dài mượt mà không khựng; hỗ trợ **Đọc / Tạm dừng / Tiếp tục / Dừng / Nhảy tới câu bất kỳ**.
* **Đọc trực quan:** Tự động làm nổi bật (highlight) đúng câu đang phát và cuộn theo.
* **Chuẩn hóa văn bản tiếng Việt:** Tự chuyển đổi số, ngày tháng, giờ (`21:30`), phần trăm (`50%`) và một số viết tắt (`TP.`, `km/h`, `kg`...) sang dạng đọc tự nhiên.
* **Mở file `.txt` / `.md` & Xuất Audiobook `.wav`:** Dễ dàng tải chương truyện vào hoặc xuất thành file âm thanh để nghe offline.
* **Lưu lịch sử & vị trí đọc dở:** Lưu truyện và vị trí câu đang đọc vào file cục bộ.

---

## Yêu cầu hệ thống

* **Python:** `3.11` (khuyên dùng `3.11` hoặc `3.12`)
* **Hệ điều hành:** Windows 10/11 (hỗ trợ chạy 1-click qua `start.bat`), Linux hoặc macOS.
* **GPU (Tùy chọn):** Card NVIDIA hỗ trợ CUDA nếu muốn chạy **VieNeu-TTS** bằng GPU. Nếu không có GPU, hệ thống vẫn chạy đầy đủ **Edge TTS**, **Piper TTS** và **VieNeu-TTS bản CPU (ONNX)**.

---

## Hướng dẫn cài đặt môi trường (sau khi clone từ GitHub)

### Bước 1: Clone repository

```bash
git clone <link-repo-cua-ban>
cd viet-story-tts
```

### Bước 2: Tạo môi trường ảo Python 3.11

**Cách A — Dùng `uv` (nhanh, khuyên dùng):**

```powershell
# Cài uv trên Windows (nếu chưa có):
winget install --id astral-sh.uv -e

# Tạo môi trường ảo Python 3.11:
uv python install 3.11
uv venv --python 3.11 .venv
```

**Cách B — Dùng `python` & `pip` truyền thống:**

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### Bước 3: Cài đặt thư viện

Chọn **1 trong 2** cấu hình tùy theo máy của bạn:

#### Lựa chọn 1: Có GPU NVIDIA (để chạy VieNeu-TTS bằng CUDA GPU)

> Yêu cầu khoảng `~8 GB` dung lượng trống cho `.venv` (chủ yếu là PyTorch CUDA).

Dùng `uv`:
```powershell
uv pip install --python .venv\Scripts\python.exe torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -e .
# Nếu uv ghi đè torch thành bản CPU, cài lại torch CUDA:
uv pip install --python .venv\Scripts\python.exe --reinstall torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

Hoặc dùng `pip` (sau khi đã kích hoạt `.venv`):
```bash
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

*(Nếu dùng GPU đời cũ hơn và driver hỗ trợ CUDA 12.4/12.1, có thể đổi `cu128` thành `cu124` hoặc `cu121`.)*

#### Lựa chọn 2: Không có GPU NVIDIA / Muốn cài nhẹ (~1.2 GB)

Hệ thống sẽ dùng **Edge TTS (online)**, **Piper TTS (offline CPU)** và **VieNeu-TTS (offline ONNX CPU)**:

```powershell
# Với uv:
uv pip install --python .venv\Scripts\python.exe -e .

# Hoặc với pip (sau khi kích hoạt .venv):
pip install -e .
```

---

## Cách khởi chạy

* **Trên Windows (1-click):** Nhấp đúp vào **`start.bat`** — tự khởi động server và mở trình duyệt tại `http://127.0.0.1:8765`.
* **Chạy bằng dòng lệnh:**

```powershell
# Windows
.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8765

# Linux / macOS
.venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8765
```

Sau đó mở trình duyệt truy cập **`http://127.0.0.1:8765`**.

> **Lưu ý lần chạy đầu với mode Offline:**
> * Khi chọn **Piper TTS** hoặc nhấn *"Chuẩn bị / Tải trước model Offline"*, hệ thống sẽ tự tải model tiếng Việt (~60 MB) về thư mục `data/models/piper/`.
> * Khi chọn **VieNeu-TTS**, hệ thống sẽ tự tải checkpoint (~390 MB) về cache Hugging Face ở lần chạy đầu tiên.

---

## Chạy kiểm thử (Tests)

Cài thêm `pytest` và `httpx` (nếu chưa có) rồi chạy:

```powershell
uv pip install --python .venv\Scripts\python.exe pytest httpx
.venv\Scripts\python.exe -m pytest -v
```

---

## Cấu trúc thư mục

```text
viet-story-tts/
├── app/
│   ├── config.py           # Cấu hình đường dẫn dữ liệu, port, model mặc định
│   ├── text_processor.py   # Chuẩn hóa văn bản & tách câu tiếng Việt
│   ├── audio_player.py     # Phát cuốn chiếu ra loa (sounddevice) & xuất .wav
│   ├── history_store.py    # Lưu lịch sử truyện & vị trí đọc (JSON)
│   ├── server.py           # FastAPI backend & WebSocket đồng bộ
│   ├── engines/            # Các engine: Edge TTS, Piper TTS, VieNeu-TTS
│   └── static/index.html   # Giao diện Web đọc truyện
├── tests/                  # Bộ unit & API tests
├── pyproject.toml          # Khai báo phụ thuộc Python
├── start.bat               # Script khởi chạy nhanh trên Windows
└── .gitignore              # Bỏ qua .venv, data/, cache khi đẩy lên GitHub
```
