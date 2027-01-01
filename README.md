# Speech Lab

Speech Lab nhận dạng từ tiếng Việt và đọc thông báo nhận tiền bằng một trong hai giọng nam. Ví dụ, với giao dịch **+125.000 VND**, loa đọc “Đã nhận một trăm hai mươi lăm nghìn đồng”.

## Chạy trên máy tính

Dùng Python 3.13 có Tkinter. Mở PowerShell tại thư mục `Final` chứa `gui.py`. Lần đầu chạy, cài các thư viện sau. GUI dùng `sounddevice` để thu và phát âm thanh.

```powershell
python -m pip install -r requirements.txt sounddevice httpx
python gui.py
```

Các lần sau chỉ cần chạy `python gui.py`.

| Mục trong Speech Lab | Cách sử dụng |
|---|---|
| **Thu mẫu** | Chọn micro, **Nam 1** hoặc **Nam 2**, rồi chọn từ. Nhấn **F8** để thu, **F9** để sang từ tiếp theo. |
| **Huấn luyện** | Chọn **22 từ thông báo**, bật tạo hai giọng LPC rồi bấm **Bắt đầu huấn luyện** khi cả hai người đủ mẫu. |
| **Nhận dạng** | Chọn **Giọng thật (asr/models_real)**, thu thử một từ hoặc mở WAV, chọn chế độ và bấm **Nhận dạng**. |
| **Đọc thông báo** | Nhập câu có số tiền hoặc chọn mức tiền mẫu. Chọn giọng và bấm **Nghe thông báo**. |

Mỗi người thu **22 từ × 20 lần = 440 file WAV**. Xem [danh sách từ, cách nhập WAV và lệnh huấn luyện](data/real_voice/README.md). Bản ghi ở mục **Nhận dạng** chỉ dùng để thử.

## Mô hình và kết quả

| Chế độ | Cách xử lý |
|---|---|
| `hmm` | Nhận dạng từ đơn bằng đặc trưng MFCC và Gaussian HMM thích nghi theo từng từ bằng MAP. |
| `hybrid` | Kết hợp điểm HMM với mạng MLP. Cả hai học từ bản ghi của hai người. |
| `baseline` | Dùng PocketSphinx với cấu hình cơ sở. |
| `adapted` | Dùng PocketSphinx với từ điển nhiều cách phát âm và tham số giải mã đã tinh chỉnh. |

Cả hai chế độ PocketSphinx dùng mô hình âm học `en-us`. Quy trình huấn luyện cập nhật từ điển, mô hình ngôn ngữ và cấu hình giải mã, không huấn luyện lại mô hình âm học này.

- `asr/models_real/` chứa mô hình nhận dạng chung, từ điển và cấu hình.
- `asr/reports_real/summary.md` và `metrics.json` trong cùng thư mục ghi kết quả đánh giá. Dùng các số liệu này để so sánh bốn chế độ.
- `data/tts_bank/speaker_01/` và `data/tts_bank/speaker_02/` chứa tham số LPC, cao độ và năng lượng cho từng giọng. Mỗi bộ gồm `vi_lpc_bank.npz` và `vi_lpc_bank.json`.

## Phát thông báo trên điện thoại

Sau khi tạo hai bộ giọng, chạy lệnh sau từ `Final` và giữ cửa sổ máy chủ mở.

```powershell
python -m soundbox.server --host 0.0.0.0 --port 8000
```

1. Mở [trạng thái máy chủ](http://127.0.0.1:8000/health) trên máy tính. Trường `voices` cần có `speaker_01` và `speaker_02` để nghe được cả hai giọng.
2. Kết nối điện thoại cùng mạng với máy tính. Xem trường `url` trong [thông tin máy chủ](http://127.0.0.1:8000/api/info) để lấy địa chỉ dùng trên điện thoại, ví dụ `http://192.168.1.10:8000`.
3. Mở địa chỉ đó trên trình duyệt, bấm **Bật loa / Cho phép âm thanh**, chọn **TTS LPC+Pitch (server)** và **Nghe thử LPC**.
4. Trong **Giả lập tin nhắn ngân hàng**, thử `VCB: TK +125,000 VND` rồi bấm **Gửi POST /api/notify**. Máy chủ mặc định bỏ qua giao dịch chuyển đi, mã OTP và tin trùng.

Để tự động phát khi có tin nhắn, xem [Soundbox cho Android](mobile/android/README.md) hoặc [Phím tắt trên iPhone](mobile/ios/README.md). Dùng mạng nội bộ tin cậy vì nội dung thông báo được gửi đến máy chủ qua HTTP.

## Kiểm tra dự án

```powershell
python tests/run_smoke.py
```

Lệnh này chạy bộ kiểm thử Python và kiểm tra API, giao diện web, cấu trúc thư mục ghi âm cùng các tệp kết quả có sẵn. Các mục `SKIP` chưa được kiểm tra.
