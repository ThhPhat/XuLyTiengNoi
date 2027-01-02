# Speech Lab

Speech Lab nhận dạng từ tiếng Việt và đọc thông báo nhận tiền bằng một trong hai giọng nam. Ví dụ, với giao dịch **+125.000 VND**, loa đọc “Đã nhận một trăm hai mươi lăm nghìn đồng”.

## Chạy trên máy tính

Dùng Python 3.13 có Tkinter. Mở PowerShell tại thư mục `Final` chứa `gui.py`. Lần đầu chạy, cài các thư viện sau. Trên Windows, GUI dùng `soundcard` để thu và `sounddevice` để phát âm thanh.

```powershell
python -m pip install -r requirements.txt sounddevice httpx
python gui.py
```

Các lần sau chỉ cần chạy `python gui.py`.

Danh sách **Micro** cập nhật theo các đầu vào đang bật trong Windows. Mục **Mặc định Windows** tự theo thiết bị mặc định của hệ thống, kể cả Stereo Mix. Để thu giọng khi Windows đang chọn Stereo Mix, chọn micro của bạn trong danh sách. Ứng dụng giữ lựa chọn thủ công đến khi bạn chọn lại mục mặc định, rút thiết bị hoặc đóng ứng dụng. Danh sách tạm khóa trong lúc thu.

Ở **Thu mẫu** và **Nhận dạng**, bật **Đếm ngược 3 giây** nếu cần thời gian chuẩn bị. Chờ dòng **● Đang thu** rồi nói. Thu theo thời lượng hiển thị số giây còn lại, còn **Thu thử** hiển thị thời gian đã thu. Bấm **Dừng thu** trong lúc đếm ngược để hủy.

| Mục trong Speech Lab | Cách sử dụng |
|---|---|
| **Thu mẫu** | Chọn micro, **Nam 1** hoặc **Nam 2**, rồi chọn từ. Nhấn **F8** để thu, **F9** để sang từ tiếp theo. |
| **Huấn luyện** | Chọn **22 từ thông báo**, bật tạo hai giọng LPC rồi bấm **Bắt đầu huấn luyện** khi cả hai người đủ mẫu. |
| **Nhận dạng** | Chọn bộ mô hình và **Chuỗi số**. Bấm **Thu thử**, đọc dãy số rồi bấm **Dừng thu** để xem văn bản. |
| **Đọc thông báo** | Nhập câu có số tiền hoặc chọn mức tiền mẫu. Chọn giọng và bấm **Nghe thông báo**. |

Mỗi người thu **22 từ × 20 lần = 440 file WAV**. Xem [danh sách từ, cách nhập WAV và lệnh huấn luyện](data/real_voice/README.md). Bản ghi ở mục **Nhận dạng** chỉ dùng để thử.

## Thử sớm với một người

Trong **Huấn luyện**, chọn **Nam 1** hoặc **Nam 2** rồi bấm **Huấn luyện thử**. Lựa chọn này độc lập với **Thu mẫu**. Nam 1 chỉ dùng WAV trong `data/real_voice/raw/speaker_01/`, Nam 2 chỉ dùng WAV trong `data/real_voice/raw/speaker_02/`. Mỗi từ cần ít nhất 3 bản ghi khác nhau sau khi lọc. Chế độ này tự chọn các từ đủ mẫu của người đó, lưu HMM riêng trong `asr/models_trial/` và mở **Nhận dạng**. Khi đã học được ít nhất hai chữ số, GUI chọn **Chuỗi số**. Với một từ, chọn **hmm**, thu thử rồi bấm **Nhận dạng**.

### Đọc dãy số

Ví dụ, khi Nam 1 đã thu “không” và “một”, chọn **HMM thử · Nam 1** và **Chuỗi số**. Bấm **Thu thử**, đọc “không một không không một” rồi **Dừng thu**. GUI tự hiện văn bản và dãy `01001`. Với file có sẵn, bấm **Mở WAV** rồi **Nhận dạng**. Kết quả xuất hiện sau khi kết thúc bản thu.

Chỉ đọc các chữ số đã học. Nếu hai tiếng liền nhau bị gộp, hãy đọc rõ từng nhịp. Sau khi thêm chữ số hoặc dùng mô hình cũ chưa hỗ trợ chuỗi, bấm **Huấn luyện thử** lại.

Nếu chỉ có một từ, HMM luôn chọn nhãn đó. Hãy thu thêm một hoặc hai từ rồi huấn luyện thử lại để kiểm tra khả năng phân biệt. Chế độ thử không tạo giọng LPC.

## Mô hình và kết quả

| Chế độ | Cách xử lý |
|---|---|
| **Chuỗi số** | Dùng MFCC và Viterbi để tìm ranh giới và nhãn của từng chữ số. Bộ mẫu theo từng giai đoạn âm được học riêng và lưu cùng HMM. |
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
