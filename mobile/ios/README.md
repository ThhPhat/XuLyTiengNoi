# Soundbox trên iPhone

Chạy [máy chủ Speech Lab](../../README.md) và kết nối iPhone cùng mạng với máy tính. Chọn một trong hai cách phát dưới đây để tránh đọc lặp cùng giao dịch.

## Tự động đọc khi nhận SMS

Dùng [hướng dẫn tạo tự động hóa trong Phím tắt](SHORTCUTS_SETUP.md). Chọn điều kiện tin nhắn đến từ ngân hàng và gửi nội dung đến `POST /api/notify`. Khi máy chủ chấp nhận giao dịch, Phím tắt tải WAV từ `event.audio_url` và phát trên iPhone.

Trong phần thân JSON, đặt `voice` thành `speaker_01` cho Nam 1 hoặc `speaker_02` cho Nam 2. Hai trường `rate` và `pitch_scale` điều chỉnh tốc độ và cao độ, mặc định đều bằng 1.

Tự động hóa này dùng tin nhắn đến trong ứng dụng Tin nhắn. Thông báo đẩy của ứng dụng ngân hàng không kích hoạt quy trình này.

## Nghe giao dịch từ máy chủ trên Safari

1. Mở địa chỉ máy chủ, ví dụ `http://192.168.1.10:8000`.
2. Bấm **Bật loa / Cho phép âm thanh** và chọn **TTS LPC+Pitch (server)**.
3. Chọn giọng, điều chỉnh tốc độ và cao độ rồi bấm **Nghe thử LPC**.
4. Giữ trang mở để nhận giao dịch qua `/api/events`. Dùng mục **Giả lập tin nhắn ngân hàng** để kiểm tra trước khi dùng với SMS.

Cài đặt giọng trên Safari chỉ áp dụng cho trang web. Nếu dùng Phím tắt, đổi giọng trong yêu cầu JSON của tự động hóa.

## Tệp đi kèm

- [Ví dụ tin nhắn](shortcut_payload_examples.json) cung cấp nội dung để thử bộ phân tích giao dịch.
- [SoundboxManager.swift](SoundboxManager.swift) là mã nguồn quản lý âm thanh và nhận sự kiện để tích hợp vào một dự án iOS. Hai cách dùng ở trên không cần cài ứng dụng Swift.
