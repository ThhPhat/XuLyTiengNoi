# Phát SMS chuyển tiền bằng Phím tắt trên iPhone

1. Tạo tự động hóa Tin nhắn, chọn người gửi ngân hàng hoặc điều kiện nội dung phù hợp, chọn chạy ngay. Dùng cùng Wi-Fi với máy chủ.
2. Thêm thao tác Lấy nội dung URL, POST đến http://<IP-PC>:8000/api/notify. Chọn phần thân JSON và nhập các trường sau. Chèn biến nội dung tin nhắn vào text.

~~~json
{"text":"<nội dung tin nhắn>", "source":"ios-shortcuts", "voice":"speaker_02", "rate":1.0, "pitch_scale":1.0}
~~~

3. Dùng thao tác Lấy giá trị từ điển để đọc accepted. Chỉ khi kết quả đúng, lấy event rồi lấy audio_url từ event. Ghép http://<IP-PC>:8000 với đường dẫn này, tải bằng GET rồi dùng Phát âm thanh. Khi accepted sai hãy dừng, kể cả khi gặp SMS trùng hoặc thiếu bộ giọng.
4. Đổi voice thành speaker_01 cho Nam 1 hoặc speaker_02 cho Nam 2. Tốc độ từ 0.6 đến 1.6, cao độ từ 0.7 đến 1.4. Các lựa chọn trong Safari chỉ áp dụng cho web. Chọn một nơi phát để tránh nghe hai lần.

Thử với SMS báo nhận tiền và kiểm tra số tiền đọc ra. Cần xác nhận trên iPhone thật.
