# Cấu hình iOS Shortcuts Automation (iOS 17/18) — đọc to giao dịch ngân hàng

## Bước cấu hình (một lần)

1. Mở app **Shortcuts (Phím tắt)** → tab **Automation (Tự động hóa)** → **+**.
2. Chọn **New Automation** → tìm **Message (Tin nhắn)**.
3. Bật **Run Immediately (Chạy ngay lập tức)**, tắt *Ask Before Running*.
4. Điều kiện: **Message Contains** — thêm 3 từ khóa: `VND`, `nhận`, `chuyển khoản`.
5. **Next** → New Blank Shortcut → thêm các action sau theo thứ tự:

### Action 1 — đẩy SMS lên server (để mọi thiết bị cùng phát)

```
Get Contents of URL
  URL:        http://<LAN_IP>:8000/api/notify
  Method:     POST
  Headers:    Content-Type: application/json
  Request Body: JSON
    { "text": "<Shortcuts > Message Body>", "source": "ios-shortcuts" }
```

- Trong JSON body, dùng biến **Shortcut Input → Message Body** cho `text`
  (chọn "Select Variable" → chèn `Shortcut Input`).

### Action 2 — phát loa trực tiếp từ URL TTS

```
Get Contents of URL
  URL: http://<LAN_IP>:8000/api/tts?text=<same text>
  Method: GET
→ Play Sound (action mặc định của Shortcuts)
```

## Kiểm tra sau khi cấu hình

- [ ] **Mute switch** gạt sang chế độ chuông (không im lặng).
- [ ] **Âm lượng Media** > 30% (nút âm lượng khi đang phát).
- [ ] **Focus Mode** (Không làm phiền) không chặn Shortcuts.
- [ ] PC đã chạy `python -m soundbox.server --host 0.0.0.0 --port 8000` và
      điện thoại cùng mạng WiFi với PC.
- [ ] Gửi thử một SMS test (hoặc dùng `shortcut_payload_examples.json` để
      hiểu payload server chấp nhận).

## Payload mẫu server chấp nhận

Xem `shortcut_payload_examples.json` — gồm VCB, MB, MoMo, ZaloPay, generic.
Server loại trừ số dư (`SD:`), từ chối OTP, phân biệt in/out, dedup 30s.

## Giới hạn đã biết

- Automation Message chỉ bắt **SMS/iMessage mặc định** — không đọc notification.
- URL phải là **HTTP LAN** — Safari/Shortcuts cho phép `Get Contents of URL`
  qua HTTP; nếu iOS từ chối, dùng HTTPS (ngrok/cloudflared) hoặc dựng HTTPS
  cục bộ với mkcert.
- Mỗi Automation chạy cần mạng tới server; khi offline, Action 2 có thể phát
  TTS lỗi — kiểm tra `Play Sound` trước đó vẫn phát âm thanh hệ thống.
