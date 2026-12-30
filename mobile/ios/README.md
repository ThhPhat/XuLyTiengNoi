# Soundbox trên iPhone / iOS — giới hạn thật của sandbox Apple

## Nói thẳng: iOS KHÔNG cho phép app đọc SMS hoặc notification của app khác

Apple chặn hoàn toàn việc một app bên thứ ba (kể cả app Swift của chúng ta)
đọc tin nhắn SMS hoặc notification của ứng dụng ngân hàng. **Không có API nào
tương đương `NotificationListenerService` của Android.** Bất kỳ ai hứa hẹn
"app iOS đọc SMS ngân hàng như Android" là **sai sự thật kỹ thuật**.

## Hai luồng hoạt động THẬT trên iOS

### 1. iOS Shortcuts Automation (khuyên dùng)

Shortcuts có quyền đọc nội dung **SMS** khi người dùng tự tạo Automation
(Message trigger). Xem hướng dẫn từng bước trong `SHORTCUTS_SETUP.md`:

```
Automation: Message — "Message Contains": VND / nhận / chuyển khoản
  → Run Immediately (không hỏi xác nhận)
  → Get Contents of URL: POST http://<LAN_IP>:8000/api/notify
  → Play Sound
```

### 2. Web Soundbox PWA trên Safari

Mở `http://<LAN_IP>:8000` trong Safari → chạm nút **"Bật loa / Cho phép
âm thanh"** (bắt buộc để unlock autoplay) → nhận SSE `/api/events` → hàng đợi
FIFO phát lần lượt. File `SoundboxManager.swift` đi kèm là app Swift nguyên
bản dùng `AVAudioSession(.playback)` + `AVAudioPlayer` + SSE listener +
`AVSpeechSynthesizer` fallback cho trường hợp muốn build app riêng.

## Giới hạn đã biết (trung thực)

- **Không có macOS/Xcode trên máy build này (Windows)** → `SoundboxManager.swift`
  **chưa từng được compile**; chỉ review mã thủ công.
- **HTTPS:** Safari coi HTTP LAN là insecure context — PWA install & getUserMedia
  bị chặn; SSE + phát audio + POST notify vẫn chạy. Cần ngrok/cloudflared/mkcert
  nếu muốn cài Home Screen.
- **Mute switch:** khi công tắc gạt im lặng, `Play Sound` trong Shortcuts và
  `AVAudioPlayer` (category `.playback` với `.duckOthers`) vẫn phát qua loa —
  nhưng hãy kiểm tra Focus Mode không chặn.
- SMS của **email/SIM khác** (không phải iMessage/SMS mặc định) có thể không
  trigger Automation Message; tin nhắn ngân hàng thường là SMS nên OK.
