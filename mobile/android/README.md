# Soundbox Android (Kotlin, Kotlin-DSL Gradle)

**Trạng thái trung thực trên máy build hiện tại:** máy này **không có Gradle
cũng không có Android SDK/Studio**, nên **APK CHƯA ĐƯỢC BUILD**. Toàn bộ mã nguồn
Kotlin + cấu hình Gradle Kotlin DSL dưới đây chỉ được **kiểm tra tĩnh** (cấu trúc
file, XML parse bằng `xml.etree.ElementTree`) — **chưa** qua `gradle assembleDebug`.

## Mở & build trong Android Studio (máy có toolchain)

1. Android Studio (Hedgehog/Koala trở lên) → **Open** → chọn thư mục
   `mobile/android/` (thư mục chứa `settings.gradle.kts`).
2. Chờ **Gradle Sync** chạy xong (tự tải Gradle wrapper + SDK phù hợp).
3. Build Debug APK: menu **Build → Build Bundle(s)/APK(s) → Build APK(s)**,
   hoặc CLI: `./gradlew assembleDebug`.
4. APK output: `app/build/outputs/apk/debug/app-debug.apk`.

## Cấu hình máy

- `minSdk = 24` (Android 7.0), `targetSdk = 34`, `compileSdk = 34`, Kotlin 1.9.x.
- Không dùng dependency ngoài nặng: `HttpURLConnection` + `org.json` chuẩn Android.

## Cấp quyền trên điện thoại

1. **Notification access:** App → nút "Mở cài đặt quyền đọc thông báo" →
   bật Soundbox trong *Device & app notifications / Notification access*.
2. **POST_NOTIFICATIONS (Android 13+):** app tự xin khi mở lần đầu.
3. **Tắt tối ưu pin** cho Soundbox (Settings → Battery) để listener không bị
   hệ thống treo khi máy khóa.
4. **Server URL:** nhập `http://<IP-LAN-của-PC>:8000` (mặc định cleartext HTTP
   LAN được phép qua `network_security_config.xml` — chỉ dùng cho demo nội bộ).

## Kiến trúc

- `BankNotificationListener` — `NotificationListenerService`: lọc package ngân
  hàng (VCB/MB/TCB/ACB/BIDV/TPBank/VPBank/MoMo/ZaloPay) hoặc chế độ "tất cả +
  từ khóa"; bỏ qua `FLAG_GROUP_SUMMARY`/`FLAG_ONGOING_EVENT`; dedup TTL 30s;
  POST `/api/notify` trên background executor (timeout 5s); đồng thời (tùy bật)
  đọc cục bộ qua `SoundboxSpeaker` để không phụ thuộc mạng.
- `SoundboxSpeaker` — xin `AudioFocus` (`USAGE_MEDIA`, `CONTENT_TYPE_SPEECH`,
  `AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK`), tải WAV từ `GET /api/tts?text=...` vào
  `cacheDir/tts_*.wav`, phát bằng `MediaPlayer`; lỗi mạng → fallback
  `TextToSpeech` locale `vi-VN`; luôn `release()` + `abandonAudioFocus()`.
- `TransferParser` — port 1:1 của `soundbox/parser.py` (loại `SD:`, decimal
  `.00`, hướng in/out, OTP reject, dedup key SHA-256).
- `MainActivity` — cấu hình URL, nút mở Notification settings, xin quyền
  Android 13+, nút "Kiểm tra loa (LPC+Pitch)", log trạng thái listener.
