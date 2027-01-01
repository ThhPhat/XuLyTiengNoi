# Soundbox cho Android

Ứng dụng nhận thông báo giao dịch, tách số tiền và phát câu “Đã nhận … đồng”. Điện thoại cần kết nối với [máy chủ Speech Lab](../../README.md) để dùng giọng Nam 1 và Nam 2.

## Cài đặt và nghe thử

1. Cài `app/build/outputs/apk/debug/app-debug.apk` trên điện thoại Android 7.0 trở lên. Nếu chưa có APK, xem phần build bên dưới.
2. Mở Soundbox. Nhập **Server URL** bằng địa chỉ máy tính trong mạng nội bộ, ví dụ `http://192.168.1.10:8000`.
3. Chọn **Nam 1** hoặc **Nam 2**. Đặt tốc độ và cao độ ở 1× để nghe giọng gốc trước khi điều chỉnh.
4. Bấm **Nghe thử LPC**. Ứng dụng yêu cầu máy chủ đọc “Đã nhận 120.000 đồng” bằng giọng đang chọn. Bấm **Lưu cài đặt** để dùng lựa chọn này cho các giao dịch sau.
5. Bấm **Mở quyền đọc thông báo** và bật quyền truy cập thông báo cho Soundbox. Quyền này khác với quyền gửi thông báo mà ứng dụng hỏi khi mở trên Android 13 trở lên.

## Kiểm tra khi không nghe đúng giọng

- Nếu **Nghe thử LPC** báo lỗi, mở `/health` trên điện thoại bằng địa chỉ máy chủ, ví dụ `http://192.168.1.10:8000/health`. Kiểm tra `voices` có `speaker_01` cho Nam 1 hoặc `speaker_02` cho Nam 2.
- Nếu nghe thử được nhưng giao dịch không phát, kiểm tra quyền đọc thông báo và nội dung thông báo của ứng dụng ngân hàng. Soundbox bỏ qua giao dịch chuyển đi và lọc thông báo trùng trong 30 giây.
- Khi nhận giao dịch, ứng dụng có thể dùng giọng hệ thống tiếng Việt nếu không tải được WAV. Nút **Nghe thử LPC** chỉ kiểm tra giọng từ máy chủ.
- Nếu nghe lặp hai lần, kiểm tra xem trình duyệt trên điện thoại cũng đang bật loa Soundbox hay không.

## Build APK debug

Dự án dùng JDK 17, Gradle 8.10.2 và Android SDK Platform 34. Mở PowerShell tại `mobile/android/`. Các đường dẫn dưới đây dành cho bộ công cụ ở `D:\AndroidToolchain`. Đổi đường dẫn nếu cài ở vị trí khác.

```powershell
$env:JAVA_HOME = 'D:\AndroidToolchain\jdk-17'
$env:ANDROID_HOME = 'D:\AndroidToolchain\sdk'
$env:ANDROID_SDK_ROOT = $env:ANDROID_HOME
& 'D:\AndroidToolchain\gradle\gradle-8.10.2\bin\gradle.bat' assembleDebug --console=plain
```

Gradle ghi APK vào `app/build/outputs/apk/debug/app-debug.apk`. Nếu dùng Android Studio, mở thư mục chứa `settings.gradle.kts`, chọn JDK 17 và bản Gradle cài trên máy, rồi chạy tác vụ `assembleDebug`.
