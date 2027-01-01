# Thu âm 22 từ và huấn luyện hai giọng

Mỗi file WAV chứa **một lần đọc một từ**. Mỗi người thu 20 bản khác nhau cho mỗi từ, tổng cộng 440 file mỗi người và 880 file cho cả nhóm.

## Thu bằng Speech Lab

1. Chạy `python gui.py` từ thư mục `Final`. Trong **Thu mẫu**, chọn micro và đúng người thu, **Nam 1** hoặc **Nam 2**.
2. Chọn từ trong bảng, giữ thời lượng 2 giây rồi bấm **Thu mẫu** hoặc **F8**. Chờ đồng hồ đếm ngược xuất hiện, đọc từ trên màn hình một lần và để máy tự dừng. Nhấn F8 lần nữa nếu cần dừng sớm.
3. Dùng **Nghe lại** để kiểm tra. Nếu đọc sai, bấm **Xóa mẫu vừa thu** trước khi chuyển từ hoặc đổi người.
4. Thu đến khi đạt 20 mẫu. Nhấn **F9** để sang từ sau hoặc **Từ chưa đạt** để tìm từ còn thiếu so với mục tiêu.
5. Đổi người thu và lặp lại. Nếu thu trên hai máy, ghép hai thư mục `speaker_01` và `speaker_02` vào cùng thư mục `raw/` trước khi huấn luyện.

## Dùng WAV có sẵn

Chép file vào đúng thư mục trong bảng dưới đây. Ví dụ, Nam 1 đọc “một” thì lưu ở `raw/speaker_01/mot/001.wav`. Nam 2 đọc “mốt” thì lưu ở `raw/speaker_02/mot_sac/001.wav`. Tên thư mục từ được ưu tiên khi gán nhãn.

Có thể chọn người thu rồi bấm **Nhập thư mục WAV** nếu nguồn chưa chia theo người. Giữ mỗi từ trong thư mục tương ứng. Nếu nguồn đã có thư mục `speaker_01` hoặc `speaker_02`, chương trình dùng nhãn đó.

- Nên dùng WAV mono 16 kHz, PCM 16 bit. Chương trình chuyển đổi về mono 16 kHz khi nhập.
- Mỗi bản ghi nên dài 0,5–2 giây, chừa một khoảng lặng ngắn ở hai đầu. File ngắn hơn 0,15 giây hoặc gần như im lặng sẽ bị loại.
- Đọc tự nhiên, thay đổi nhẹ tốc độ giữa các lần thu. Nếu âm thanh bị rè, lùi xa micro một chút rồi thu lại.

## Danh sách từ

Nhấn vào tên thư mục để xem hướng dẫn của từng người.

| Từ cần đọc | Thanh | Nam 1 | Nam 2 |
|---|---|---|---|
| **không** | ngang | [`khong`](raw/speaker_01/khong/README.md) | [`khong`](raw/speaker_02/khong/README.md) |
| **một** | nặng | [`mot`](raw/speaker_01/mot/README.md) | [`mot`](raw/speaker_02/mot/README.md) |
| **hai** | ngang | [`hai`](raw/speaker_01/hai/README.md) | [`hai`](raw/speaker_02/hai/README.md) |
| **ba** | ngang | [`ba`](raw/speaker_01/ba/README.md) | [`ba`](raw/speaker_02/ba/README.md) |
| **bốn** | sắc | [`bon`](raw/speaker_01/bon/README.md) | [`bon`](raw/speaker_02/bon/README.md) |
| **năm** | ngang | [`nam`](raw/speaker_01/nam/README.md) | [`nam`](raw/speaker_02/nam/README.md) |
| **sáu** | sắc | [`sau`](raw/speaker_01/sau/README.md) | [`sau`](raw/speaker_02/sau/README.md) |
| **bảy** | hỏi | [`bay`](raw/speaker_01/bay/README.md) | [`bay`](raw/speaker_02/bay/README.md) |
| **tám** | sắc | [`tam`](raw/speaker_01/tam/README.md) | [`tam`](raw/speaker_02/tam/README.md) |
| **chín** | sắc | [`chin`](raw/speaker_01/chin/README.md) | [`chin`](raw/speaker_02/chin/README.md) |
| **mười** | huyền | [`muoi_10`](raw/speaker_01/muoi_10/README.md) | [`muoi_10`](raw/speaker_02/muoi_10/README.md) |
| **mươi** | ngang | [`muoi`](raw/speaker_01/muoi/README.md) | [`muoi`](raw/speaker_02/muoi/README.md) |
| **trăm** | ngang | [`tram`](raw/speaker_01/tram/README.md) | [`tram`](raw/speaker_02/tram/README.md) |
| **nghìn** | huyền | [`nghin`](raw/speaker_01/nghin/README.md) | [`nghin`](raw/speaker_02/nghin/README.md) |
| **triệu** | nặng | [`trieu`](raw/speaker_01/trieu/README.md) | [`trieu`](raw/speaker_02/trieu/README.md) |
| **lẻ** | hỏi | [`le`](raw/speaker_01/le/README.md) | [`le`](raw/speaker_02/le/README.md) |
| **lăm** | ngang | [`lam`](raw/speaker_01/lam/README.md) | [`lam`](raw/speaker_02/lam/README.md) |
| **mốt** | sắc | [`mot_sac`](raw/speaker_01/mot_sac/README.md) | [`mot_sac`](raw/speaker_02/mot_sac/README.md) |
| **tư** | ngang | [`tu`](raw/speaker_01/tu/README.md) | [`tu`](raw/speaker_02/tu/README.md) |
| **đồng** | huyền | [`dong`](raw/speaker_01/dong/README.md) | [`dong`](raw/speaker_02/dong/README.md) |
| **đã** | ngã | [`da`](raw/speaker_01/da/README.md) | [`da`](raw/speaker_02/da/README.md) |
| **nhận** | nặng | [`nhan`](raw/speaker_01/nhan/README.md) | [`nhan`](raw/speaker_02/nhan/README.md) |

## Huấn luyện

Mở **Huấn luyện**, chọn **22 từ thông báo**, bật **Tạo hai giọng LPC riêng để đọc thông báo** và bấm **Bắt đầu huấn luyện** một lần cho cả hai người. Giữ tùy chọn sao lưu nếu muốn lưu bộ giọng cũ dưới dạng `.bak`.

Ngưỡng mặc định là **3 mẫu hợp lệ mỗi từ mỗi người**. Đặt ngưỡng thành 20 nếu muốn chương trình chỉ chạy khi đủ mục tiêu. Bộ đếm trên giao diện tính số file. Bước nhập còn lọc file lỗi và loại bản sao, nên số mẫu hợp lệ có thể thấp hơn.

Chương trình chia dữ liệu riêng cho từng cặp người và từ trước khi gộp để huấn luyện ASR. Với 20 bản hợp lệ mỗi cặp, 13 bản dùng để học, 3 bản để tinh chỉnh và 4 bản để kiểm tra. Kết quả đo khả năng nhận dạng bản ghi mới của hai người đã tham gia huấn luyện.

Để tổng hợp tiếng nói, chương trình chọn một bản đại diện cho mỗi từ của từng người. Mở **Đọc thông báo** và thử cùng một số tiền với **Nam 1** và **Nam 2**.

## Chạy bằng dòng lệnh

Nếu dùng PowerShell thay GUI, chạy lần lượt từ `Final`. Dừng khi một bước báo lỗi. Thêm `--minimum 20` vào lệnh đầu để yêu cầu đủ 20 mẫu hợp lệ mỗi từ mỗi người.

```powershell
python -m data.import_real_audio --src data/real_voice/raw --out data/real_voice --require-scope minimal
python -m asr.build_lexicon_lm --data-dir data/real_voice --models-dir asr/models_real
python -m asr.train_eval --data-dir data/real_voice --models-dir asr/models_real --reports-dir asr/reports_real --skip-trial
python -m tts.build_unit_bank --from-dir data/real_voice/raw/speaker_01 --out data/tts_bank/speaker_01/vi_lpc_bank.npz
python -m tts.build_unit_bank --from-dir data/real_voice/raw/speaker_02 --out data/tts_bank/speaker_02/vi_lpc_bank.npz
```

[Quay lại hướng dẫn Speech Lab](../../README.md)
