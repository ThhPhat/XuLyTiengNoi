# mười (`muoi_10`)

- **Nhóm:** `MINIMAL_VOICE_VOCAB` (bộ 22 từ tối giản — bắt buộc cho ASR và câu
  "Đã nhận <số tiền> đồng"; đủ để train ASR + bank TTS cho câu tối giản)
- **Từ tiếng Việt:** `mười`
- **Thanh điệu:** thanh huyền
- **Tên thư mục (ASCII):** `muoi_10`
- **Số file khác nhau nên ghi âm:** **Tối thiểu `3` file** (code yêu cầu để chia
  train/val/test không rò rỉ). **Khuyến nghị `10–15` file** (tốt nhất `15–20` file
  hoặc nhiều người đọc).
- **Cách tạo đa dạng tự nhiên (tránh đọc lặp máy móc hoặc copy file):**
  - Đổi nhẹ tốc độ nói (chậm, bình thường, hơi nhanh).
  - Đổi nhẹ khoảng cách mic (gần vừa, xa hơn một chút) và âm lượng tự nhiên (không hét gây clipping).
  - Đổi ngữ điệu nhẹ theo ngữ cảnh thực tế (đọc rời rõ ràng / đọc như đang thông báo số tiền).
  - Có thể thu ở 2 thời điểm hoặc thêm 1–2 người nói khác nhau nếu có.
- **Lưu ý riêng:** Đây là số **10 ('mười', thanh huyền)** — KHÔNG phải 'mươi' (`muoi`, thanh ngang). Khi import, thư mục cha luôn thắng nên đặt nhầm folder là gán sai nhãn hoàn toàn.
- **Đặt tên & định dạng:** `muoi_10_01.wav`, `muoi_10_02.wav`, ... | `.wav`, thời lượng `>= 0.15s` (nên `0.5s–2.0s`), không im lặng, không clipping.
- **Không xóa file `README.md` này** (pipeline tự bỏ qua file `.md`, chỉ đọc `.wav`).
