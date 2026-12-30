# Ghi âm giọng thật — `data/real_voice/` (bộ 22 từ tối giản)

## 1. Tổng quan

Dự án đã **gỡ bỏ toàn bộ dữ liệu/model ảo** (`data/speech_vi/`, `data/tts_bank/`,
`asr/models/`, `asr/reports/`, `tts/outputs/demo_tts.wav`). Từ giờ toàn bộ dữ liệu
train phải là **giọng người thật**, đặt trong `data/real_voice/raw/<slug>/`.

- **22 thư mục `<slug>`** khớp 100% `MINIMAL_VOICE_VOCAB` trong `common/vi_text.py`
  (một tập con của `ASR_VOCAB`; `ASR_VOCAB` 25 từ và `ALL_WORDS` 61 từ vẫn giữ nguyên
  trong code để tương thích ngược).
- Mỗi thư mục có `README.md` riêng ghi rõ từ tiếng Việt, thanh điệu, số file nên thu
  và lưu ý đọc.
- Pipeline **100% không AI**: không dùng edge_tts/formant để sinh dữ liệu train.

> **Câu phát ra loa tối giản: "Đã nhận `<số tiền>` đồng"** (vd: `Đã nhận một trăm
> hai mươi nghìn đồng`, `Đã nhận hai triệu năm trăm nghìn đồng`). Sau này muốn đọc
> thêm tên ngân hàng/câu dài hơn thì mới cần thu thêm `duoc`, `chuyen`, `khoan` và
> 36 từ phụ `TTS_EXTRA_WORDS` (tạo lại thư mục `raw/<slug>/` theo
> `common/vi_text.py:ALL_WORDS` rồi thu bình thường).

## 2. Yêu cầu kỹ thuật mỗi file WAV

- Định dạng `.wav` (khuyến nghị 16 kHz mono PCM16; pipeline tự resample nếu khác).
- Thời lượng `>= 0.15s` (nên `0.5s–2.0s` cho 1 từ đơn, chừa ~0.1–0.2s im lặng nhẹ đầu/cuối).
- Không im lặng gần như toàn bộ (`rms >= 1e-4`), không clipping (đừng nói sát mic quá to).
- Tên file ASCII: `<slug>_01.wav`, `<slug>_02.wav`, ... đặt đúng thư mục `raw/<slug>/`.
  Không dùng dấu tiếng Việt trong tên file/thư mục.
- **Không copy nhân bản** 1 file thành nhiều file — `import_real_audio.py` tự dedup
  bằng SHA-256 trên tín hiệu PCM16 16 kHz nên bản sao sẽ bị bỏ.

## 3. Số lượng mẫu nên thu

| Mức | Số file/từ |
|---|---|
| Tối thiểu (code yêu cầu — đủ chia 1 train / 1 val / 1 test không rò rỉ) | `3` |
| Khuyến nghị (~7 train / 2 val / 1 test, ổn định hơn cho HMM-MAP và MLP) | `10–15` |
| Tốt nhất (hoặc nhiều người nói) | `15–20` |

## 4. Cặp từ dễ nhầm & thanh điệu hay đọc sai (kiểm kỹ trước khi lưu)

- `muoi_10` (**mười** — số 10, thanh huyền) vs `muoi` (**mươi** — *hai mươi*, thanh ngang)
- `mot` (**một** — số 1, thanh nặng) vs `mot_sac` (**mốt** — *hai mươi mốt*, thanh sắc)
- `nam` (**năm** — số 5, thanh ngang, đầu `n-`) vs `lam` (**lăm** — *mười lăm*, thanh ngang, đầu `l-`)
- `tu` (**tư** — *hai mươi tư*, thanh ngang KHÔNG dấu) — đừng đọc thành "từ" (thanh huyền)
- Thanh điệu dễ sai: `bon` (bốn), `sau` (sáu), `tam` (tám), `chin` (chín), `trieu` (triệu),
  `nhan` (nhận) = **thanh sắc/nặng** (không phải ngang/huyền); `bay` (bảy), `le` (lẻ) =
  **thanh hỏi**; `da` (đã) = **thanh ngã**.
- Khi import, **thư mục cha luôn thắng** khi gán nhãn: đặt nhầm file (ví dụ ghi 'mười'
  vào `muoi/`) là gán sai nhãn hoàn toàn — kiểm tra lại folder trước khi chạy import.

## 5. Bảng 22 từ tối giản (`MINIMAL_VOICE_VOCAB`)

| Slug (tên folder) | Từ tiếng Việt | Thanh điệu | Số file tối thiểu | Số file khuyến nghị | Lưu ý phân biệt/phát âm |
|---|---|---|---|---|---|
| `khong` | không | thanh ngang | 3 | 10–15 (tốt nhất 15–20) | — |
| `mot` | một | thanh nặng | 3 | 10–15 (tốt nhất 15–20) | Đây là số **1 ('một', thanh nặng)** — KHÔNG phải 'mốt' (`mot_sac`, thanh sắc). |
| `hai` | hai | thanh ngang | 3 | 10–15 (tốt nhất 15–20) | — |
| `ba` | ba | thanh ngang | 3 | 10–15 (tốt nhất 15–20) | — |
| `bon` | bốn | thanh sắc | 3 | 10–15 (tốt nhất 15–20) | — |
| `nam` | năm | thanh ngang | 3 | 10–15 (tốt nhất 15–20) | Đây là số **5 ('năm', thanh ngang)**, phụ âm đầu **n-** — KHÔNG phải 'lăm' (`lam`, thanh ngang, đầu l-). |
| `sau` | sáu | thanh sắc | 3 | 10–15 (tốt nhất 15–20) | — |
| `bay` | bảy | thanh hỏi | 3 | 10–15 (tốt nhất 15–20) | Đây là số **7 ('bảy', thanh hỏi)** — dấu hỏi ( ̉ ), KHÔNG phải thanh ngang hay sắc. |
| `tam` | tám | thanh sắc | 3 | 10–15 (tốt nhất 15–20) | — |
| `chin` | chín | thanh sắc | 3 | 10–15 (tốt nhất 15–20) | — |
| `muoi_10` | mười | thanh huyền | 3 | 10–15 (tốt nhất 15–20) | Đây là số **10 ('mười', thanh huyền)** — KHÔNG phải 'mươi' (`muoi`, thanh ngang). Khi import, thư mục cha luôn thắng nên đặt nhầm folder là gán sai nhãn hoàn toàn. |
| `muoi` | mươi | thanh ngang | 3 | 10–15 (tốt nhất 15–20) | Đây là **'mươi' (thanh ngang)** trong *hai mươi, ba mươi* — KHÔNG phải số 10 ('mười', `muoi_10`, thanh huyền). |
| `tram` | trăm | thanh ngang | 3 | 10–15 (tốt nhất 15–20) | — |
| `nghin` | nghìn | thanh huyền | 3 | 10–15 (tốt nhất 15–20) | — |
| `trieu` | triệu | thanh nặng, vần `-iêu` | 3 | 10–15 (tốt nhất 15–20) | Đây là **'triệu' (thanh nặng)**, vần **-iêu** — kết thúc giọng dứt xuống. |
| `le` | lẻ | thanh hỏi | 3 | 10–15 (tốt nhất 15–20) | Đây là **'lẻ' (thanh hỏi)** trong *trăm lẻ* — KHÔNG phải 'lê' (thanh ngang). |
| `lam` | lăm | thanh ngang | 3 | 10–15 (tốt nhất 15–20) | Đây là **'lăm' (thanh ngang)**, phụ âm đầu **l-**, trong *mười lăm / hai mươi lăm* — KHÔNG phải 'năm' (`nam`). |
| `mot_sac` | mốt | thanh sắc | 3 | 10–15 (tốt nhất 15–20) | Đây là **'mốt' (thanh sắc)** trong *hai mươi mốt* — KHÔNG phải số 1 ('một', `mot`, thanh nặng). |
| `tu` | tư | thanh ngang | 3 | 10–15 (tốt nhất 15–20) | Đây là **'tư' (thanh ngang, KHÔNG dấu)** trong *hai mươi tư* — khác 'từ' (thanh huyền, có dấu huyền, KHÔNG thuộc bộ 22 từ này). |
| `dong` | đồng | thanh huyền | 3 | 10–15 (tốt nhất 15–20) | — |
| `da` | đã | thanh ngã | 3 | 10–15 (tốt nhất 15–20) | Đây là **'đã' (thanh ngã)** — đọc với dấu ngã (~), KHÔNG phải thanh sắc. |
| `nhan` | nhận | thanh nặng, phụ âm đầu `nh-` | 3 | 10–15 (tốt nhất 15–20) | Đây là **'nhận' (thanh nặng)**, phụ âm đầu **nh-** — đừng đọc nhạt thành thanh ngang. |

## 6. Cách thu âm

- **Qua GUI:** `python gui.py` → tab **"Thu âm giọng thật & Train"** → chọn đúng thiết bị
  mic (đã tự lọc loopback/mapper), chọn từ trong bảng (mặc định **22 từ tối giản**),
  bấm **Thu mẫu / Dừng**. File tự lưu vào `data/real_voice/raw/<slug>/<slug>_<timestamp>.wav`.
  Phạm vi train (radio): `10 chữ số` / **`22 từ tối giản (khuyến nghị)` — mặc định** /
  `Đủ 25 từ`.
- **Từ file có sẵn:** chép WAV vào đúng `data/real_voice/raw/<slug>/` rồi chạy lệnh
  import/train bên dưới. Bộ đếm trên GUI (`count_raw_samples()`) chỉ đếm `*.wav`,
  tự bỏ qua các file `README.md`.

## 7. Lệnh train no-AI (chạy tại thư mục gốc dự án)

```powershell
python -m data.import_real_audio --src data/real_voice/raw --out data/real_voice
python -m asr.build_lexicon_lm --data-dir data/real_voice --models-dir asr/models_real
python -m asr.train_eval --data-dir data/real_voice --models-dir asr/models_real --reports-dir asr/reports_real --skip-trial
python -m tts.build_unit_bank --from-dir data/real_voice/raw --out data/tts_bank/vi_lpc_bank_real.npz
```

- Train đủ 22 từ vẫn chạy bình thường qua cả 4 bước trên (`import_real_audio` →
  `build_lexicon_lm` → `train_eval` → `build_unit_bank`); radio `22 từ tối giản` chỉ
  siết điều kiện **đủ mẫu trước khi train**.
- Sau bước build bank: nếu muốn Soundbox dùng ngay bank giọng thật, xuất thẳng
  `--out data/tts_bank/vi_lpc_bank.npz` hoặc chọn "Ghi đè data/tts_bank/vi_lpc_bank.npz"
  trên GUI.
- Lưu ý: dropdown model/bank trên GUI mặc định trỏ `asr/models` và `vi_lpc_bank.npz`
  — chưa tồn tại cho tới khi train xong lần đầu bằng giọng thật, nên trước đó bấm
  *Nhận dạng* / *Đọc TTS* sẽ báo thiếu file/bank (không crash).

## 8. Mở rộng (tùy chọn, khi cần câu dài hơn)

Muốn đọc thêm tên ngân hàng (`viet`, `com`, `bank`, `mb`, ...), từ `duoc`, `chuyen`,
`khoan` và 36 từ phụ `TTS_EXTRA_WORDS`: tạo lại thư mục `data/real_voice/raw/<slug>/`
theo `common/vi_text.py:ALL_WORDS` (61 từ), thu như mục 6, rồi train lại. Code
(`ASR_VOCAB`, `ALL_WORDS`) đã hỗ trợ sẵn, không cần sửa gì thêm.
