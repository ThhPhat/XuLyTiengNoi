# SpeechProcessing — Vietnamese ASR + LPC/Pitch TTS + Bank-Transfer Soundbox

Toàn bộ pipeline tiếng Việt chạy trên **Python 3.13 hệ thống** (không `torch`,
không `pytest`, không `ffmpeg`, không SphinxTrain): PocketSphinx 5.1.1 (en-us)
+ hmmlearn UBM-MAP + sklearn MLP cho ASR; LPC (Levinson-Durbin tự viết) +
YIN/CMNDF pitch + vocoder overlap-add cho TTS; FastAPI + SSE + PWA cho Soundbox.

## Cấu trúc

```
common/   audio_io (WAV/MP3 -> float32 mono 16 kHz), vi_text (số -> chữ, slug ASCII)
data/     real_voice/ (giọng người thật: raw/<slug>/ + train/val/test) + import_real_audio.py
          + build_dataset.py (legacy AI builder); speech_vi/ + tts_bank/ ĐÃ GỠ BỎ
asr/      build_lexicon_lm, features (39-dim MFCC+CMVN), hmm_map (Bakis + MAP),
          mlp_rescorer, sphinx_decoder, train_eval, recognize — models/ + reports/ ĐÃ GỠ BỎ
tts/      lpc_core, pitch_vuv, vocoder, resynthesize, build_unit_bank, synthesize
soundbox/ parser.py, server.py (FastAPI+SSE), web/ (PWA)
mobile/   android/ (Kotlin, CHƯA build APK vì thiếu Gradle) + ios/ (Shortcuts + Swift)
tests/    6 unittest files + run_smoke.py
```

**Đã gỡ toàn bộ dữ liệu ảo** (`data/speech_vi/`, `data/tts_bank/` gồm
`vi_lpc_bank.npz`, `asr/models/`, `asr/reports/`, `tts/outputs/demo_tts.wav`):
từ giờ train chỉ dùng **giọng người thật** trong `data/real_voice/raw/<slug>/`
(**22 thư mục** khớp 100% `MINIMAL_VOICE_VOCAB` trong `common/vi_text.py` — bộ từ
tối giản cho câu loa "Đã nhận <số tiền> đồng"; `ASR_VOCAB` 25 từ và `ALL_WORDS`
61 từ vẫn giữ nguyên trong code để tương thích ngược). Quy cách WAV + bảng 22 từ
kèm thanh điệu + số file nên thu: **`data/real_voice/README.md`**.
`tts/outputs/trial_*` giữ nguyên vì sinh từ `../trial.wav` thật. Khi chưa
train lại: `/health` báo `tts_ready: false`, Soundbox trả 503 cho `/api/tts`
và `tts_unavailable` cho `/api/notify` — đó là hành vi trung thực, không phải lỗi.

## Lệnh chạy

### 1) Thu âm + train từ giọng thật (khuyến nghị — 100% không AI)

```powershell
python gui.py                                                  # tab "Thu âm giọng thật & Train" (mặc định 22 từ tối giản)
python -m data.import_real_audio --src data/real_voice/raw --out data/real_voice
python -m asr.build_lexicon_lm --data-dir data/real_voice --models-dir asr/models_real
python -m asr.train_eval --data-dir data/real_voice --models-dir asr/models_real --reports-dir asr/reports_real --skip-trial
python -m tts.build_unit_bank --from-dir data/real_voice/raw --out data/tts_bank/vi_lpc_bank_real.npz
```

Bộ tối giản 22 từ (`MINIMAL_VOICE_VOCAB`) là mặc định; câu loa là
"Đã nhận <số tiền> đồng" (vd: "Đã nhận một trăm hai mươi nghìn đồng"). Muốn đọc
thêm tên ngân hàng/câu dài hơn: tạo lại folder `raw/<slug>/` theo
`common/vi_text.py:ALL_WORDS` rồi thu thêm (quy cách + bảng 22 từ kèm thanh điệu:
`data/real_voice/README.md`).
Nếu muốn Soundbox dùng ngay bank giọng thật: xuất `--out data/tts_bank/vi_lpc_bank.npz`
hoặc chọn "Ghi đè data/tts_bank/vi_lpc_bank.npz" trên GUI.

### 2) Công cụ khác

```powershell
python -m asr.recognize --wav ../trial.wav --mode adapted --json
python -m tts.resynthesize --wav ../trial.wav --out-dir tts/outputs --order 14
python -m soundbox.server --host 0.0.0.0 --port 8000
python -m unittest discover -s tests -p "test_*.py" -v
python tests/run_smoke.py
```

(`python -m data.build_dataset` và `python -m tts.build_unit_bank` online là builder
legacy dùng edge_tts/formant — KHÔNG thuộc luồng giọng thật no-AI.)

## Số liệu thực nghiệm (LỊCH SỬ — log chạy thật vòng 2, 2026-12-28, không bịa)

> **Lưu ý:** các số liệu dưới đây đo trên dataset ảo `data/speech_vi/` và model
> `asr/models/` **đã gỡ bỏ**, nên chỉ là lịch sử trước khi dọn data ảo — không phản
> ánh model hiện có trong repo. Chạy lại luồng giọng thật (mục "Lệnh chạy") để có số liệu mới.

### Dataset (`data/speech_vi/manifest.json` — đã gỡ)
- **436 utterances**: train 270 / val 58 / test 58 / test_noisy 50; **source = `mixed`**
  (19 edge_tts + 417 synthetic_fallback — edge_tts bị rate-limit theo IP, circuit
  breaker mở với close code 1006).
- **Anti-leakage đã kiểm chứng bằng SHA-256**: 0 file clean word WAV trùng byte
  giữa train/val/test (fallback seed gồm text+voice+rate+pitch+group; unit 'năm'/'lăm'
  được phân biệt bằng rng jitter). `cross_voice_available: false` (trung thực —
  edge_tts không đủ mẫu ở cả train và test cho 2 giọng).
- manifest tách `slug` (ASCII, dùng cho dict/JSGF/HMM) và `text` (tiếng Việt có dấu).

### ASR (`asr/reports/metrics.json`, `summary.md` — đã gỡ) — token space: slug, đã lọc `<s>/</s>/<sil>`
| System | test_clean words | test_noisy words |
|---|---|---|
| pocketsphinx_baseline | WER 0.98 / EM 0.04 | WER 0.96 / EM 0.04 |
| pocketsphinx_adapted | WER 1.00 / EM 0.00 | WER 1.00 / EM 0.00 |
| hmmlearn_bakis_map | WER 0.92 / EM 0.08 | WER 0.92 / EM 0.08 |
| hybrid_plus_mlp | WER 0.88 / EM 0.12 | WER 0.88 / EM 0.12 |

- Kết quả gần random là **trung thực**: audio fallback formant không intelligible
  với AM en-us, và leakage vòng 1 (45/54 hash group trùng) đã bị loại bỏ —
  val_acc hybrid giảm từ 0.333 (leak) về 0.100 (no-leak). Confusion matrix có
  cột `<OOV/EMPTY>` (không còn giả đường chéo). UBM-MAP dùng posteriors của UBM
  (Gauvain-Lee), 25/25 từ adapt thành công.
- trial.wav smoke: baseline `[SPEECH] tu` (213 ms), adapted `''` (84 ms).

### TTS (`tts/outputs/metrics.json`) — artifact tái tạo SAU khi sửa toàn bộ tts/
- Resynthesis order 14: **SNR 0.01 dB, RMSE 0.2704, LSD 4.34 dB, nén 4.66x**,
  voiced_ratio 0.997, mean F0 227.1 Hz, stability_fixed_frames 285
  (khớp recompute độc lập của reviewer — không còn stale).
- demo_tts.wav: 3.505 s, OOV 0; bank 61 units — `khach/trieu/ty` không còn
  voiced_ratio 0.0, `tai/bay` không còn tụt 70 Hz (YIN 2 ngưỡng + local-min dip).

### Soundbox (chạy thật trên 127.0.0.1:8765, vòng 1; vòng 2 kiểm bằng TestClient)
- SSE `text/event-stream` + `event: connected`; notify VCB 1,500,000đ → accepted
  + WAV RIFF phát lại được. **Outgoing + announce_outgoing=false bị từ chối**
  (`accepted: false, reason: "outgoing_transfer"`), OTP "Mã xác thực" có dấu bị lọc.

## Giới hạn đã biết (trung thực)
- edge_tts bị rate-limit theo IP trong lần chạy này -> dataset chủ yếu là
  synthetic_fallback; chạy lại khi mạng ổn sẽ ghi đè bằng audio edge_tts.
- ASR trên synthetic audio: English AM + audio không intelligible — số liệu
  chỉ minh họa pipeline, không phải chất lượng ASR tiếng Việt thực.
- `mobile/android/` **chưa build APK** (máy không có Gradle/SDK); `SoundboxManager.swift`
  **chưa compile** (không có Xcode). Cả hai chỉ được kiểm tra tĩnh (XML/JSON parse).
- Thu mic trực tiếp trên PWA + cài Home Screen cần HTTPS (ngrok/cloudflared/mkcert).
- SphinxTrain `bw`/`map_adapt` không có trên Windows — acoustic adaptation dùng
  UBM-MAP trên GaussianHMM (`asr/hmm_map.py`), không phải MLLR thật.

## Bảo mật Soundbox
CORS qua `SOUNDBOX_CORS_ORIGINS` (mặc định `*`, `allow_credentials=False`);
`/api/notify` dùng Pydantic model (text > 500 -> 422), `/api/tts` <= 400,
`/api/asr` đọc theo chunk tối đa 5 MB (+1) và decode trong `asyncio.to_thread`;
`/api/audio/{id}` chỉ nhận hex/UUID từ dict bộ nhớ (không đọc path user);
frontend render bằng `textContent` (không `innerHTML` với dữ liệu ngoài).
