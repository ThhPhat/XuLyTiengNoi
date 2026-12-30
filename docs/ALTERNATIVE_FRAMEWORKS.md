# ALTERNATIVE_FRAMEWORKS.md — Tại sao dự án này không dùng Kaldi / HTK / SphinxTrain

Bản ghi tóm tắt khách quan về các toolchain ASR/TTS "chuẩn ngành" và lý do chúng
không được yêu cầu cài trên máy Windows 11 này. **Không có cài đặt nào dưới đây được
thực hiện trong repo** — đây là tài liệu tham khảo.

## 1. SphinxTrain (CMU)

- Là bộ công cụ train acoustic model chính thức của CMU Sphinx: `sphinx_fe`
  (trích MFCC), `bw` (Baum-Welch/forward-backward), `map_adapt` (MAP adaptation),
  `mllr_solve`/`mllr_transform` (MLLR), `mk_s2sendump`, v.v.
- Chạy **ổn định nhất trên Linux/macOS**. Trên Windows chỉ có build MSVC thủ công
  hoặc WSL2; các binary `sphinx_fe`, `bw`, `map_adapt` **không có sẵn** trên máy này
  (đã kiểm tra PATH).
- Kết quả: repo này **không** gọi SphinxTrain. Adaptation âm học được thay bằng
  UBM + MAP mean adaptation tự viết trên `hmmlearn.GaussianHMM`
  (`asr/hmm_map.py`), và MLLR qua `pocketsphinx.Config(mllr=...)` chỉ được thử
  có kiểm chứng unit test (nếu Decoder từ chối thì không ép).

## 2. Kaldi (– phân phối BUT Brno, chain models)

- Standard FOSS ASR toolkit, recipe `kaldi-asr` và các model chain tiếng Anh
  (BUT Brno `babel`, `librispeech`) mạnh hơn PocketSphinx nhiều.
- Cài đặt trên Windows native **không được hỗ trợ chính thức**; cần WSL2/Cygwin
  + build C++ lâu (từ 30 phút tới vài giờ) + công cụ `kaldilm`, `openfst`.
- Chi phí cài vượt phạm vi đồ án (chính sách không cho sửa máy rộng); không bắt buộc.

## 3. HTK / Festival / Merlin (University of Edinburgh)

- **HTK**: HMM toolkit kinh điển (train GMM-HMM), license riêng (phải đăng ký
  email), build MSVC cũ, không tiện trên máy này.
- **Festival + Festvox**: hệ TTS unit-selection/d2c của Edinburgh, pipeline phức
  tạp (chọn units từ corpus ghi âm thật — ta không có corpus ghi âm người).
- **Merlin**: TTS neural (DNN), cần `torch`/Theano + nhiều giờ train — máy này
  chủ sách **không có `torch`** và policy cấm thêm.

## 4. Điều repo này dùng thay thế (đã có sẵn)

| Vai trò | Tool đã dùng | Lý do |
|---|---|---|
| ASR decoder | `pocketsphinx` 5.1.1 (Python wheel, `en-us` AM) | Có sẵn, chạy Windows native, C API `process_raw` |
| Acoustic adaptation | `hmmlearn` `GaussianHMM` + UBM-MAP tự viết | Thay `bw`/`map_adapt` bị thiếu |
| Rescoring | `sklearn` `MLPClassifier` (không `torch`) | DNN low-resource theo Jimerson et al., SLTU 2018 |
| DSP/TTS | `numpy`/`scipy` thuần (Levinson-Durbin, YIN/CMNDF tự viết) | Không cần `ffmpeg`/`espeak-ng` |
| Audio decode | `soundfile` (hỗ trợ MP3/OGG/WAV/FLAC) | Thay `ffmpeg` bị thiếu |
| Dataset TTS | `edge-tts` (online) + formant synth fallback offline | Không cần API key |
| Test | `unittest` chuẩn Python | Không có `pytest` theo policy |

Cập nhật lần cuối: 2026-12-28.
