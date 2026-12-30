"""Speech Lab GUI (python gui.py): WAV/Mic STT + LPC+Pitch resynth/TTS + real-voice
capture & 100% no-AI retrain (lexicon/LM + HMM-MAP + MLP -> asr/models_real).
Device selection never hardcodes indexes; loopback-style inputs are filtered out."""

from __future__ import annotations

import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.audio_io import TARGET_SR, load_audio, save_wav  # noqa: E402
from common.vi_text import ASR_VOCAB, MINIMAL_VOICE_VOCAB  # noqa: E402

MODEL_CHOICES = {
    "Mặc định (asr/models)": ROOT / "asr" / "models",
    "Giọng thật (asr/models_real)": ROOT / "asr" / "models_real",
}
BANK_CHOICES = {
    "Mặc định (vi_lpc_bank.npz)": ROOT / "data" / "tts_bank" / "vi_lpc_bank.npz",
    "Giọng thật (vi_lpc_bank_real.npz)": ROOT / "data" / "tts_bank" / "vi_lpc_bank_real.npz",
}
TMP_DIR = ROOT / "data" / "real_voice" / "tmp"
RAW_DIR = ROOT / "data" / "real_voice" / "raw"

# --------------------------- pure helpers (no Tk needed) ---------------------------

INPUT_BLACKLIST = (
    "stereo mix", "pc speaker", "what u hear", "wave out", "loopback",
    "speakers", "output", "headphones", "headset earphone",
    "sound mapper", "primary sound capture", "primary sound driver",
)


def is_blacklisted_input_device(name: str) -> bool:
    low = str(name or "").lower()
    return any(bad in low for bad in INPUT_BLACKLIST)


def list_input_devices(devices: list[dict] | None = None,
                       hostapis: list[dict] | None = None) -> tuple[list[dict], bool]:
    """Input devices minus blacklisted/loopback ones -> (device_list, used_fallback)."""
    if devices is None:
        import sounddevice as sd

        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
    api_names = {i: str(h.get("name", i)) for i, h in enumerate(hostapis or [])}
    raw: list[dict] = []
    for d in devices:
        try:
            if int(d.get("max_input_channels", 0)) <= 0:
                continue
        except (TypeError, ValueError):
            continue
        raw.append({
            "index": int(d.get("index", 0)),
            "name": str(d.get("name", "")),
            "hostapi": api_names.get(int(d.get("hostapi", 0)), str(d.get("hostapi", "?"))),
            "sr": int(float(d.get("default_samplerate", 16000))),
            "channels": int(d.get("max_input_channels", 1)),
        })
    filtered = [d for d in raw if not is_blacklisted_input_device(d["name"])]
    used_fallback = not filtered
    out = filtered if filtered else raw
    for d in out:
        clean = " ".join(str(d["name"]).split())  # WDM-KS names embed \r\n
        d["label"] = f"[{d['index']}] {clean} ({d['hostapi']}, {d['sr']}Hz, {d['channels']}ch)"
    return out, used_fallback


def pick_default_input_device(devices: list[dict], default_idx: int | None = None) -> dict | None:
    """Pick a default mic: honored default_idx if still valid, then mic-like names."""
    if not devices:
        return None
    if default_idx is not None:
        for d in devices:
            if d["index"] == int(default_idx):
                return d
    for d in devices:
        low = str(d.get("name", "")).lower()
        if re.search(r"\bmic(?:rophone)?\b", low) or "headset" in low:
            return d
    return devices[0]


def pick_default_output_device() -> int | None:
    try:
        import sounddevice as sd

        devs = sd.query_devices()
        out_idx = int(sd.default.device[1])
        if 0 <= out_idx < len(devs) and int(devs[out_idx]["max_output_channels"]) > 0:
            return out_idx
        for i, d in enumerate(devs):
            if int(d["max_output_channels"]) > 0:
                return i
    except Exception:
        return None
    return None


def resample_to_16k(sig: np.ndarray, src_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Stereo mean -> DC removal -> resample_poly(gcd) -> clip -> float32 mono."""
    import math

    from scipy.signal import resample_poly

    x = np.asarray(sig, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = x.reshape(-1).astype(np.float32)
    x = (x - np.mean(x, dtype=np.float64)).astype(np.float32)
    src_sr, target_sr = int(src_sr), int(target_sr)
    if src_sr != target_sr and x.size:
        g = math.gcd(target_sr, src_sr)
        x = resample_poly(x.astype(np.float64), target_sr // g, src_sr // g).astype(np.float32)
    return np.clip(np.nan_to_num(x), -1.0, 1.0).astype(np.float32)


def validate_recording_signal(sig: np.ndarray, sr: int = 16000, min_dur_s: float = 0.15) -> dict:
    x = np.asarray(sig, dtype=np.float64).reshape(-1)
    res = {"ok": True, "duration_s": round(x.size / float(sr), 3), "rms": 0.0, "peak": 0.0,
           "warnings": [], "error": None}
    if x.size == 0:
        res["ok"], res["error"] = False, "tín hiệu rỗng"
        return res
    if not bool(np.all(np.isfinite(x))):
        res["ok"], res["error"] = False, "tín hiệu chứa NaN/Inf"
        return res
    rms = float(np.sqrt(np.mean(x**2)))
    peak = float(np.max(np.abs(x)))
    res["rms"], res["peak"] = round(rms, 6), round(peak, 4)
    if res["duration_s"] < min_dur_s:
        res["ok"], res["error"] = False, f"quá ngắn: {res['duration_s']}s < {min_dur_s}s"
        return res
    if rms < 1e-4:
        res["ok"], res["error"] = False, "gần như im lặng (rms < 1e-4)"
        return res
    if rms < 0.005:
        res["warnings"].append("âm lượng rất nhỏ (rms < 0.005)")
    if peak >= 0.99:
        res["warnings"].append("tín hiệu bị clipping (peak >= 0.99)")
    return res


def _open_input_stream(dev: dict, callback=None):
    """Try (device default sr, 48000, 44100, 16000) x (1ch, 2ch) until PortAudio accepts."""
    import sounddevice as sd

    srs: list[int] = []
    for s in (dev.get("sr", 16000), 48000, 44100, 16000):
        if int(s) not in srs:
            srs.append(int(s))
    chs = [1, 2] if int(dev.get("channels", 1)) >= 2 else [1]
    last: Exception | None = None
    for sr in srs:
        for ch in chs:
            try:
                stream = sd.InputStream(samplerate=sr, channels=ch, device=int(dev["index"]),
                                        dtype="float32", callback=callback)
                return stream, sr, ch
            except Exception as exc:  # noqa: BLE001
                last = exc
    raise RuntimeError(f"không mở được input stream: {last}")


# --------------------------------- main GUI class ---------------------------------

class SpeechLabGUI:
    def __init__(self, root: tk.Tk, auto_start_poll: bool = True) -> None:
        self.root = root
        root.title("Speech Lab — ASR & LPC+Pitch TTS (giọng thật, không AI)")
        root.geometry("900x740")
        self._closing = False
        self._ui_queue: queue.Queue = queue.Queue()
        self._proc: subprocess.Popen | None = None
        self._stream = None
        self._stream_lock = threading.Lock()
        self._recording = False
        self._stop_rec = False
        self._training = False
        self._devices: list[dict] = []
        self._wav_sig: np.ndarray | None = None
        self._wav_path: Path | None = None
        self._resynth_sig: np.ndarray | None = None
        self._last_sample: Path | None = None
        self._word_idx = 0
        self._slugs = list(MINIMAL_VOICE_VOCAB.keys())  # default: 22 minimal words
        self._canvas = None
        self._ax = None
        self._build_ui()
        self._refresh_devices()
        self._refresh_counts()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        if auto_start_poll:
            root.after(50, self._poll_queue)

    # ------------------------------- UI construction -------------------------------

    @staticmethod
    def _row(parent, padding=None, **pk) -> ttk.Frame:
        f = ttk.Frame(parent, padding=padding) if padding else ttk.Frame(parent)
        f.pack(fill="x", **pk)
        return f

    def _build_ui(self) -> None:
        top = self._row(self.root, padding=6)
        ttk.Label(top, text="Micro:").pack(side="left")
        self.dev_var = tk.StringVar()
        self.dev_combo = ttk.Combobox(top, textvariable=self.dev_var, state="readonly", width=52)
        self.dev_combo.pack(side="left", padx=4)
        ttk.Button(top, text="Làm mới", command=self._refresh_devices).pack(side="left")
        ttk.Label(top, text="   Model ASR:").pack(side="left")
        self.model_var = tk.StringVar(value="Mặc định (asr/models)")
        self.model_combo = ttk.Combobox(top, textvariable=self.model_var, state="readonly",
                                        values=list(MODEL_CHOICES), width=26)
        self.model_combo.pack(side="left", padx=4)
        self.status_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.status_var, foreground="#b00").pack(side="right")
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True)
        tab1, tab2 = ttk.Frame(nb, padding=8), ttk.Frame(nb, padding=8)
        nb.add(tab1, text="Kiểm tra WAV & Mic STT")
        nb.add(tab2, text="Thu âm giọng thật & Train")
        self._build_tab1(tab1)
        self._build_tab2(tab2)

    def _build_tab1(self, f: ttk.Frame) -> None:
        row = self._row(f)
        for text, cmd in (("Mở WAV", self._on_open_wav), ("Nghe lại", self._on_play_wav),
                          ("Dừng phát", self._on_stop_play)):
            ttk.Button(row, text=text, command=cmd).pack(side="left")
        self.rec_btn = ttk.Button(row, text="Thu / Dừng", command=self._on_record_toggle)
        self.rec_btn.pack(side="left", padx=10)
        self.dur_var = tk.StringVar(value="2.0s")
        ttk.Combobox(row, textvariable=self.dur_var, state="readonly",
                     values=["1.5s", "2.0s", "3.0s", "4.0s"], width=6).pack(side="left")
        ttk.Button(row, text="Thu theo thời lượng",
                   command=self._on_record_timed).pack(side="left", padx=4)
        self._plot_frame = ttk.Frame(f, height=160)
        self._plot_frame.pack(fill="both", pady=4)
        stf = ttk.LabelFrame(f, text="Nhận dạng (PocketSphinx + HMM/MLP)", padding=6)
        stf.pack(fill="x")
        row2 = self._row(stf)
        ttk.Label(row2, text="Mode:").pack(side="left")
        self.mode_var = tk.StringVar(value="hmm")
        self.mode_combo = ttk.Combobox(row2, textvariable=self.mode_var, state="readonly",
                                       values=["hmm", "hybrid", "adapted", "baseline"], width=10)
        self.mode_combo.pack(side="left", padx=4)
        self.btn_recognize = ttk.Button(row2, text="Nhận dạng", command=self._on_recognize)
        self.btn_recognize.pack(side="left", padx=6)
        self.result_var = tk.StringVar(value="—")
        ttk.Label(stf, textvariable=self.result_var, font=("Segoe UI", 14, "bold"),
                  foreground="#036").pack(anchor="w", pady=2)
        self.top3 = ttk.Treeview(stf, columns=("word", "prob", "score"), show="headings", height=3)
        for col, txt, w in (("word", "Từ", 150), ("prob", "Xác suất (%)", 120),
                            ("score", "Score gốc", 120)):
            self.top3.heading(col, text=txt)
            self.top3.column(col, width=w, anchor="center")
        self.top3.pack(fill="x")
        ttk.Label(stf, text="Xác suất tương đối (softmax, chưa hiệu chuẩn).",
                  foreground="#666").pack(anchor="w")
        lp = ttk.LabelFrame(f, text="LPC+Pitch", padding=6)
        lp.pack(fill="x", pady=4)
        row3 = self._row(lp)
        ttk.Button(row3, text="Tái tổng hợp LPC+Pitch", command=self._on_resynth).pack(side="left")
        ttk.Button(row3, text="Nghe bản tái tổng hợp",
                   command=self._on_play_resynth).pack(side="left", padx=4)
        self.metric_var = tk.StringVar(value="")
        ttk.Label(row3, textvariable=self.metric_var).pack(side="left", padx=8)
        row4 = self._row(lp, pady=2)
        self.tts_text = tk.StringVar(value="Đã nhận được 120.000đ")
        ttk.Entry(row4, textvariable=self.tts_text, width=32).pack(side="left")
        self.bank_var = tk.StringVar(value="Mặc định (vi_lpc_bank.npz)")
        ttk.Combobox(row4, textvariable=self.bank_var, state="readonly",
                     values=list(BANK_CHOICES), width=30).pack(side="left", padx=4)
        ttk.Button(row4, text="Đọc TTS LPC+Pitch", command=self._on_tts).pack(side="left")
        self.oov_var = tk.StringVar(value="")
        ttk.Label(row4, textvariable=self.oov_var, foreground="#b60").pack(side="left", padx=6)

    def _build_tab2(self, f: ttk.Frame) -> None:
        ttk.Label(f, foreground="#a00", wraplength=840, justify="left", text=(
            "Lưu ý: PocketSphinx trên Windows KHÔNG có SphinxTrain (bw/map_adapt) nên acoustic "
            "model en-us không train lại được; chỉ lexicon/LM, HMM-MAP, MLP rescorer và tùy chọn "
            "LPC unit bank được train từ giọng thật (100% không AI).")).pack(fill="x")
        row0 = self._row(f, pady=2)
        ttk.Button(row0, text="< Từ trước", command=lambda: self._step_word(-1)).pack(side="left")
        ttk.Button(row0, text="Từ sau >", command=lambda: self._step_word(1)).pack(side="left", padx=4)
        self.word_var = tk.StringVar(value="")
        ttk.Label(row0, textvariable=self.word_var,
                  font=("Segoe UI", 15, "bold")).pack(side="left", padx=12)
        mid = ttk.Frame(f)
        mid.pack(fill="both", expand=True)
        cols = ("slug", "word", "n", "state")
        self.word_tree = ttk.Treeview(mid, columns=cols, show="headings", height=10)
        for col, txt, w, a in (("slug", "Slug", 110, "w"), ("word", "Từ", 110, "w"),
                               ("n", "Số mẫu", 70, "center"), ("state", "Trạng thái", 90, "center")):
            self.word_tree.heading(col, text=txt)
            self.word_tree.column(col, width=w, anchor=a)
        self.word_tree.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(mid, command=self.word_tree.yview)
        sb.pack(side="left", fill="y")
        self.word_tree.configure(yscrollcommand=sb.set)
        self.word_tree.bind("<<TreeviewSelect>>", self._on_word_select)
        for i, (slug, word) in enumerate(MINIMAL_VOICE_VOCAB.items()):  # default scope
            self.word_tree.insert("", "end", iid=str(i), values=(slug, word, 0, ""))
        recf = ttk.LabelFrame(f, text="Thu mẫu", padding=6)
        recf.pack(fill="x", pady=4)
        self.dur2_var = tk.StringVar(value="2.0s")
        ttk.Combobox(recf, textvariable=self.dur2_var, state="readonly",
                     values=["1.5s", "2.0s", "2.5s", "3.0s"], width=6).pack(side="left")
        self.sample_btn = ttk.Button(recf, text="Thu mẫu / Dừng", command=self._on_record_sample)
        self.sample_btn.pack(side="left", padx=4)
        ttk.Button(recf, text="Nghe mẫu vừa thu", command=self._on_play_sample).pack(side="left")
        ttk.Button(recf, text="Xóa mẫu vừa thu", command=self._on_delete_sample).pack(side="left", padx=4)
        ttk.Button(recf, text="Import thư mục .wav", command=self._on_import_dir).pack(side="left", padx=12)
        trf = ttk.LabelFrame(f, text="Train lại từ giọng thật (không AI)", padding=6)
        trf.pack(fill="x")
        rowt = self._row(trf)
        self.scope_var = tk.StringVar(value="minimal")
        self.scope_var.trace_add("write", self._on_scope_change)
        ttk.Radiobutton(rowt, text="10 chữ số (khong..chin)", value="digits",
                        variable=self.scope_var).pack(side="left")
        ttk.Radiobutton(rowt, text="22 từ tối giản (khuyến nghị)", value="minimal",
                        variable=self.scope_var).pack(side="left", padx=8)
        ttk.Radiobutton(rowt, text="Đủ 25 từ (ASR_VOCAB)", value="all",
                        variable=self.scope_var).pack(side="left")
        ttk.Label(rowt, text="Mẫu tối thiểu/từ:").pack(side="left", padx=(12, 2))
        self.min_var = tk.StringVar(value="3")
        spin = ttk.Spinbox(rowt, from_=3, to=50, textvariable=self.min_var, width=4,
                           command=self._refresh_counts)
        spin.pack(side="left")
        spin.bind("<Return>", lambda _e: self._refresh_counts())
        spin.bind("<FocusOut>", lambda _e: self._refresh_counts())
        self.ttsbank_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(rowt, text="Cập nhật bank TTS giọng thật (vi_lpc_bank_real.npz)",
                        variable=self.ttsbank_var).pack(side="left", padx=12)
        self.overwrite_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(trf, text="Ghi đè data/tts_bank/vi_lpc_bank.npz (tạo backup .bak)",
                        variable=self.overwrite_var).pack(anchor="w")
        ttk.Button(trf, text="Train lại từ giọng thật", command=self._on_train).pack(anchor="w", pady=4)
        self.log_text = tk.Text(trf, height=9, state="disabled", font=("Consolas", 9), wrap="none")
        self.log_text.pack(fill="both", expand=True)
        self._select_word(0)

    # ------------------------------ device / word list ------------------------------

    def _refresh_devices(self) -> None:
        try:
            import sounddevice as sd

            default_idx = int(sd.default.device[0])
        except Exception:
            default_idx = None
        try:
            devices, fallback = list_input_devices()
        except Exception as exc:  # noqa: BLE001
            self.status_var.set(f"Không đọc được thiết bị audio: {exc}")
            return
        self._devices = devices
        self.dev_combo["values"] = [d["label"] for d in devices]
        chosen = pick_default_input_device(devices, default_idx)
        if chosen:
            self.dev_var.set(chosen["label"])
        self.status_var.set("CẢNH BÁO: mọi input bị lọc (loopback?) — hiện danh sách gốc"
                            if fallback else "")

    def _current_input_device(self) -> dict:
        label = self.dev_var.get()
        for d in self._devices:
            if d["label"] == label:
                return d
        return pick_default_input_device(self._devices) or {}

    def _step_word(self, delta: int) -> None:
        if self._slugs:
            self._select_word((self._word_idx + delta) % len(self._slugs))

    def _select_word(self, idx: int) -> None:
        self._word_idx = idx
        iid = str(idx)
        if self.word_tree.exists(iid):
            self.word_tree.selection_set(iid)
            self.word_tree.see(iid)
        slug = self._slugs[idx]
        self.word_var.set(f"{ASR_VOCAB[slug]}  ({slug})")

    def _on_word_select(self, _evt=None) -> None:
        sel = self.word_tree.selection()
        if not sel:
            return
        try:
            self._word_idx = int(sel[0])
        except ValueError:
            return
        slug = self._slugs[self._word_idx]
        self.word_var.set(f"{ASR_VOCAB[slug]}  ({slug})")

    def _current_slug(self) -> str | None:
        if not self._slugs:
            return None
        return self._slugs[min(max(self._word_idx, 0), len(self._slugs) - 1)]

    def _vocab_for_scope(self, scope: str) -> dict[str, str]:
        """Recording list for the selected readiness scope (all ⊂ ASR_VOCAB)."""
        if scope == "digits":
            from data.import_real_audio import DIGIT_SLUGS

            return {s: ASR_VOCAB[s] for s in DIGIT_SLUGS}
        if scope == "all":
            return dict(ASR_VOCAB)
        return dict(MINIMAL_VOICE_VOCAB)

    def _on_scope_change(self, *_args) -> None:
        """Rebuild the word list when the readiness scope radio changes."""
        vocab = self._vocab_for_scope(self.scope_var.get())
        self._slugs = list(vocab.keys())
        self.word_tree.delete(*self.word_tree.get_children())
        for i, (slug, word) in enumerate(vocab.items()):
            self.word_tree.insert("", "end", iid=str(i), values=(slug, word, 0, ""))
        self._word_idx = 0
        self._select_word(0)
        self._refresh_counts()

    def _refresh_counts(self) -> None:
        try:
            from data.import_real_audio import count_raw_samples

            counts = count_raw_samples(RAW_DIR)
        except Exception:
            counts = {}
        try:
            min_per = max(3, int(self.min_var.get()))
        except Exception:
            min_per = 3
        for iid in self.word_tree.get_children():
            slug = self.word_tree.set(iid, "slug")
            n = int(counts.get(slug, 0))
            self.word_tree.set(iid, "n", str(n))
            self.word_tree.set(iid, "state", "Đủ" if n >= min_per else "Thiếu")

    # ------------------------------- tab 1: WAV / STT -------------------------------

    def _on_open_wav(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")])
        if path:
            self._bg(self._open_wav_run, Path(path))

    def _open_wav_run(self, path: Path) -> None:
        sig, sr = load_audio(path.read_bytes(), TARGET_SR)  # bytes: safe for Vietnamese paths
        self._ui_queue.put(("wav_loaded", {"path": str(path), "sig": sig,
                                           "valid": validate_recording_signal(sig, TARGET_SR)}))

    def _on_wav_loaded(self, p: dict) -> None:
        if not p["valid"]["ok"]:
            self._append_log(f"[từ chối] {Path(p['path']).name}: {p['valid']['error']}")
            return
        self._wav_sig, self._wav_path = p["sig"], Path(p["path"])
        self._resynth_sig = None
        self._draw_wave()
        self._append_log(f"Đã mở: {p['path']} ({p['valid']['duration_s']}s)")

    def _on_play_wav(self) -> None:
        if self._wav_sig is not None:
            self._play(self._wav_sig)

    def _on_stop_play(self) -> None:
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass

    def _on_record_toggle(self) -> None:
        if self._recording:
            self._stop_rec = True
        else:
            self._start_recording(None, "preview")

    def _on_record_timed(self) -> None:
        if self._recording:
            self._stop_rec = True
        else:
            self._start_recording(float(self.dur_var.get().rstrip("s")), "preview")

    def _start_recording(self, seconds: float | None, kind: str, slug: str | None = None) -> None:
        if self._recording or self._closing:
            return
        dev = self._current_input_device()  # main thread: never read Tk vars from workers
        if not dev:
            messagebox.showerror("Thu âm", "Không có thiết bị input khả dụng.")
            return
        self._recording = True
        self._stop_rec = False
        self._on_rec_state(True)  # main thread: flip record buttons to "Dừng"
        threading.Thread(target=self._record_worker, args=(dev, seconds, kind, slug),
                         daemon=True).start()

    def _record_worker(self, dev: dict, seconds: float | None, kind: str, slug: str | None) -> None:
        chunks: list[np.ndarray] = []

        def cb(indata, frames, _t, _status) -> None:
            chunks.append(indata.copy())

        try:
            stream, sr, ch = _open_input_stream(dev, callback=cb)
            with self._stream_lock:
                self._stream = stream
            stream.start()
            try:
                deadline = time.monotonic() + seconds if seconds else None
                while not self._closing and not self._stop_rec:
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    time.sleep(0.03)
            finally:
                with self._stream_lock:
                    for meth in ("stop", "close"):
                        try:
                            getattr(stream, meth)()
                        except Exception:
                            pass
                    if self._stream is stream:
                        self._stream = None
            data = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, ch), np.float32)
            sig = resample_to_16k(data, sr)
            self._ui_queue.put(("record_done", {"kind": kind, "slug": slug, "sig": sig,
                                                "valid": validate_recording_signal(sig, TARGET_SR)}))
        except Exception as exc:  # noqa: BLE001
            self._ui_queue.put(("error", f"Thu âm lỗi: {type(exc).__name__}: {exc}"))
        finally:
            self._recording = False
            self._stop_rec = False
            self._ui_queue.put(("rec_state", False))

    def _on_record_done(self, p: dict) -> None:
        v = p["valid"]
        if not v["ok"]:
            self._append_log(f"[từ chối] {v['error']}")
            messagebox.showerror("Thu âm", f"Bỏ tín hiệu này: {v['error']}")
            return
        for wmsg in v["warnings"]:
            self._append_log(f"[cảnh báo] {wmsg}")
        if p["kind"] == "preview":
            path = TMP_DIR / "gui_preview.wav"
            save_wav(path, p["sig"], TARGET_SR)
            self._wav_sig, self._wav_path = p["sig"], path
            self._resynth_sig = None
            self._draw_wave()
            self._append_log(f"Đã thu {v['duration_s']}s -> {path.name}")
        else:
            now = datetime.now()
            slug = p["slug"]
            path = RAW_DIR / slug / f"{slug}_{now:%Y%m%d_%H%M%S}_{now.microsecond // 1000:03d}.wav"
            save_wav(path, p["sig"], TARGET_SR)
            self._last_sample = path
            self._append_log(f"Đã lưu mẫu: {path}")
            self._refresh_counts()

    def _on_rec_state(self, recording: bool) -> None:
        self.rec_btn.config(text="Dừng" if recording else "Thu / Dừng")
        self.sample_btn.config(text="Dừng" if recording else "Thu mẫu / Dừng")

    def _on_recognize(self) -> None:
        if self._wav_path is None:
            messagebox.showinfo("Nhận dạng", "Chưa có WAV: mở file hoặc thu mic trước.")
            return
        wav, models_dir = self._wav_path, MODEL_CHOICES[self.model_var.get()]
        self.btn_recognize.config(state="disabled")
        self._bg(self._stt_run, wav, self.mode_var.get(), models_dir)

    def _stt_run(self, wav: Path, mode: str, models_dir: Path) -> None:
        try:
            from asr import recognize

            if mode in ("hmm", "hybrid"):
                fn = recognize.recognize_hmm if mode == "hmm" else recognize.recognize_hybrid
                out = fn(wav, models_dir, top_k=3)
            else:
                from asr.sphinx_decoder import decode_file

                kw = recognize.load_decoder_config(models_dir)["adapted_config"] if mode == "adapted" else {}
                try:
                    r = decode_file(wav, mode=mode, models_dir=models_dir, **kw)
                except TypeError:
                    r = decode_file(wav, mode=mode)
                out = {"text": r.text, "score": r.score,
                       "latency_ms": round(r.latency_ms, 1), "mode": mode}
            if out.get("error"):
                self._ui_queue.put(("error", f"Nhận dạng: {out['error']}"))
            else:
                self._ui_queue.put(("stt_done", out))
        except Exception as exc:  # noqa: BLE001
            self._ui_queue.put(("error", f"Nhận dạng lỗi: {type(exc).__name__}: {exc}"))
        finally:
            self._ui_queue.put(("stt_idle", None))  # always re-enable the button

    def _on_stt_idle(self, _payload=None) -> None:
        self.btn_recognize.config(state="normal")

    def _on_stt_done(self, out: dict) -> None:
        self.result_var.set(
            f"{out.get('word') or out.get('text', '?')}  [{out.get('text', '')}]  "
            f"{out.get('latency_ms', 0.0):.0f} ms — score {out.get('score', 0.0):.1f}")
        self.top3.delete(*self.top3.get_children())
        for e in out.get("top_k", []):
            self.top3.insert("", "end", values=(e["word"], f"{e['prob'] * 100:.1f}%",
                                                f"{e['score']:.1f}"))

    # ------------------------------- LPC+Pitch frame -------------------------------

    def _on_resynth(self) -> None:
        if self._wav_sig is None:
            messagebox.showinfo("LPC+Pitch", "Chưa có tín hiệu (mở WAV hoặc thu mic).")
        else:
            self._bg(self._resynth_run, self._wav_sig.copy())  # snapshot before worker

    def _resynth_run(self, sig: np.ndarray) -> None:
        try:
            from tts.resynthesize import analyze, compute_metrics
            from tts.vocoder import synthesize_from_params

            params = analyze(sig, TARGET_SR, 14)
            y = synthesize_from_params(params["lpc_coeffs"], params["f0"], params["voiced"],
                                       params["gain"], sr=TARGET_SR, seed=42)
            y = np.nan_to_num(y).astype(np.float32)
            path = TMP_DIR / "gui_resynth.wav"
            save_wav(path, y, TARGET_SR)
            self._ui_queue.put(("resynth_done", {"sig": y, "path": str(path),
                                                 "metrics": compute_metrics(sig, y, TARGET_SR, params)}))
        except Exception as exc:  # noqa: BLE001
            self._ui_queue.put(("error", f"Resynth lỗi: {type(exc).__name__}: {exc}"))

    def _on_resynth_done(self, p: dict) -> None:
        m = p["metrics"]
        self._resynth_sig = p["sig"]
        self.metric_var.set(f"SNR {m.get('snr_db')} dB | LSD {m.get('lsd_db')} dB | "
                            f"nén {m.get('compression_ratio')}x")
        self._draw_wave()
        self._append_log(f"resynth -> {p['path']}")

    def _on_play_resynth(self) -> None:
        if self._resynth_sig is not None:
            self._play(self._resynth_sig)

    def _on_tts(self) -> None:
        text = self.tts_text.get().strip()
        if not text:
            messagebox.showinfo("TTS", "Nhập câu số tiền trước.")
        else:
            self._bg(self._tts_run, text, BANK_CHOICES[self.bank_var.get()])

    def _tts_run(self, text: str, bank: Path) -> None:
        try:
            from tts.synthesize import synthesize_vietnamese_text

            y, meta = synthesize_vietnamese_text(text, bank)
            if meta.get("error"):
                self._ui_queue.put(("error", f"TTS: {meta['error']}"))
            else:
                path = TMP_DIR / "gui_tts.wav"
                save_wav(path, y, TARGET_SR)
                self._ui_queue.put(("tts_done", {"sig": y, "path": str(path), "meta": meta}))
        except Exception as exc:  # noqa: BLE001
            self._ui_queue.put(("error", f"TTS lỗi: {type(exc).__name__}: {exc}"))

    def _on_tts_done(self, p: dict) -> None:
        oov = p["meta"].get("oov_words") or []
        self.oov_var.set("OOV: " + (", ".join(oov) if oov else "không"))
        self._append_log(f"TTS -> {p['path']} ({p['meta'].get('duration_s', '?')}s)")
        self._play(p["sig"])

    # ------------------------------ tab 2: capture/train ------------------------------

    def _on_record_sample(self) -> None:
        if self._recording:
            self._stop_rec = True
            return
        slug = self._current_slug()
        if not slug:
            messagebox.showinfo("Thu mẫu", "Chưa chọn từ.")
            return
        seconds = float(self.dur2_var.get().rstrip("s"))
        self._start_recording(seconds, "sample", slug)
        self._append_log(f"Thu mẫu '{ASR_VOCAB[slug]}' ({slug}) trong {seconds}s...")

    def _on_play_sample(self) -> None:
        path = self._last_sample
        if path is None or not path.exists():
            messagebox.showinfo("Nghe mẫu", "Chưa có mẫu vừa thu.")
        else:
            self._bg(self._play_sample_run, path)

    def _play_sample_run(self, path: Path) -> None:
        try:
            sig, sr = load_audio(path.read_bytes(), TARGET_SR)
            self._ui_queue.put(("play", (sig, sr)))
        except Exception as exc:  # noqa: BLE001
            self._ui_queue.put(("error", f"Đọc mẫu lỗi: {exc}"))

    def _on_delete_sample(self) -> None:
        path = self._last_sample
        if path is None or not path.exists():
            messagebox.showinfo("Xóa mẫu", "Chưa có mẫu vừa thu.")
            return
        try:
            path.unlink()
            self._append_log(f"Đã xóa: {path}")
        except OSError as exc:
            messagebox.showerror("Xóa mẫu", f"Không xóa được: {exc}")
        self._last_sample = None
        self._refresh_counts()

    def _on_import_dir(self) -> None:
        src = filedialog.askdirectory(title="Chọn thư mục chứa .wav giọng thật")
        if src:
            self._append_log(f"Import từ: {src}")
            self._bg(self._import_run, src)

    def _import_run(self, src: str) -> None:
        try:
            from data.import_real_audio import import_real_audio

            self._ui_queue.put(("import_done", import_real_audio(src, RAW_DIR.parent,
                                                                 copy_to_raw=True)))
        except Exception as exc:  # noqa: BLE001
            self._ui_queue.put(("error", f"Import lỗi: {type(exc).__name__}: {exc}"))

    def _on_import_done(self, s: dict) -> None:
        self._refresh_counts()
        total = sum(s["counts_by_slug"].values())
        self._append_log(f"import: {total} mẫu, trùng bỏ {s['duplicates_removed']}, "
                         f"skipped {len(s['skipped'])}, raw+{s.get('copied_to_raw', 0)}")
        messagebox.showinfo("Import", f"Nhập {total} mẫu {s['splits']}\n"
                                      f"Trùng đã loại: {s['duplicates_removed']}\n"
                                      f"Bỏ qua: {len(s['skipped'])}\n"
                                      f"Copy vào raw/: {s.get('copied_to_raw', 0)}")

    def _on_train(self) -> None:
        if self._training or self._proc is not None:
            messagebox.showwarning("Train", "Đang train — chờ xong hoặc đóng app để hủy.")
            return
        scope = self.scope_var.get()
        try:
            min_per = max(3, int(self.min_var.get()))
        except ValueError:
            min_per = 3
        from data.import_real_audio import check_training_readiness, count_raw_samples

        ready, missing, warns = check_training_readiness(count_raw_samples(RAW_DIR), scope, min_per)
        for w in warns:
            self._append_log(f"[thiếu] {w}")
        if not ready:
            messagebox.showwarning("Chưa đủ mẫu",
                                   "Thiếu mẫu tối thiểu:\n"
                                   + "\n".join(f"  {s}: {h}/{n}" for s, h, n in missing))
            return
        bank_out, overwrite = None, self.overwrite_var.get()
        if self.ttsbank_var.get():
            bank_out = (ROOT / "data" / "tts_bank" / "vi_lpc_bank.npz" if overwrite
                        else ROOT / "data" / "tts_bank" / "vi_lpc_bank_real.npz")
            if overwrite and not messagebox.askyesno(
                    "Ghi đè bank mặc định",
                    "Sẽ GHI ĐÈ data/tts_bank/vi_lpc_bank.npz (tự tạo .bak). Tiếp tục?"):
                return
        self._append_log(f"Train bắt đầu (scope={scope}, min={min_per})...")
        self._training = True  # main thread: gate double-clicks before the worker starts
        self._bg(self._train_run, scope, bank_out, overwrite)

    def _train_run(self, scope: str, bank_out: Path | None, overwrite: bool) -> None:
        ok = True
        try:
            if overwrite and bank_out is not None:
                for src in (bank_out, bank_out.with_suffix(".json")):
                    if src.exists():
                        shutil.copy2(src, Path(str(src) + ".bak"))
                        self._ui_queue.put(("log", f"backup: {src.name} -> .bak\n"))
            steps = [
                ["-m", "data.import_real_audio", "--src", "data/real_voice/raw",
                 "--out", "data/real_voice"],
                ["-m", "asr.build_lexicon_lm", "--data-dir", "data/real_voice",
                 "--models-dir", "asr/models_real"],
                ["-m", "asr.train_eval", "--data-dir", "data/real_voice",
                 "--models-dir", "asr/models_real", "--reports-dir", "asr/reports_real",
                 "--skip-trial"],
            ]
            if bank_out is not None:
                steps.append(["-m", "tts.build_unit_bank", "--from-dir", "data/real_voice/raw",
                              "--out", bank_out.relative_to(ROOT).as_posix()])
            for i, args in enumerate(steps, 1):
                if self._closing:
                    ok = False
                    break
                self._ui_queue.put(("log", f"\n=== Bước {i}/{len(steps)}: python {' '.join(args)}\n"))
                proc = subprocess.Popen([sys.executable, *args], cwd=str(ROOT),
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace", bufsize=1)
                self._proc = proc
                for line in proc.stdout:
                    if self._closing:
                        break
                    self._ui_queue.put(("log", line))
                rc = proc.wait()
                self._proc = None
                if rc != 0:
                    self._ui_queue.put(("error", f"Bước {i} ({args[1]}) thoát mã {rc} — dừng chuỗi."))
                    ok = False
                    break
        except Exception as exc:  # noqa: BLE001
            self._ui_queue.put(("error", f"Train lỗi: {type(exc).__name__}: {exc}"))
            ok = False
        self._ui_queue.put(("train_done", ok))

    def _on_train_done(self, ok: bool) -> None:
        self._training = False
        self._refresh_counts()
        if ok:
            self._append_log("TRAIN XONG: asr/models_real + asr/reports_real đã cập nhật. "
                             "Chọn 'Giọng thật (asr/models_real)' ở dropdown để nhận dạng thử.")
            messagebox.showinfo("Train", "Train lại từ giọng thật hoàn tất.")
        else:
            messagebox.showwarning("Train", "Chuỗi train dừng giữa chừng — xem log.")

    # ------------------------------ playback / drawing ------------------------------

    def _play(self, sig: np.ndarray, sr: int = TARGET_SR) -> None:
        try:
            import sounddevice as sd

            dev = pick_default_output_device()
            sd.play(np.ascontiguousarray(sig, dtype=np.float32), int(sr),
                    **({"device": dev} if dev is not None else {}))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Phát", f"Không phát được: {exc}")

    def _on_play(self, payload: tuple) -> None:
        sig, sr = payload
        self._play(sig, sr)

    def _ensure_canvas(self) -> bool:
        if self._canvas is not None:
            return True
        try:
            import matplotlib

            matplotlib.use("TkAgg")
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure

            fig = Figure(figsize=(7.6, 1.9), dpi=100)
            self._ax = fig.add_subplot(111)
            self._canvas = FigureCanvasTkAgg(fig, master=self._plot_frame)
            self._canvas.get_tk_widget().pack(fill="both", expand=True)
            return True
        except Exception as exc:  # noqa: BLE001
            self.status_var.set(f"matplotlib unavailable: {exc}")
            return False

    def _draw_wave(self) -> None:
        if not self._ensure_canvas():
            return
        ax = self._ax
        ax.clear()
        sig = self._wav_sig
        if sig is None or sig.size == 0:
            ax.set_title("Chưa có tín hiệu")
        else:
            step = max(1, sig.size // 4000)
            ax.plot(np.arange(sig.size)[::step] / TARGET_SR, sig[::step], lw=0.6, label="gốc")
            r = self._resynth_sig
            if r is not None and r.size:
                step2 = max(1, r.size // 4000)
                ax.plot(np.arange(r.size)[::step2] / TARGET_SR, r[::step2], lw=0.6, ls="--",
                        alpha=0.8, label="resynth LPC+Pitch")
                ax.legend(loc="upper right", fontsize=8)
            ax.set_xlabel("thời gian (s)")
            ax.set_ylabel("biên độ")
        self._canvas.draw_idle()

    # ------------------------------ queue / threading ------------------------------

    def _bg(self, fn, *args) -> None:
        def wrap():
            try:
                fn(*args)
            except Exception as exc:  # noqa: BLE001
                self._ui_queue.put(("error", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=wrap, daemon=True).start()

    def _append_log(self, text: str) -> None:
        self.log_text.config(state="normal")
        self.log_text.insert("end", text if text.endswith("\n") else text + "\n")
        if int(self.log_text.index("end-1c").split(".")[0]) > 3000:
            self.log_text.delete("1.0", "1000.0")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def _on_error(self, msg: str) -> None:
        self._append_log(f"[LỖI] {msg}")
        messagebox.showerror("Lỗi", msg)

    def _poll_queue(self) -> None:
        if self._closing:
            return
        handlers = {
            "log": self._append_log, "error": self._on_error,
            "rec_state": self._on_rec_state, "record_done": self._on_record_done,
            "wav_loaded": self._on_wav_loaded, "stt_done": self._on_stt_done,
            "resynth_done": self._on_resynth_done, "tts_done": self._on_tts_done,
            "import_done": self._on_import_done, "train_done": self._on_train_done,
            "stt_idle": self._on_stt_idle, "play": self._on_play,
        }
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                handler = handlers.get(kind)
                if handler:
                    handler(payload)
        except queue.Empty:
            pass
        except tk.TclError:
            return
        self.root.after(50, self._poll_queue)

    def _on_close(self) -> None:
        self._closing = True
        self._stop_rec = True
        with self._stream_lock:
            stream, self._stream = self._stream, None
        if stream is not None:
            for meth in ("stop", "close"):
                try:
                    getattr(stream, meth)()
                except Exception:
                    pass
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass
        proc = self._proc
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            self.root.destroy()
        except Exception:
            pass


def main() -> None:
    root = tk.Tk()
    SpeechLabGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
