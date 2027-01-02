"""Speech Lab GUI (python gui.py): WAV/Mic STT + LPC+Pitch resynth/TTS + real-voice
capture & 100% no-AI retrain (lexicon/LM + HMM-MAP + MLP -> asr/models_real).
Windows capture follows active Core Audio endpoints by ID."""

from __future__ import annotations

import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from contextlib import contextmanager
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
    **{name: ROOT / "data" / "tts_bank" / name / "vi_lpc_bank.npz" for name in ("speaker_01", "speaker_02")},
    "Mặc định (vi_lpc_bank.npz)": ROOT / "data" / "tts_bank" / "vi_lpc_bank.npz",
    "Giọng thật (vi_lpc_bank_real.npz)": ROOT / "data" / "tts_bank" / "vi_lpc_bank_real.npz",
}
TMP_DIR = ROOT / "data" / "real_voice" / "tmp"
from data.import_real_audio import SPEAKERS

RAW_DIR = ROOT / "data" / "real_voice" / "raw"
TRIAL_NAMES = {speaker: f"HMM thử · Nam {i}" for i, speaker in enumerate(SPEAKERS, 1)}
MODEL_CHOICES.update({name: ROOT / "asr" / "models_trial" / speaker
                      for speaker, name in TRIAL_NAMES.items()})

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

        devices = list(sd.query_devices())
        hostapis = list(sd.query_hostapis())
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


def windows_inputs():
    """Return active capture endpoints only, including virtual inputs enabled by Windows."""
    import soundcard as sc

    devices = [{"endpoint": mic.id, "name": mic.name} for mic in sc.all_microphones()]
    try:
        default = sc.default_microphone().id if devices else None
    except (OSError, RuntimeError):
        default = None
    devices.sort(key=lambda d: d["endpoint"] != default)
    seen = {}
    for dev in devices:
        name = dev["name"]
        seen[name] = seen.get(name, 0) + 1
        suffix = f" ({seen[name]})" if seen[name] > 1 else ""
        dev["default"] = dev["endpoint"] == default
        dev["label"] = ("Mặc định Windows · " if dev["default"] else "") + name + suffix
    return devices


@contextmanager
def windows_recorder(endpoint):
    """Create and release the WASAPI client on the capture thread."""
    import ctypes
    import soundcard as sc

    ole = ctypes.windll.ole32
    result = ole.CoInitializeEx(None, 0)
    if result < 0:
        raise OSError(f"Không khởi tạo được Windows Audio ({result})")
    try:
        mic = next((m for m in sc.all_microphones() if m.id == endpoint), None)
        if mic is None:
            raise RuntimeError("Thiết bị đã ngắt kết nối. Hãy chọn lại micro.")
        with mic.recorder(samplerate=48000) as recorder:
            yield recorder
    finally:
        ole.CoUninitialize()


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
        root.title("Speech Lab  •  Tiếng nói tiếng Việt")
        root.geometry(f"{min(1000, root.winfo_screenwidth()-40)}x{min(720, root.winfo_screenheight()-100)}")
        root.minsize(850, 620)
        self.counts = {}
        self.minimum = 3
        self._closing = False
        self._ui_queue: queue.Queue = queue.Queue()
        self._proc: subprocess.Popen | None = None
        self._stream = None
        self._stream_lock = threading.Lock()
        self._recording = False
        self._stop_rec = False
        self._training = False
        self._devices: list[dict] = []
        self._manual_endpoint = None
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
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        if auto_start_poll:
            root.after(50, self._poll_queue)
            if sys.platform == "win32":
                pass

    # ------------------------------- UI construction -------------------------------

    @staticmethod
    def _row(parent, padding=None, **pk) -> ttk.Frame:
        f = ttk.Frame(parent, padding=padding) if padding else ttk.Frame(parent)
        f.pack(fill="x", **pk)
        return f

    def _build_ui(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        ink, muted = "#242522", "#61635e"
        style.configure(".", font=("Segoe UI", -14), background="white", foreground=ink)
        style.configure("Title.TLabel", font=("Cambria", -27, "bold"))
        style.configure("Sub.TLabel", font=("Segoe UI Semibold", -16))
        style.configure("Hint.TLabel", foreground=muted)
        style.configure("Word.TLabel", font=("Cambria", -61, "bold"), foreground=ink)
        style.configure("TButton", padding=(12, 8), borderwidth=0, background="#f1f1ee",
                        font=("Segoe UI Semibold", -14), anchor="center")
        for name, bg, hover in (("Main", ink, "#41433e"), ("Stop", "#b13a38", "#922e30")):
            style.configure(name+".TButton", background=bg, foreground="white", padding=(18, 10))
            style.map(name+".TButton", background=[("disabled", "#e9eae5"), ("active", hover)],
                      foreground=[("disabled", muted)])
        style.configure("TCombobox", padding=5, arrowsize=14, arrowcolor=ink)
        for widget in ("TCombobox", "TEntry", "TSpinbox", "Treeview", "Horizontal.TProgressbar"):
            style.configure(widget, bordercolor="#dedfd9", lightcolor="white", darkcolor="white")
        style.configure("Vertical.TScrollbar", background="#d9dad4", troughcolor="#f7f7f5",
                        bordercolor="white", arrowsize=12, arrowcolor=muted)
        style.configure("TSeparator", background="#e1e2dc")
        style.configure("TCheckbutton", padding=4)
        style.map("TButton", foreground=[("disabled", "#878983")],
                  background=[("pressed", "#d9dad3"), ("active", "#e6e6e1")])
        style.map("TCombobox", fieldbackground=[("readonly", "white")],
                  selectbackground=[("readonly", "white")], selectforeground=[("readonly", ink)])
        style.configure("Treeview", rowheight=31, borderwidth=0, background="white", fieldbackground="white")
        style.configure("Treeview.Heading", background="#f4f4f1", padding=6, borderwidth=0,
                        font=("Segoe UI Semibold", -13))
        style.map("Treeview", background=[("selected", "#e6e7e1")], foreground=[("selected", "#191b17")])
        style.configure("Horizontal.TProgressbar", background=ink, troughcolor="#ecece7",
                        borderwidth=0, thickness=7)
        self.root.configure(bg="#f3f3f0")
        self.root.option_add("*TCombobox.font", ("Segoe UI", -14))
        self.root.option_add("*TCombobox*Listbox.font", ("Segoe UI", -14))
        nav = tk.Frame(self.root, bg="white")
        nav.pack(fill="x")
        mark = tk.Canvas(nav, width=34, height=36, bg="white", highlightthickness=0)
        mark.pack(side="left", padx=(22, 5))
        for i, h in enumerate((4, 10, 6, 14, 8, 4)):
            mark.create_line(3+i*5, 18-h, 3+i*5, 18+h, fill=ink, width=3, capstyle="round")
        tk.Label(nav, text="Speech Lab", font=("Cambria", -23, "bold"), bg="white",
                 fg=ink).pack(side="left", padx=(0, 30))
        self.pages, self.nav, self.lines = [], [], []
        for i, name in enumerate(("Thu mẫu", "Huấn luyện", "Nhận dạng", "Đọc thông báo")):
            item = tk.Frame(nav, bg="white")
            item.pack(side="left")
            b = tk.Button(item, text=name, font=("Segoe UI Semibold", -15), relief="flat",
                          bd=0, padx=18, pady=15, cursor="hand2", bg="white", activebackground="#f4f4f1",
                          activeforeground=ink, command=lambda idx=i: self._show_page(idx))
            b.pack()
            line = tk.Frame(item, height=3)
            line.pack(fill="x", padx=15)
            self.lines.append(line)
            self.nav.append(b)
            self.pages.append(ttk.Frame(self.root, padding=(23, 17)))
        ttk.Separator(self.root).pack(fill="x")
        self.mic = ttk.Frame(self.root, padding=(24, 7))
        ttk.Label(self.mic, text="Micro", style="Sub.TLabel").pack(side="left")
        self.dev_var = tk.StringVar()
        self.dev_combo = ttk.Combobox(self.mic, textvariable=self.dev_var, state="readonly", width=28)
        self.dev_combo.pack(side="left", padx=12, fill="x", expand=True)
        if sys.platform == "win32":
            self.dev_combo.configure(postcommand=self._refresh_devices)
            self.dev_combo.bind("<<ComboboxSelected>>", self._choose_input)
        self.refresh_btn = ttk.Button(self.mic, text="Làm mới", command=self._refresh_devices)
        self.refresh_btn.pack(side="left")
        self.count_in = tk.BooleanVar(value=False)
        self.count_in_btn = ttk.Checkbutton(self.mic, text="Đếm ngược 3 giây", variable=self.count_in)
        self.count_in_btn.pack(side="left", padx=10)
        self.status_var = tk.StringVar()
        ttk.Label(self.mic, textvariable=self.status_var, foreground="#a53b30",
                  wraplength=185).pack(side="left")
        self._build_capture(self.pages[0])
        self._build_training(self.pages[1])
        self._build_check(self.pages[2])
        self._build_voice(self.pages[3])
        self._select_word(0)
        self._show_page(0)
        self.root.bind("<F8>", self._record_shortcut)
        self.root.bind("<F9>", self._next_shortcut)

    def _record_shortcut(self, event):
        if self.pages[0].winfo_ismapped():
            self._on_record_sample()
            return "break"

    def _next_shortcut(self, event):
        if self.pages[0].winfo_ismapped():
            self._step_word(1)
            return "break"

    def _show_page(self, index):
        self.mic.pack_forget()
        for i, page in enumerate(self.pages):
            page.pack_forget()
            self.nav[i].config(fg="#1c1d1a" if i == index else "#70716b")
            self.lines[i].config(bg="#20211d" if i == index else "white")
        if index in (0, 2):
            self.mic.pack(fill="x")
        self.pages[index].pack(fill="both", expand=True, padx=16, pady=14)
        if index in (0, 1):
            self._refresh_counts()

    def _build_capture(self, f):
        head = self._row(f, pady=(0, 14))
        ttk.Label(head, text="Phòng thu", style="Title.TLabel").pack(side="left")
        ttk.Button(head, text="Nhập thư mục WAV", command=self._on_import_dir).pack(side="right")
        ttk.Label(head, text="Người thu", style="Hint.TLabel").pack(side="left", padx=(30, 8))
        self.speaker_var = tk.StringVar(value=SPEAKERS[0])
        self.speaker_buttons = []
        for i, person in enumerate(SPEAKERS, 1):
            btn = ttk.Button(head, text=f"Nam {i}", width=8, command=lambda v=person: self._choose_voice(v))
            btn.pack(side="left", padx=1)
            self.speaker_buttons.append(btn)
        self.speaker_buttons[0].configure(style="Main.TButton")
        ttk.Button(head, text="Từ chưa đạt →", command=self._next_missing).pack(side="right", padx=6)
        bottom = self._row(f, pady=(14, 0))
        self.summary = tk.StringVar()
        ttk.Label(bottom, textvariable=self.summary, style="Hint.TLabel").pack(side="left")
        ttk.Button(bottom, text="Sang huấn luyện  →", command=lambda: self._show_page(1)).pack(side="right")
        bottom.pack_configure(side="bottom")
        mid = ttk.Frame(f)
        mid.pack(fill="both", expand=True)
        listing = ttk.Frame(mid)
        mid.columnconfigure(0, weight=1, uniform="capture")
        mid.columnconfigure(2, weight=1, uniform="capture")
        mid.rowconfigure(0, weight=1)
        listing.grid(row=0, column=0, sticky="nsew")
        self.word_tree = ttk.Treeview(listing, columns=("slug", "word", "n", "state"),
                                      displaycolumns=("word", "n", "state"), selectmode="browse",
                                      show="headings", height=7)
        for col, txt, width in (("word", "Từ cần đọc", 120), ("n", "Đã thu", 75), ("state", "Tiến độ", 105)):
            self.word_tree.heading(col, text=txt)
            self.word_tree.column(col, width=width, anchor="center")
        self.word_tree.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(listing, command=self.word_tree.yview)
        sb.pack(side="left", fill="y")
        self.word_tree.configure(yscrollcommand=sb.set)
        self.word_tree.bind("<<TreeviewSelect>>", self._on_word_select)
        for i, (slug, word) in enumerate(MINIMAL_VOICE_VOCAB.items()):
            self.word_tree.insert("", "end", iid=str(i), values=(slug, word, 0, ""))
        ttk.Separator(mid, orient="vertical").grid(row=0, column=1, sticky="ns", padx=15)
        box = ttk.Frame(mid)
        box.grid(row=0, column=2, sticky="nsew")
        rec = ttk.Frame(box)
        rec.place(relx=.5, rely=.5, anchor="center", relwidth=.98)
        self.word_var, self.take_var = tk.StringVar(), tk.StringVar()
        self.cue = tk.StringVar(value="Đọc một lần sau khi bấm Thu mẫu")
        self.sample_clock = ttk.Label(rec, textvariable=self.cue, style="Sub.TLabel")
        self.sample_clock.pack()
        ttk.Label(rec, textvariable=self.word_var, style="Word.TLabel").pack()
        ttk.Label(rec, textvariable=self.take_var, style="Sub.TLabel").pack()
        self.progress = ttk.Progressbar(rec, length=240)
        self.progress.pack(pady=(6, 4))
        self.meter = tk.Canvas(rec, width=260, height=36, bg="white", highlightthickness=0)
        self.meter.pack(pady=(0, 3))
        self._levels = []
        self._paint_levels()
        controls = ttk.Frame(rec)
        controls.pack()
        self.dur2_var = tk.StringVar(value="2.0s")
        ttk.Combobox(controls, textvariable=self.dur2_var, state="readonly",
                     values=["1.5s", "2.0s", "2.5s", "3.0s"], width=5).pack(side="left", padx=8)
        self.sample_btn = ttk.Button(controls, text="●  Thu mẫu   F8", width=14, style="Main.TButton",
                                     command=self._on_record_sample)
        self.sample_btn.pack(side="left")
        actions = ttk.Frame(rec)
        actions.pack(pady=6)
        self.review_buttons = []
        for name, cmd in (("Nghe lại", self._on_play_sample), ("Xóa mẫu vừa thu", self._on_delete_sample)):
            b = ttk.Button(actions, text=name, command=cmd, state="disabled")
            b.pack(side="left", padx=3)
            self.review_buttons.append(b)
        steps = ttk.Frame(rec)
        steps.pack()
        for name, delta in (("←  Từ trước", -1), ("Từ sau   F9", 1)):
            ttk.Button(steps, text=name, command=lambda d=delta: self._step_word(d)).pack(side="left", padx=3)
    def _build_training(self, f):
        trial = self._row(f, pady=(0, 8))
        self.trial_speaker = tk.StringVar(value=SPEAKERS[0])
        self.trial_options = []
        for i, person in enumerate(SPEAKERS, 1):
            option = ttk.Radiobutton(trial, text=f"Nam {i}", value=person, variable=self.trial_speaker)
            option.pack(side="left", padx=(0, 12))
            self.trial_options.append(option)
        self.trial_btn = ttk.Button(trial, text="Huấn luyện thử", command=self._on_trial)
        self.trial_btn.pack(side="left")
        ttk.Label(trial, text="Chỉ dùng WAV của người đã chọn · Tối thiểu 3 mẫu hợp lệ mỗi từ",
                  style="Hint.TLabel").pack(side="left", padx=10)
        ttk.Separator(f).pack(fill="x", pady=(0, 8))
        ttk.Label(f, text="Huấn luyện từ hai giọng", style="Title.TLabel").pack(anchor="w")
        ttk.Label(f, text="HMM và MLP học chung để nhận dạng từ. PocketSphinx chỉ cập nhật từ điển và bộ giải mã.",
                  style="Hint.TLabel").pack(anchor="w", pady=(4, 15))
        row = self._row(f)
        self.scope_var = tk.StringVar(value="minimal")
        for key, name in (("digits", "10 chữ số"), ("minimal", "22 từ thông báo"), ("all", "25 từ mở rộng")):
            ttk.Radiobutton(row, text=name, value=key, variable=self.scope_var).pack(side="left", padx=(0, 16))
        self.scope_var.trace_add("write", self._on_scope_change)
        ttk.Label(row, text="Tối thiểu mỗi từ / người").pack(side="left")
        self.min_var = tk.StringVar(value="3")
        spin = ttk.Spinbox(row, from_=3, to=50, textvariable=self.min_var, width=4,
                           command=self._refresh_counts)
        spin.pack(side="left", padx=8)
        spin.bind("<Return>", lambda e: self._refresh_counts())
        spin.bind("<FocusOut>", lambda e: self._refresh_counts())
        self.readiness = tk.StringVar()
        ttk.Label(f, textvariable=self.readiness, style="Sub.TLabel").pack(anchor="w", pady=14)
        self.ttsbank_var = tk.BooleanVar(value=True)
        self.overwrite_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Tạo hai giọng LPC riêng để đọc thông báo", variable=self.ttsbank_var).pack(anchor="w")
        ttk.Checkbutton(f, text="Sao lưu bộ giọng cũ trước khi cập nhật", variable=self.overwrite_var).pack(anchor="w")
        actions = self._row(f, pady=14)
        self.train_btn = ttk.Button(actions, text="Bắt đầu huấn luyện", style="Main.TButton", command=self._on_train)
        self.train_btn.pack(side="left")
        ttk.Button(actions, text="Kiểm tra lại WAV", command=self._refresh_counts).pack(side="left", padx=10)
        self.train_status = tk.StringVar(value="Kiểm tra số mẫu của cả hai người trước khi bắt đầu.")
        ttk.Label(actions, textvariable=self.train_status, style="Hint.TLabel").pack(side="left")
        ttk.Label(f, text="Nhật ký xử lý", style="Sub.TLabel").pack(anchor="w", pady=(0, 6))
        self.log_text = tk.Text(f, height=5, width=40, state="disabled", font=("Consolas", -13),
                                bg="#f6f6f3", fg="#343631", bd=0, padx=12, pady=8, wrap="word")
        scroll = ttk.Scrollbar(f, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.log_text.pack(fill="both", expand=True)

    def _build_check(self, f):
        header = self._row(f)
        ttk.Label(header, text="Kiểm tra nhận dạng", style="Title.TLabel").pack(side="left")
        self.preview_time = tk.StringVar(value="Micro đang tắt")
        self.preview_clock = ttk.Label(header, textvariable=self.preview_time, style="Sub.TLabel")
        self.preview_clock.pack(side="right")
        row = self._row(f, pady=8)
        self.rec_btn = ttk.Button(row, text="Thu thử", command=self._on_record_toggle)
        self.rec_btn.pack(side="left")
        self.dur_var = tk.StringVar(value="2.0s")
        ttk.Combobox(row, textvariable=self.dur_var, state="readonly",
                     values=["1.5s", "2.0s", "3.0s", "4.0s"], width=5).pack(side="left", padx=(12, 4))
        ttk.Button(row, text="Thu hẹn giờ", command=self._on_record_timed).pack(side="left")
        for name, cmd in (("Mở WAV", self._on_open_wav), ("Nghe lại", self._on_play_wav),
                          ("Dừng phát", self._on_stop_play)):
            ttk.Button(row, text=name, command=cmd).pack(side="left", padx=(10, 0))
        self._plot_frame = ttk.Frame(f, height=54)
        self._plot_frame.pack(fill="both", expand=True)
        self._plot_frame.pack_propagate(False)
        self.empty_wave = ttk.Label(self._plot_frame, text="Thu thử hoặc mở một file WAV. Mẫu thử không dùng để huấn luyện.",
                                    style="Hint.TLabel")
        self.empty_wave.place(relx=.5, rely=.5, anchor="center")
        row = self._row(f, pady=9)
        ttk.Label(row, text="Bộ mô hình").pack(side="left")
        self.model_var = tk.StringVar(value="Giọng thật (asr/models_real)")
        self.model_combo = ttk.Combobox(row, textvariable=self.model_var, state="readonly",
                                        values=list(MODEL_CHOICES), width=26)
        self.model_combo.pack(side="left", padx=8)
        ttk.Label(row, text="Chế độ").pack(side="left")
        self.mode_var = tk.StringVar(value="Chuỗi số")
        self.mode_combo = ttk.Combobox(row, textvariable=self.mode_var, state="readonly",
                                       width=12)
        self.mode_combo.pack(side="left", padx=8)
        self.btn_recognize = ttk.Button(row, text="Nhận dạng", style="Main.TButton", command=self._on_recognize)
        self.btn_recognize.pack(side="left")
        self.mode_help = tk.StringVar()
        def explain_mode(*args):
            self.top3.pack_forget()
            self.transcript.pack_forget()
            (self.transcript if self.mode_var.get() == "Chuỗi số" else self.top3).pack(fill="x")
            self._clear_result()
            self.mode_help.set({
                "Chuỗi số": "Đọc các chữ số liên tiếp. Khi dừng thu, lời nói sẽ tự chuyển thành văn bản.",
                "hmm": "HMM nhận dạng từng từ đã thu.",
                "hybrid": "Hybrid kết hợp HMM và mạng MLP để nhận dạng từng từ.",
                "adapted": "PocketSphinx với từ điển và tham số đã tinh chỉnh.",
                "baseline": "PocketSphinx với cấu hình cơ sở để so sánh.",
            }[self.mode_var.get()])
        def select_model(*args):
            modes = ["Chuỗi số", "hmm"]
            if self.model_var.get() not in TRIAL_NAMES.values():
                modes.extend(["hybrid", "adapted", "baseline"])
            self.mode_combo.configure(values=modes)
            self.mode_var.set(self.mode_var.get() if self.mode_var.get() in modes else modes[0])

        ttk.Label(f, textvariable=self.mode_help, style="Hint.TLabel").pack(anchor="w")
        self.result_var = tk.StringVar(value="Kết quả nhận dạng")
        ttk.Label(f, textvariable=self.result_var, style="Sub.TLabel").pack(anchor="w", pady=(1, 5))
        ttk.Style(self.root).configure("Result.Treeview", rowheight=24)
        panel = ttk.Frame(f)
        panel.pack(fill="x")
        self.transcript = tk.Text(panel, height=3, wrap="word", font=("Segoe UI", -21),
                                  padx=10, pady=6, state="disabled")
        self.top3 = ttk.Treeview(panel, style="Result.Treeview", columns=("word", "prob", "score"), show="headings", height=3)
        for col, txt in (("word", "Từ"), ("prob", "Xác suất tương đối"), ("score", "Điểm gốc")):
            self.top3.heading(col, text=txt)
            self.top3.column(col, width=120, anchor="center")
        self.model_var.trace_add("write", select_model)
        self.mode_var.trace_add("write", explain_mode)
        if not (MODEL_CHOICES[self.model_var.get()] / "hmm_map.pkl").exists():
            for name in TRIAL_NAMES.values():
                if (MODEL_CHOICES[name] / "hmm_map.pkl").exists():
                    self.model_var.set(name)
                    break
        select_model()
        row = self._row(f, pady=(9, 0))
        ttk.Button(row, text="Tái tổng hợp LPC + Pitch", command=self._on_resynth).pack(side="left")
        ttk.Button(row, text="Nghe bản tái tổng hợp", command=self._on_play_resynth).pack(side="left", padx=8)
        self.metric_var = tk.StringVar()
        ttk.Label(row, textvariable=self.metric_var, style="Hint.TLabel").pack(side="left")

    def _build_voice(self, f):
        ttk.Label(f, text="Đọc thông báo", style="Title.TLabel").pack(anchor="w")
        ttk.Label(f, text="Chọn giọng đã tạo ở mục Huấn luyện để nghe thử một giao dịch.",
                  style="Hint.TLabel").pack(anchor="w", pady=(5, 24))
        ttk.Label(f, text="Nội dung cần đọc", style="Sub.TLabel").pack(anchor="w")
        self.tts_text = tk.StringVar(value="Đã nhận 120.000 đồng")
        ttk.Entry(f, textvariable=self.tts_text, font=("Segoe UI", -22)).pack(fill="x", ipady=9, pady=10)
        examples = self._row(f, pady=(0, 20))
        ttk.Label(examples, text="Thử nhanh", style="Hint.TLabel").pack(side="left", padx=(0, 10))
        for amount in ("15.000", "125.000", "1.500.000"):
            ttk.Button(examples, text=amount + " đ",
                       command=lambda a=amount: self.tts_text.set(f"Đã nhận {a} đồng")).pack(side="left", padx=3)
        ttk.Separator(f).pack(fill="x", pady=8)
        self.voice_options = {"Nam 1": SPEAKERS[0], "Nam 2": SPEAKERS[1]}
        self.voice_options.update({k: k for k in BANK_CHOICES if k not in SPEAKERS})
        self.bank_var = tk.StringVar(value="Nam 1")
        row = self._row(f, pady=8)
        ttk.Label(row, text="Giọng đọc").pack(side="left")
        ttk.Combobox(row, textvariable=self.bank_var, state="readonly",
                     values=list(self.voice_options), width=31).pack(side="left", padx=10)
        ttk.Button(row, text="Nghe thông báo", style="Main.TButton", command=self._on_tts).pack(side="left")
        ttk.Button(row, text="Dừng phát", command=self._on_stop_play).pack(side="left", padx=8)
        self.oov_var = tk.StringVar()
        ttk.Label(f, textvariable=self.oov_var, style="Hint.TLabel", wraplength=700).pack(anchor="w", pady=10)

    def _paint_levels(self):
        self.meter.delete("all")
        for i, level in enumerate(([0] * 52 + self._levels)[-52:]):
            h = max(1, min(16, int(32 * level ** .5)))
            self.meter.create_line(3 + 5*i, 18-h, 3 + 5*i, 18+h, width=3,
                                   fill="#b13a38" if level > .98 else "#242522" if h > 1 else "#c9cac4")

    def _on_level(self, payload):
        kind, text, live, level = payload
        if kind == "sample":
            clock, label = self.cue, self.sample_clock
        else:
            clock, label = self.preview_time, self.preview_clock
        clock.set(text)
        label.configure(foreground="#b13a38" if live else "#43463f")
        if level is None or kind != "sample":
            return
        self._levels.append(level)
        self._paint_levels()

    def _update_prompt(self):
        slug = self._current_slug()
        if not slug:
            return
        if self.word_var.get() != ASR_VOCAB[slug] or not (self._last_sample or self._recording):
            self._levels.clear()
            self._paint_levels()
        self.word_var.set(ASR_VOCAB[slug])
        n = self.counts.get(slug, 0)
        target = max(20, self.minimum)
        self.take_var.set(f"{n} / {target} mẫu")
        self.progress.configure(value=min(n, target), maximum=target)
        if self._last_sample and self._last_sample.parent != RAW_DIR / self.speaker_var.get() / slug:
            self._last_sample = None
        for button in self.review_buttons:
            button.config(state="normal" if self._last_sample and not self._recording else "disabled")
        if not self._recording:
            self.cue.set("Đã lưu mẫu vừa thu" if self._last_sample else "Bấm Thu mẫu rồi đọc một lần")

    # ------------------------------ device / word list ------------------------------

    def _watch_inputs(self):
        if self._closing:
            return
        if self.mic.winfo_ismapped() and not self.dev_combo.instate(["pressed"]):
            self._refresh_devices()
        self.root.after(2000, self._watch_inputs)

    def _choose_input(self, _event=None):
        selected = self._current_input_device()
        self._manual_endpoint = None if selected.get("default") else selected.get("endpoint")

    def _refresh_devices(self) -> None:
        if self._recording:
            return
        try:
            if False:
                devices = windows_inputs()
                chosen = next((d for d in devices if d["endpoint"] == self._manual_endpoint), None)
                if chosen is None:
                    self._manual_endpoint = None
                    chosen = devices[0] if devices else None
            else:
                import sounddevice as sd
                devices, _ = list_input_devices()
                chosen = next((d for d in devices if d["label"] == self.dev_var.get()), None) or pick_default_input_device(devices, sd.default.device[0])
        except Exception as exc:
            self.status_var.set(f"Không đọc được thiết bị audio: {exc}")
            return
        if devices != self._devices:
            self._devices = devices
            self.dev_combo["values"] = [d["label"] for d in devices]
        label = chosen["label"] if chosen else ""
        if self.dev_var.get() != label:
            self.dev_var.set(label)
        self.status_var.set("" if chosen else "Không tìm thấy micro")

    def _current_input_device(self) -> dict:
        label = self.dev_var.get()
        return next((d for d in self._devices if d["label"] == label), {})

    def _step_word(self, delta: int) -> None:
        if self._slugs and not self._recording:
            self._select_word((self._word_idx + delta) % len(self._slugs))

    def _select_word(self, idx: int) -> None:
        self._word_idx = idx
        iid = str(idx)
        if self.word_tree.exists(iid):
            self.word_tree.selection_set(iid)
            self.word_tree.see(iid)
        slug = self._slugs[idx]
        self._update_prompt()

    def _on_word_select(self, _evt=None) -> None:
        sel = self.word_tree.selection()
        if not sel:
            return
        try:
            self._word_idx = int(sel[0])
        except ValueError:
            return
        slug = self._slugs[self._word_idx]
        self._update_prompt()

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

    def _next_missing(self):
        if self._recording:
            return
        for offset in range(1, len(self._slugs) + 1):
            idx = (self._word_idx + offset) % len(self._slugs)
            if self.counts.get(self._slugs[idx], 0) < max(20, self.minimum):
                self._select_word(idx)
                return
        self.cue.set("Đã đạt mục tiêu cho tất cả các từ")

    def _choose_voice(self, person):
        if person == self.speaker_var.get() or self._recording:
            return
        self.speaker_var.set(person)
        for btn, voice in zip(self.speaker_buttons, SPEAKERS):
            btn.configure(style="Main.TButton" if voice == person else "TButton")
        self._change_speaker()

    def _change_speaker(self, event=None):
        self._last_sample = None
        self.bank_var.set(f"Nam {SPEAKERS.index(self.speaker_var.get()) + 1}")
        self._refresh_counts()

    def _refresh_counts(self) -> None:
        try:
            from data.import_real_audio import count_raw_samples

            everyone = {person: count_raw_samples(RAW_DIR / person) for person in SPEAKERS}
        except OSError as exc:
            self.status_var.set(str(exc))
            return
        self.counts = everyone[self.speaker_var.get()]
        try:
            self.minimum = max(3, int(self.min_var.get()))
        except ValueError:
            self.minimum = 3
        goal = max(20, self.minimum)
        for iid in self.word_tree.get_children():
            slug = self.word_tree.set(iid, "slug")
            n = self.counts.get(slug, 0)
            self.word_tree.set(iid, "n", str(n))
            state = "Đạt mục tiêu" if n >= goal else "Đủ tối thiểu" if n >= self.minimum else "Chưa đủ" if n else "Chưa thu"
            self.word_tree.set(iid, "state", state)
        self.readiness.set("      •      ".join(
            f"Nam {SPEAKERS.index(v)+1}   {sum(c.get(w, 0) >= self.minimum for w in self._slugs)}/{len(self._slugs)} từ đủ mẫu"
            for v, c in everyone.items()))
        done = sum(min(goal, self.counts.get(w, 0)) for w in self._slugs)
        self.summary.set(f"{len(self._slugs)} từ   •   Mục tiêu {goal} mẫu mỗi từ   •   Đã thu {done}/{goal * len(self._slugs)}")
        self._update_prompt()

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
        if sys.platform == "win32":
            self._refresh_devices()
        dev = self._current_input_device()  # main thread: never read Tk vars from workers
        if not dev:
            messagebox.showerror("Thu âm", "Không có thiết bị input khả dụng.")
            return
        self._capture_kind = kind
        self._recording = True
        self._stop_rec = False
        self._on_rec_state(True)  # main thread: flip record buttons to "Dừng"
        threading.Thread(target=self._record_worker, args=(dev, seconds, kind, slug, self.speaker_var.get(), self.count_in.get()),
                         daemon=True).start()

    @contextmanager
    def _capture_source(self, dev, callback):
        if "endpoint" in dev:
            with windows_recorder(dev["endpoint"]) as recorder:
                yield 48000, recorder
            return
        stream, sr, _ = _open_input_stream(dev, callback=callback)
        with self._stream_lock:
            self._stream = stream
        try:
            stream.start()
            yield sr, None
        finally:
            with self._stream_lock:
                if self._stream is stream:
                    self._stream = None
                    for meth in ("stop", "close"):
                        try:
                            getattr(stream, meth)()
                        except Exception:
                            pass

    def _record_worker(self, dev: dict, seconds: float | None, kind: str, slug: str | None,
                       speaker: str = SPEAKERS[0], count_in: bool = False) -> None:
        chunks: list[np.ndarray] = []
        received = 0

        def cb(indata, frames, _t, _status) -> None:
            nonlocal received
            chunks.append(indata.copy())
            received += frames

        def show(text, live=False, level=None):
            self._ui_queue.put(("level", (kind, text, live, level)))

        try:
            if count_in:
                start = time.monotonic()
                for n in (3, 2, 1):
                    show(f"Chuẩn bị  ·  Mở micro sau {n} giây")
                    while time.monotonic() - start < 4 - n:
                        if self._closing or self._stop_rec:
                            return
                        time.sleep(.02)
            if self._closing or self._stop_rec:
                return
            show("Đang mở micro…")
            with self._capture_source(dev, cb) as (sr, recorder):
                last_chunk = 0
                last_data = time.monotonic()
                target = round(seconds * sr) if seconds else None
                while not self._closing and not self._stop_rec:
                    if recorder is not None:
                        block = recorder.record(numframes=sr // 25)
                        if len(block):
                            cb(block, len(block), None, None)
                    if len(chunks) > last_chunk:
                        last_data = time.monotonic()
                        recent = chunks[last_chunk:]
                        last_chunk += len(recent)
                        peak = max(float(np.max(np.abs(c))) for c in recent if c.size)
                        elapsed = received / sr
                        timer = (f"Còn {max(0, seconds - elapsed):.1f} giây" if seconds else
                                 f"{int(elapsed // 60):02d}:{elapsed % 60:04.1f}")
                        show(f"●  Đang thu  ·  {timer}", True, peak)
                        if target and received >= target:
                            break
                    elif time.monotonic() - last_data > 5:
                        raise RuntimeError("Micro không gửi dữ liệu. Hãy chọn lại thiết bị.")
                    if recorder is None:
                        time.sleep(.02)
            if not chunks or self._closing:
                return
            data = np.concatenate(chunks, axis=0)[:target]
            show(f"Đã dừng thu  ·  {len(data) / sr:.1f} giây")
            sig = resample_to_16k(data, sr)
            self._ui_queue.put(("record_done", {"kind": kind, "speaker": speaker, "slug": slug, "sig": sig,
                                                "valid": validate_recording_signal(sig, TARGET_SR)}))
        except Exception as exc:  # noqa: BLE001
            self._ui_queue.put(("error", f"Thu âm lỗi: {type(exc).__name__}: {exc}"))
        finally:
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
            if self.mode_var.get() == "Chuỗi số" and (MODEL_CHOICES[self.model_var.get()] / "hmm_map.pkl").is_file():
                self._on_recognize()
            self._append_log(f"Đã thu {v['duration_s']}s -> {path.name}")
        else:
            now = datetime.now()
            slug = p["slug"]
            path = RAW_DIR / p["speaker"] / slug / f"{slug}_{now:%Y%m%d_%H%M%S}_{now.microsecond // 1000:03d}.wav"
            save_wav(path, p["sig"], TARGET_SR)
            self._last_sample = path if p["speaker"] == self.speaker_var.get() else None
            self._append_log(f"Đã lưu mẫu: {path}")
            self._refresh_counts()

    def _on_rec_state(self, recording: bool) -> None:
        self._recording = recording
        if not recording:
            self._stop_rec = False
        sample = getattr(self, "_capture_kind", None) == "sample"
        self.dev_combo.configure(state="disabled" if recording else "readonly")
        for control in (self.refresh_btn, self.count_in_btn):
            control.configure(state="disabled" if recording else "normal")
        self.rec_btn.config(text="Dừng thu" if recording else "Thu thử")
        self.sample_btn.config(text="Dừng thu" if recording else "●  Thu mẫu   F8",
                               style="Stop.TButton" if recording else "Main.TButton")
        for button in self.speaker_buttons:
            button.config(state="disabled" if recording else "normal")
        self.word_tree.configure(selectmode="none" if recording else "browse")
        for button in self.nav:
            button.config(state="disabled" if recording else "normal")
        self._update_prompt()
        if recording and sample:
            self._levels.clear()
            self._paint_levels()
        if recording:
            text = "Chuẩn bị  ·  Mở micro sau 3 giây" if self.count_in.get() else "Đang mở micro…"
            self._on_level((self._capture_kind, text, False, None))
        else:
            self.sample_clock.configure(foreground="#43463f")
            if not sample and not self.preview_time.get().startswith("Đã dừng thu"):
                self._on_level(("preview", "Micro đang tắt", False, None))

    def _clear_result(self):
        self._request_id = getattr(self, "_request_id", 0) + 1
        self.result_var.set("Văn bản" if self.mode_var.get() == "Chuỗi số" else "Kết quả nhận dạng")
        self.top3.delete(*self.top3.get_children())
        self._set_transcript("")

    def _set_transcript(self, text):
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        self.transcript.insert("1.0", text)
        self.transcript.configure(state="disabled")

    def _on_recognize(self) -> None:
        if self._wav_path is None or self._wav_sig is None:
            messagebox.showinfo("Nhận dạng", "Chưa có WAV: mở file hoặc thu mic trước.")
            return
        wav, models_dir = self._wav_path, MODEL_CHOICES[self.model_var.get()]
        if self.model_var.get() in TRIAL_NAMES.values() and not (models_dir / "hmm_map.pkl").is_file():
            messagebox.showinfo("HMM thử", "Vào Huấn luyện, chọn Nam 1 hoặc Nam 2 rồi bấm Huấn luyện thử.")
            return
        if self.mode_var.get() == "Chuỗi số":
            if not (models_dir / "hmm_map.pkl").exists():
                messagebox.showinfo("Chuỗi số", "Chọn bộ mô hình đã huấn luyện hoặc bấm Huấn luyện thử.")
                return
            self._clear_result()
            self.result_var.set("Đang chuyển lời nói thành văn bản…")
            self._bg(self._sequence_run, self._request_id, self._wav_sig.copy(), models_dir)
            return
        self.btn_recognize.config(state="disabled")
        self._bg(self._stt_run, wav, self.mode_var.get(), models_dir, self._request_id)

    def _sequence_run(self, request_id, signal, models_dir):
        try:
            from asr.digits import transcribe
            from asr.hmm_map import load_model
            model = load_model(models_dir / "hmm_map.pkl")
            out = transcribe(signal, getattr(model, "digit_model", None))
        except Exception as exc:
            out = {"mode": "Chuỗi số", "error": str(exc)}
        self._ui_queue.put(("stt_done", dict(out, request_id=request_id)))

    def _stt_run(self, wav: Path, mode: str, models_dir: Path, request_id=None) -> None:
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
                self._ui_queue.put(("stt_done", dict(out, request_id=request_id)))
        except Exception as exc:  # noqa: BLE001
            self._ui_queue.put(("error", f"Nhận dạng lỗi: {type(exc).__name__}: {exc}"))
        finally:
            self._ui_queue.put(("stt_idle", None))  # always re-enable the button

    def _on_stt_idle(self, _payload=None) -> None:
        self.btn_recognize.config(state="normal")

    def _on_stt_done(self, out: dict) -> None:
        if out.get("request_id") not in (None, self._request_id):
            return
        if out.get("mode") == "Chuỗi số":
            self.result_var.set(out["error"] if "error" in out else "Dãy số  ·  " + out["digits"])
            self._set_transcript(out.get("text", ""))
            return
        if out.get("mode") == "hmm" and len(out.get("top_k", [])) == 1:
            self.top3.delete(*self.top3.get_children())
            self.result_var.set(f"Chỉ có một nhãn “{out['word']}” · Chưa phân biệt được từ khác")
            self.top3.insert("", "end", values=(out["word"], "—", f"{out['score']:.1f}"))
            return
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
            bank = BANK_CHOICES[self.voice_options[self.bank_var.get()]]
            if not bank.exists():
                self.oov_var.set("Chưa có giọng này. Vào Huấn luyện và chọn tạo hai giọng LPC.")
                return
            self.oov_var.set("Đang tổng hợp…")
            self._bg(self._tts_run, text, bank)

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
        self.oov_var.set("Thiếu từ " + ", ".join(oov) if oov else "Đã tổng hợp bằng LPC và Pitch.")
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
            self._bg(self._import_run, src, self.speaker_var.get())

    def _import_run(self, src: str, speaker: str) -> None:
        try:
            from data.import_real_audio import import_real_audio

            self._ui_queue.put(("import_done", import_real_audio(src, RAW_DIR.parent,
                                                                 copy_to_raw=True, speaker=speaker)))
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

    def _set_trial_enabled(self, enabled):
        for control in (self.trial_btn, *self.trial_options):
            control.configure(state="normal" if enabled else "disabled")

    def _on_trial(self):
        if self._training or self._recording:
            return
        person = self.trial_speaker.get()
        self._training = True
        self._set_trial_enabled(False)
        self.train_btn.configure(state="disabled")
        self.train_status.set(f"Đang huấn luyện {TRIAL_NAMES[person]}…")
        self._bg(self._trial_worker, person)

    def _trial_worker(self, person):
        name = TRIAL_NAMES[person]
        try:
            from asr.trial import train_trial
            report = train_trial(RAW_DIR / person, MODEL_CHOICES[name])
        except Exception as exc:
            report = {"error": str(exc)}
        self._ui_queue.put(("trial_done", (name, report)))

    def _trial_done(self, payload):
        name, report = payload
        self._training = False
        self.train_btn.configure(state="normal")
        self._set_trial_enabled(True)
        if "error" in report:
            self.train_status.set("Chưa tạo được HMM thử")
            self._on_error(report["error"])
            return
        words = [ASR_VOCAB[w] for w in report["words"]]
        self.train_status.set(f"{name} · {len(words)} từ · {report['trained']} mẫu học")
        self._append_log(self.train_status.get() + " — " + ", ".join(words))
        if report["skipped"]:
            self._append_log("Chưa đủ 3 mẫu: " + ", ".join(report["skipped"]))
        self.model_var.set(name)
        self.mode_var.set("Chuỗi số" if report.get("sequence") else "hmm")
        self._show_page(2)
        self.result_var.set("Đã học “" + words[0] + "” · Hãy thu thử hoặc mở WAV" if len(words) == 1
                            else f"Đã học {len(words)} từ · Hãy thu thử hoặc mở WAV")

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

        for person in SPEAKERS:
            ready, missing, _ = check_training_readiness(count_raw_samples(RAW_DIR / person), scope, min_per)
            if not ready:
                messagebox.showwarning("Chưa đủ mẫu", person + "\n" +
                                       "\n".join(f"{ASR_VOCAB.get(s,s)}: {h}/{n}" for s, h, n in missing))
                return
        self._set_trial_enabled(False)
        self.train_btn.config(state="disabled")
        self.train_status.set("Đang huấn luyện…")
        self._training = True
        self._bg(self._train_run, scope, min_per, self.ttsbank_var.get(), self.overwrite_var.get())

    def _train_run(self, scope: str, minimum: int, build_tts: bool, backup: bool) -> None:
        ok = True
        try:
            steps = [
                ["-m", "data.import_real_audio", "--src", "data/real_voice/raw",
                 "--out", "data/real_voice", "--require-scope", scope, "--minimum", str(minimum)],
                ["-m", "asr.build_lexicon_lm", "--data-dir", "data/real_voice",
                 "--models-dir", "asr/models_real"],
                ["-m", "asr.train_eval", "--data-dir", "data/real_voice",
                 "--models-dir", "asr/models_real", "--reports-dir", "asr/reports_real",
                 "--skip-trial"],
            ]
            if build_tts:
                for person in SPEAKERS:
                    bank = BANK_CHOICES[person]
                    if backup:
                        for src in (bank, bank.with_suffix(".json")):
                            if src.exists():
                                shutil.copy2(src, str(src) + ".bak")
                    steps.append(["-m", "tts.build_unit_bank", "--from-dir", f"data/real_voice/raw/{person}",
                                  "--out", bank.relative_to(ROOT).as_posix()])
            labels = ("Kiểm tra WAV", "Tạo từ điển", "Huấn luyện HMM và MLP", "Tạo giọng Nam 1", "Tạo giọng Nam 2")
            for i, args in enumerate(steps, 1):
                self._ui_queue.put(("step", f"Bước {i}/{len(steps)}   ·   {labels[i-1]}"))
                if self._closing:
                    ok = False
                    break
                self._ui_queue.put(("log", f"\n=== Bước {i}/{len(steps)}: python {' '.join(args)}\n"))
                proc = subprocess.Popen([sys.executable, *args], cwd=str(ROOT),
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace", bufsize=1)
                self._proc = proc
                if proc.stdout is None:
                    raise RuntimeError("Không mở được luồng nhật ký huấn luyện.")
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
        self._set_trial_enabled(True)
        self.train_btn.config(state="normal")
        self.train_status.set("Đã hoàn tất" if ok else "Đã dừng. Xem nhật ký bên dưới.")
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
            sd.play(np.ascontiguousarray(sig, dtype=np.float32), int(sr), device=dev)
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

            self.empty_wave.place_forget()
            fig = Figure(figsize=(6, 1.2), dpi=100, layout="constrained")
            self._ax = fig.add_subplot(111)
            self._canvas = FigureCanvasTkAgg(fig, master=self._plot_frame)
            self._canvas.get_tk_widget().pack(fill="both", expand=True)
            return True
        except Exception as exc:  # noqa: BLE001
            self.status_var.set(f"matplotlib unavailable: {exc}")
            return False

    def _draw_wave(self) -> None:
        if self._resynth_sig is None:
            self._clear_result()
            self.metric_var.set("")
        if not self._ensure_canvas():
            return
        ax, canvas = self._ax, self._canvas
        if ax is None or canvas is None:
            return
        ax.clear()
        sig = self._wav_sig
        if sig is None or sig.size == 0:
            ax.set_title("Chưa có tín hiệu")
        else:
            step = max(1, sig.size // 4000)
            ax.plot(np.arange(sig.size)[::step] / TARGET_SR, sig[::step], lw=0.8, color="#242522", label="gốc")
            r = self._resynth_sig
            if r is not None and r.size:
                step2 = max(1, r.size // 4000)
                ax.plot(np.arange(r.size)[::step2] / TARGET_SR, r[::step2], lw=0.6, ls="--",
                        alpha=0.8, label="resynth LPC+Pitch")
                ax.legend(loc="upper right", fontsize=8)
            ax.set_xlabel("thời gian (s)")
            ax.set_ylabel("biên độ")
        canvas.draw_idle()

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
        if msg.startswith("TTS"):
            self.oov_var.set("Không tạo được âm thanh.")
        self._append_log(f"[LỖI] {msg}")
        messagebox.showerror("Lỗi", msg)

    def _poll_queue(self) -> None:
        if self._closing:
            return
        handlers = {
            "level": self._on_level, "step": self.train_status.set,
            "log": self._append_log, "error": self._on_error,
            "rec_state": self._on_rec_state, "record_done": self._on_record_done,
            "wav_loaded": self._on_wav_loaded, "stt_done": self._on_stt_done,
            "resynth_done": self._on_resynth_done, "tts_done": self._on_tts_done,
            "trial_done": self._trial_done,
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
