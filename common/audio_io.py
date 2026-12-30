"""Audio IO utilities: load WAV/MP3/OGG/FLAC -> float32 mono 16 kHz, save PCM16 WAV.

Uses `soundfile` (verified MP3/OGG/WAV/FLAC decode on this machine) and
`scipy.signal.resample_poly` for resampling. No ffmpeg dependency.
"""

from __future__ import annotations

import io
import math
import wave
from pathlib import Path
from typing import Union

import numpy as np
import soundfile as sf
from scipy import signal

TARGET_SR = 16000
PathLike = Union[str, Path]


def load_audio(
    path_or_bytes: PathLike | bytes,
    target_sr: int = TARGET_SR,
    remove_dc: bool = True,
) -> tuple[np.ndarray, int]:
    """Load audio file path or raw bytes (WAV/MP3/OGG/FLAC) -> (float32 mono, sr).

    Output samples are in [-1, 1]. Resamples via resample_poly(gcd-based) when needed.
    """
    if isinstance(path_or_bytes, (str, Path)):
        data, sr = sf.read(str(path_or_bytes), dtype="float32", always_2d=True)
    elif isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        data, sr = sf.read(io.BytesIO(bytes(path_or_bytes)), dtype="float32", always_2d=True)
    else:
        raise TypeError(f"load_audio expects path or bytes, got {type(path_or_bytes)!r}")

    mono = data.mean(axis=1).astype(np.float32)
    if remove_dc:
        mono = mono - np.mean(mono, dtype=np.float64)
        mono = mono.astype(np.float32)

    sr = int(sr)
    if sr != target_sr:
        g = math.gcd(int(target_sr), sr)
        up, down = int(target_sr) // g, sr // g
        mono = signal.resample_poly(mono.astype(np.float64), up, down).astype(np.float32)
        sr = int(target_sr)

    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(mono, -1.0, 1.0), sr


def save_wav(path: PathLike, sig: np.ndarray, sr: int = TARGET_SR) -> None:
    """Save float signal as PCM16 WAV, safely clipped to [-1, 1]."""
    x = np.asarray(sig, dtype=np.float32).reshape(-1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1.0, 1.0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, int(sr), subtype="PCM_16")


def to_wav_bytes(sig: np.ndarray, sr: int = TARGET_SR) -> bytes:
    """Return in-memory 16-bit PCM WAV bytes (RIFF) for HTTP responses."""
    x = np.asarray(sig, dtype=np.float32).reshape(-1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm)
    return buf.getvalue()


def to_pcm16_bytes(sig: np.ndarray) -> bytes:
    """Raw little-endian int16 bytes, exactly what pocketsphinx.Decoder.process_raw wants."""
    x = np.asarray(sig, dtype=np.float32).reshape(-1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1.0, 1.0)
    return (x * 32767.0).astype(np.int16).tobytes()


def add_noise_snr(sig: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise at the requested SNR (dB) relative to signal power."""
    x = np.asarray(sig, dtype=np.float32).reshape(-1)
    ps = float(np.mean(x.astype(np.float64) ** 2))
    if ps <= 1e-12:
        return x.copy()
    pn = ps / (10.0 ** (float(snr_db) / 10.0))
    noise = rng.standard_normal(x.shape[0]) * math.sqrt(pn)
    y = x + noise.astype(np.float32)
    return np.clip(y, -1.0, 1.0)


def trim_silence(
    sig: np.ndarray,
    sr: int = TARGET_SR,
    top_db: float = 35.0,
    pad_ms: float = 40.0,
) -> np.ndarray:
    """Trim leading/trailing low-energy frames. Returns original copy if (near-)silent."""
    x = np.asarray(sig, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x.copy()
    win = max(1, int(0.025 * sr))
    hop = max(1, int(0.010 * sr))
    n_frames = 1 + max(0, (x.size - win) // hop)
    energies = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = x[i * hop : i * hop + win].astype(np.float64)
        energies[i] = float(np.mean(seg**2))
    max_e = float(energies.max()) if n_frames else 0.0
    if max_e <= 1e-12:
        return x.copy()  # all silence: return original, never an empty array
    thr = max_e * (10.0 ** (-float(top_db) / 10.0))
    active = np.nonzero(energies >= thr)[0]
    pad = int(pad_ms / 1000.0 * sr)
    start = max(0, int(active[0]) * hop - pad)
    end = min(x.size, int(active[-1]) * hop + win + pad)
    if end - start < win // 2:
        return x.copy()
    return x[start:end].copy()
