"""Build the Vietnamese ASR dataset `data/speech_vi/` from scratch.

Design (anti-leakage):
- 25 isolated words x 2 voices x 3 (rate, pitch) groups. For each (word, voice)
  the group->split assignment is fixed: exactly one group per split, so the same
  clean recording NEVER appears in both train and test.
- Splits are decided BEFORE noise augmentation. Only `train` gets noise copies
  (SNR 15/20 dB) and gain scaling. `test_noisy` is generated with a SEPARATE
  noise seed and never shared with train.
- 36 connected-phrase templates split 20/8/8 by template (unseen templates).
- Cross-voice test: if >= 2 real voices, report cross-voice availability.
- edge_tts with connect_timeout=8 / receive_timeout=20 / 2 retries + MP3 cache;
  circuit breaker after 2 consecutive failures -> deterministic formant
  synthesizer fallback, labelled honestly via manifest "source".

Usage: python -m data.build_dataset
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.audio_io import add_noise_snr, load_audio, save_wav  # noqa: E402
from common.vi_text import ASR_VOCAB  # noqa: E402

OUT_DIR = ROOT / "data" / "speech_vi"
CACHE_DIR = OUT_DIR / "cache"
SR = 16000

VOICES = ["vi-VN-HoaiMyNeural", "vi-VN-NamMinhNeural"]
# (rate, pitch) groups; each (word, voice) gets one group per split.
RATE_PITCH_GROUPS = [("-10%", "-6Hz"), ("+0%", "+6Hz"), ("+12%", "-6Hz")]

PHRASE_TEMPLATES: list[tuple[str, str]] = []
_train = [
    "đã nhận được năm mươi nghìn đồng",
    "đã nhận được một trăm nghìn đồng",
    "đã nhận được hai trăm năm mươi nghìn đồng",
    "đã nhận được ba trăm nghìn đồng",
    "đã nhận được bốn trăm nghìn đồng",
    "đã nhận được năm trăm nghìn đồng",
    "đã nhận được sáu trăm nghìn đồng",
    "đã nhận được bảy trăm nghìn đồng",
    "đã nhận được tám trăm nghìn đồng",
    "đã nhận được một triệu đồng",
    "chuyển khoản mười nghìn đồng",
    "chuyển khoản hai mươi nghìn đồng",
    "chuyển khoản ba mươi nghìn đồng",
    "chuyển khoản bốn mươi nghìn đồng",
    "chuyển khoản sáu mươi nghìn đồng",
    "chuyển khoản bảy mươi nghìn đồng",
    "chuyển khoản tám mươi nghìn đồng",
    "chuyển khoản chín mươi nghìn đồng",
    "đã nhận được mười lăm nghìn đồng",
    "đã nhận được một nghìn đồng",
]
_val = [
    "chuyển khoản hai nghìn đồng",
    "chuyển khoản ba nghìn đồng",
    "chuyển khoản năm nghìn đồng",
    "chuyển khoản bảy nghìn đồng",
    "đã nhận được mười triệu đồng",
    "đã nhận được hai triệu đồng",
    "chuyển khoản một triệu đồng",
    "chuyển khoản năm trăm nghìn đồng",
]
_test = [
    "đã nhận được một trăm hai mươi nghìn đồng",
    "chuyển khoản năm mươi lăm nghìn đồng",
    "đã nhận được một trăm năm mươi nghìn đồng",
    "chuyển khoản chín trăm nghìn đồng",
    "đã nhận được ba triệu năm trăm nghìn đồng",
    "chuyển khoản hai triệu đồng",
    "đã nhận được năm triệu đồng",
    "chuyển khoản một trăm mươi nghìn đồng",
]
for t in _train:
    PHRASE_TEMPLATES.append(("train", t))
for t in _val:
    PHRASE_TEMPLATES.append(("val", t))
for t in _test:
    PHRASE_TEMPLATES.append(("test", t))

assert len(PHRASE_TEMPLATES) == 36
assert len({t for _, t in PHRASE_TEMPLATES}) == 36, "templates must be unique"


# ---------------------------------------------------------------------------
# Deterministic offline formant synthesizer (fallback)
# ---------------------------------------------------------------------------

_VOWEL_FORMANTS = {
    "a": (730.0, 1090.0, 2440.0),
    "ă": (690.0, 1120.0, 2550.0),
    "â": (570.0, 940.0, 2270.0),
    "e": (530.0, 1840.0, 2480.0),
    "ê": (430.0, 2100.0, 2600.0),
    "i": (270.0, 2290.0, 3010.0),
    "o": (570.0, 840.0, 2410.0),
    "ô": (450.0, 800.0, 2500.0),
    "ơ": (490.0, 910.0, 2290.0),
    "u": (300.0, 870.0, 2240.0),
    "ư": (300.0, 1080.0, 2340.0),
    "y": (300.0, 1700.0, 2800.0),
}
_VOICED_CONS = "bđgmnlrvzxđ"
_FRIC_CONS = "fsxhjkptcq"
_TONE_CONTOURS = [
    (0.00, 0.05),    # ngang-ish
    (0.10, 0.35),    # sắc (rise)
    (0.05, -0.15),   # huyền (fall)
    (-0.10, 0.10),   # hỏi (dip-rise)
    (0.00, 0.30),    # ngã (rise, glottalized -> approximated)
    (-0.05, -0.25),  # nặng (fall, tight)
]


def _resonator(x: np.ndarray, freq: float, bw: float, sr: int) -> np.ndarray:
    """2-pole resonator at `freq` Hz with bandwidth `bw` Hz (deterministic)."""
    r = np.exp(-np.pi * bw / sr)
    theta = 2.0 * np.pi * freq / sr
    a = np.array([1.0, -2.0 * r * np.cos(theta), r * r])
    # stable by construction (|r| < 1); scale gain to ~unity at center freq
    den = np.abs(np.polyval(a, np.exp(1j * theta)))
    b = np.array([float(den)])
    from scipy import signal as _sig

    return _sig.lfilter(b, a, x)


def _stable_seed(text: str) -> int:
    """Process-independent seed from text (hash() is salted per process)."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def formant_synthesize_words(
    words: list[str], sr: int = SR, voice_idx: int = 0, seed: int = 0,
    rate: str = "+0%", pitch: str = "+0Hz",
) -> np.ndarray:
    """Very simple deterministic Vietnamese-ish formant synth (offline fallback).

    Not intelligible speech: pipeline-grade placeholder audio, labelled
    "synthetic_fallback" everywhere it is used.

    `rate` changes syllable duration (e.g. "+12%" is faster), `pitch` shifts the
    f0 base (e.g. "-6Hz" / "+6Hz") — so different (rate, pitch) groups produce
    DIFFERENT waveforms and anti-leakage hashing holds across splits.
    """
    rng = np.random.default_rng(seed)
    f0_base = 175.0 if voice_idx == 0 else 120.0
    try:
        rate_factor = 1.0 - float(rate.strip().rstrip("%")) / 100.0  # +12% -> 0.88x duration
    except ValueError:
        rate_factor = 1.0
    rate_factor = float(np.clip(rate_factor, 0.7, 1.3))
    try:
        pitch_shift = float(pitch.strip().rstrip("Hz").strip())
    except ValueError:
        pitch_shift = 0.0
    f0_base *= 2.0 ** (float(np.clip(pitch_shift, -12.0, 12.0)) / 12.0)  # semitone-ish
    chunks: list[np.ndarray] = []
    for wi, word in enumerate(words):
        chars = [c for c in word.lower() if c != " "]
        if not chars:
            continue
        n_syll = max(1, min(len(chars), 4))
        for si in range(n_syll):
            ch = chars[(si * max(1, len(chars) // n_syll)) % len(chars)]
            f1, f2, f3 = _VOWEL_FORMANTS.get(ch, (570.0, 1150.0, 2400.0))
            dur = (0.16 + 0.02 * ((wi + si) % 3)) * rate_factor
            n = int(dur * sr)
            t = np.arange(n) / sr
            start, stop = _TONE_CONTOURS[(wi + si) % len(_TONE_CONTOURS)]
            # rng-driven jitter so DIFFERENT seeds NEVER produce identical bytes
            # (words differing only in consonant hums would otherwise collide)
            jitter = 1.0 + rng.uniform(-0.02, 0.02)
            f0 = f0_base * (1.0 + np.linspace(start, stop, n)) * jitter
            phase = 2.0 * np.pi * np.cumsum(f0) / sr
            # pulse-like glottal source: differentiated half-sine train via phase wrap
            exc = np.sign(np.sin(phase)) * (np.abs(np.sin(phase)) ** 3)
            src = _resonator(exc, f1, 90.0, sr) + 0.55 * _resonator(exc, f2, 130.0, sr) + 0.28 * _resonator(exc, f3, 200.0, sr)
            env = np.hanning(n) if n >= 8 else np.ones(n)
            src = src * env * (1.0 + 0.03 * rng.standard_normal(n))  # seeded dither
            # consonant burst before vowel
            if ch in _FRIC_CONS:
                n_b = int(0.045 * sr)
                burst = rng.standard_normal(n_b) * np.hanning(n_b)
                chunks.append(burst.astype(np.float32) * 0.35)
            elif ch in _VOICED_CONS:
                n_b = int(0.035 * sr)
                hum = np.sin(2 * np.pi * f0_base * np.arange(n_b) / sr) * np.hanning(n_b)
                chunks.append(hum.astype(np.float32) * 0.25)
            chunks.append(src.astype(np.float32) * 0.55)
            chunks.append(np.zeros(int(0.025 * sr), dtype=np.float32))
    if not chunks:
        return np.zeros(int(0.3 * sr), dtype=np.float32)
    y = np.concatenate(chunks)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1e-9:
        y = y * (0.85 / peak)
    return y.astype(np.float32)


# ---------------------------------------------------------------------------
# edge_tts fetch with cache + circuit breaker
# ---------------------------------------------------------------------------


class EdgeTTSClient:
    """Async edge-tts fetcher with MP3 cache and a 2-failure circuit breaker."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.consecutive_failures = 0
        self.offline = False
        self.total_ok = 0
        self.total_fail = 0

    async def _list_voices(self) -> set[str]:
        import edge_tts

        try:
            voices = await edge_tts.list_voices()
            return {v["ShortName"] for v in voices}
        except Exception:
            return set()

    async def _fetch_one(self, text: str, voice: str, rate: str, pitch: str) -> bytes | None:
        import edge_tts

        key = hashlib.sha256(f"{voice}|{rate}|{pitch}|{text}".encode("utf-8")).hexdigest()[:24]
        cache_path = self.cache_dir / f"tts_{key}.mp3"
        if cache_path.exists() and cache_path.stat().st_size > 500:
            return cache_path.read_bytes()
        kwargs = dict(rate=rate, pitch=pitch, connect_timeout=8, receive_timeout=20)
        for attempt in range(2):
            try:
                try:
                    comm = edge_tts.Communicate(text, voice, **kwargs)
                except TypeError:
                    comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
                mp3 = bytearray()
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        mp3.extend(chunk["data"])
                if len(mp3) > 500:
                    cache_path.write_bytes(bytes(mp3))
                    return bytes(mp3)
            except Exception as exc:  # noqa: BLE001
                print(f"  edge_tts attempt {attempt + 1}/2 failed: {type(exc).__name__}: {exc}")
                await asyncio.sleep(1.0)
        return None

    def fetch(self, text: str, voice: str, rate: str, pitch: str) -> bytes | None:
        """Synchronous wrapper. Returns MP3 bytes or None (also triggers breaker)."""
        if self.offline:
            return None
        # This is only called from synchronous build code (no running loop here);
        # asyncio.run is the correct single entry point.
        result = asyncio.run(self._fetch_one(text, voice, rate, pitch))
        if result is None:
            self.total_fail += 1
            self.consecutive_failures += 1
            if self.consecutive_failures >= 2:
                self.offline = True
                print("!! circuit breaker OPEN: edge_tts failed 2x in a row -> offline fallback")
        else:
            self.total_ok += 1
            self.consecutive_failures = 0
        return result


def decode_mp3_to_wav(mp3_bytes: bytes, wav_path: Path) -> bool:
    """MP3 bytes -> PCM16 16 kHz mono WAV via soundfile (MP3 decode verified)."""
    import io

    import soundfile as sf

    try:
        data, sr = sf.read(io.BytesIO(mp3_bytes), dtype="float32", always_2d=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  soundfile decode failed: {exc}")
        return False
    from scipy import signal as _sig
    import math

    mono = data.mean(axis=1).astype(np.float32)
    if sr != SR:
        g = math.gcd(SR, int(sr))
        mono = _sig.resample_poly(mono.astype(np.float64), SR // g, int(sr) // g).astype(np.float32)
    save_wav(wav_path, mono, SR)
    return True


# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------


def build() -> None:
    t0 = time.time()
    for sub in ("train", "val", "test"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    client = EdgeTTSClient(CACHE_DIR)
    # probe network once
    try:
        available = asyncio.run(client._list_voices())
    except Exception:  # noqa: BLE001
        available = set()
    usable_voices = [v for v in VOICES if v in available] if available else []
    if not usable_voices:
        print("edge_tts voices unavailable -> synthetic_fallback for ALL data")
        client.offline = True
    else:
        print(f"edge_tts OK, usable vi-VN voices: {usable_voices}")

    entries: list[dict] = []
    word_items = list(ASR_VOCAB.items())  # (ASCII slug, Vietnamese word)

    def synth_file(text: str, wav_path: Path, voice: str, rate: str, pitch: str,
                   voice_idx: int, seed_extra: str = "") -> str | None:
        """Returns 'edge_tts' | 'synthetic_fallback' | None (hard failure)."""
        mp3 = client.fetch(text, voice, rate, pitch)
        if mp3 is not None and decode_mp3_to_wav(mp3, wav_path):
            return "edge_tts"
        # offline formant fallback — seed includes text+voice+rate+pitch+group so
        # NO two (split, group) combinations share identical bytes (anti-leakage)
        from common.vi_text import normalize_text_for_tts

        words_list = normalize_text_for_tts(text)
        seed = _stable_seed("|".join([text, voice, rate, pitch, seed_extra]))
        sig = formant_synthesize_words(words_list, SR, voice_idx, seed=seed, rate=rate, pitch=pitch)
        save_wav(wav_path, sig, SR)
        return "synthetic_fallback"

    # ---- isolated words: split assigned per (word, voice) BEFORE augment ----
    rng_test = np.random.default_rng(987654321)  # separate seed for test_noisy
    for wi, (slug, vi_word) in enumerate(word_items):
        for vi, voice in enumerate(usable_voices or VOICES):
            voice_idx = vi % 2
            group_order = [(wi + vi + g) % 3 for g in range(3)]  # rotation keeps 1 group/split
            split_of_group = {group_order[0]: "train", group_order[1]: "val", group_order[2]: "test"}
            for gi, (rate, pitch) in enumerate(RATE_PITCH_GROUPS):
                split = split_of_group[gi]
                fid = f"w_{slug}_{vi}_g{gi}"
                wav_path = OUT_DIR / split / f"{fid}.wav"
                src = synth_file(vi_word, wav_path, voice, rate, pitch, voice_idx,
                                 seed_extra=f"group{gi}|split{split}")
                if src is None:  # pragma: no cover
                    continue
                entries.append({
                    "id": fid, "path": str(wav_path.relative_to(OUT_DIR)),
                    "slug": slug, "text": vi_word,
                    "words": [vi_word], "type": "word", "voice": voice,
                    "rate": rate, "pitch": pitch, "snr_db": None, "split": split, "source": src,
                })

                if split == "train":
                    sig, sr = load_audio(wav_path, SR)
                    for snr_db in (15.0, 20.0):
                        # seed separated per (snr_db, voice, group) — never shared
                        nseed = _stable_seed(f"noise|{snr_db}|{voice}|g{gi}|{slug}")
                        noisy = add_noise_snr(sig, snr_db, np.random.default_rng(nseed))
                        nid = f"{fid}_snr{int(snr_db)}"
                        npath = OUT_DIR / "train" / f"{nid}.wav"
                        save_wav(npath, noisy, SR)
                        entries.append({
                            "id": nid, "path": str(npath.relative_to(OUT_DIR)),
                            "slug": slug, "text": vi_word,
                            "words": [vi_word], "type": "word", "voice": voice,
                            "rate": rate, "pitch": pitch, "snr_db": snr_db, "split": "train", "source": src,
                        })
                    for gain in (0.8, 1.2):
                        gid = f"{fid}_g{int(gain * 10)}"
                        gpath = OUT_DIR / "train" / f"{gid}.wav"
                        save_wav(gpath, np.clip(sig * gain, -1.0, 1.0), SR)
                        entries.append({
                            "id": gid, "path": str(gpath.relative_to(OUT_DIR)),
                            "slug": slug, "text": vi_word,
                            "words": [vi_word], "type": "word", "voice": voice,
                            "rate": rate, "pitch": pitch, "snr_db": None, "split": "train", "source": src,
                        })
                elif split == "test":
                    sig, sr = load_audio(wav_path, SR)
                    snr_db = 15.0 if gi == 1 else 20.0
                    noisy = add_noise_snr(sig, snr_db, rng_test)  # SEPARATE seed
                    nid = f"{fid}_noisy"
                    npath = OUT_DIR / "test" / f"{nid}.wav"
                    save_wav(npath, noisy, SR)
                    entries.append({
                        "id": nid, "path": str(npath.relative_to(OUT_DIR)),
                        "slug": slug, "text": vi_word,
                        "words": [vi_word], "type": "word", "voice": voice,
                        "rate": rate, "pitch": pitch, "snr_db": snr_db, "split": "test_noisy", "source": src,
                    })

    # ---- connected phrases: template-level split (unseen) ----
    phrase_voices = usable_voices or VOICES
    for pi, (split, text) in enumerate(PHRASE_TEMPLATES):
        voice = phrase_voices[pi % max(1, len(phrase_voices))]
        voice_idx = pi % 2
        fid = f"p_{pi:02d}"
        wav_path = OUT_DIR / split / f"{fid}.wav"
        src = synth_file(text, wav_path, voice, "+0%", "+0Hz", voice_idx,
                         seed_extra=f"p{pi}|split{split}")
        if src is None:  # pragma: no cover
            continue
        from common.vi_text import normalize_text_for_tts

        entries.append({
            "id": fid, "path": str(wav_path.relative_to(OUT_DIR)),
            "slug": fid, "text": text,
            "words": normalize_text_for_tts(text), "type": "phrase", "voice": voice,
            "rate": "+0%", "pitch": "+0Hz", "snr_db": None, "split": split, "source": src,
        })

    sources_used = sorted({e["source"] for e in entries})
    # cross-voice is only claimable with >= 2 REAL edge_tts voices that actually
    # produced enough samples in BOTH train and test
    real_voices = [v for v in (usable_voices or [])]
    cross_ok = False
    if len(real_voices) >= 2:
        for v in real_voices:
            n_train = sum(1 for e in entries if e["split"] == "train" and e["voice"] == v and e["source"] == "edge_tts")
            n_test = sum(1 for e in entries if e["split"] == "test" and e["voice"] == v and e["source"] == "edge_tts")
            if n_train >= 10 and n_test >= 5:
                cross_ok = True
                break
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": sources_used[0] if len(sources_used) == 1 else "mixed",
        "sources_used": sources_used,
        "voices": usable_voices or VOICES,
        "sr": SR,
        "cross_voice_available": cross_ok,
        "splits": {
            "train": [e["id"] for e in entries if e["split"] == "train"],
            "val": [e["id"] for e in entries if e["split"] == "val"],
            "test": [e["id"] for e in entries if e["split"] == "test"],
            "test_noisy": [e["id"] for e in entries if e["split"] == "test_noisy"],
        },
        "entries": entries,
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    counts: dict[str, int] = {}
    for e in entries:
        counts[e["split"]] = counts.get(e["split"], 0) + 1
    print(f"dataset written: {len(entries)} utterances in {time.time() - t0:.1f}s")
    print(f"source(s): {sources_used} | edge_tts ok={client.total_ok} fail={client.total_fail}")
    for k in ("train", "val", "test", "test_noisy"):
        print(f"  {k}: {counts.get(k, 0)}")


if __name__ == "__main__":
    build()
