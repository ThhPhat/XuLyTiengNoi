"""Mode 2 — Vietnamese TTS from text using the LPC+Pitch unit bank.

Text is normalized with common.vi_text.normalize_text_for_tts (numbers,
money, bank codes). Unit parameter sequences are concatenated with a 1-2 frame
Hann crossfade, a 40 ms pause between phrases/numbers, and the ORIGINAL F0
contour per unit (keeps Vietnamese tones). OOV words go to meta["oov_words"]
and are skipped safely.

Usage:
    python -m tts.synthesize --text "Đã nhận được một trăm hai mươi nghìn đồng" --out tts/outputs/demo_tts.wav
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.audio_io import load_audio, save_wav  # noqa: E402
from common.vi_text import normalize_text_for_tts  # noqa: E402
from tts.vocoder import synthesize_from_params  # noqa: E402

DEFAULT_BANK = ROOT / "data" / "tts_bank" / "vi_lpc_bank.npz"
PAUSE_FRAMES = 4  # 4 frames x 10 ms = 40 ms inter-unit pause
XFADE_FRAMES = 2  # 1-2 frame crossfade
BANK_META_KEYS = {"sr", "order", "hop_ms", "win_ms"}  # npz namespace shared with units


def _concat_unit_params(
    units: list[tuple[str, dict]], bank_arrays: dict, hop_ms: float = 10.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Concatenate (lpc, f0, voiced, gain) across units with pauses + REAL fades.

    A true fade-out (gain 1->0) is applied at the tail and fade-in (0->1) at the
    head of every unit, with exact cursor tracking of each unit span — this
    removes boundary clicks without flattening anything else.

    Returns (lpc, f0, voiced, gain, oov_words).
    """
    oov: list[str] = []
    if not units:
        return (np.zeros((1, 15), np.float64), np.zeros(1), np.zeros(1, bool),
                np.zeros(1), oov)

    lpc_all: list[np.ndarray] = []
    f0_all: list[np.ndarray] = []
    v_all: list[np.ndarray] = []
    g_all: list[np.ndarray] = []
    unit_spans: list[tuple[int, int]] = []  # (start_frame, length) per unit
    cursor = 0
    pause_lpc = None
    for i, (_w, params) in enumerate(units):
        seg_l = params["lpc"]
        seg_f = params["f0"]
        seg_v = params["voiced"]
        seg_g = params["gain"]
        if pause_lpc is None:
            pause_lpc = np.repeat(seg_l[-1:].copy(), PAUSE_FRAMES, axis=0)
        lpc_all.append(seg_l)
        f0_all.append(seg_f)
        v_all.append(seg_v)
        g_all.append(seg_g)
        unit_spans.append((cursor, seg_f.size))
        cursor += seg_f.size
        if i < len(units) - 1:
            lpc_all.append(pause_lpc)
            f0_all.append(np.zeros(PAUSE_FRAMES))
            v_all.append(np.zeros(PAUSE_FRAMES, dtype=bool))
            g_all.append(np.zeros(PAUSE_FRAMES))
            cursor += PAUSE_FRAMES
    lpc = np.concatenate(lpc_all, axis=0)
    f0 = np.concatenate(f0_all)
    voiced = np.concatenate(v_all)
    gain = np.concatenate(g_all)

    # real boundary fades on the gain envelope
    for start, length in unit_spans:
        xf = min(XFADE_FRAMES, max(1, length // 2))
        if start > 0:
            gain[start : start + xf] *= np.linspace(0.0, 1.0, xf)  # fade-in
        end = start + length
        if end < cursor:
            gain[end - xf : end] *= np.linspace(1.0, 0.0, xf)  # fade-out
    return lpc, f0, voiced, gain, oov


def synthesize_vietnamese_text(
    text: str,
    bank_path: str | Path = DEFAULT_BANK,
    pitch_scale: float = 1.0,
    rate_scale: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Text -> (float32 signal @16 kHz, meta dict). OOV-safe, never crashes."""
    bank_path = Path(bank_path)
    meta: dict = {"text": text, "oov_words": [], "units_used": [], "source": None}
    if not bank_path.exists():
        meta["error"] = f"bank missing: {bank_path} (run python -m tts.build_unit_bank)"
        return np.zeros(int(0.3 * 16000), dtype=np.float32), meta
    data = np.load(bank_path, allow_pickle=False)
    # prefer <bank_stem>.json (e.g. vi_lpc_bank_real.json) next to the bank;
    # fall back to the legacy vi_lpc_bank.json for the original default bank
    jpath = bank_path.with_suffix(".json")
    if not jpath.exists() and bank_path.name == "vi_lpc_bank.npz":
        # legacy fallback ONLY for the original default bank, never custom banks
        jpath = bank_path.with_name("vi_lpc_bank.json")
    if jpath.exists():
        meta["source"] = json.loads(jpath.read_text(encoding="utf-8")).get("source")

    words = normalize_text_for_tts(text)
    units = []
    sr = int(data["sr"]) if "sr" in data else 16000
    hop_ms = float(data["hop_ms"]) if "hop_ms" in data else 10.0
    for w in words:
        slug = w
        if slug not in data or slug in BANK_META_KEYS:
            from common.vi_text import slug_for_word

            s2 = slug_for_word(w)
            slug = s2 if s2 and s2 in data and s2 not in BANK_META_KEYS else None
        if slug is None:
            meta["oov_words"].append(w)
            continue
        params = {
            "lpc": np.asarray(data[slug], dtype=np.float64),
            "f0": np.asarray(data[f"{slug}__f0"], dtype=np.float64),
            "voiced": np.asarray(data[f"{slug}__voiced"], dtype=bool),
            "gain": np.asarray(data[f"{slug}__gain"], dtype=np.float64),
        }
        units.append((w, params))
        meta["units_used"].append(w)
    if not units:
        meta["error"] = "no in-vocabulary units found"
        return np.zeros(int(0.3 * sr), dtype=np.float32), meta

    lpc, f0, voiced, gain, _oov = _concat_unit_params(units, data, hop_ms)
    y = synthesize_from_params(lpc, f0, voiced, gain, sr=sr, hop_ms=hop_ms,
                               pitch_scale=pitch_scale, rate_scale=rate_scale, seed=42)
    y = np.nan_to_num(y)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.95:
        y *= 0.95 / peak
    meta["duration_s"] = round(y.size / sr, 3)
    meta["oov_words"] = sorted(set(meta["oov_words"]))
    return y.astype(np.float32), meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", default="tts/outputs/demo_tts.wav")
    ap.add_argument("--pitch", type=float, default=1.0)
    ap.add_argument("--rate", type=float, default=1.0)
    args = ap.parse_args()

    y, meta = synthesize_vietnamese_text(args.text, DEFAULT_BANK, args.pitch, args.rate)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    save_wav(out, y, 16000)
    print(json.dumps(meta, ensure_ascii=False))
    print(f"written: {out} ({y.size} samples, {meta.get('duration_s', '?')} s, oov={meta.get('oov_words')})")


if __name__ == "__main__":
    main()
