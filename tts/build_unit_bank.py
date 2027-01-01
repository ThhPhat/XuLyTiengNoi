"""Build the Vietnamese LPC+Pitch unit bank — parameters ONLY (no raw WAV).

Two mutually exclusive modes:

1. Default (online): units for every word in ASR_VOCAB | TTS_EXTRA_WORDS
   (~61 units). Preferred voice vi-VN-HoaiMyNeural (female, clear for bank
   announcements) via edge_tts; deterministic formant fallback when offline.
   Each unit is analyzed with tts.lpc_core + tts.pitch_vuv and stored as
   (lpc_coeffs, f0, voiced, gain) in data/tts_bank/vi_lpc_bank.npz plus
   metadata vi_lpc_bank.json.

2. Real-voice (--from-dir, strict no-AI): analyze REAL human WAV recordings
   only. The edge_tts / formant_synthesize_words imports live inside the
   online branch — the --from-dir branch NEVER imports or calls them. Picks
   one best representative take per slug, writes the bank + metadata JSON
   (source "real_voice", honest missing_slugs list).

Usage:
    python -m tts.build_unit_bank                          # online mode
    python -m tts.build_unit_bank --from-dir data/real_voice/raw \
        --out data/tts_bank/vi_lpc_bank_real.npz           # real-voice, no AI
"""

from __future__ import annotations

import argparse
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

from common.vi_text import ALL_WORDS, ASR_VOCAB, TTS_EXTRA_WORDS  # noqa: E402
from tts.resynthesize import analyze  # noqa: E402

BANK_DIR = ROOT / "data" / "tts_bank"
SR = 16000
PREFERRED_VOICE = "vi-VN-HoaiMyNeural"
MIN_TAKE_DURATION_S = 0.15
CLIP_THRESHOLD = 0.99


def _pick_representative(takes: list[dict]) -> dict:
    """Choose the best take: not clipped, RMS closest to the median (stable),
    deterministic tie-break by filename."""
    good = [t for t in takes if not t["clipped"]] or takes
    med = float(np.median([t["rms"] for t in good])) if good else 0.0
    return min(good, key=lambda t: (abs(np.log(t["rms"] + 1e-9) - np.log(med + 1e-9)), t["name"]))


def build_from_dir(src_dir: str | Path, out_npz: str | Path = BANK_DIR / "vi_lpc_bank.npz",
                   order: int = 14) -> dict:
    """Build a 100% real-voice unit bank from a folder of human WAV takes.

    STRICT NO-AI: never imports or calls edge_tts / formant_synthesize_words.
    Scans raw/<slug>/*.wav, train/<slug>_*.wav or flat <slug>_*.wav layouts via
    data.import_real_audio.infer_slug_from_path. Raises ValueError (no files
    written) when no valid take is found.
    """
    from common.audio_io import load_audio, trim_silence
    from data.import_real_audio import infer_slug_from_path

    src = Path(src_dir)
    out_path = Path(out_npz)
    from data.import_real_audio import SPEAKERS
    if any((src / name).is_dir() for name in SPEAKERS):
        raise ValueError("Chọn riêng raw/speaker_01 hoặc raw/speaker_02 để tạo một giọng.")
    wavs = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")
    by_slug: dict[str, list[dict]] = {}
    for p in wavs:
        # vocab=ALL_WORDS: scan all 61 slugs (25 ASR_VOCAB + 36 TTS_EXTRA_WORDS);
        # the old ASR_VOCAB default silently dropped the 36 extra words.
        slug = infer_slug_from_path(p, src, vocab=ALL_WORDS)
        if slug is None:
            continue
        try:
            sig, sr = load_audio(p.read_bytes(), SR)
        except Exception as exc:  # noqa: BLE001
            print(f"  skip unreadable {p.name}: {type(exc).__name__}: {exc}")
            continue
        dur = sig.size / float(SR)
        if dur < MIN_TAKE_DURATION_S:
            print(f"  skip too-short {p.name} ({dur:.2f}s)")
            continue
        peak = float(np.max(np.abs(sig))) if sig.size else 0.0
        rms = float(np.sqrt(np.mean(sig.astype(np.float64) ** 2))) if sig.size else 0.0
        if rms < 1e-4:
            print(f"  skip near-silent {p.name} (rms={rms:.2e})")
            continue
        by_slug.setdefault(slug, []).append({
            "path": p, "name": p.name, "sig": sig, "sr": sr,
            "dur": dur, "peak": peak, "rms": rms, "clipped": peak >= CLIP_THRESHOLD,
        })

    if not by_slug:
        raise ValueError(
            f"No valid real-voice WAV files found in {src} (need >= {MIN_TAKE_DURATION_S}s takes "
            f"matching ALL_WORDS slugs)"
        )

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, dict] = {}
    for i, slug in enumerate(sorted(by_slug.keys())):
        best = _pick_representative(by_slug[slug])
        sig = trim_silence(best["sig"], SR, top_db=35.0, pad_ms=40.0)
        params = analyze(sig, best["sr"], order)
        arrays[slug] = params["lpc_coeffs"].astype(np.float32)
        arrays[f"{slug}__f0"] = params["f0"].astype(np.float32)
        arrays[f"{slug}__voiced"] = params["voiced"]
        arrays[f"{slug}__gain"] = params["gain"].astype(np.float32)
        meta[slug] = {
            "word": ALL_WORDS.get(slug, slug),
            "source": "real_voice",
            "file": best["name"],
            "takes": len(by_slug[slug]),
            "frames": int(params["lpc_coeffs"].shape[0]),
            "order": order,
            "voiced_ratio": round(float(np.mean(params["voiced"])), 3),
            "mean_f0_hz": round(float(np.mean(params["f0"][params["voiced"]])) if params["voiced"].any() else 0.0, 1),
            "peak": round(best["peak"], 3),
        }
        print(f"  [{i + 1}/{len(by_slug)}] {slug} <- {best['name']} "
              f"({meta[slug]['frames']} frames, peak={best['peak']:.2f})")

    arrays["sr"] = np.int32(SR)
    arrays["order"] = np.int32(order)
    arrays["hop_ms"] = np.float32(10.0)
    arrays["win_ms"] = np.float32(25.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **arrays)

    missing_slugs = sorted(set(ASR_VOCAB.keys()) - set(meta.keys()))
    bank_meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "real_voice",
        "sources_used": ["real_voice"],
        "preferred_voice": src.name if src.name in SPEAKERS else None,
        "sr": SR, "order": order, "hop_ms": 10.0, "win_ms": 25.0,
        "n_units": len(meta),
        "missing_slugs": missing_slugs,
        "missing_tts_extra_slugs": sorted(set(TTS_EXTRA_WORDS.keys()) - set(meta.keys())),
        "units": meta,
    }
    out_path.with_suffix(".json").write_text(
        json.dumps(bank_meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"real-voice bank written: {out_path} ({out_path.stat().st_size:,} bytes), "
          f"{len(meta)} units, missing_slugs={len(missing_slugs)}")
    return bank_meta


def build_online(out_npz: Path, order: int = 14) -> dict:
    """Original edge_tts pipeline (imports the AI/fallback helpers HERE only)."""
    # AI imports are intentionally LOCAL to this branch so `--from-dir` stays
    # strict no-AI even if these modules were broken/absent.
    from data.build_dataset import EdgeTTSClient, decode_mp3_to_wav, formant_synthesize_words  # noqa: F401

    import asyncio

    BANK_DIR.mkdir(parents=True, exist_ok=True)
    units = dict(ASR_VOCAB)
    units.update(TTS_EXTRA_WORDS)
    cache_dir = BANK_DIR / "cache"
    cache_dir.mkdir(exist_ok=True)

    client = EdgeTTSClient(cache_dir)
    try:
        available = asyncio.run(client._list_voices())
    except Exception:  # noqa: BLE001
        available = set()
    voice = PREFERRED_VOICE if PREFERRED_VOICE in available else (sorted(available)[0] if available else None)
    if voice is None:
        print("edge_tts unavailable -> deterministic formant fallback (source: synthetic_fallback)")
        client.offline = True

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, dict] = {}
    for i, (slug, word) in enumerate(sorted(units.items())):
        wav_tmp = cache_dir / f"u_{slug}.wav"
        if not client.offline:
            mp3 = client.fetch(word, voice, "+0%", "+0Hz")
            ok = mp3 is not None and decode_mp3_to_wav(mp3, wav_tmp)
        else:
            ok = False
        if ok:
            from common.audio_io import load_audio, trim_silence

            sig, sr = load_audio(wav_tmp, SR)
            # neural TTS pads silence; trim so concatenation is natural-length
            sig = trim_silence(sig, SR, top_db=35.0, pad_ms=40.0)
            source = "edge_tts"
        else:
            from data.build_dataset import _stable_seed

            sig = formant_synthesize_words(
                [word], SR, voice_idx=0, seed=_stable_seed(f"bank|{slug}|{word}|+0%|+0Hz"),
                rate="+0%", pitch="+0Hz",
            )
            sr = SR
            source = "synthetic_fallback"
        params = analyze(sig, sr, order)
        arrays[slug] = params["lpc_coeffs"].astype(np.float32)
        arrays[f"{slug}__f0"] = params["f0"].astype(np.float32)
        arrays[f"{slug}__voiced"] = params["voiced"]
        arrays[f"{slug}__gain"] = params["gain"].astype(np.float32)
        meta[slug] = {
            "word": word, "source": source, "frames": int(params["lpc_coeffs"].shape[0]),
            "order": order, "voiced_ratio": round(float(np.mean(params["voiced"])), 3),
            "mean_f0_hz": round(float(np.mean(params["f0"][params["voiced"]])) if params["voiced"].any() else 0.0, 1),
        }
        print(f"  [{i + 1}/{len(units)}] {slug} = '{word}' ({source}, {meta[slug]['frames']} frames)")

    np.savez(out_npz, **arrays)
    sources_used = sorted({m["source"] for m in meta.values()})
    bank_meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": sources_used[0] if len(sources_used) == 1 else "mixed",
        "sources_used": sources_used,
        "preferred_voice": voice,
        "sr": SR, "order": order, "hop_ms": 10.0, "win_ms": 25.0,
        "n_units": len(meta),
        "units": meta,
    }
    out_npz.with_suffix(".json").write_text(
        json.dumps(bank_meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return bank_meta


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Build the Vietnamese LPC+Pitch unit bank")
    ap.add_argument("--from-dir", default=None,
                    help="folder of real-voice WAVs -> strict no-AI real bank")
    ap.add_argument("--out", default=None, help="output .npz path (default data/tts_bank/vi_lpc_bank.npz)")
    ap.add_argument("--order", type=int, default=14, help="LPC order (default 14)")
    ap.add_argument("--no-ai", action="store_true",
                    help="forbid any AI synthesis; requires --from-dir")
    args = ap.parse_args()

    out_npz = Path(args.out) if args.out else (BANK_DIR / "vi_lpc_bank.npz")

    if args.from_dir:
        build_from_dir(args.from_dir, out_npz, order=args.order)
        print(f"done ({time.time() - t0:.1f}s)")
        return

    if args.no_ai:
        print("ERROR: --no-ai requires --from-dir <real-voice WAV folder>; "
              "the default online pipeline uses edge_tts/formant synthesis.")
        sys.exit(2)

    build_online(out_npz, order=args.order)
    print(f"bank written: {out_npz.name} ({out_npz.stat().st_size:,} bytes) "
          f"({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
