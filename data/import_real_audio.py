"""Import real human voice WAVs into `data/real_voice/` — 100% no-AI pipeline.

Reads user-recorded or user-provided `.wav` files, infers the vocabulary slug
(longest-prefix match with delimiter boundary check), dedups identical content
by SHA-256 of the normalized PCM16 16 kHz mono signal, and splits train/val/test
deterministically per slug so NO identical recording ever leaks across splits.

Target layout (100% ASCII paths):
    data/real_voice/
      raw/<speaker>/<slug>/<slug>_<YYYYMMDD_HHMMSS_fff>.wav   # untouched original takes
      train/<slug>_<idx:03d>.wav                    # split outputs (rewritten)
      val/<slug>_<idx:03d>.wav
      test/<slug>_<idx:03d>.wav
      manifest.json                                 # same schema as build_dataset
      tmp/                                          # GUI scratch (never imported)

Strict no-AI: this module NEVER imports `edge_tts` or `data.build_dataset`, and
never synthesizes or modifies speech content. Source labels stay "real_voice".

Usage:
    python -m data.import_real_audio --src <dir> [--out data/real_voice]
                                     [--seed 42] [--copy-to-raw] [--json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.audio_io import TARGET_SR, load_audio, save_wav, to_pcm16_bytes  # noqa: E402
from common.vi_text import ALL_WORDS, ASR_VOCAB, MINIMAL_VOICE_VOCAB  # noqa: E402

REAL_DATA_DIR = ROOT / "data" / "real_voice"
MIN_DURATION_S = 0.15
MIN_RMS = 1e-4
SPEAKERS = ("speaker_01", "speaker_02")
SPLIT_DIRS = ("train", "val", "test")

DIGIT_SLUGS = ["khong", "mot", "hai", "ba", "bon", "nam", "sau", "bay", "tam", "chin"]
_ALL_SLUGS = sorted(ASR_VOCAB.keys())


def _stable_seed(text: str) -> int:
    """Process-independent deterministic seed (hash() is salted per process)."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def infer_slug_from_path(path: str | Path, src_root: str | Path,
                         vocab: dict[str, str] = ASR_VOCAB) -> str | None:
    """Infer the vocab slug for a WAV file (never guesses across vocabs).

    1. Immediate parent directory named exactly like a slug (`<src>/khong/*.wav`).
    2. Flat filename with longest-prefix match over the vocab, requiring the
       next character to be a delimiter (`_`, `-`, `.`) or end of stem, so
       `muoi_10_01.wav` -> `muoi_10` (NOT `muoi`) and `mot_sac_02.wav` ->
       `mot_sac` (NOT `mot`).
    Anti-collision: when the parent folder or the longest matching slug belongs
    to ALL_WORDS but not to `vocab` (e.g. `tu_from` vs ASR_VOCAB's `tu`),
    return None instead of guessing a shorter in-vocab slug.
    Returns None for files that match no slug.
    """
    p = Path(path)
    parent = p.parent.name.strip().lower()
    if parent in vocab:
        return parent
    if parent in ALL_WORDS and parent not in vocab:
        return None
    stem = p.stem.strip().lower()
    for slug in sorted(set(vocab) | set(ALL_WORDS), key=len, reverse=True):
        if stem.startswith(slug):
            nxt = stem[len(slug):len(slug) + 1]
            if nxt == "" or nxt in ("_", "-", "."):
                return slug if slug in vocab else None
    return None


def _pcm16_sha256(sig: np.ndarray) -> str:
    return hashlib.sha256(to_pcm16_bytes(sig)).hexdigest()


def _iter_source_wavs(src: Path, out: Path) -> list[Path]:
    """All .wav under src, excluding the importer's own split/tmp outputs."""
    skip_roots = [out / d for d in (*SPLIT_DIRS, "tmp")]
    skip = {r.resolve() for r in skip_roots}
    files: list[Path] = []
    for p in sorted(src.rglob("*")):
        if not p.is_file() or p.suffix.lower() != ".wav":
            continue
        try:
            rp = p.resolve()
        except OSError:
            continue
        if any(rp == s or s in rp.parents for s in skip):
            continue
        files.append(p)
    return files


def _split_sizes(n: int) -> tuple[int, int, list[str]]:
    """Deterministic anti-leakage split sizes for one slug with n samples.

    Returns (n_test, n_val, warnings); train gets the remainder.
    """
    if n >= 6:
        return max(1, round(n * 0.2)), max(1, round(n * 0.15)), []
    if n >= 3:
        return 1, 1, []
    if n == 2:
        return 0, 1, ["slug has only 2 samples -> 1 train / 1 val, no test sample"]
    return 0, 0, ["slug has only 1 sample -> train only, no val/test sample"]


def _raw_content_hashes(raw: Path) -> set[str]:
    """PCM16-16kHz content hashes of takes already archived under raw/.

    Dedups re-imports consistently with `seen_content` (independent of WAV
    container bytes), so a re-encoded copy of an archived take is not re-copied.
    """
    hashes: set[str] = set()
    if not raw.exists():
        return hashes
    for p in raw.rglob("*.wav"):
        try:
            sig, _sr = load_audio(p.read_bytes(), TARGET_SR)
        except Exception:  # noqa: BLE001
            continue
        hashes.add(_pcm16_sha256(sig))
    return hashes


def import_real_audio(src_dir: str | Path, out_dir: str | Path = REAL_DATA_DIR,
                      seed: int = 42, copy_to_raw: bool = False, speaker: str | None = None,
                      require_scope: str | None = None, minimum: int = 3) -> dict:
    """Import a folder of real-voice WAVs into out_dir with anti-leakage split.

    - Reads every source file via read_bytes() -> load_audio (safe for Vietnamese
      paths on Windows; nothing is passed to native C libraries).
    - Skips (records in `skipped`) unreadable, < 0.15 s or near-silent files.
    - Dedups identical PCM16 content (hash) keeping one representative.
    - Splits per slug deterministically with `seed`; rewrites ONLY the .wav files
      inside train/, val/, test/ (raw/ is never touched or deleted).
    - copy_to_raw=True also archives each new (hash-unseen) file under
      raw/<speaker>/<slug>/ so GUI counters and the Train step can reuse them.
    """
    src = Path(src_dir)
    out = Path(out_dir)
    if not src.exists():
        raise FileNotFoundError(f"source dir not found: {src}")

    for d in (*SPLIT_DIRS, "raw", "tmp"):
        (out / d).mkdir(parents=True, exist_ok=True)

    raw_hash_seen = _raw_content_hashes(out / "raw") if copy_to_raw else set()

    # ---- scan + validate + dedup -------------------------------------------------
    if speaker and speaker not in SPEAKERS:
        raise ValueError("Unknown speaker")
    per_slug: dict[tuple[str, str], list[dict]] = {}
    skipped: list[dict] = []
    duplicates_removed = 0
    seen_content: dict[str, str] = {}  # pcm16 hash -> first source name
    for p in _iter_source_wavs(src, out):
        slug = infer_slug_from_path(p, src)
        if slug is None:
            skipped.append({"file": p.name, "reason": "no vocab slug matched"})
            continue
        try:
            raw_bytes = p.read_bytes()
            sig, sr = load_audio(raw_bytes, TARGET_SR)
        except Exception as exc:  # noqa: BLE001
            skipped.append({"file": p.name, "reason": f"unreadable: {type(exc).__name__}: {exc}"})
            continue
        dur = sig.size / float(TARGET_SR)
        rms = float(np.sqrt(np.mean(sig.astype(np.float64) ** 2))) if sig.size else 0.0
        if dur < MIN_DURATION_S:
            skipped.append({"file": p.name, "reason": f"too short: {dur:.3f}s < {MIN_DURATION_S}s"})
            continue
        if rms < MIN_RMS:
            skipped.append({"file": p.name, "reason": f"near-silent: rms={rms:.2e}"})
            continue
        content_hash = _pcm16_sha256(sig)
        if content_hash in seen_content:
            duplicates_removed += 1
            skipped.append({"file": p.name,
                            "reason": f"duplicate of {seen_content[content_hash]} (sha256 match)"})
            continue
        seen_content[content_hash] = p.name
        voice = next((part for part in p.relative_to(src).parts[:-1] if part in SPEAKERS),
                     src.name if src.name in SPEAKERS else speaker or "real_human")
        if require_scope and voice not in SPEAKERS:
            raise ValueError(f"Thiếu thư mục người thu cho {p}")
        per_slug.setdefault((slug, voice), []).append({
            "path": p, "sig": sig, "raw_bytes": raw_bytes,
            "content_hash": content_hash,
        })

    # ---- copy to raw (hash-deduped, timestamped names) ---------------------------
    copied_to_raw = 0
    if copy_to_raw:
        now = datetime.now()
        ts_base = f"{now:%Y%m%d_%H%M%S}_{now.microsecond // 1000:03d}"  # ms: no same-second clash
        for slug, voice in sorted(per_slug):
            rdir = out / "raw" / (voice if voice in SPEAKERS else "") / slug
            rdir.mkdir(parents=True, exist_ok=True)
            for i, item in enumerate(per_slug[slug, voice]):
                if item["content_hash"] in raw_hash_seen:
                    continue  # identical normalized content already archived
                fpath = rdir / f"{slug}_{ts_base}_{i:03d}.wav"
                suffix = 1
                while fpath.exists():  # never overwrite an existing take
                    fpath = rdir / f"{slug}_{ts_base}_{i:03d}_{suffix}.wav"
                    suffix += 1
                fpath.write_bytes(item["raw_bytes"])
                raw_hash_seen.add(item["content_hash"])
                copied_to_raw += 1

    if require_scope:
        for person in SPEAKERS:
            counts = {word: len(items) for (word, v), items in per_slug.items() if v == person}
            ready, missing, _ = check_training_readiness(counts, require_scope, minimum)
            if not ready:
                raise ValueError(f"{person}: thiếu mẫu hợp lệ sau lọc trùng: {missing}")

    # ---- clear ONLY old split wavs (raw/ untouched) -------------------------------
    for d in SPLIT_DIRS:
        for old in (out / d).glob("*.wav"):
            try:
                old.unlink()
            except OSError:
                pass

    # ---- deterministic split + write ---------------------------------------------
    entries: list[dict] = []
    split_ids: dict[str, list[str]] = {d: [] for d in (*SPLIT_DIRS, "test_noisy")}
    counts_by_slug: dict[str, int] = {}
    warnings: list[str] = []

    for slug, voice in sorted(per_slug):
        items = sorted(per_slug[slug, voice], key=lambda it: (it["path"].name, str(it["path"])))
        n = len(items)
        counts_by_slug[slug] = counts_by_slug.get(slug, 0) + n
        n_test, n_val, w = _split_sizes(n)
        warnings.extend(f"{slug}: {msg}" for msg in w)
        rng = random.Random(_stable_seed(f"{seed}|{slug}"))
        order = list(range(n))
        rng.shuffle(order)
        prefix = f"{voice}_{slug}" if voice in SPEAKERS else slug
        assign: list[str] = ["train"] * n
        for j in range(n_test):
            assign[order[j]] = "test"
        for j in range(n_val):
            assign[order[n_test + j]] = "val"
        counters = {"train": 0, "val": 0, "test": 0}
        for item, split in zip(items, assign):
            counters[split] += 1
            fname = f"{prefix}_{counters[split]:03d}.wav"
            rel = str(Path(split) / fname)
            save_wav(out / rel, item["sig"], TARGET_SR)
            eid = f"{split}_{prefix}_{counters[split]:03d}"
            split_ids[split].append(eid)
            entries.append({
                "id": eid,
                "path": rel,
                "slug": slug,
                "text": ASR_VOCAB[slug],
                "words": [ASR_VOCAB[slug]],
                "type": "word",
                "voice": voice,
                "rate": "natural",
                "pitch": "natural",
                "snr_db": None,
                "split": split,
                "source": "real_voice",
                "sha256": item["content_hash"],
            })

    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "source": "real_voice",
        "sources_used": ["real_voice"],
        "voices": sorted({e["voice"] for e in entries}),
        "sr": TARGET_SR,
        "cross_voice_available": False,
        "splits": {
            "train": split_ids["train"],
            "val": split_ids["val"],
            "test": split_ids["test"],
            "test_noisy": split_ids["test_noisy"],
        },
        "entries": entries,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    summary = {
        "out_dir": str(out),
        "source": "real_voice",
        "counts_by_slug": counts_by_slug,
        "splits": {"train": len(split_ids["train"]), "val": len(split_ids["val"]),
                   "test": len(split_ids["test"]), "test_noisy": 0},
        "duplicates_removed": duplicates_removed,
        "copied_to_raw": copied_to_raw,
        "skipped": skipped,
        "warnings": warnings,
        "manifest_path": str(manifest_path),
    }
    print(f"import_real_audio: {len(entries)} samples from {src} -> {out}")
    print(f"  splits: {summary['splits']} | duplicates_removed={duplicates_removed} "
          f"| copied_to_raw={copied_to_raw} | skipped={len(skipped)}")
    return summary


def count_raw_samples(raw_dir: str | Path = REAL_DATA_DIR / "raw") -> dict[str, int]:
    """Count recorded raw samples per slug (supports raw/<speaker>/<slug>/ and flat raw/)."""
    raw = Path(raw_dir)
    counts: dict[str, int] = {}
    if not raw.exists():
        return counts
    for p in raw.rglob("*.wav"):
        slug = infer_slug_from_path(p, raw)
        if slug is not None:
            counts[slug] = counts.get(slug, 0) + 1
    return counts


def check_training_readiness(counts: dict[str, int], scope: str = "digits",
                             min_per_word: int = 3) -> tuple[bool, list[tuple[str, int, int]], list[str]]:
    """Verify every target slug has >= min_per_word raw samples.

    scope="digits" -> the 10 digit slugs; scope="minimal" -> the 22 minimal
    real-voice words (MINIMAL_VOICE_VOCAB); scope="all" -> all 25 ASR_VOCAB slugs.
    Returns (ready, missing[(slug, have, need)], warnings).
    """
    if scope == "digits":
        slugs = DIGIT_SLUGS
    elif scope == "minimal":
        slugs = list(MINIMAL_VOICE_VOCAB.keys())
    else:
        slugs = _ALL_SLUGS
    missing: list[tuple[str, int, int]] = []
    warnings: list[str] = []
    for s in slugs:
        have = int(counts.get(s, 0))
        if have < min_per_word:
            missing.append((s, have, min_per_word))
            warnings.append(f"{s}: {have}/{min_per_word} mau (thieu)")
    return (len(missing) == 0), missing, warnings


def main() -> None:
    ap = argparse.ArgumentParser(description="Import real-voice WAVs (no AI) into data/real_voice")
    ap.add_argument("--src", required=True, help="folder containing real .wav recordings")
    ap.add_argument("--out", default=str(REAL_DATA_DIR), help="output dataset dir (default data/real_voice)")
    ap.add_argument("--seed", type=int, default=42, help="deterministic split seed (default 42)")
    ap.add_argument("--copy-to-raw", action="store_true", help="also archive new files under raw/<speaker>/<slug>/")
    ap.add_argument("--json", action="store_true", help="print machine-readable JSON summary")
    ap.add_argument("--require-scope", choices=["minimal", "digits", "all"])
    ap.add_argument("--minimum", type=int, default=3)
    args = ap.parse_args()

    summary = import_real_audio(args.src, args.out, seed=args.seed, copy_to_raw=args.copy_to_raw,
                                require_scope=args.require_scope, minimum=max(3, args.minimum))
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=1))
    else:
        for slug in sorted(summary["counts_by_slug"]):
            print(f"  {slug}: {summary['counts_by_slug'][slug]}")
        for s in summary["warnings"]:
            print(f"  WARN {s}")
        for sk in summary["skipped"]:
            print(f"  SKIP {sk['file']}: {sk['reason']}")


if __name__ == "__main__":
    main()
