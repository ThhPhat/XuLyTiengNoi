"""CLI recognition of a single WAV file.

Usage:
    python -m asr.recognize --wav trial.wav --mode adapted [--json]
    python -m asr.recognize --wav trial.wav --mode hmm --top-k 3 --json
Modes: baseline | adapted | hmm | hybrid
Mic option: --mic (requires sounddevice or pyaudio; prints a clear message if absent).
`--models-dir` points at asr/models (default) or asr/models_real (real-voice retrain).
Top-k probabilities are RELATIVE softmax scores over the word scores — they are
NOT calibrated probabilities.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from asr.sphinx_decoder import MODELS_DIR, decode_file  # noqa: E402
from common.audio_io import load_audio, TARGET_SR  # noqa: E402
from common.vi_text import word_for_slug  # noqa: E402

SENTINEL = -1e17  # scores <= this are "no model" sentinels, excluded from softmax


def load_decoder_config(models_dir: Path = MODELS_DIR) -> dict:
    """Tuned decoder config (lw/wip/use_jsgf + hybrid alpha) from train_eval."""
    models_dir = Path(models_dir)
    cpath = models_dir / "decoder_config.json"
    if not cpath.exists():
        return {"adapted_config": {}, "hybrid_alpha": 0.5}
    data = json.loads(cpath.read_text(encoding="utf-8"))
    data.setdefault("adapted_config", {})
    data.setdefault("hybrid_alpha", 0.5)
    return data


def _softmax_top_k(scores: dict[str, float], k: int = 3) -> list[dict]:
    """Relative softmax over per-word scores -> top-k list (descending).

    Subtracts max(scores) before np.exp to avoid overflow/underflow. Entries
    with sentinel scores (no model) are excluded entirely; an empty or
    all-sentinel dict returns [].
    """
    if not scores:
        return []
    usable = {w: float(s) for w, s in scores.items() if float(s) > SENTINEL and math.isfinite(float(s))}
    if not usable:
        return []
    m = max(usable.values())
    exps = {w: math.exp(s - m) for w, s in usable.items()}
    total = sum(exps.values())
    ranked = sorted(usable.items(), key=lambda kv: kv[1], reverse=True)[: max(0, int(k))]
    return [
        {
            "slug": w,
            "word": word_for_slug(w) or w,
            "score": round(float(s), 3),
            "prob": round(float(exps[w] / total), 4),
        }
        for w, s in ranked
    ]


def recognize_hmm(wav: str | Path, models_dir: Path = MODELS_DIR, top_k: int = 3) -> dict:
    from asr import hmm_map

    models_dir = Path(models_dir)
    model_path = models_dir / "hmm_map.pkl"
    if not model_path.exists():
        return {"error": f"{models_dir.as_posix()}/hmm_map.pkl missing - run python -m asr.train_eval first"}
    model = hmm_map.load_model(model_path)
    sig, sr = load_audio(wav, TARGET_SR)
    feats = hmm_map.extract_mfcc(sig, sr)[:13, :].T.astype(np.float64)
    t0 = time.perf_counter()
    w, s = model.classify(feats)
    scores = {word: model.score_word(feats, word) for word in model.word_list}
    return {
        "text": w or "<none>",
        "word": word_for_slug(w) if w else None,
        "score": s,
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
        "mode": "hmm",
        "top_k": _softmax_top_k(scores, top_k),
        "prob_note": "relative softmax over log-likelihood (uncalibrated)",
    }


def recognize_hybrid(wav: str | Path, models_dir: Path = MODELS_DIR, top_k: int = 3) -> dict:
    from asr import hmm_map, mlp_rescorer

    models_dir = Path(models_dir)
    hmm_path = models_dir / "hmm_map.pkl"
    mlp_path = models_dir / "mlp_rescorer.pkl"
    if not (hmm_path.exists() and mlp_path.exists()):
        return {"error": f"{models_dir.as_posix()}/hmm_map.pkl / mlp_rescorer.pkl missing - run python -m asr.train_eval first"}
    model = hmm_map.load_model(hmm_path)
    rescorer = mlp_rescorer.MLPRescorer.load(mlp_path)
    conf = load_decoder_config(models_dir)
    alpha = conf["hybrid_alpha"]
    sig, sr = load_audio(wav, TARGET_SR)
    feats = hmm_map.extract_mfcc(sig, sr)[:13, :].T.astype(np.float64)
    t0 = time.perf_counter()
    hs = {w: model.score_word(feats, w) for w in model.word_list}
    all_scores = rescorer.hybrid_scores_all(hs, sig, alpha, sr)
    raw_w = max(all_scores, key=lambda k: all_scores[k]) if all_scores else ""
    w = rescorer.correct(raw_w)
    return {
        "text": w or "<none>",
        "word": word_for_slug(w) if w else None,
        "raw_text": raw_w or "<none>",
        "corrected": bool(w and raw_w and w != raw_w),
        "score": all_scores.get(w, -1e18),
        "alpha": alpha,
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
        "mode": "hybrid",
        "top_k": _softmax_top_k(all_scores, top_k),
        "prob_note": "relative softmax over z-scored hybrid scores (uncalibrated)",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Vietnamese isolated/phrase recognition")
    ap.add_argument("--wav", required=True, help="path to a 16 kHz (or resampled) WAV file")
    ap.add_argument("--mode", default="adapted", choices=["baseline", "adapted", "hmm", "hybrid"])
    ap.add_argument("--json", action="store_true", help="print machine-readable JSON")
    ap.add_argument("--mic", action="store_true", help="record from mic (needs sounddevice/pyaudio)")
    ap.add_argument("--models-dir", default=str(MODELS_DIR),
                    help="model dir with vi_bank_*.dict/.lm + hmm_map.pkl (default asr/models)")
    ap.add_argument("--top-k", type=int, default=3,
                    help="number of top candidates for hmm/hybrid (default 3)")
    args = ap.parse_args()
    models_dir = Path(args.models_dir)

    if args.mic:
        try:
            import sounddevice  # noqa: F401
            print("mic recording not implemented in this CLI build; use --wav instead")
        except Exception:
            print("mic capture unavailable: neither sounddevice nor pyaudio is installed; use --wav <file>")
        return

    wav = Path(args.wav)
    if not wav.exists():
        print(json.dumps({"error": f"file not found: {wav}"}, ensure_ascii=False) if args.json else f"file not found: {wav}")
        sys.exit(2)

    if args.mode in ("hmm", "hybrid"):
        out = recognize_hmm(wav, models_dir, args.top_k) if args.mode == "hmm" \
            else recognize_hybrid(wav, models_dir, args.top_k)
    else:
        # apply the tuned lw/wip/use_jsgf from decoder_config.json for adapted
        kwargs = load_decoder_config(models_dir)["adapted_config"] if args.mode == "adapted" else {}
        try:
            r = decode_file(wav, mode=args.mode, models_dir=models_dir, **kwargs)
        except TypeError:
            r = decode_file(wav, mode=args.mode)
        out = {"text": r.text, "words": r.words, "score": r.score,
               "latency_ms": round(r.latency_ms, 1), "mode": r.mode, **({"config": kwargs} if kwargs else {})}
    if args.json:
        print(json.dumps(out, ensure_ascii=False))
    else:
        for k, v in out.items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
