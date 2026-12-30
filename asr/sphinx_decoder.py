"""PocketSphinx 5.1.1 wrapper: baseline and adapted decoding of in-memory PCM.

Honesty note: SphinxTrain binaries (`bw`, `map_adapt`, `sphinx_fe`) are NOT
available on this Windows machine, so acoustic-model adaptation via MLLR is only
attempted opportunistically: if a `Config(mllr=...)` decoder rejects the file,
we fall back and the REAL acoustic adaptation lives in asr/hmm_map.py
(UBM + MAP mean adaptation on GaussianHMM), reported as such.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.audio_io import load_audio, to_pcm16_bytes  # noqa: E402
from common.audio_io import TARGET_SR  # noqa: E402

MODELS_DIR = ROOT / "asr" / "models"


@dataclass
class DecodeResult:
    text: str
    words: list[str] = field(default_factory=list)
    score: float = 0.0
    nbest: list[tuple[str, float]] = field(default_factory=list)
    latency_ms: float = 0.0
    mode: str = "baseline"


def check_model_path() -> Path:
    import pocketsphinx

    mp = Path(pocketsphinx.get_model_path())
    if not mp.exists():
        raise FileNotFoundError(f"pocketsphinx model path missing: {mp}")
    return mp


def get_hmm_dir() -> str:
    """Directory holding means/variances/mdef (nested en-us/en-us in 5.1.1)."""
    import pocketsphinx

    mp = Path(pocketsphinx.get_model_path())
    for cand in (mp / "en-us" / "en-us", mp / "en-us", mp):
        if (cand / "means").exists() or (cand / "mdef").exists():
            return str(cand)
    return str(mp / "en-us")


def _make_decoder(dict_file: Path, lm_file: Path | None = None, jsgf_file: Path | None = None,
                  lw: float = 6.5, wip: float = 1.0):
    """Build a Decoder. NOTE: lm/jsgf MUST be constructor kwargs — set_string()
    after init leaves the default en-us lm enabled and init fails with
    "Only one of lm, jsgf, fsg ... can be enabled at a time"."""
    import pocketsphinx

    extra: dict[str, str] = {}
    if jsgf_file is not None:
        extra["jsgf"] = str(jsgf_file)
    elif lm_file is not None:
        extra["lm"] = str(lm_file)
    cfg = pocketsphinx.Config(
        hmm=get_hmm_dir(),
        dict=str(dict_file),
        lw=lw,
        wip=wip,
        samprate=TARGET_SR,
        logfn=os_devnull(),
        **extra,
    )
    return pocketsphinx.Decoder(cfg)


def os_devnull() -> str:
    return "NUL" if sys.platform.startswith("win") else "/dev/null"


def decode_pcm(pcm_bytes: bytes, mode: str = "baseline", lw: float = 6.5, wip: float = 1.0,
               use_jsgf: bool = True, models_dir: Path = MODELS_DIR) -> DecodeResult:
    """Decode raw PCM16 bytes; mode in {baseline, adapted}.

    `models_dir` holds the vi_bank_*.dict/.lm/.jsgf files (default asr/models;
    pass asr/models_real for real-voice retrained lexicons/LMs).
    """
    import pocketsphinx

    models_dir = Path(models_dir)
    check_model_path()
    if mode == "baseline":
        d = _make_decoder(models_dir / "vi_bank_baseline.dict", lm_file=models_dir / "vi_bank_baseline.lm",
                          lw=lw, wip=wip)
    else:
        jsgf = models_dir / "vi_bank.jsgf" if use_jsgf and (models_dir / "vi_bank.jsgf").exists() else None
        lm = models_dir / "vi_bank_adapted.lm" if jsgf is None else None
        d = _make_decoder(models_dir / "vi_bank_adapted.dict", lm_file=lm, jsgf_file=jsgf, lw=lw, wip=wip)

    t0 = time.perf_counter()
    d.start_utt()
    d.process_raw(pcm_bytes, False, True)
    d.end_utt()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    hyp = d.hyp()
    words = [seg.word for seg in d.seg()] if hyp is not None else []
    text = " ".join(w for w in words if w not in ("<sil>", "<s>", "</s>", "(NULL)"))
    nbest: list[tuple[str, float]] = []
    try:
        for i, h in enumerate(d.nbest() or []):
            if i >= 10:
                break
            t = (h.hypstr or "").strip()
            nbest.append((t, float(h.score)))
    except Exception:
        nbest = []
    score = float(hyp.score) if hyp is not None else 0.0
    return DecodeResult(text=text, words=words, score=score, nbest=nbest,
                        latency_ms=latency_ms, mode=mode)


def decode_file(wav_path: str | Path, mode: str = "baseline", models_dir: Path = MODELS_DIR,
                **kw) -> DecodeResult:
    sig, sr = load_audio(wav_path, TARGET_SR)
    return decode_pcm(to_pcm16_bytes(sig), mode=mode, models_dir=models_dir, **kw)


def try_mllr_config(mllr_path: Path) -> bool:
    """Verify (unit-test style) whether the Decoder accepts an MLLR file.

    Returns True only if a decoder with the mllr parameter initializes AND
    decodes a short utterance without error. On this machine we expect False
    unless someone built a matching MLLR matrix (SphinxTrain missing).
    """
    try:
        import pocketsphinx

        cfg = pocketsphinx.Config(
            hmm=get_hmm_dir(),
            dict=str(MODELS_DIR / "vi_bank_baseline.dict"),
            mllr=str(mllr_path),
            logfn=os_devnull(),
        )
        d = pocketsphinx.Decoder(cfg)
        d.start_utt()
        d.process_raw(b"\x00\x00" * 16000, False, True)
        d.end_utt()
        return True
    except Exception:
        return False
