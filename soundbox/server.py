"""FastAPI Soundbox server: SSE + notify + TTS + ASR + PWA static.

Run: python -m soundbox.server --host 0.0.0.0 --port 8000 [--public-ip x.x.x.x]

Security posture (local LAN tool):
- CORS via SOUNDBOX_CORS_ORIGINS (default '*' WITHOUT allow_credentials).
- /api/notify text <= 500 chars; /api/tts text <= 400; /api/asr upload <= 5 MB.
- /api/audio/{id} accepts hex/UUID ids only (memory dict, no path from user).
- SSE: per-client asyncio.Queue(maxsize=50), cleaned in finally, ping=15s.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import socket
import sys
import time
import uuid
from collections import OrderedDict, deque
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from sse_starlette.sse import EventSourceResponse  # noqa: E402

from common.audio_io import load_audio, to_wav_bytes, TARGET_SR  # noqa: E402
from soundbox.parser import Deduplicator, ParsedTransfer, SUPPORTED_BANKS, parse_transfer  # noqa: E402

WEB_DIR = Path(__file__).resolve().parent / "web"
from typing import Literal
from urllib.parse import quote
from data.import_real_audio import SPEAKERS

Voice = Literal["speaker_01", "speaker_02"]
TTS_BANK = ROOT / "data" / "tts_bank" / "vi_lpc_bank.npz"

HISTORY_MAX = 100
AUDIO_CACHE_MAX = 50
SSE_QUEUE_MAX = 50

app = FastAPI(title="SpeechProcessing Soundbox", version="1.0")

_cors = os.environ.get("SOUNDBOX_CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _cors if o.strip()] or ["*"],
    # NOTE: wildcard origin + credentials is unsafe; credentials stay False.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

history: deque[dict] = deque(maxlen=HISTORY_MAX)
audio_cache: OrderedDict[str, bytes] = OrderedDict()
clients: set[asyncio.Queue] = set()
deduplicator = Deduplicator(30.0)

_TTS_STATE: dict = {"ready": False, "source": None}
_ASR_STATE: dict = {"ready": False, "mode": "unavailable"}


def _bank(voice: Voice | None = None) -> Path:
    if voice is not None:
        return TTS_BANK.parent / voice / TTS_BANK.name
    for person in SPEAKERS:
        candidate = _bank(person)
        if candidate.is_file() and candidate.with_suffix(".json").is_file():
            return candidate
    return TTS_BANK


def _tts_ready(voice: Voice | None = None) -> bool:
    bank = _bank(voice)
    try:
        meta = json.loads(bank.with_suffix(".json").read_text(encoding="utf-8"))
        return bank.is_file() and isinstance(meta, dict)
    except (OSError, ValueError):
        return False


def _models():
    real = ROOT / "asr" / "models_real"
    return real if (real / "vi_bank_adapted.dict").exists() else ROOT / "asr" / "models"


def _asr_ready() -> bool:
    adapted = (_models() / "vi_bank_adapted.dict").exists()
    baseline = (_models() / "vi_bank_baseline.dict").exists()
    _ASR_STATE["ready"] = adapted or baseline
    _ASR_STATE["mode"] = "adapted" if adapted else ("baseline" if baseline else "unavailable")
    return _ASR_STATE["ready"]


def detect_lan_ip() -> str:
    """Outbound-interface IP via a UDP 'connect' probe (no packets sent)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
        finally:
            s.close()
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and not ip.startswith("172."):
                return ip
        # last resort: return first non-loopback found even if 172.x
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    return "127.0.0.1"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "tts_ready": _tts_ready(), "voices": [v for v in SPEAKERS if _tts_ready(v)], "asr_ready": _asr_ready(), "clients": len(clients)}


@app.get("/api/info")
def info(request: Request) -> dict:
    port = request.url.port or 8000
    ip = detect_lan_ip()
    return {
        "lan_ip": ip,
        "port": port,
        "url": f"http://{ip}:{port}",
        "tts_source": _TTS_STATE["source"] or ("lpc-pitch" if _tts_ready() else None),
        "asr_mode": _ASR_STATE["mode"],
        "supported_banks": SUPPORTED_BANKS,
    }


async def broadcast(event_type: str, data: dict) -> None:
    payload = {"type": event_type, "data": data, "ts": time.time()}
    dead = []
    for q in list(clients):
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            # drop the OLDEST item to keep the newest events flowing
            try:
                q.get_nowait()
                q.put_nowait(payload)
            except Exception:
                pass  # never block the event loop on a slow client
        except Exception:
            dead.append(q)
    for q in dead:
        clients.discard(q)


class NotifyBody(BaseModel):
    text: str = Field(default="", max_length=500)
    source: str = Field(default="manual", max_length=40)
    force: bool = False
    announce_outgoing: bool = False
    voice: Voice | None = None
    rate: float = Field(default=1.0, ge=0.6, le=1.6)
    pitch_scale: float = Field(default=1.0, ge=0.7, le=1.4)


@app.post("/api/notify")
async def notify(body: NotifyBody) -> JSONResponse:
    text = body.text
    if len(text) > 500:
        return JSONResponse({"accepted": False, "reason": "text_too_long"}, status_code=200)
    if not text.strip():
        return JSONResponse({"accepted": False, "reason": "empty"}, status_code=200)

    parsed: ParsedTransfer = parse_transfer(text, deduplicator, body.announce_outgoing)
    # outgoing transfers are NEVER announced unless explicitly forced or opted-in
    if parsed.direction == "out" and not body.announce_outgoing and not body.force:
        return JSONResponse({"accepted": False, "reason": "outgoing_transfer", "parsed": {
            "bank": parsed.bank, "direction": parsed.direction,
            "amount_vnd": parsed.amount_vnd, "dedup_key": parsed.dedup_key,
        }}, status_code=200)
    if not parsed.is_transfer and not body.force:
        return JSONResponse({"accepted": False, "reason": parsed.reason, "parsed": {
            "bank": parsed.bank, "direction": parsed.direction,
            "amount_vnd": parsed.amount_vnd, "dedup_key": parsed.dedup_key,
        }}, status_code=200)
    if body.force and parsed.amount_vnd is None:
        return JSONResponse({"accepted": False, "reason": parsed.reason or "unparseable"}, status_code=200)

    if not _tts_ready(body.voice):
        return JSONResponse({"accepted": False, "reason": "tts_unavailable"}, status_code=200)

    speech = parsed.speech_text or f"{text[:200]}"
    event = {
        "id": uuid.uuid4().hex[:12],
        "bank": parsed.bank,
        "direction": parsed.direction,
        "amount_vnd": parsed.amount_vnd,
        "content": parsed.content,
        "speech_text": speech,
        "source": body.source,
        "voice": body.voice, "rate": body.rate, "pitch_scale": body.pitch_scale,
    }
    try:
        from tts.synthesize import synthesize_vietnamese_text

        sig, meta = await asyncio.to_thread(synthesize_vietnamese_text, speech, _bank(body.voice),
                                            body.pitch_scale, body.rate)
        if meta.get("error") or meta.get("oov_words"):
            return JSONResponse({"accepted": False, "reason": "missing_units",
                                 "words": meta.get("oov_words", [])})
        wav = to_wav_bytes(sig, TARGET_SR)
        audio_id = uuid.uuid4().hex[:16]
        audio_cache[audio_id] = wav
        while len(audio_cache) > AUDIO_CACHE_MAX:
            audio_cache.popitem(last=False)
        event["audio_url"] = f"/api/audio/{audio_id}"
        event["oov_words"] = meta.get("oov_words", [])
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"accepted": False, "reason": f"tts_error: {type(exc).__name__}"}, status_code=200)

    history.appendleft(event)
    if parsed.dedup_key:
        deduplicator.mark(parsed.dedup_key)
    await broadcast("transfer", event)
    return JSONResponse({"accepted": True, "event": event}, status_code=200)


_AUDIO_ID_RE = re.compile(r"^[0-9a-f]{8,64}$")


@app.get("/api/audio/{audio_id}")
def audio(audio_id: str) -> Response:
    if not _AUDIO_ID_RE.fullmatch(audio_id):
        raise HTTPException(status_code=400, detail="invalid audio id")
    wav = audio_cache.get(audio_id)
    if wav is None:
        raise HTTPException(status_code=404, detail="not found (expired)")
    return Response(content=wav, media_type="audio/wav")


@app.get("/api/tts")
def tts(voice: Voice | None = None, text: str = Query(...), rate: float = 1.0, pitch_scale: float = 1.0) -> Response:
    if not (1 <= len(text) <= 400):
        raise HTTPException(status_code=400, detail="text must be 1..400 chars")
    rate = min(max(rate, 0.6), 1.6)
    pitch_scale = min(max(pitch_scale, 0.7), 1.4)
    if not _tts_ready(voice):
        raise HTTPException(status_code=503, detail="TTS bank missing")
    from tts.synthesize import synthesize_vietnamese_text

    # sync endpoint -> FastAPI runs it in a worker threadpool (event loop unblocked)
    sig, meta = synthesize_vietnamese_text(text, _bank(voice), pitch_scale, rate)
    if voice and (meta.get("error") or meta.get("oov_words")):
        raise HTTPException(status_code=422, detail="Missing voice units")
    wav = to_wav_bytes(sig, TARGET_SR)
    headers = {
        "X-TTS-Engine": "lpc-pitch",
        "X-OOV-Words": quote(",".join(meta.get("oov_words", []))) or "-",
    }
    return Response(content=wav, media_type="audio/wav", headers=headers)


@app.post("/api/asr")
async def asr(file: UploadFile = File(...)) -> dict:
    # chunked read: never buffer more than 5 MB + 1 in RAM
    limit = 5 * 1024 * 1024
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit + 1:
            raise HTTPException(status_code=413, detail="file too large (max 5 MB)")
        chunks.append(chunk)
    data = b"".join(chunks)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail="file too large (max 5 MB)")
    if not _asr_ready():
        raise HTTPException(status_code=503, detail="ASR models missing")
    from asr.sphinx_decoder import decode_pcm

    from common.audio_io import to_pcm16_bytes

    def _decode() -> dict:
        try:
            sig, sr = load_audio(data, TARGET_SR)  # soundfile validates WAV/MP3/OGG/FLAC
        except Exception:
            raise HTTPException(status_code=400, detail="unsupported audio format")
        pcm = to_pcm16_bytes(sig)
        mode = _ASR_STATE["mode"]
        try:
            r = decode_pcm(pcm, models_dir=_models(), mode=mode)
        except Exception:
            r = decode_pcm(pcm, models_dir=_models(), mode="baseline")
        return {"text": r.text, "words": r.words, "score": r.score, "mode": r.mode,
                "latency_ms": round(r.latency_ms, 1)}

    return await asyncio.to_thread(_decode)


@app.get("/api/events")
async def events(request: Request) -> EventSourceResponse:
    queue: asyncio.Queue = asyncio.Queue(maxsize=SSE_QUEUE_MAX)
    clients.add(queue)

    async def gen():
        try:
            yield {"event": "connected", "data": json.dumps({"ok": True})}
            while True:
                if await request.is_disconnected():
                    break
                # keepalive handled by EventSourceResponse(ping=15) itself
                payload = await queue.get()
                yield {"event": payload["type"], "data": json.dumps(payload, ensure_ascii=False)}
        finally:
            clients.discard(queue)

    return EventSourceResponse(gen(), ping=15)


@app.get("/api/history")
def get_history() -> dict:
    return {"items": list(history)}


# Static PWA mounted LAST so API routes above are not shadowed.
app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="pwa")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--public-ip", default=None, help="override the auto-detected LAN IP in /api/info")
    args = ap.parse_args()
    if args.public_ip:
        import soundbox.server as _srv

        _srv.detect_lan_ip = lambda: args.public_ip  # type: ignore[assignment]
    import uvicorn

    print(f"Soundbox server on http://{args.public_ip or detect_lan_ip()}:{args.port} (SSE: /api/events)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
