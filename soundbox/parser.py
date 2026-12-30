"""Vietnamese bank-transfer SMS/notification parser + dedup.

Strict VND amount rules:
1. Prefer amounts right after '+', 'GD:', 'so tien', 'nhận được', 'chuyển khoản'...
2. EXCLUDE balance segments (SD:, Số dư:, Balance:, Bal:).
3. Strip trailing decimal '.00'/',00' BEFORE removing thousand separators.
4. Units: VND/VNĐ/đ/d/đồng/dong/k(K=x1000).
5. Direction: '-' / 'trừ' / 'chi tiêu' / 'chuyển đi' -> out.
6. Reject OTP/promo unless there is a credit signal.
7. Validate 1 <= amount <= 10_000_000_000_000.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass

MAX_AMOUNT = 10_000_000_000_000


@dataclass
class ParsedTransfer:
    is_transfer: bool
    direction: str = "unknown"          # in | out | unknown
    bank: str = ""
    amount_vnd: int | None = None
    content: str = ""
    raw_text: str = ""
    speech_text: str = ""
    dedup_key: str = ""
    reason: str = ""


SUPPORTED_BANKS = ["VCB", "MB", "TCB", "ACB", "BIDV", "TPBank", "VPBank", "MoMo", "ZaloPay"]

_BANK_PATTERNS: list[tuple[str, str]] = [
    (r"vietcombank|\bvcb\b", "VCB"),
    (r"mbbank|\bmb\b|ngan hang quan doi", "MB"),
    (r"techcombank|\btcb\b", "TCB"),
    (r"\bacb\b", "ACB"),
    (r"\bbidv\b", "BIDV"),
    (r"tpbank|\btp\b\s*bank", "TPBank"),
    (r"vpbank", "VPBank"),
    (r"\bmomo\b", "MoMo"),
    (r"zalopay|\bzalo\s*pay\b", "ZaloPay"),
]

_BALANCE_RE = re.compile(
    r"(?ims)^\s*(?:sd|so\s*du|s[ốo]\s*d[ưu]|balance|bal)\s*[::].*$"
)
# balance keyword anywhere (to cut segments)
_BALANCE_SPLIT_RE = re.compile(r"(?ims)(?:sd|so\s*du|s[ốo]\s*d[ưu]|balance|bal)\s*[::]")
_OTP_RE = re.compile(r"(?i)(?:otp|m[ãa]\s*x[áa]c\s*th[ựu]c|m[ãa]\s*xac\s*thuc|ma\s*xac\s*thuc|verify\s*code)")
_PROMO_RE = re.compile(r"(?i)(khuy[ếe]n\s*m[ãa]i|giam\s*gia|gi[ảả]m\s*gi[áa]|promo|voucher|sale)")
_CREDIT_SIGNAL_RE = re.compile(
    r"(?i)(nh(?:ậ|a|â)n\s*(?:được|đươc|duoc)|\+\s*[\d.,]+|gd\s*[::]|"
    r"giao\s*d[ịi]ch\s*th[àa]nh\s*c[ôo]ng|chuy[ểe]n\s*kho[ảa]n\s*[đd][ếe]n|nh[ậa]n\s*ti[ềe]n)"
)
_OUT_SIGNAL_RE = re.compile(r"(?i)(tr[ừu]|chi\s*ti[êe]u|chuy[ểe]n\s*[đd]i|thanh\s*to[áa]n\s*ti[ềe]n|\-\s*[\d.,]+\s*(?:vnd|vn[đd]|[đd])|^\s*\-\s*[\d.,]+)")

_AMOUNT_RE = re.compile(
    r"(?P<sign>[-+])?\s*(?P<num>\d{1,15}(?:[.,]\d{3})+|\d{1,15})"
    r"(?:[.,](?P<dec>\d{2}))?\s*"
    r"(?P<unit>vnd|vn[đd]|[đd]ong|dong|[đd]|k)?",
    re.IGNORECASE,
)

_DIR_HINT_IN = re.compile(
    r"(?i)(nh(?:ậ|a|â)n\s*(?:được|đươc|duoc)|\+|giao\s*d[ịi]ch\s*c[ôo]ng|"
    r"chuy[ểe]n\s*kho[ảa]n\s*[đd][ếe]n|nh[ậa]n\s*ti[ềe]n|"
    r"thanh\s*to[áa]n\s*th[àa]nh\s*c[ôo]ng\s*(?:t[ừu]|tu))"
)
_DIR_HINT_OUT = re.compile(r"(?i)(tr[ừu]|chi\s*ti[êe]u|chuy[ểe]n\s*[đd]i|chuy[ểe]n\s*kho[ảa]n\s*[đd][ếe]n\s*t[àai]\s*kho[ảa]n)")

_LEADING_KEYWORD_RE = re.compile(
    r"(?i)(?:\+\s*|gd\s*[::]\s*|so\s*tien\s*[::]?\s*|s[ốo]\s*ti[ềe]n\s*[::]?\s*|"
    r"nh(?:ậ|a|â)n\s*(?:được|đươc|duoc)\s*|chuy[ểe]n\s*kho[ảa]n\s*|giao\s*d[ịi]ch\s*[::]?\s*)"
)


def _detect_bank(text: str) -> str:
    for pat, name in _BANK_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            return name
    return "generic"


def _parse_amount_str(raw: str, dec: str | None, unit: str | None) -> int | None:
    s = raw.strip()
    if dec is not None and int(dec) == 0:
        pass  # trailing .00/,00 stripped implicitly below
    # remove thousand separators
    s_clean = re.sub(r"[.,]", "", s)
    if not s_clean.isdigit():
        return None
    value = int(s_clean)
    if unit and unit.lower() == "k":
        value *= 1000
    return value


def _find_amount(segment: str) -> int | None:
    """Amount search that prioritizes keyword-anchored matches.

    Tries each keyword anchor in order; falls back to a whole-segment scan.
    """
    def scan(text: str) -> int | None:
        for m2 in _AMOUNT_RE.finditer(text):
            val = _parse_amount_str(m2.group("num"), m2.group("dec"), m2.group("unit"))
            if val is None:
                continue
            if not (1 <= val <= MAX_AMOUNT):
                continue
            return val
        return None

    for m in _LEADING_KEYWORD_RE.finditer(segment):
        val = scan(segment[m.end():])
        if val is not None:
            return val
    return scan(segment)


def _direction(text: str, amount_signed: str | None) -> str:
    if amount_signed == "-":
        return "out"
    if _DIR_HINT_OUT.search(text) and not _DIR_HINT_IN.search(text):
        return "out"
    if _DIR_HINT_IN.search(text):
        return "in"
    return "unknown"


def format_speech_text(parsed: ParsedTransfer) -> str:
    """Minimal spoken sentence for TTS: "Đã nhận <amount> đồng" (credits) or
    "Đã chuyển <amount> đồng" (outgoing, announced only when forced).

    Word-minimal on purpose: the real-voice TTS bank trains on the 22-word
    MINIMAL_VOICE_VOCAB (no "được", no bank names) — see data/real_voice/README.md.
    """
    if not parsed.is_transfer or parsed.amount_vnd is None:
        return ""
    amt = parsed.amount_vnd
    if parsed.direction == "out":
        return f"Đã chuyển {amt:,} đồng".replace(",", ".")
    return f"Đã nhận {amt:,} đồng".replace(",", ".")


def _norm_content(c: str) -> str:
    return re.sub(r"\s+", " ", c).strip().lower()


class Deduplicator:
    """TTL dedup on SHA-256(bank, amount, normalized content[:60])."""

    def __init__(self, ttl_seconds: float = 30.0) -> None:
        self.ttl = ttl_seconds
        self._seen: dict[str, float] = {}

    def key(self, bank: str, amount_vnd: int | None, content: str) -> str:
        raw = f"{bank}|{amount_vnd}|{_norm_content(content)[:60]}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def is_duplicate(self, key: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        seen_at = self._seen.get(key)
        if seen_at is not None and (now - seen_at) < self.ttl:
            return True
        # prune expired
        self._seen = {k: t for k, t in self._seen.items() if (now - t) < self.ttl}
        return False

    def mark(self, key: str, now: float | None = None) -> None:
        self._seen[key] = time.time() if now is None else now


def parse_transfer(text: str, dedup: Deduplicator | None = None,
                   announce_outgoing: bool = False) -> ParsedTransfer:
    raw = text or ""
    parsed = ParsedTransfer(is_transfer=False, raw_text=raw)
    if not raw.strip():
        parsed.reason = "empty"
        return parsed
    if len(raw) > 2000:
        parsed.reason = "too_long"
        return parsed

    # 1) cut balance segments before anything else
    no_balance = _BALANCE_SPLIT_RE.split(raw)[0]

    # 2) OTP / promo rejection (unless a credit signal exists)
    has_otp = bool(_OTP_RE.search(no_balance))
    has_credit = bool(_CREDIT_SIGNAL_RE.search(no_balance))
    if has_otp and not has_credit:
        parsed.reason = "otp_message"
        return parsed
    if _PROMO_RE.search(no_balance) and not has_credit:
        parsed.reason = "promo_message"
        return parsed

    bank = _detect_bank(no_balance)
    parsed.bank = bank

    # 3) signed amount scan (for direction detection use the raw segment)
    signed = re.search(r"(?P<sign>[-+])\s*(?P<num>\d{1,15}(?:[.,]\d{3})+|\d{1,15})\s*(?:vnd|vn[đd]|[đd]|k)?", no_balance, re.IGNORECASE)
    amount = _find_amount(no_balance)
    if amount is None:
        parsed.reason = "no_amount_found"
        return parsed

    direction = _direction(no_balance, signed.group("sign") if signed else None)
    parsed.direction = direction
    parsed.amount_vnd = amount
    parsed.content = _norm_content(no_balance)

    # outgoing: accepted but flagged (speaker decides whether to announce)
    if direction == "out" and not announce_outgoing:
        parsed.is_transfer = True
        parsed.reason = "outgoing_transfer"
        parsed.speech_text = format_speech_text(parsed)
        parsed.dedup_key = (dedup.key(bank, amount, parsed.content) if dedup else
                            hashlib.sha256(f"{bank}|{amount}|{parsed.content[:60]}".encode()).hexdigest())
        return parsed

    if direction == "unknown" and not has_credit:
        parsed.reason = "no_direction_signal"
        return parsed

    # dedup
    dkey = dedup.key(bank, amount, parsed.content) if dedup else \
        hashlib.sha256(f"{bank}|{amount}|{parsed.content[:60]}".encode()).hexdigest()
    if dedup is not None and dedup.is_duplicate(dkey) :
        parsed.is_transfer = False
        parsed.reason = "duplicate"
        parsed.dedup_key = dkey
        return parsed

    parsed.is_transfer = True
    parsed.reason = "ok"
    parsed.dedup_key = dkey
    parsed.speech_text = format_speech_text(parsed)
    return parsed
