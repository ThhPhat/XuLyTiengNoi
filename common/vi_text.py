"""Vietnamese text normalization: numbers -> words, bank names, slug<->word maps.

ASR vocab slugs are 100% ASCII (safe for PocketSphinx C fopen on Windows).
Vietnamese diacritics appear only inside UTF-8 string contents.
"""

from __future__ import annotations

import re
import sys

# ---------------------------------------------------------------------------
# Vocabularies (ASCII slug -> Vietnamese word). Unique slugs on NTFS
# (case-insensitive): all lowercase, underscore-separated.
# ---------------------------------------------------------------------------

ASR_VOCAB: dict[str, str] = {
    # digits 0-9
    "khong": "không",
    "mot": "một",
    "hai": "hai",
    "ba": "ba",
    "bon": "bốn",
    "nam": "năm",
    "sau": "sáu",
    "bay": "bảy",
    "tam": "tám",
    "chin": "chín",
    # number grammar / currency
    "muoi_10": "mười",
    "muoi": "mươi",
    "tram": "trăm",
    "nghin": "nghìn",
    "trieu": "triệu",
    "le": "lẻ",
    "lam": "lăm",
    "mot_sac": "mốt",
    "tu": "tư",
    "dong": "đồng",
    # transfer keywords
    "da": "đã",
    "nhan": "nhận",
    "duoc": "được",
    "chuyen": "chuyển",
    "khoan": "khoản",
}

TTS_EXTRA_WORDS: dict[str, str] = {
    "ty": "tỷ",
    "vao": "vào",
    "tai": "tài",
    "tu_from": "từ",
    "noi": "nội",
    "dung": "dung",
    "ngan": "ngân",
    "hang": "hàng",
    "viet": "việt",
    "com": "com",
    "bank": "bank",
    "mb": "em",
    "bi": "bi",
    "tech": "tếch",
    "a": "a",
    "ce": "xê",
    "b": "bê",
    "i": "i",
    "de": "đê",
    "te": "tê",
    "pe": "pê",
    "ve": "vê",
    "mo": "mô",
    "za": "da",
    "lo": "lô",
    "pay": "pay",
    "giao": "giao",
    "dich": "dịch",
    "so": "số",
    "tien": "tiền",
    "thanh": "thanh",
    "toan": "toán",
    "khach": "khách",
    "cam": "cảm",
    "on": "ơn",
    "quy": "quý",
}

WORD_TO_SLUG: dict[str, str] = {v: k for k, v in ASR_VOCAB.items()}
WORD_TO_SLUG.update({v: k for k, v in TTS_EXTRA_WORDS.items()})

ALL_WORDS: dict[str, str] = {**ASR_VOCAB, **TTS_EXTRA_WORDS}

# Minimal real-voice recording set (22 words, ASR_VOCAB order): everything the
# Soundbox ever speaks in the minimal sentence "Đã nhận <số tiền> đồng".
# ASR_VOCAB / TTS_EXTRA_WORDS / ALL_WORDS stay untouched for backward compat.
MINIMAL_VOICE_VOCAB: dict[str, str] = {
    slug: ASR_VOCAB[slug]
    for slug in (
        "khong", "mot", "hai", "ba", "bon", "nam", "sau", "bay", "tam", "chin",
        "muoi_10", "muoi", "tram", "nghin", "trieu", "le", "lam", "mot_sac",
        "tu", "dong", "da", "nhan",
    )
}

BANK_SPEECH_MAP: dict[str, list[str]] = {
    "VCB": ["việt", "com", "bank"],
    "VIETCOMBANK": ["việt", "com", "bank"],
    "MB": ["em", "bi", "bank"],
    "MBBANK": ["em", "bi", "bank"],
    "TCB": ["tếch", "com", "bank"],
    "TECHCOMBANK": ["tếch", "com", "bank"],
    "ACB": ["a", "xê", "bê"],
    "BIDV": ["bê", "i", "đê", "vê"],
    "TPBANK": ["tê", "pê", "bank"],
    "VPBANK": ["vê", "pê", "bank"],
    "MOMO": ["mô", "mô"],
    "ZALOPAY": ["da", "lô", "pay"],
}


def slug_for_word(word: str) -> str | None:
    """Vietnamese word -> ASCII slug (None if unknown)."""
    return WORD_TO_SLUG.get(word.strip().lower())


def word_for_slug(slug: str) -> str | None:
    """ASCII slug -> Vietnamese word (None if unknown)."""
    return ALL_WORDS.get(slug.strip().lower())


# ---------------------------------------------------------------------------
# number_to_vietnamese_words
# ---------------------------------------------------------------------------

_DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]

_SCALE_UNITS = ["", "nghìn", "triệu", "tỷ"]


def _three_digits_to_words(n: int) -> list[str]:
    """0..999 -> Vietnamese words (no scale word)."""
    assert 0 <= n <= 999
    parts: list[str] = []
    hundreds, rem = divmod(n, 100)
    tens, units = divmod(rem, 10)
    if hundreds > 0:
        parts.append(_DIGITS[hundreds])
        parts.append("trăm")
    if tens == 0:
        if hundreds > 0 and units > 0:
            parts.append("lẻ")
        if units > 0 or (hundreds == 0 and tens == 0):
            if units > 0:
                parts.append(_DIGITS[units])
        return parts
    if tens == 1:
        parts.append("mười")
        if units > 0:
            parts.append("lăm" if units == 5 else _DIGITS[units])
        return parts
    parts.append(_DIGITS[tens])
    parts.append("mươi")
    if units > 0:
        if units == 1:
            parts.append("mốt")
        elif units == 4:
            parts.append("tư")
        elif units == 5:
            parts.append("lăm")
        else:
            parts.append(_DIGITS[units])
    return parts


def number_to_vietnamese_words(n: int) -> list[str]:
    """Integer 0..999_999_999_999 (negatives prefixed with 'âm') -> Vietnamese words.

    >>> number_to_vietnamese_words(10)
    ['mười']
    >>> number_to_vietnamese_words(25)
    ['hai', 'mươi', 'lăm']
    >>> number_to_vietnamese_words(1005)
    ['một', 'nghìn', 'không', 'trăm', 'lẻ', 'năm']
    """
    n = int(n)
    if n < 0:
        return ["âm"] + number_to_vietnamese_words(-n)
    if n > 999_999_999_999:
        raise ValueError("number_to_vietnamese_words supports 0..999_999_999_999")
    if n == 0:
        return ["không"]

    groups: list[int] = []
    while n > 0:
        groups.append(n % 1000)
        n //= 1000
    # groups[i] holds the 1000**i block, i = 0..3 (unit, nghìn, triệu, tỷ)
    words: list[str] = []
    top = len(groups) - 1
    for i in range(top, -1, -1):
        g = groups[i]
        if g == 0:
            continue
        block_words = _three_digits_to_words(g)
        if i < top and g < 100:
            # Lower block after a higher one: zero-pad the hundreds digit.
            # 1005 -> "một nghìn | không trăm lẻ năm"; 1050 -> "... không trăm năm mươi".
            if g < 10:
                block_words = ["không", "trăm", "lẻ", _DIGITS[g]]
            else:
                block_words = ["không", "trăm"] + block_words
        words.extend(block_words)
        if i > 0:
            words.append(_SCALE_UNITS[i])
    return words


# ---------------------------------------------------------------------------
# normalize_text_for_tts
# ---------------------------------------------------------------------------

_MONEY_RE = re.compile(
    r"(?P<num>\d{1,15}(?:[.,]\d{3})*(?:[.,]\d{1,2})?)\s*"
    r"(?P<unit>đồng|dong|vnđ|vnd|nghìn|triệu|tỷ|đ|k\+|k)?"
    r"(?![\w\u00C0-\u1EF9])",
    re.IGNORECASE,
)
_CURRENCY_UNITS = {"đ", "vnd", "vnđ", "đồng", "dong", "k", "k+"}
_SCALE_UNITS_TTS = {"nghìn", "triệu", "tỷ"}
_BANK_RE = re.compile(
    r"(vietcombank|techcombank|mbbank|tpbank|vpbank|zalopay|momo|vcb|tcb|acb|bidv|mb)\b",
    re.IGNORECASE,
)


def _parse_amount_str(raw: str) -> int:
    """'120.000' / '1,500,000.00' / '120000' -> int; '.00'/',00' decimals handled."""
    s = raw.strip()
    # trailing decimal part like .00 or ,00 (1-2 digits only)
    m = re.search(r"([.,])(\d{1,2})$", s)
    if m:
        s = s[: m.start()]
    # strip thousands separators
    s = re.sub(r"[.,]", "", s)
    return int(s) if s else 0


def normalize_text_for_tts(text: str) -> list[str]:
    """Text (money amounts, bank codes, plain words) -> lowercase Vietnamese word list.

    '120.000đ' -> ['một', 'trăm', 'hai', 'mươi', 'nghìn', 'đồng']
    '50k'      -> ['năm', 'mươi', 'nghìn', 'đồng']
    'VCB'      -> ['việt', 'com', 'bank']
    """
    out: list[str] = []
    text = text.strip()

    def push_plain(chunk: str) -> None:
        for tok in re.findall(r"[\w\u00C0-\u1EF9]+", chunk, flags=re.UNICODE):
            out.append(tok.lower())

    # First pass: bank names.
    segments: list[tuple[str, str | list[str]]] = []  # ("text", str) | ("bank", word list)
    last = 0
    for m in _BANK_RE.finditer(text):
        if m.start() > last:
            segments.append(("text", text[last : m.start()]))
        key = m.group(0).upper().replace(" ", "")
        words = BANK_SPEECH_MAP.get(key) or BANK_SPEECH_MAP.get(key.replace("VIETCOMBANK", "VCB")) or []
        segments.append(("bank", words if words else [m.group(0).lower()]))
        last = m.end()
    if last < len(text):
        segments.append(("text", text[last:]))

    for kind, val in segments:
        if kind == "bank":
            out.extend(val)  # type: ignore[arg-type]
            continue
        # Second pass: money amounts inside this text chunk.
        last2 = 0
        for m in _MONEY_RE.finditer(val):
            if m.start() > last2:
                push_plain(val[last2 : m.start()])
            raw_num = m.group("num")
            num = _parse_amount_str(raw_num)
            unit = (m.group("unit") or "").lower()
            dm = re.search(r"([.,])(\d{1,2})$", raw_num)
            if dm and unit in _SCALE_UNITS_TTS:
                # "1.2 triệu" -> 1,200,000 (decimal applied to the scale)
                scale = {"nghìn": 1000, "triệu": 1_000_000, "tỷ": 1_000_000_000}[unit]
                num = num * scale + int(dm.group(2)) * scale // (10 ** len(dm.group(2)))
                words = number_to_vietnamese_words(num)
                out.extend(words)
                rest_tail = val[m.end():]
                if not re.match(r"\s*(?:đồng|dong)\b", rest_tail, flags=re.IGNORECASE):
                    out.append("đồng")
                last2 = m.end()
                continue
            words = number_to_vietnamese_words(num)
            rest = val[m.end():]
            if unit in _SCALE_UNITS_TTS:
                # keep the scale word ("5 triệu đồng" -> năm triệu + đồng từ phần còn lại)
                words.append(unit)
                if not re.match(r"\s*(?:đồng|dong)\b", rest, flags=re.IGNORECASE):
                    words.append("đồng")
            elif unit in _CURRENCY_UNITS:
                if unit in ("k", "k+"):
                    words.append("nghìn")
                words.append("đồng")
            # unit None: bare number, NO forced "đồng"
            out.extend(words)
            last2 = m.end()
        if last2 < len(val):
            push_plain(val[last2:])
    # collapse punctuation-only tokens
    out = [w for w in out if w]
    return out


def demo() -> None:  # pragma: no cover
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for n in (0, 10, 11, 15, 20, 21, 24, 25, 100, 101, 105, 115, 1000, 1005, 120000, 1005000, 15000000, 1250000000):
        print(n, "->", number_to_vietnamese_words(n))
    for t in ("Đã nhận được 120.000đ", "chuyển khoản 1,500,000 VND từ VCB", "50k"):
        print(repr(t), "->", normalize_text_for_tts(t))


if __name__ == "__main__":
    demo()
