"""Build Vietnamese lexicons, JSGF grammar and ARPA LMs for PocketSphinx.

- Reads the REAL 39-phone ARPAbet inventory from `cmudict-en-us.dict` (plus SIL
  from noisedict) shipped inside pocketsphinx 5.1.1 en-us model.
- validate_dict_phones() raises on any phone outside that inventory.
- Outputs: vi_bank_baseline.dict (1 pron/word), vi_bank_adapted.dict (2-3
  regional variants), vi_bank.jsgf, vi_bank_baseline.lm (unigram),
  vi_bank_adapted.lm (bigram, add-k, trained ONLY on the train split).

Usage: python -m asr.build_lexicon_lm
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.vi_text import ASR_VOCAB  # noqa: E402
import pocketsphinx  # noqa: E402

MODELS_DIR = ROOT / "asr" / "models"
DATA_DIR = ROOT / "data" / "speech_vi"

# Approximate ARPAbet pronunciations for the 25 Vietnamese words, using ONLY
# phones that exist in the en-us inventory. Base variants:
BASE_PRONUNCIATIONS: dict[str, list[str]] = {
    "khong": ["K AO NG", "K AW NG"],
    "mot": ["M AH T", "M AO T"],
    "hai": ["HH AY", "F AY"],
    "ba": ["B AA", "B AH"],
    "bon": ["B AO N", "B AA N"],
    "nam": ["N AE M", "N AA M"],
    "sau": ["S AW", "SH AW"],
    "bay": ["B EY", "B AA Y"],
    "tam": ["T AE M", "T AA M"],
    "chin": ["CH IH N", "SH IH N"],
    "muoi_10": ["M UW IY", "M UW EY"],
    "muoi": ["M UW IY", "M OY"],
    "tram": ["CH R AE M", "T R AE M"],
    "nghin": ["N IY N", "NG IY N"],
    "trieu": ["CH IY AW", "T R IY AW"],
    "le": ["L EY", "L EH"],
    "lam": ["L AE M", "L AA M"],
    "mot_sac": ["M AH T", "M OW T"],
    "tu": ["T UW", "T AH"],
    "dong": ["D AO NG", "D AW NG"],
    "da": ["D AA", "Z AA"],
    "nhan": ["N Y AE N", "N AA N"],
    "duoc": ["D UW K", "Z UW K"],
    "chuyen": ["CH W EH N", "JH W EH N"],
    "khoan": ["K W AE N", "K W AA N"],
}
# Northern (Hanoi) vs Southern (Saigon) alternates appended as (2)/(3) variants.
REGIONAL_ALTERNATES: dict[str, list[str]] = {
    "nghin": ["NG IY N", "N IY N"],
    "gi": ["D ZH IY"],  # reserved
    "tram": ["T R AE M"],  # southern tr -> t+r
    "chuyen": ["JH W EH N", "CH W EH N"],
    "duoc": ["Y UW K", "D UW K"],
    "hai": ["HH AY", "F AY"],
    "sau": ["S AW", "SH AW"],
    "da": ["D AA", "Y AA"],
    "nam": ["N AA M", "N AE M"],
    "khong": ["K AW NG", "K AO NG"],
    "mot": ["M AH T", "M AO T"],
    "ba": ["B AA", "B AE"],
    "bay": ["B AA Y", "B EY"],
    "tam": ["T AA M", "T AE M"],
    "chin": ["T IH N", "CH IH N"],
    "le": ["L EH", "L EY"],
    "lam": ["L AA M", "L AE M"],
    "dong": ["D AO NG", "D OW NG"],
    "trieu": ["T R IY AW", "CH IY AW"],
    "nhan": ["N AA N", "N Y AE N"],
    "khoan": ["K W AA N", "K W AE N"],
    "muoi": ["M OY", "M UW IY"],
    "muoi_10": ["M UW EY", "M UW IY"],
    "bon": ["B AA N", "B AO N"],
    "tu": ["T AH", "T UW"],
}


def get_model_dict_path() -> Path:
    """Path to the en-us cmudict shipped with pocketsphinx."""
    mp = Path(pocketsphinx.get_model_path())
    d = mp / "en-us" / "cmudict-en-us.dict"
    if not d.exists():
        # older layouts
        alt = mp / "en-us" / "cmudict-en-us.dict"
        for cand in mp.rglob("cmudict*.dict"):
            alt = cand
            break
        d = alt
    if not d.exists():
        raise FileNotFoundError(f"en-us dict not found under {mp}")
    return d


def read_allowed_phones(dict_path: Path) -> set[str]:
    """Extract the real phone inventory from cmudict-en-us.dict."""
    phones: set[str] = set()
    for line in dict_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith(";;;"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        phones.update(p.strip("()0123456789") for p in parts[1:])
    return phones


def get_noise_phones() -> set[str]:
    """SIL and friends from the noisedict shipped with the model (nested layout)."""
    mp = Path(pocketsphinx.get_model_path())
    candidates = list(mp.rglob("noisedict"))
    out: set[str] = set()
    for nd in candidates:
        for line in nd.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                parts = line.split()
                if parts:
                    out.add(parts[0])
    return out


def validate_dict_phones(dict_path: Path, allowed_phones: set[str]) -> list[str]:
    """Validate EVERY line (including `(2)`/`(3)` alternate pronunciations).

    Split on any whitespace (dict files are TAB-separated) so the FIRST phone is
    checked too. Raises ValueError if any phone is outside the inventory.
    """
    invalid: set[str] = set()
    for lineno, line in enumerate(dict_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith(";;;"):
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Malformed dict line {lineno} in {dict_path}: {line!r}")
        for phone in parts[1:]:
            if phone not in allowed_phones:
                invalid.add(phone)
    if invalid:
        raise ValueError(f"Invalid phones in {dict_path}: {sorted(invalid)}")
    return []


def write_baseline_dict(path: Path) -> None:
    lines = [f"{word}\t{' '.join(BASE_PRONUNCIATIONS[word][0:1][0].split())}" for word in ASR_VOCAB]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_adapted_dict(path: Path) -> None:
    lines = []
    for word in ASR_VOCAB:
        variants: list[str] = []
        base = BASE_PRONUNCIATIONS[word][0]
        variants.append(base)
        # regional alternates not already identical to base
        for alt in REGIONAL_ALTERNATES.get(word, []):
            if alt != base and alt not in variants:
                variants.append(alt)
        # plus the second base variant if distinct
        if len(BASE_PRONUNCIATIONS[word]) > 1 and BASE_PRONUNCIATIONS[word][1] not in variants:
            variants.append(BASE_PRONUNCIATIONS[word][1])
        lines.append(f"{word}\t{' '.join(variants[0].split())}")
        for i, v in enumerate(variants[1:], start=2):
            lines.append(f"{word}({i})\t{' '.join(v.split())}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_jsgf(path: Path) -> None:
    words = list(ASR_VOCAB.keys())
    lines = [
        "#JSGF V1.0;",
        "grammar vi_bank;",
        "public <word> = " + " | ".join(f"<w_{w}>" for w in words) + " ;",
    ]
    for w in words:
        lines.append(f"<w_{w}> = {w} ;")
    # phrase rules: transfer patterns with number sequences
    lines.append("public <da_nhan> = da nhan duoc <num> dong ;")
    lines.append("public <chuyen_khoan> = chuyen khoan <num> dong ;")
    lines.append("<num> = <digit> | <digit> <num10> | <num10> | <digit> tram [le <digit>] ;")
    lines.append("<num10> = muoi_10 [le <digit>] | <digit> muoi [mot_sac | lam | tu] ;")
    lines.append("<digit> = khong | mot | hai | ba | bon | nam | sau | bay | tam | chin ;")
    lines.append("public <phrase> = <da_nhan> | <chuyen_khoan> ;")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_train_texts(data_dir: Path = DATA_DIR) -> list[str]:
    """Words/phrases from the TRAIN split ONLY (no val/test leakage)."""
    data_dir = Path(data_dir)
    man = data_dir / "manifest.json"
    if not man.exists():
        # fallback: just the vocab words (LM still valid)
        return list(ASR_VOCAB.values())
    data = json.loads(man.read_text(encoding="utf-8"))
    texts = [e["text"] for e in data.get("entries", []) if e.get("split") == "train"]
    return texts if texts else list(ASR_VOCAB.values())


def _text_to_slug_tokens(text: str) -> list[str]:
    """Vietnamese phrase -> ASCII slug tokens matching the .dict vocabulary."""
    from common.vi_text import WORD_TO_SLUG

    toks: list[str] = []
    for w in text.lower().split():
        s = WORD_TO_SLUG.get(w.strip(".,!?;:"))
        if s:
            toks.append(s)
    return toks


def write_unigram_lm(path: Path, texts: list[str]) -> None:
    """ARPA unigram over ASCII slugs (tokens matching vi_bank_baseline.dict)."""
    counter: Counter[str] = Counter()
    for t in texts:
        counter.update(_text_to_slug_tokens(t))
    total = sum(counter.values())
    # PocketSphinx REQUIRES <s>/</s> in the LM (ngram_search.c: "Language model
    # does not contain </s>") — include them in vocab AND the header count.
    vocab = sorted(set(ASR_VOCAB.keys()) | set(counter.keys()) | {"<s>", "</s>"})
    lines = [
        "\\data\\",
        f"ngram 1={len(vocab)}",
        "",
        "\\1-grams:",
    ]
    # standard ARPA 1-gram line: log10(p) TAB word TAB backoff
    for w in vocab:
        if w in ("<s>", "</s>"):
            p = 1e-6
        else:
            c = counter.get(w, 0)
            p = (c + 1) / (total + len(vocab))  # add-1
        lines.append(f"{math.log10(p):.4f}\t{w}\t0.0000")
    lines += ["", "\\end\\"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_bigram_lm(path: Path, texts: list[str]) -> None:
    """ARPA bigram (add-k) over ASCII slugs, trained ONLY on the given texts.

    - log10 probabilities (ARPA standard, NOT dB)
    - `ngram 1=` / `ngram 2=` match the emitted row counts exactly (incl <s>)
    - highest order (2-gram) lines carry NO backoff column
    """
    uni: Counter[str] = Counter()
    bi: Counter[tuple[str, str]] = Counter()
    for t in texts:
        ws = ["<s>"] + _text_to_slug_tokens(t) + ["</s>"]
        uni.update(ws)
        bi.update(zip(ws, ws[1:]))
    vocab = sorted(set(ASR_VOCAB.keys()) | set(uni.keys()) | {"<s>", "</s>"})
    V = len(vocab)
    total_uni = sum(uni.values())
    k = 1.0  # add-k / Laplace

    bigrams: list[tuple[float, str, str]] = []
    for w1 in vocab:
        cw = uni.get(w1, 0)
        for w2 in vocab:
            c = bi.get((w1, w2), 0)
            if c == 0 and cw == 0 and w1 not in ("<s>", "</s>"):
                continue
            p = (c + k) / (cw + k * V)
            bigrams.append((math.log10(p), w1, w2))

    uni_lines: list[str] = []
    for w in vocab:
        p = (uni.get(w, 0) + 1) / (total_uni + V)
        uni_lines.append(f"{math.log10(p):.4f}\t{w}\t0.0000")

    lines = ["\\data\\", f"ngram 1={V}", f"ngram 2={len(bigrams)}", "", "\\1-grams:"] + uni_lines
    lines += ["", "\\2-grams:"]
    for logp, w1, w2 in bigrams:
        lines.append(f"{logp:.4f}\t{w1} {w2}")
    lines += ["", "\\end\\"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_all(data_dir: Path = DATA_DIR, models_dir: Path = MODELS_DIR) -> dict:
    """Write lexicons + JSGF + LMs into models_dir, LM trained on data_dir train split."""
    data_dir = Path(data_dir)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    dict_path = get_model_dict_path()
    phones = read_allowed_phones(dict_path)
    noise_phones = get_noise_phones()
    allowed = phones | noise_phones
    print(f"en-us phone inventory: {len(phones)} phones + noisedict {sorted(noise_phones)}")
    print(f"phones: {', '.join(sorted(phones))}")

    baseline = models_dir / "vi_bank_baseline.dict"
    adapted = models_dir / "vi_bank_adapted.dict"
    jsgf = models_dir / "vi_bank.jsgf"
    lm_base = models_dir / "vi_bank_baseline.lm"
    lm_adapt = models_dir / "vi_bank_adapted.lm"

    write_baseline_dict(baseline)
    write_adapted_dict(adapted)
    write_jsgf(jsgf)
    train_texts = load_train_texts(data_dir)
    write_unigram_lm(lm_base, train_texts)
    write_bigram_lm(lm_adapt, train_texts)

    validate_dict_phones(baseline, allowed)
    validate_dict_phones(adapted, allowed)
    print(f"OK: {baseline.name}, {adapted.name}, {jsgf.name}, {lm_base.name}, {lm_adapt.name}")
    print(f"LM trained on {len(train_texts)} train-split texts ONLY")
    return {"models_dir": str(models_dir), "data_dir": str(data_dir), "n_train_texts": len(train_texts)}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Build PocketSphinx lexicons/JSGF/LMs")
    ap.add_argument("--data-dir", default=str(DATA_DIR),
                    help="dataset dir with manifest.json (default data/speech_vi)")
    ap.add_argument("--models-dir", default=str(MODELS_DIR),
                    help="output dir for dict/lm/jsgf (default asr/models)")
    args = ap.parse_args()
    build_all(Path(args.data_dir), Path(args.models_dir))


if __name__ == "__main__":
    main()
