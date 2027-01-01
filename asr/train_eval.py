"""Train & evaluate the 4 ASR systems on the dataset, emit reports.

Systems (same test set for all):
1. pocketsphinx_baseline  - en-us AM + baseline dict + unigram LM
2. pocketsphinx_adapted   - en-us AM + multi-pron dict + JSGF/LM tuned on val
3. hmmlearn_bakis_map     - per-word Bakis HMM (UBM-MAP adapted), isolated words
4. hybrid_plus_mlp        - HMM-MAP + MLP rescorer (alpha tuned on val)

Metrics (self-written Levenshtein DP): WER, CER, exact match.
Outputs: asr/models/{hmm_map.pkl, mlp_rescorer.pkl, decoder_config.json}
         asr/reports/{metrics.json, summary.md, confusion_matrix.png}
trial.wav is decoded as an out-of-domain smoke sample (NOT counted in WER).

Usage: python -m asr.train_eval
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from asr import hmm_map, mlp_rescorer  # noqa: E402
from asr.sphinx_decoder import decode_file, decode_pcm, MODELS_DIR  # noqa: E402
from common.audio_io import load_audio, to_pcm16_bytes, TARGET_SR  # noqa: E402
from common.vi_text import ASR_VOCAB  # noqa: E402

REPORTS_DIR = ROOT / "asr" / "reports"
DATA_DIR = ROOT / "data" / "speech_vi"


# ---------------------------------------------------------------------------
# Metrics (standard DP implementations)
# ---------------------------------------------------------------------------

def levenshtein(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return dp[n]


def wer(ref_words: list[str], hyp_words: list[str]) -> float:
    """Word error rate; empty reference -> 0.0 if hyp empty else 1.0."""
    ref = list(ref_words)
    hyp = list(hyp_words)
    if len(ref) == 0:
        return 0.0 if len(hyp) == 0 else 1.0
    return levenshtein(ref, hyp) / len(ref)


def cer(ref_str: str, hyp_str: str) -> float:
    r = list(ref_str.replace(" ", ""))
    h = list(hyp_str.replace(" ", ""))
    if len(r) == 0:
        return 0.0 if len(h) == 0 else 1.0
    return levenshtein(r, h) / len(r)


def exact_match(refs: list[str], hyps: list[str]) -> float:
    if not refs:
        return 0.0
    return sum(1 for r, h in zip(refs, hyps) if r == h) / len(refs)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_manifest(data_dir: Path = DATA_DIR) -> dict:
    data_dir = Path(data_dir)
    man = data_dir / "manifest.json"
    if not man.exists():
        raise FileNotFoundError(
            f"{data_dir}/manifest.json missing - run the dataset build/import step first")
    return json.loads(man.read_text(encoding="utf-8"))


SKIP_TOKENS = {"<s>", "</s>", "<sil>", "(NULL)", "(2)", "(3)", "[SPEECH]", "[NOISE]", "[IGNORE]", "<error>"}


def ref_slug_tokens(entry: dict) -> list[str]:
    """Reference tokens in SLUG space (decoder outputs slugs, not Vietnamese)."""
    from asr.build_lexicon_lm import _text_to_slug_tokens

    if entry.get("type") == "word":
        return [entry["slug"]]
    return _text_to_slug_tokens(entry["text"])


def eval_entries(entries: list[dict], eval_fn, data_dir: Path = DATA_DIR) -> dict:
    refs, hyps, lat, per_item = [], [], [], []
    for e in entries:
        p = Path(data_dir) / e["path"]
        if not p.exists():
            continue
        ref_words = ref_slug_tokens(e)
        try:
            hyp_words, latency_ms = eval_fn(p)
        except Exception as exc:  # noqa: BLE001
            print(f"    decode failed {p.name}: {type(exc).__name__}: {exc}")
            hyp_words, latency_ms = ["<error>"], 0.0
        hyp_words = [w for w in hyp_words if w not in SKIP_TOKENS]
        refs.append(" ".join(ref_words))
        hyps.append(" ".join(hyp_words).lower())
        lat.append(latency_ms)
        per_item.append({"id": e["id"], "ref": " ".join(ref_words), "hyp": " ".join(hyp_words).lower(),
                         "wer": wer(ref_words, hyp_words)})
    w = float(np.mean([p["wer"] for p in per_item])) if per_item else 1.0
    c = float(np.mean([cer(r, h) for r, h in zip(refs, hyps)])) if refs else 1.0
    em = exact_match(refs, hyps) if refs else 0.0
    return {"wer": round(w, 4), "cer": round(c, 4), "exact_match": round(em, 4),
            "n": len(per_item), "avg_latency_ms": round(float(np.mean(lat)) if lat else 0.0, 1)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(data_dir: Path = DATA_DIR, models_dir: Path = MODELS_DIR,
         reports_dir: Path = REPORTS_DIR, skip_trial: bool = False) -> None:
    t_start = time.time()
    data_dir = Path(data_dir)
    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(data_dir)
    entries = manifest["entries"]
    by_split: dict[str, list[dict]] = {}
    for e in entries:
        by_split.setdefault(e["split"], []).append(e)
    print(f"dataset: { {k: len(v) for k, v in by_split.items()} }")

    metrics: dict[str, dict] = {}

    # ---- 1) pocketsphinx baseline on words + phrases ----
    print("[1/4] pocketsphinx_baseline")
    def eval_base(p: Path) -> tuple[list[str], float]:
        r = decode_file(p, mode="baseline", models_dir=models_dir)
        return r.words, r.latency_ms
    metrics["pocketsphinx_baseline"] = {
        "test_clean_words": eval_entries([e for e in by_split.get("test", []) if e["type"] == "word"], eval_base, data_dir),
        "test_clean_phrases": eval_entries([e for e in by_split.get("test", []) if e["type"] == "phrase"], eval_base, data_dir),
        "test_noisy_words": eval_entries([e for e in by_split.get("test_noisy", []) if e["type"] == "word"], eval_base, data_dir),
    }

    # ---- 2) pocketsphinx adapted: tune (lw, wip, use_jsgf) on VAL ----
    print("[2/4] pocketsphinx_adapted (val tuning)")
    val_words = [e for e in by_split.get("val", []) if e["type"] == "word"]  # FULL val split
    best_cfg, best_err = {"lw": 6.5, "wip": 1.0, "use_jsgf": True}, 1e18
    if val_words:
        for lw in (6.5, 9.0, 12.0):
            for wip in (0.5, 1.0):
                for jsgf in (True, False):
                    errs = []
                    for e in val_words:
                        try:
                            r = decode_file(data_dir / e["path"], mode="adapted", models_dir=models_dir,
                                            lw=lw, wip=wip, use_jsgf=jsgf)
                            hyp = [x for x in r.words if x not in SKIP_TOKENS]
                            errs.append(wer(ref_slug_tokens(e), hyp))
                        except Exception:
                            errs.append(1.0)
                    m = float(np.mean(errs))
                    print(f"    lw={lw} wip={wip} jsgf={jsgf} -> val_wer={m:.3f}")
                    if m < best_err:
                        best_err, best_cfg = m, {"lw": lw, "wip": wip, "use_jsgf": jsgf}
    print(f"    chosen: {best_cfg} (val_wer={best_err:.3f})")

    def eval_adapted(p: Path) -> tuple[list[str], float]:
        r = decode_file(p, mode="adapted", models_dir=models_dir, **best_cfg)
        return r.words, r.latency_ms
    metrics["pocketsphinx_adapted"] = {
        "config": best_cfg,
        "val_wer_tuning": round(best_err, 4),
        "test_clean_words": eval_entries([e for e in by_split.get("test", []) if e["type"] == "word"], eval_adapted, data_dir),
        "test_clean_phrases": eval_entries([e for e in by_split.get("test", []) if e["type"] == "phrase"], eval_adapted, data_dir),
        "test_noisy_words": eval_entries([e for e in by_split.get("test_noisy", []) if e["type"] == "word"], eval_adapted, data_dir),
    }

    # ---- 3) HMM-MAP + 4) hybrid MLP on isolated words ----
    print("[3/4] hmmlearn_bakis_map (UBM + MAP)")
    train_words = [e for e in by_split.get("train", []) if e["type"] == "word"]
    if not train_words:
        raise RuntimeError("No train word entries found in manifest")
    hmm_model = hmm_map.train_ubm_and_map(train_words, data_dir)
    hmm_map.save_model(hmm_model, models_dir / "hmm_map.pkl")

    def eval_hmm(p: Path) -> tuple[list[str], float]:
        sig, sr = load_audio(p, TARGET_SR)
        feats = hmm_map.extract_mfcc(sig, sr)[:13, :].T.astype(np.float64)
        t0 = time.perf_counter()
        w, s = hmm_model.classify(feats)
        return ([w] if w else ["<none>"]), (time.perf_counter() - t0) * 1000.0
    metrics["hmmlearn_bakis_map"] = {
        "n_word_models": len(hmm_model.word_models),
        "test_clean_words": eval_entries([e for e in by_split.get("test", []) if e["type"] == "word"], eval_hmm, data_dir),
        "test_noisy_words": eval_entries([e for e in by_split.get("test_noisy", []) if e["type"] == "word"], eval_hmm, data_dir),
    }

    print("[4/4] hybrid_plus_mlp")
    rescorer = mlp_rescorer.MLPRescorer()
    info = rescorer.fit_words(train_words, data_dir)
    # alpha tuned on the FULL val isolated-word split
    val_hmm = [e for e in by_split.get("val", []) if e["type"] == "word"]
    best_alpha, best_acc = 0.5, -1.0
    if val_hmm and info.get("trained"):
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            correct = 0
            for e in val_hmm:
                sig, sr = load_audio(data_dir / e["path"], TARGET_SR)
                feats = hmm_map.extract_mfcc(sig, sr)[:13, :].T.astype(np.float64)
                hs = {w: hmm_model.score_word(feats, w) for w in hmm_model.word_list}
                w_, _ = rescorer.hybrid_score(hs, sig, alpha, sr)
                correct += 1 if w_ == e["slug"] else 0
            acc = correct / max(1, len(val_hmm))
            print(f"    alpha={alpha} -> val_acc={acc:.3f}")
            if acc > best_acc:
                best_acc, best_alpha = acc, alpha
    print(f"    chosen alpha={best_alpha} (val_acc={best_acc:.3f})")
    # lexicon confusion correction learned from train/val decodes ONLY
    pairs = []
    for e in by_split.get("train", []) + by_split.get("val", []):
        if e["type"] != "word" or not (data_dir / e["path"]).exists():
            continue
        try:
            r = decode_file(data_dir / e["path"], mode="adapted", models_dir=models_dir, **best_cfg)
            hyp = " ".join(x for x in r.words if x not in SKIP_TOKENS)
            pairs.append((e["slug"], hyp))
        except Exception:
            continue
    rescorer.learn_confusions(pairs)
    rescorer.save(models_dir / "mlp_rescorer.pkl")

    def eval_hybrid(p: Path) -> tuple[list[str], float]:
        sig, sr = load_audio(p, TARGET_SR)
        feats = hmm_map.extract_mfcc(sig, sr)[:13, :].T.astype(np.float64)
        t0 = time.perf_counter()
        hs = {w: hmm_model.score_word(feats, w) for w in hmm_model.word_list}
        w_, _ = rescorer.hybrid_score(hs, sig, best_alpha, sr)
        w_ = rescorer.correct(w_)
        return ([w_] if w_ else ["<none>"]), (time.perf_counter() - t0) * 1000.0
    metrics["hybrid_plus_mlp"] = {
        "alpha": best_alpha,
        "mlp_info": info,
        "test_clean_words": eval_entries([e for e in by_split.get("test", []) if e["type"] == "word"], eval_hybrid, data_dir),
        "test_noisy_words": eval_entries([e for e in by_split.get("test_noisy", []) if e["type"] == "word"], eval_hybrid, data_dir),
    }

    # ---- cross-voice ----
    if manifest.get("cross_voice_available"):
        voices = manifest.get("voices", [])
        if len(voices) >= 2:
            other = voices[1]
            cross = [e for e in by_split.get("test", []) if e.get("voice") == other and e["type"] == "word"]
            if cross:
                metrics["cross_voice_test"] = {
                    "voice": other,
                    "words_adapted": eval_entries(cross, eval_adapted, data_dir),
                    "words_baseline": eval_entries(cross, eval_base, data_dir),
                }

    # ---- out-of-domain smoke: trial.wav (NOT counted in WER) ----
    trial = ROOT / "trial.wav"
    if not skip_trial and trial.exists():
        sig, sr = load_audio(trial, TARGET_SR)
        pcm = to_pcm16_bytes(sig)
        t0 = time.perf_counter()
        try:
            r_base = decode_pcm(pcm, mode="baseline", models_dir=models_dir)
            r_ad = decode_pcm(pcm, mode="adapted", models_dir=models_dir, **best_cfg)
            metrics["out_of_domain_smoke"] = {
                "file": "trial.wav",
                "note": "No reference transcript; hypotheses are printed only, NOT scored.",
                "baseline_hyp": r_base.text, "baseline_ms": round(r_base.latency_ms, 1),
                "adapted_hyp": r_ad.text, "adapted_ms": round(r_ad.latency_ms, 1),
            }
            print(f"    trial.wav baseline hyp: '{r_base.text}' ({r_base.latency_ms:.0f} ms)")
            print(f"    trial.wav adapted  hyp: '{r_ad.text}' ({r_ad.latency_ms:.0f} ms)")
        except Exception as exc:  # noqa: BLE001
            metrics["out_of_domain_smoke"] = {"file": "trial.wav", "error": f"{type(exc).__name__}: {exc}"}

    (models_dir / "decoder_config.json").write_text(
        json.dumps({"adapted_config": best_cfg, "hybrid_alpha": best_alpha}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    metrics["_meta"] = {"elapsed_s": round(time.time() - t_start, 1),
                        "data_source": manifest.get("source"),
                        "cross_voice_available": manifest.get("cross_voice_available", False),
                        "models_dir": str(models_dir)}
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")

    # confusion matrix plot for isolated words (adapted decoder, test_clean)
    # ONLY when the test split actually has word entries (real-voice subsets may not)
    test_word_entries = [e for e in by_split.get("test", []) if e["type"] == "word"]
    if not test_word_entries:
        print("confusion matrix skipped: no word entries in the test split")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if test_word_entries:
            labels = sorted({e["slug"] for e in test_word_entries})
            idx = {w: i for i, w in enumerate(labels)}
            n = len(labels)
            # +1 final column shows honest empty/OOV hypotheses (NO diagonal fallback)
            M = np.zeros((n, n + 1), dtype=int)
            oov_col = n
            for e in test_word_entries:
                r = decode_file(data_dir / e["path"], mode="adapted", models_dir=models_dir, **best_cfg)
                hyp = " ".join(x for x in r.words if x not in SKIP_TOKENS)
                ri = idx[e["slug"]]
                M[ri, idx.get(hyp, oov_col)] += 1
            fig, ax = plt.subplots(figsize=(12, 9))
            im = ax.imshow(M, cmap="viridis")
            ax.set_xticks(range(n + 1))
            ax.set_xticklabels(labels + ["<OOV/EMPTY>"], rotation=90, fontsize=7)
            ax.set_yticks(range(n))
            ax.set_yticklabels(labels, fontsize=7)
            ax.set_xlabel("Hypothesis (adapted decoder)")
            ax.set_ylabel("Reference")
            ax.set_title("Isolated-word confusion — pocketsphinx_adapted, test_clean")
            fig.colorbar(im)
            fig.tight_layout()
            fig.savefig(reports_dir / "confusion_matrix.png", dpi=110)
            plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        print(f"confusion matrix plot failed: {type(exc).__name__}: {exc}")

    # summary.md
    def fmt(d: dict) -> str:
        return f"WER {d['wer']:.3f} / CER {d['cer']:.3f} / EM {d['exact_match']:.3f} (n={d['n']}, {d['avg_latency_ms']} ms)"

    lines = [
        "# ASR Evaluation Summary",
        "",
        f"- Data source: `{manifest.get('source')}` (voices: {', '.join(manifest.get('voices', []))})",
        f"- Cross-voice eval: {'yes' if manifest.get('cross_voice_available') else 'no (no held-out speaker)'}",
        f"- SphinxTrain `bw`/`map_adapt`: NOT available on Windows (acoustic adaptation done via UBM-MAP on GaussianHMM).",
        f"- `torch`: NOT installed (MLP from scikit-learn).",
        f"- Reference: R. Jimerson, K. Simha, R. Ptucha, E. Prud'hommeaux, \"Improving ASR output for endangered language documentation\", SLTU 2018.",
        "",
        "| System | test_clean words | test_clean phrases | test_noisy words |",
        "|---|---|---|---|",
    ]
    if manifest.get("source") == "real_voice":
        lines += [
            "",
            "## Real-voice training notes (honest limitations)",
            "",
            f"- Data is REAL human voice (`real_voice`); {len(hmm_model.word_models)} of {len(ASR_VOCAB)} vocab words actually had train samples and got HMM-MAP models.",
            "- SphinxTrain (`bw`/`map_adapt`/`sphinx_fe`) is NOT available on Windows, so the PocketSphinx `en-us` acoustic model was NOT retrained; only the lexicon/LM, GaussianHMM-MAP word models, MLP rescorer and hybrid alpha were (re)trained from real voice.",
            "- With a tiny real-voice test split (possibly 1 sample/word) the metrics below are indicative only and are NOT comparable to the synthetic dataset numbers.",
        ]
    def _na_stub() -> dict:
        return {"wer": "n/a", "cer": "n/a", "exact_match": "n/a", "n": 0, "avg_latency_ms": 0}

    for sysname in ("pocketsphinx_baseline", "pocketsphinx_adapted", "hmmlearn_bakis_map", "hybrid_plus_mlp"):
        m = metrics.get(sysname, {})
        w = m.get("test_clean_words", _na_stub())
        p = m.get("test_clean_phrases", _na_stub())
        n = m.get("test_noisy_words", _na_stub())
        lines.append(f"| {sysname} | WER {w.get('wer', 'n/a')} CER {w.get('cer', 'n/a')} EM {w.get('exact_match', 'n/a')} | "
                     f"WER {p.get('wer', 'n/a')} EM {p.get('exact_match', 'n/a')} | WER {n.get('wer', 'n/a')} EM {n.get('exact_match', 'n/a')} |")
    cv = metrics.get("cross_voice_test")
    if cv:
        lines += ["", f"## Cross-voice ({cv['voice']})", "", f"- adapted: {fmt(cv['words_adapted'])}", f"- baseline: {fmt(cv['words_baseline'])}"]
    if "out_of_domain_smoke" in metrics:
        s = metrics["out_of_domain_smoke"]
        lines += ["", "## Out-of-domain smoke (trial.wav)", "",
                  f"- baseline hypothesis: `{s.get('baseline_hyp', '')}` ({s.get('baseline_ms', '?')} ms)",
                  f"- adapted hypothesis: `{s.get('adapted_hyp', '')}` ({s.get('adapted_ms', '?')} ms)",
                  "- No reference transcript: NOT included in WER."]
    lines += ["", "## Limitations", ""]
    if manifest.get("source") == "real_voice":
        lines.append("- Voices are REAL human recordings collected via the GUI/CLI import; evaluation quality is limited by the number of takes per word.")
    else:
        lines.append("- Voices are edge_tts neural TTS (or offline formant fallback if network failed); real human speech is expected to score worse.")
    lines += [
        "- Lexicon uses approximate ARPAbet transliterations of Vietnamese words (en-us acoustic model).",
        f"- Hybrid alpha={best_alpha} and decoder config {best_cfg} were tuned on the val split only."]
    (reports_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"reports written to {reports_dir} ({metrics['_meta']['elapsed_s']}s)")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Train & evaluate the 4 ASR systems")
    ap.add_argument("--data-dir", default=str(DATA_DIR),
                    help="dataset dir with manifest.json (default data/speech_vi)")
    ap.add_argument("--models-dir", default=str(MODELS_DIR),
                    help="output dir for hmm_map.pkl/mlp_rescorer.pkl/decoder_config.json (default asr/models)")
    ap.add_argument("--reports-dir", default=str(REPORTS_DIR),
                    help="output dir for metrics.json/summary.md/confusion_matrix.png (default asr/reports)")
    ap.add_argument("--skip-trial", action="store_true", help="skip the out-of-domain trial.wav decode")
    args = ap.parse_args()
    main(Path(args.data_dir), Path(args.models_dir), Path(args.reports_dir), skip_trial=args.skip_trial)
