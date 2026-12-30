"""MLP rescorer (sklearn MLPClassifier) — low-resource ASR rescoring.

Approach follows R. Jimerson, K. Simha, R. Ptucha, E. Prud'hommeaux,
"Improving ASR output for endangered language documentation", SLTU 2018
(neural-network rescoring on top of a low-resource ASR; no numbers invented
here — the paper is cited for the *approach* only).

Two concrete uses:
1. Isolated-word hybrid: linear mix of GaussianHMM-MAP log-likelihood and
   MLP log-probability, score = alpha*hmm_norm + (1-alpha)*mlp_logprob,
   alpha tuned on the val split.
2. Utterance-level N-best rescorer: features = (acoustic score, log length,
   keyword LM indicator) per candidate; trained on train/val decodes.
   Plus a lexicon confusion-correction map learned from train/val
   (clearly separated from acoustic rescoring in the report).
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from asr.features import extract_utterance_summary  # noqa: E402
from common.audio_io import load_audio, TARGET_SR  # noqa: E402


def make_mlp(seed: int = 42, early_stopping: bool = True):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(128, 64), activation="relu",
            max_iter=300, early_stopping=early_stopping, random_state=seed,
        )),
    ])


def build_word_training_set(entries: list[dict], base_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Utterance-summary features for isolated word entries."""
    X, y = [], []
    labels = sorted({(e.get("slug") or e["text"]) for e in entries if e.get("type") == "word"})
    for e in entries:
        if e.get("type") != "word":
            continue
        p = base_dir / e["path"]
        if not p.exists():
            continue
        sig, sr = load_audio(p, TARGET_SR)
        X.append(extract_utterance_summary(sig, sr))
        y.append(labels.index(e.get("slug") or e["text"]))
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64), labels


class MLPRescorer:
    """Isolated-word classifier + N-best rescorer + confusion correction map."""

    def __init__(self) -> None:
        self.pipeline = None
        self.labels: list[str] = []
        self.confusion_map: dict[str, str] = {}

    def fit_words(self, train_entries: list[dict], base_dir: Path, seed: int = 42) -> dict:
        X, y, labels = build_word_training_set(train_entries, base_dir)
        if len(X) < 8 or len(labels) < 2:
            print(f"  [mlp] too few samples ({len(X)}) -> MLP disabled")
            return {"n_train": len(X), "labels": len(labels), "trained": False, "early_stopping": False}
        # early_stopping needs a stratified validation split; with tiny real-voice
        # datasets (e.g. 10 digits x 1-3 takes) it can raise ValueError. Only
        # enable it when there is enough data and every class has >= 2 samples.
        from collections import Counter

        min_class = min(Counter(y.tolist()).values())
        use_es = (len(X) >= max(40, 4 * len(labels))) and min_class >= 2
        self.pipeline = make_mlp(seed, early_stopping=use_es)
        try:
            self.pipeline.fit(X, y)
        except ValueError as exc:
            print(f"  [mlp] fit failed with early_stopping={use_es} ({exc}); retrying without it")
            use_es = False
            self.pipeline = make_mlp(seed, early_stopping=False)
            self.pipeline.fit(X, y)
        self.labels = labels
        acc = float(self.pipeline.score(X, y))
        print(f"  [mlp] trained on {len(X)} samples, {len(labels)} words, train-acc={acc:.3f} "
              f"(early_stopping={use_es})")
        return {"n_train": len(X), "labels": len(labels), "trained": True, "train_acc": acc,
                "early_stopping": use_es}

    def log_proba(self, sig: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
        if self.pipeline is None:
            return np.array([])
        x = extract_utterance_summary(sig, sr).reshape(1, -1)
        lp = self.pipeline.predict_log_proba(x)[0]
        return lp

    def hybrid_scores_all(self, hmm_scores: dict[str, float], sig: np.ndarray, alpha: float,
                          sr: int = TARGET_SR) -> dict[str, float]:
        """alpha*hmm_z + (1-alpha)*mlp_z for EVERY vocab word (top_k support).

        BOTH scales are z-score normalized first so the linear mix compares
        comparable quantities (raw HMM log-likelihood and MLP log-probability
        live on different scales).
        """
        if not hmm_scores:
            return {}
        words = list(hmm_scores.keys())
        h = np.array([hmm_scores[w] for w in words], dtype=np.float64)
        hz = (h - h.mean()) / (h.std() + 1e-9)
        lp = self.log_proba(sig, sr)
        if lp.size:
            lpf = np.full(len(self.labels), float(lp.min()) - 5.0, dtype=np.float64)
            for i, v in enumerate(lp):
                if i < len(lpf):
                    lpf[i] = v
            lz = (lpf - lpf.mean()) / (lpf.std() + 1e-9)
        else:
            lz = np.zeros(len(self.labels), dtype=np.float64)
        scores: dict[str, float] = {}
        for i, w in enumerate(words):
            idx = self.labels.index(w) if w in self.labels else -1
            mlp_z = float(lz[idx]) if 0 <= idx < len(lz) else float(lz.min() if lz.size else 0.0)
            scores[w] = float(alpha * hz[i] + (1.0 - alpha) * mlp_z)
        return scores

    def hybrid_score(self, hmm_scores: dict[str, float], sig: np.ndarray, alpha: float,
                     sr: int = TARGET_SR) -> tuple[str, float]:
        """Best (word, score) of hybrid_scores_all (same tie-break as before)."""
        scores = self.hybrid_scores_all(hmm_scores, sig, alpha, sr)
        if not scores:
            return "", -1e18
        best_w = max(scores, key=lambda k: scores[k])
        return best_w, scores[best_w]

    def learn_confusions(self, pairs: list[tuple[str, str]]) -> None:
        """pairs = (reference_text, asr_hyp_text) from train/val only."""
        from collections import Counter

        wrong: Counter[tuple[str, str]] = Counter()
        for ref, hyp in pairs:
            if ref != hyp and hyp:
                wrong[(hyp, ref)] += 1
        self.confusion_map = {h: r for (h, r), c in wrong.items() if c >= 2}

    def correct(self, text: str) -> str:
        return self.confusion_map.get(text, text)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"pipeline": self.pipeline, "labels": self.labels,
                         "confusion_map": self.confusion_map}, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: Path) -> "MLPRescorer":
        with open(path, "rb") as f:
            d = pickle.load(f)  # noqa: S301
        obj = MLPRescorer()
        obj.pipeline = d.get("pipeline")
        obj.labels = d.get("labels", [])
        obj.confusion_map = d.get("confusion_map", {})
        return obj
