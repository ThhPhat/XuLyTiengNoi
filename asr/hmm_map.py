"""hmmlearn Left-to-right (Bakis) GaussianHMM + UBM MAP mean adaptation.

MAP formula (tau = 16.0), implemented for real:
    mu_hat[w,k] = (n[w,k] * x_bar[w,k] + tau * mu0[k]) / (n[w,k] + tau)

Per-word Bakis HMMs (trained on train-split isolated words) provide
log-likelihood scoring for isolated-word recognition and hybrid rescoring.
Pickles are saved with a warning: only load files you produced yourself.
"""

from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from asr.features import extract_mfcc  # noqa: E402
from common.audio_io import load_audio, TARGET_SR  # noqa: E402

N_COMPONENTS = 5
TAU = 16.0
MIN_COVAR = 1e-3


def make_bakis_hmm(n_comp: int = N_COMPONENTS, n_features: int = 13, seed: int = 42):
    """Left-to-right Bakis GaussianHMM with fixed startprob/transmat skeleton."""
    from hmmlearn import hmm as _hmm

    startprob = np.zeros(n_comp)
    startprob[0] = 1.0
    transmat = np.zeros((n_comp, n_comp))
    for i in range(n_comp - 1):
        transmat[i, i] = 0.6
        transmat[i, i + 1] = 0.4
    transmat[n_comp - 1, n_comp - 1] = 1.0
    model = _hmm.GaussianHMM(
        n_components=n_comp, covariance_type="diag", n_iter=60, tol=1e-3,
        min_covar=MIN_COVAR, random_state=seed,
        init_params="mc", params="tmc", transmat_prior=1.0 + transmat,
        # Keep unoccupied states finite on short, nearly constant recordings.
        means_weight=1e-3, covars_weight=1.01,
    )
    model.startprob_ = startprob
    model.transmat_ = transmat
    model.n_features = n_features
    return model


@dataclass
class UBMMAPModel:
    """Universal Background Model + MAP-adapted per-word HMMs."""

    ubm: object = None
    word_models: dict[str, object] = field(default_factory=dict)
    word_list: list[str] = field(default_factory=list)

    digit_model: dict | None = None

    def score_word(self, feats: np.ndarray, word: str) -> float:
        m = self.word_models.get(word)
        if m is None:
            return -1e18
        try:
            return float(m.score(feats))
        except Exception:
            return -1e18

    def classify(self, feats: np.ndarray) -> tuple[str, float]:
        best_w, best_s = "", -1e18
        for w in self.word_list:
            s = self.score_word(feats, w)
            if s > best_s:
                best_w, best_s = w, s
        return best_w, best_s


def _frames_from_entries(entries: list[dict], base_dir: Path) -> tuple[list[np.ndarray], dict[str, list[np.ndarray]]]:
    """Extract 13-dim MFCC frames for all entries; returns (all_frames, per_word_frames)."""
    per_word: dict[str, list[np.ndarray]] = {}
    all_frames: list[np.ndarray] = []
    for e in entries:
        p = base_dir / e["path"]
        if not p.exists():
            continue
        sig, sr = load_audio(p, TARGET_SR)
        feats = extract_mfcc(sig, sr)[:13, :].T.astype(np.float64)  # (T, 13)
        if feats.shape[0] < 4:
            continue
        all_frames.append(feats)
        # key by ASCII slug when available (matches .dict/HMM label space)
        label = e.get("slug") or e["text"]
        per_word.setdefault(label, []).append(feats)
    return all_frames, per_word


def train_ubm_and_map(train_entries: list[dict], base_dir: Path, seed: int = 42) -> UBMMAPModel:
    """Train UBM on all train frames, then MAP-adapt means per word."""
    print("  [hmm_map] extracting train frames...")
    all_frames, per_word = _frames_from_entries(train_entries, base_dir)
    if not all_frames:
        raise RuntimeError("no usable train audio for UBM")
    lengths = [len(frames) for frames in all_frames]
    X = np.concatenate(all_frames, axis=0)
    print(f"  [hmm_map] UBM training on {X.shape[0]} frames x {X.shape[1]} dims")
    ubm = make_bakis_hmm(n_comp=N_COMPONENTS, n_features=X.shape[1], seed=seed)
    try:
        ubm.fit(X, lengths)
    except ValueError as exc:
        print(f"  [hmm_map] UBM fit strict issue ({exc}); retry with smaller floor")
        ubm = make_bakis_hmm(n_comp=N_COMPONENTS, n_features=X.shape[1], seed=seed)
        ubm.min_covar = 1e-2
        ubm.fit(X, lengths)

    model = UBMMAPModel(ubm=ubm, word_list=sorted(per_word.keys()))
    mu0 = ubm.means_.copy()  # (n_comp, n_features)
    for word, flist in per_word.items():
        Xw = np.concatenate(flist, axis=0)
        try:
            # Gauvain-Lee UBM-MAP: adapt the UBM itself with the word's frames,
            # using UBM posteriors so state k aligns exactly with mu0[k].
            post = ubm.predict_proba(Xw, [len(f) for f in flist])  # (T, n_comp)
            n_k = post.sum(axis=0)  # (n_comp,)
            xbar = (post.T @ Xw) / np.maximum(n_k[:, None], 1e-10)
            mu_w = (n_k[:, None] * xbar + TAU * mu0) / (n_k[:, None] + TAU)
            m = make_bakis_hmm(n_comp=N_COMPONENTS, n_features=X.shape[1], seed=seed)
            m.startprob_ = ubm.startprob_.copy()
            m.transmat_ = ubm.transmat_.copy()
            m.means_ = mu_w.copy()
            # hmmlearn 0.3.3 keeps diag covars_ expanded to (K, D, D); the
            # covars_ SETTER for 'diag' expects (K, D) — take the diagonal.
            cv = np.asarray(ubm.covars_, dtype=np.float64)
            if cv.ndim == 3:
                cv = np.stack([np.diag(cv[k]) for k in range(cv.shape[0])], axis=0)
            m.covars_ = cv.copy()
            if not np.isfinite(m.score(flist[0])):
                raise ValueError("Non-finite HMM score")
            model.word_models[word] = m
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Cannot train HMM for {word}: {exc}") from exc
    missing = {e.get("slug") or e["text"] for e in train_entries} - set(model.word_models)
    if missing:
        raise RuntimeError(f"No usable frames for {sorted(missing)}")
    print(f"  [hmm_map] MAP-adapted HMMs for {len(model.word_models)}/{len(model.word_list)} words (tau={TAU})")
    from asr.digits import train_digits
    model.digit_model = train_digits(train_entries, base_dir)
    return model


def save_model(model: UBMMAPModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_model(path: Path) -> UBMMAPModel:
    """Load a pickle produced by this repo. Never unpickle untrusted files."""
    with open(path, "rb") as f:
        return pickle.load(f)  # noqa: S301


if __name__ == "__main__":
    print("Use python -m asr.train_eval to train; this module only exposes helpers.")
