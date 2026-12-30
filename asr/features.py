"""Acoustic feature extraction: 39-dim MFCC(13)+delta+delta-delta with CMVN,
plus a fixed-size utterance summary vector for the MLP rescorer.

n_fft=512, win_length=400 (25 ms), hop_length=160 (10 ms), fmin=80, fmax=7600.
"""

from __future__ import annotations

import numpy as np

N_MFCC = 13
FEATURE_DIM = 3 * N_MFCC
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
FMIN = 80.0
FMAX = 7600.0
EPS = 1e-6


def extract_mfcc(signal: np.ndarray, sr: int = 16000) -> np.ndarray:
    """(39, T) float32 matrix: MFCC13 stacked with deltas and delta-deltas, CMVN'd."""
    import librosa

    x = np.asarray(signal, dtype=np.float32).reshape(-1)
    # pad very short signals so the STFT has >= 2 frames (delta needs 2)
    if x.size < WIN_LENGTH:
        x = np.pad(x, (0, WIN_LENGTH - x.size))
    n_fft = min(N_FFT, max(64, 1 << (x.size - 1).bit_length())) if x.size < N_FFT else N_FFT
    m = librosa.feature.mfcc(
        y=x, sr=sr, n_mfcc=N_MFCC, n_fft=n_fft, win_length=min(WIN_LENGTH, x.size),
        hop_length=HOP_LENGTH, fmin=FMIN, fmax=min(FMAX, sr / 2.0),
    ).astype(np.float32)
    delta = librosa.feature.delta(m, width=3, axis=-1).astype(np.float32)
    delta2 = librosa.feature.delta(delta, width=3, axis=-1).astype(np.float32)
    feats = np.concatenate([m, delta, delta2], axis=0)  # (39, T)
    # utterance-level CMVN (guarded against zero-variance)
    mu = feats.mean(axis=1, keepdims=True)
    sd = feats.std(axis=1, keepdims=True) + EPS
    feats = (feats - mu) / sd
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats.astype(np.float32)


def extract_utterance_summary(signal: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Fixed-size summary vector for MLPClassifier input (no NaN/Inf).

    Layout: mfcc mean(13) + mfcc std(13) + delta mean(13) + zcr + rms + centroid
    = 41 dims.
    """
    import librosa

    x = np.asarray(signal, dtype=np.float32).reshape(-1)
    if x.size < WIN_LENGTH:
        x = np.pad(x, (0, WIN_LENGTH - x.size))
    mfcc = librosa.feature.mfcc(
        y=x, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, win_length=min(WIN_LENGTH, x.size),
        hop_length=HOP_LENGTH, fmin=FMIN, fmax=min(FMAX, sr / 2.0),
    ).astype(np.float64)
    dm = np.abs(np.diff(mfcc, axis=-1)).mean(axis=-1)
    zcr = float(librosa.feature.zero_crossing_rate(x, frame_length=WIN_LENGTH, hop_length=HOP_LENGTH).mean())
    rms = float(librosa.feature.rms(y=x, frame_length=WIN_LENGTH, hop_length=HOP_LENGTH).mean())
    cent = float(librosa.feature.spectral_centroid(y=x, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH).mean())
    vec = np.concatenate([mfcc.mean(axis=-1), mfcc.std(axis=-1), dm, [zcr, rms, cent]]).astype(np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec
