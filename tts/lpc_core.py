"""LPC analysis core — Levinson-Durbin written BY HAND (no library solver).

Conventions:
    A(z) = 1 + a_1 z^-1 + ... + a_p z^-p
    a = [1, a_1, ..., a_p]  (np.ndarray, length order+1)
    r = autocorrelation R[0..order]
    err = prediction error energy (E_p)
    k = reflection coefficients

Safety: float64, diagonal loading on R[0], early stop when E <= 1e-12,
clamp |k| <= 0.995, plus stabilize_lpc() shrinking root radii to < max_radius.
"""

from __future__ import annotations

import numpy as np

lpc_order_default = 14  # sr=16 kHz rule: p ~ fs/1000 + 2..4 => 14..18


def pre_emphasis(x: np.ndarray, alpha: float = 0.97) -> np.ndarray:
    """y[n] = x[n] - alpha * x[n-1] (y[0] = x[0])."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return x.copy()
    y = np.empty_like(x)
    y[0] = x[0]
    y[1:] = x[1:] - alpha * x[:-1]
    return y


def de_emphasis(x: np.ndarray, alpha: float = 0.97) -> np.ndarray:
    """Inverse of pre_emphasis: y[n] = x[n] + alpha * y[n-1] (scalar IIR, no lfilter)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.empty_like(x)
    acc = 0.0
    for i, v in enumerate(x):
        acc = v + alpha * acc
        y[i] = acc
    return y


def frame_signal(x: np.ndarray, sr: int, win_ms: float = 25.0, hop_ms: float = 10.0) -> np.ndarray:
    """Frame into (n_frames, win_len) with Hamming window; zero-pads the tail.

    Safe for signals shorter than one frame (returns at least 1 frame).
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    win_len = max(8, int(sr * win_ms / 1000.0))
    hop = max(1, int(sr * hop_ms / 1000.0))
    if x.size < win_len:
        x = np.pad(x, (0, win_len - x.size))
    n_frames = 1 + int(np.ceil((x.size - win_len) / hop))
    pad_needed = (n_frames - 1) * hop + win_len - x.size
    if pad_needed > 0:
        x = np.pad(x, (0, pad_needed))
    idx = np.arange(win_len)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx]
    window = np.hamming(win_len)
    return frames * window[None, :]


def autocorrelation(frame: np.ndarray, order: int) -> np.ndarray:
    """Biased windowed autocorrelation R[0..order] in float64 (Toeplitz PSD)."""
    f = np.asarray(frame, dtype=np.float64).reshape(-1)
    n = f.size
    m = min(order, n - 1)
    r = np.zeros(order + 1, dtype=np.float64)
    for k in range(m + 1):
        r[k] = float(np.dot(f[: n - k], f[k:])) / n
    if m < order:
        r[m + 1:] = 0.0
    return r


def levinson_durbin(r: np.ndarray, order: int) -> tuple[np.ndarray, float, np.ndarray]:
    """Solve LPC via Durbin's recursion (Yule-Walker). Returns (a, err, k).

    Solves Toeplitz{r}[0..p-1] . a[1..p] = -r[1..p] for A(z) = 1 + sum a_j z^-j:
        k_1 = -r[1]/r[0]; a_j <- a_j + k_i * a_{i-j}; a_i = k_i; e *= (1-k_i^2)
    Guards: r[0] <= 1e-12 -> a=[1,0,...], err=0, k=0.
            diagonal loading r[0] *= (1 + 1e-6).
            stop early when e <= 1e-12; clamp |k_i| <= 0.995.
    """
    r = np.asarray(r, dtype=np.float64).reshape(-1)
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    k = np.zeros(order, dtype=np.float64)
    if r.size < 2 or r[0] <= 1e-12:
        return a, 0.0, k
    r = r.copy()
    r[0] *= 1.0 + 1e-6  # diagonal loading against degenerate matrices
    e = r[0]
    for i in range(1, order + 1):
        if i >= r.size:
            break
        acc = r[i] + float(np.dot(a[1:i], r[i - 1 : 0 : -1])) if i > 1 else r[i]
        ki = -acc / e if abs(e) > 1e-300 else 0.0
        if not np.isfinite(ki):
            break
        ki = float(np.clip(ki, -0.995, 0.995))
        k[i - 1] = ki
        a_new = a.copy()
        a_new[i] = ki
        if i > 1:
            a_new[1:i] = a[1:i] + ki * a[1:i][::-1]
        a = a_new
        e = e * (1.0 - ki * ki)
        if e <= 1e-12:
            break
    return a, float(max(e, 0.0)), k


def lpc_from_frame(frame: np.ndarray, order: int) -> tuple[np.ndarray, float, bool]:
    """autocorrelation + levinson_durbin + stabilize; returns (a, err, was_fixed)."""
    r = autocorrelation(frame, order)
    a, err, _k = levinson_durbin(r, order)
    if not np.isfinite(err):
        err = 0.0
    a, was_fixed = stabilize_lpc(a)
    return a, err, was_fixed


def stabilize_lpc(a: np.ndarray, max_radius: float = 0.99) -> tuple[np.ndarray, bool]:
    """Shrink roots with |z| >= max_radius inward (same angle). Returns (a_new, was_fixed)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    if a.size <= 1:
        return a.copy(), False
    try:
        roots = np.roots(a)
    except Exception:  # singular / NaN poly
        out = np.zeros_like(a)
        out[0] = 1.0
        return out, True
    if not np.all(np.isfinite(roots)):
        out = np.zeros_like(a)
        out[0] = 1.0
        return out, True
    was_fixed = False
    mag = np.abs(roots)
    if np.any(mag >= max_radius):
        was_fixed = True
        bad = mag >= max_radius
        roots[bad] = roots[bad] / mag[bad] * max_radius
    # force conjugate-pair symmetry by rebuilding from real poly
    a_new = np.real(np.poly(roots))
    a_new = a_new / a_new[0] if a_new[0] != 0 else a_new
    a_new[0] = 1.0
    return a_new, was_fixed
