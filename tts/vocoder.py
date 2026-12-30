"""LPC vocoder: excitation (impulse/glottal vs noise) -> 1/A(z) filter -> OLA.

- phase-continuous impulse train for voiced frames (no frame-boundary clicks)
- white Gaussian noise for unvoiced frames (energy-normalized)
- silent frames (gain < 1e-6) output exact zeros
- per-frame lfilter with Hann overlap-add + window-weight normalization
  (sum_w >= 1e-6 guard) to avoid discontinuities
- de-emphasis after synthesis, NaN/Inf clamp, peak normalization to 0.95
- rate_scale resamples the frame grid; pitch_scale multiplies f0 (clamped 65..420 Hz)
"""

from __future__ import annotations

import numpy as np

from tts.lpc_core import de_emphasis


def synthesize_from_params(
    lpc_coeffs: np.ndarray,
    f0: np.ndarray,
    voiced: np.ndarray,
    gain: np.ndarray,
    sr: int = 16000,
    hop_ms: float = 10.0,
    win_ms: float = 25.0,
    pitch_scale: float = 1.0,
    rate_scale: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize a time-domain signal from LPC/pitch/V-UV/gain parameter frames."""
    rng = np.random.default_rng(seed)
    a = np.asarray(lpc_coeffs, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    T = a.shape[0]
    f0 = np.asarray(f0, dtype=np.float64).reshape(-1)
    voiced = np.asarray(voiced, dtype=bool).reshape(-1)
    gain = np.asarray(gain, dtype=np.float64).reshape(-1)
    if not (len(f0) == len(voiced) == len(gain) == T):
        raise ValueError("param frame counts mismatch")

    # rate scaling: resample the parameter grid (linear interp on continuous params)
    if abs(rate_scale - 1.0) > 1e-9 and T > 2:
        n_new = max(2, int(round(T / max(rate_scale, 1e-6))))
        xi = np.linspace(0, T - 1, n_new)
        f0 = np.interp(xi, np.arange(T), f0)
        gain = np.interp(xi, np.arange(T), gain)
        idx = np.clip(np.round(xi).astype(int), 0, T - 1)
        voiced = voiced[idx]
        a = a[idx]
        T = n_new

    # pitch scaling with clamp
    ps = float(np.clip(pitch_scale, 0.5, 2.0))
    f0_use = np.clip(f0 * ps, 0.0, 420.0)
    f0_use[(f0_use > 0) & (f0_use < 65.0)] = 65.0

    hop = max(1, int(sr * hop_ms / 1000.0))
    win_len = max(hop + 1, int(sr * win_ms / 1000.0))
    hann = np.hanning(win_len)
    n_out = (T - 1) * hop + win_len
    y_ola = np.zeros(n_out, dtype=np.float64)
    w_ola = np.zeros(n_out, dtype=np.float64)

    phase = 0.0  # continuous phase accumulator (radians)
    for t in range(T):
        g = gain[t]
        if not np.isfinite(g):
            g = 0.0
        start = t * hop
        n_seg = min(win_len, n_out - start)
        if n_seg <= 0:
            continue
        if g < 1e-6:
            # silence: zeros (no noise floor)
            w_ola[start : start + n_seg] += hann[:n_seg] ** 2
            continue
        if voiced[t]:
            f0t = f0_use[t] if f0_use[t] > 0 else 120.0
            dt = 2.0 * np.pi * f0t / sr
            ph = phase + dt * np.arange(n_seg)
            phase = float((phase + dt * n_seg) % (2.0 * np.pi))
            # soft glottal-ish pulse: ANALYTIC derivative of sin^2 on the FULL
            # phase array (np.gradient on a masked array would tear cycles):
            # d/dph sin^2(ph) = 2 sin(ph) cos(ph); chain rule adds factor dt.
            s = np.sin(ph)
            exc = 2.0 * s * np.cos(ph) * (dt if dt > 0 else 1.0)
            exc = np.where(s > 0, exc, 0.0)  # glottal opening half only
            exc -= exc.mean()
            # normalize to RMS 1 (NOT max 1) so gain[t]=sqrt(err) matches energy
            rms_exc = float(np.sqrt(np.mean(exc**2)))
            if rms_exc > 1e-12:
                exc /= rms_exc
        else:
            exc = rng.standard_normal(n_seg)
            exc -= exc.mean()
            sd = float(np.std(exc))
            if sd > 1e-12:
                exc /= sd
        at = a[t]
        # stability guard: skip filter if coefficients non-finite (sample into
        # y_ola; window WEIGHT still goes to w_ola as hann**2)
        if not np.all(np.isfinite(at)):
            seg = exc * g
            seg = np.nan_to_num(seg)
            y_ola[start : start + n_seg] += hann[:n_seg] * seg
            w_ola[start : start + n_seg] += hann[:n_seg] ** 2
            continue
        seg = exc * g
        # per-frame IIR synthesis (no state carried across frames)
        from scipy.signal import lfilter

        try:
            seg = lfilter([1.0], at, seg)
        except Exception:
            seg = exc * g  # fall back to unfiltered excitation
        seg = np.nan_to_num(seg, nan=0.0, posinf=0.0, neginf=0.0)
        y_ola[start : start + n_seg] += hann[:n_seg] * seg
        w_ola[start : start + n_seg] += hann[:n_seg] ** 2

    bad = w_ola < 1e-6
    y = np.zeros_like(y_ola)
    y[~bad] = y_ola[~bad] / w_ola[~bad]

    y = de_emphasis(y, 0.97)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.95:
        y *= 0.95 / peak
    return y.astype(np.float32)
