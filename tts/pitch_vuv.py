"""Pitch (F0) estimation via YIN/CMNDF + V/UV decision + gain tracking.

- estimate_f0_frame: cumulative mean normalized difference function over lag
  range [sr/fmax, sr/fmin], absolute-threshold dip (0.15..0.20) + parabolic
  interpolation around the chosen dip (reduces octave halving/doubling).
- detect_vuv_and_gain: combines short-term energy (dB), ZCR and the YIN
  voicing score into a per-frame voiced flag; f0 median-smoothed with
  scipy.signal.medfilt(kernel_size=5) over voiced frames only.
- Gain G = sqrt(max(err, 0)) normalized by frame length; non-finite -> 0.
"""

from __future__ import annotations

import numpy as np

FMIN_DEFAULT = 70.0
FMAX_DEFAULT = 350.0


def _cmndf(frame: np.ndarray, lag_min: int, lag_max: int) -> np.ndarray:
    """Cumulative Mean Normalized Difference Function over lags [lag_min, lag_max]."""
    f = np.asarray(frame, dtype=np.float64).reshape(-1)
    n = f.size
    lags = np.arange(lag_min, min(lag_max, n - 1) + 1)
    if lags.size == 0:
        return np.array([1.0])
    d = np.empty(lags.size, dtype=np.float64)
    for i, lag in enumerate(lags):
        diff = f[: n - lag] - f[lag:]
        d[i] = float(np.dot(diff, diff))
    # cumulative mean normalization
    cm = np.cumsum(d) / (np.arange(1, lags.size + 1))
    cm[cm <= 0] = 1.0
    return d / cm


def _parabolic_interp(y: np.ndarray, i: int) -> float:
    """Return fractional offset delta for vertex of parabola through y[i-1..i+1]."""
    if i <= 0 or i >= y.size - 1:
        return 0.0
    denom = y[i - 1] - 2.0 * y[i] + y[i + 1]
    if abs(denom) < 1e-12:
        return 0.0
    delta = 0.5 * (y[i - 1] - y[i + 1]) / denom
    return float(np.clip(delta, -1.0, 1.0))


def estimate_f0_frame(frame: np.ndarray, sr: int, fmin: float = FMIN_DEFAULT,
                      fmax: float = FMAX_DEFAULT) -> tuple[float, float]:
    """YIN/CMNDF pitch for one frame. Returns (f0_hz, voicing_score).

    voicing_score = aperiodicity at chosen dip (0 = perfectly periodic).
    """
    f = np.asarray(frame, dtype=np.float64).reshape(-1)
    if f.size < 64:
        return 0.0, 1.0
    lag_min = max(2, int(sr / fmax))
    lag_max = min(f.size - 2, int(sr / fmin))
    if lag_max <= lag_min:
        return 0.0, 1.0
    cmndf = _cmndf(f, lag_min, lag_max)

    def _first_local_min_below(y: np.ndarray, thr: float) -> int:
        """First LOCAL minimum of CMNDF below `thr` (YIN first-dip anti-octave rule)."""
        for i in range(y.size):
            if y[i] < thr:
                left_ok = (i == 0) or (y[i] <= y[i - 1])
                right_ok = (i == y.size - 1) or (y[i] <= y[i + 1])
                if left_ok and right_ok:
                    return i
        return -1

    # Stage 1: strict threshold -> exact period on clean periodic frames.
    # Stage 2: loose threshold -> rescues formant-rich neural-TTS frames where
    # the true dip sits at 0.2..0.45 (0.18 left 'tai'/'bay' with NO dip below,
    # pushing the argmin fallback onto subharmonics ~71 Hz). The local-minimum
    # requirement rejects premature shoulder dips.
    dip_i = _first_local_min_below(cmndf, 0.20)
    if dip_i < 0:
        dip_i = _first_local_min_below(cmndf, 0.45)
    if dip_i < 0:
        i = int(np.argmin(cmndf))
        if cmndf[i] > 0.55:
            return 0.0, 1.0
        dip_i = i
    delta = _parabolic_interp(cmndf, dip_i)
    lag = lag_min + dip_i + delta
    if lag <= 0:
        return 0.0, 1.0
    f0 = sr / lag
    score = float(cmndf[dip_i])
    if not (FMIN_DEFAULT * 0.7 <= f0 <= FMAX_DEFAULT * 1.4) or not np.isfinite(f0):
        return 0.0, 1.0
    return float(f0), float(np.clip(score, 0.0, 1.0))


def detect_vuv_and_gain(frames: np.ndarray, lpc_errs: np.ndarray, sr: int,
                        fmin: float = FMIN_DEFAULT, fmax: float = FMAX_DEFAULT
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify frames and track pitch/gain.

    Returns (voiced: bool[T], f0: float[T], gain: float[T]).
    """
    from scipy.signal import medfilt

    frames = np.asarray(frames, dtype=np.float64)
    if frames.ndim == 1:
        frames = frames[None, :]
    T = frames.shape[0]
    f0 = np.zeros(T, dtype=np.float64)
    vscore = np.ones(T, dtype=np.float64)
    energy_db = np.full(T, -120.0, dtype=np.float64)
    zcr = np.zeros(T, dtype=np.float64)
    for t in range(T):
        fr = frames[t]
        f0[t], vscore[t] = estimate_f0_frame(fr, sr, fmin, fmax)
        rms = float(np.sqrt(np.mean(fr**2)))
        energy_db[t] = 20.0 * np.log10(max(rms, 1e-10))
        sgn = np.signbit(fr)
        zcr[t] = float(np.mean(sgn[1:] != sgn[:-1])) if fr.size > 1 else 0.0

    e_max = float(energy_db.max()) if T else -120.0
    e_thr = e_max - 35.0  # relative silence gate
    voiced = np.zeros(T, dtype=bool)
    for t in range(T):
        cond = (
            (vscore[t] < 0.45)  # YIN periodicity dip (0.25 was too strict for TTS)
            and (energy_db[t] > e_thr)  # audible
            and (zcr[t] < 0.35)  # not noise-like
        )
        voiced[t] = bool(cond)

    # median smoothing of f0 over voiced runs (removes octave spikes)
    f0_sm = f0.copy()
    idx_v = np.nonzero(voiced)[0]
    if idx_v.size >= 5:
        vals = f0[idx_v]
        try:
            k = 5 if idx_v.size >= 5 else 1
            smoothed = medfilt(vals, kernel_size=k)
            f0_sm[idx_v] = smoothed
        except Exception:
            f0_sm = f0
    f0_sm[~voiced] = 0.0

    gain = np.sqrt(np.maximum(np.asarray(lpc_errs, dtype=np.float64), 0.0))
    gain = np.nan_to_num(gain, nan=0.0, posinf=0.0, neginf=0.0)
    gain[~voiced & (energy_db <= e_thr)] = 0.0  # true silence -> zero excitation
    return voiced, f0_sm, gain
