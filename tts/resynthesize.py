"""Mode 1 — Analysis-Synthesis on any WAV: params -> npz -> resynth WAV + metrics.

Usage: python -m tts.resynthesize --wav trial.wav --out-dir tts/outputs --order 14
Outputs: <name>_params.npz, <name>_resynth.wav, <name>_analysis.png, metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.audio_io import load_audio, save_wav  # noqa: E402
from tts.lpc_core import de_emphasis, frame_signal, lpc_from_frame, pre_emphasis  # noqa: E402
from tts.pitch_vuv import detect_vuv_and_gain  # noqa: E402
from tts.vocoder import synthesize_from_params  # noqa: E402

EPS = 1e-10


def analyze(signal: np.ndarray, sr: int, order: int = 14) -> dict:
    """LPC + pitch analysis -> dict of parameter arrays."""
    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    x = x - np.mean(x)  # DC removal
    if x.size < int(sr * 0.025):  # pad shorter than one frame
        x = np.pad(x, (0, int(sr * 0.025) - x.size))
    xp = pre_emphasis(x, 0.97)
    frames = frame_signal(xp, sr, 25.0, 10.0)
    T = frames.shape[0]
    A = np.zeros((T, order + 1), dtype=np.float64)
    errs = np.zeros(T, dtype=np.float64)
    fixed_frames = 0
    for t in range(T):
        a, err, was_fixed = lpc_from_frame(frames[t], order)
        A[t] = a
        if was_fixed:
            fixed_frames += 1
    # err must be the ACTUAL residual power of the final (possibly clamped /
    # stabilized) filter, otherwise gain=sqrt(err) mismatches 1/A's power gain.
    from scipy.signal import lfilter as _lfilter

    for t in range(T):
        resid = _lfilter(A[t], [1.0], frames[t])
        errs[t] = float(np.mean(resid**2))
    # undo the Hamming analysis-window energy loss so gain = sqrt(err)
    # reproduces the UNWINDOWED signal energy at synthesis time
    window_factor = float(np.mean(np.hamming(frames.shape[1]) ** 2))
    errs = errs / max(window_factor, 1e-6)
    voiced, f0, gain = detect_vuv_and_gain(frames, errs, sr)
    return {"lpc_coeffs": A, "f0": f0, "voiced": voiced, "gain": gain,
            "order": order, "sr": sr, "hop_ms": 10.0, "win_ms": 25.0,
            "stability_fixed_frames": fixed_frames}


def _lsd_db(ref: np.ndarray, hyp: np.ndarray, sr: int) -> float:
    """Log-Spectral Distortion (dB) averaged over frames, 0..8 kHz band, eps-guarded."""
    from scipy.signal import stft

    n = min(ref.size, hyp.size)
    if n < 256:
        return float("nan")
    f, _, R = stft(ref[:n], fs=sr, nperseg=512, noverlap=256)
    _, _, H = stft(hyp[:n], fs=sr, nperseg=512, noverlap=256)
    mask = f <= 8000.0
    logR = np.log(np.abs(R[mask]) ** 2 + EPS)
    logH = np.log(np.abs(H[mask]) ** 2 + EPS)
    return float(np.mean(np.sqrt(np.mean((logR - logH) ** 2, axis=0))) * 10.0 / np.log(10) / 2.0)


def compute_metrics(ref: np.ndarray, hyp: np.ndarray, sr: int, params: dict) -> dict:
    """SNR (length+gain aligned), RMSE, LSD, sizes, voiced ratio, mean F0."""
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    h = np.asarray(hyp, dtype=np.float64).reshape(-1)
    n = min(r.size, h.size)
    r, h = r[:n], h[:n]
    # gain alignment before SNR (least-squares scalar)
    denom = float(np.dot(h, h))
    g = float(np.dot(r, h) / denom) if denom > EPS else 1.0
    h_al = h * g
    noise = r - h_al
    noise_power = float(np.dot(noise, noise)) / max(1, n)
    signal_power = float(np.dot(r, r)) / max(1, n)
    snr_db = 10.0 * np.log10(signal_power / noise_power) if noise_power > EPS and signal_power > EPS else float("nan")
    rmse = float(np.sqrt(np.mean((r - h_al) ** 2))) if n else float("nan")
    lsd = _lsd_db(r, h_al, sr)
    raw_bytes = int(r.size * 2)  # PCM16
    T = params["lpc_coeffs"].shape[0]
    order = params["order"]
    param_bytes = int(T * (order + 1) * 4 + T * 4 + T * 1 + T * 4)
    voiced_ratio = float(np.mean(params["voiced"])) if T else 0.0
    v = params["f0"][params["voiced"]]
    mean_f0 = float(np.mean(v)) if v.size else 0.0
    return {
        "snr_db": round(float(snr_db), 2) if np.isfinite(snr_db) else None,
        "rmse": round(rmse, 6) if np.isfinite(rmse) else None,
        "lsd_db": round(lsd, 2) if np.isfinite(lsd) else None,
        "raw_bytes": raw_bytes,
        "param_bytes_uncompressed": param_bytes,
        "compression_ratio": round(raw_bytes / max(param_bytes, 1), 2),
        "stability_fixed_frames": 0,
        "voiced_ratio": round(voiced_ratio, 3),
        "mean_f0_hz": round(mean_f0, 1),
    }


def make_plot(orig: np.ndarray, resynth: np.ndarray, sr: int, params: dict, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import stft

    fig, axes = plt.subplots(4, 1, figsize=(11, 12))
    t = np.arange(orig.size) / sr
    t2 = np.arange(resynth.size) / sr
    axes[0].plot(t, orig, label="gốc", lw=0.6)
    axes[0].plot(t2, resynth, label="tái tổng hợp", lw=0.6, alpha=0.75)
    axes[0].set_title("1) Waveform gốc vs tái tổng hợp")
    axes[0].legend(loc="upper right")

    axes[1].plot(np.arange(params["f0"].size) * params["hop_ms"] / 1000.0, params["f0"], lw=0.8)
    axes[1].fill_between(np.arange(params["voiced"].size) * params["hop_ms"] / 1000.0, 0, 1,
                         where=params["voiced"], alpha=0.15, color="green", transform=axes[1].get_xaxis_transform())
    axes[1].set_title("2) F0 contour + vùng voiced (xanh lá)")
    axes[1].set_ylabel("Hz")

    # spectral envelope at one representative voiced frame
    vidx = np.nonzero(params["voiced"])[0]
    A = params["lpc_coeffs"]
    if vidx.size:
        fr = vidx[len(vidx) // 2]
        a = A[fr]
        w = np.linspace(0, np.pi, 1024)
        H = np.abs(1.0 / np.polyval(a, np.exp(1j * w)))
        axes[2].plot(w * sr / (2 * np.pi), 20 * np.log10(H + EPS), label="LPC envelope |1/A|")
        n = min(orig.size, (fr + 1) * int(sr * 0.010) + 400)
        seg = orig[max(0, n - 400):n]
        if seg.size >= 256:
            f, _, S = stft(seg, fs=sr, nperseg=min(512, seg.size))
            axes[2].plot(f, 20 * np.log10(np.abs(S[:, S.shape[1] // 2]) + EPS), alpha=0.6, label="FFT frame")
    axes[2].set_title("3) LPC spectral envelope vs FFT log-spectrum (1 frame voiced)")
    axes[2].set_xlabel("Hz")
    axes[2].set_ylabel("dB")
    axes[2].legend()

    sizes = ["WAV raw (bytes)", "Tham số LPC+pitch (bytes)"]
    vals = [params["_metrics"]["raw_bytes"], params["_metrics"]["param_bytes_uncompressed"]]
    bars = axes[3].bar(sizes, vals, color=["#4c72b0", "#dd8452"])
    for b, v in zip(bars, vals):
        axes[3].text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom")
    ratio = params["_metrics"]["compression_ratio"]
    axes[3].set_title(f"4) Dung lượng: WAV vs tham số (tỷ lệ nén ≈ {ratio}x)")
    axes[3].set_ylabel("bytes")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out-dir", default="tts/outputs")
    ap.add_argument("--order", type=int, default=14)
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.wav).stem

    sig, sr = load_audio(Path(args.wav), 16000)
    params = analyze(sig, sr, args.order)
    y = synthesize_from_params(params["lpc_coeffs"], params["f0"], params["voiced"],
                               params["gain"], sr=sr, seed=42)
    if not np.all(np.isfinite(y)):
        print("WARNING: synthesized signal contains non-finite values -> zeroed")
        y = np.nan_to_num(y)

    wav_path = out_dir / f"{stem}_resynth.wav"
    save_wav(wav_path, y, sr)
    npz_path = out_dir / f"{stem}_params.npz"
    np.savez(npz_path,
             lpc_coeffs=params["lpc_coeffs"].astype(np.float32),
             f0=params["f0"].astype(np.float32),
             voiced=params["voiced"],
             gain=params["gain"].astype(np.float32),
             sr=np.int32(sr), order=np.int32(params["order"]),
             hop_ms=np.float32(params["hop_ms"]), win_ms=np.float32(params["win_ms"]))

    metrics = compute_metrics(sig, y, sr, params)
    metrics["stability_fixed_frames"] = int(params["stability_fixed_frames"])
    metrics["npz_bytes"] = int(npz_path.stat().st_size)
    params["_metrics"] = metrics
    make_plot(sig, y, sr, params, out_dir / f"{stem}_analysis.png")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
