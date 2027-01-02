"""Connected digit recognition using segmental Viterbi on isolated training words."""
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt, find_peaks

from common.audio_io import TARGET_SR, load_audio
from common.vi_text import ASR_VOCAB

DIGITS = "khong mot hai ba bon nam sau bay tam chin".split()
PHASES = 4
MIN_FRAMES = 8
MAX_FRAMES = 70


def _features(signal):
    import librosa

    # 10 ms steps. Suppress low-frequency rumble before estimating speech energy.
    x = sosfilt(butter(3, 240, fs=TARGET_SR, btype="highpass", output="sos"), signal)
    if len(x) < MIN_FRAMES * 160:
        return []
    energy = librosa.feature.rms(y=x, frame_length=400, hop_length=160)[0]
    energy = uniform_filter1d(energy, 3)
    noise, peak = np.percentile(energy, 35), energy.max()
    if peak < 1e-5:
        return []
    threshold = max(.08 * peak, min(2.5 * noise, .25 * peak))
    active = np.flatnonzero(energy > threshold)
    # Short valleys may be inside a syllable. Longer pauses force a word boundary.
    groups = np.split(active, np.flatnonzero(np.diff(active) > 6) + 1)
    mfcc = librosa.feature.mfcc(y=x, sr=TARGET_SR, n_fft=512, win_length=400,
                                hop_length=160, n_mfcc=14, n_mels=40, fmin=200)[1:].T
    return [(mfcc[g[0]:g[-1]+1], energy[g[0]:g[-1]+1])
            for g in groups if len(g) >= 5 and energy[g].max() > .30 * peak and g[-1]-g[0]+1 >= MIN_FRAMES]


def train_digits(entries, base: Path):
    examples = {}
    for entry in entries:
        slug = entry.get("slug")
        if slug not in DIGITS:
            continue
        x, _ = load_audio(base / entry["path"], TARGET_SR)
        groups = _features(x)
        if groups:
            frames, _ = max(groups, key=lambda g: np.sum(g[1] ** 2))
            if len(frames) <= MAX_FRAMES:
                examples.setdefault(slug, []).append(frames)
    if len(examples) < 2:
        return None
    means, lengths = [], []
    for samples in examples.values():
        phases = [np.split(f, np.arange(1, PHASES)*len(f)//PHASES) for f in samples]
        means.append(np.mean([[part.mean(0) for part in seq] for seq in phases], axis=0))
        lengths.append(np.median(list(map(len, samples))))
    frames = np.concatenate([f for samples in examples.values() for f in samples])
    return dict(labels=list(examples), means=np.array(means), lengths=np.array(lengths),
                scale=np.maximum(frames.std(0), 1.0))


def _decode(frames, energy, model):
    # Score every possible digit interval with four successive acoustic phases.
    # Prefix sums keep the search bounded even when adjacent words have no pause.
    n = len(frames)
    x = frames / model["scale"]
    means = model["means"] / model["scale"]
    costs = (np.sum(means**2, axis=2) - 2 * np.einsum("tf,dpf->tdp", x, means)) / x.shape[1]
    prefix = np.pad(costs.cumsum(0), ((1, 0), (0, 0), (0, 0)))
    best = np.full(n+1, np.inf)
    best[0] = 0
    back = {}
    phase = np.arange(PHASES)
    # A dip between two strong vowel nuclei favours restarting even the same digit.
    envelope = energy / energy.max()
    peaks, _ = find_peaks(np.pad(envelope, 1), distance=10, prominence=.18, height=.32)
    boundary = 2 + 6 * envelope
    for left, right in zip(peaks[:-1]-1, peaks[1:]-1):
        valley = left + np.argmin(envelope[left:right+1])
        boundary[valley] -= 12
    for end in range(MIN_FRAMES, n+1):
        starts = np.arange(max(0, end-MAX_FRAMES), end-MIN_FRAMES+1)
        length = end - starts
        edges = starts[:, None] + length[:, None] * np.arange(PHASES+1) // PHASES
        scores = (prefix[edges[:, 1:], :, phase] - prefix[edges[:, :-1], :, phase]).sum(1)
        # Prefer natural syllable lengths and low-energy boundaries, allowing repeats.
        scores += 4 * np.log(length[:, None] / model["lengths"])**2
        scores += best[starts, None] + boundary[starts, None]
        i, digit = np.unravel_index(scores.argmin(), scores.shape)
        best[end] = scores[i, digit]
        back[end] = starts[i], model["labels"][digit]
    words = []
    while n:
        n, label = back[n]
        words.append(label)
    return words[::-1]


def transcribe(signal, model):
    if not model:
        raise ValueError("Cần huấn luyện lại với ít nhất hai chữ số, ví dụ “không” và “một”.")
    labels = [slug for frames, energy in _features(signal) for slug in _decode(frames, energy, model)]
    if not labels:
        raise ValueError("Chưa nghe rõ chữ số. Hãy thu lại gần micro hơn.")
    return {"mode": "Chuỗi số", "text": " ".join(ASR_VOCAB[s] for s in labels),
            "digits": "".join(str(DIGITS.index(s)) for s in labels)}
