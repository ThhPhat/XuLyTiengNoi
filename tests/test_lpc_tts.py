"""Tests for tts.lpc_core, tts.pitch_vuv, tts.vocoder, tts.synthesize."""

import unittest

import numpy as np

from tts.lpc_core import (
    autocorrelation,
    de_emphasis,
    frame_signal,
    levinson_durbin,
    lpc_order_default,
    pre_emphasis,
    stabilize_lpc,
)
from tts.pitch_vuv import detect_vuv_and_gain, estimate_f0_frame
from tts.vocoder import synthesize_from_params


def make_ar_signal(n=4000, sr=16000, f0=180.0, seed=7):
    """Voiced-ish AR(2) signal with known stable poles (r=0.9)."""
    rng = np.random.default_rng(seed)
    a = np.array([1.0, -1.26, 0.81])  # poles at 0.9*e(+-j0.3525)
    exc = rng.standard_normal(n)
    from scipy.signal import lfilter

    return lfilter([1.0], a, exc) * 0.05


class TestLevinsonDurbin(unittest.TestCase):
    def test_recovers_ar2(self):
        x = make_ar_signal()
        frames = frame_signal(x, 16000)
        r = autocorrelation(frames[10], 2)
        a, err, k = levinson_durbin(r, 2)
        self.assertTrue(np.all(np.isfinite(a)))
        self.assertEqual(a[0], 1.0)
        self.assertAlmostEqual(a[1], -1.26, delta=0.15)
        self.assertAlmostEqual(a[2], 0.81, delta=0.15)
        roots = np.roots(a)
        self.assertTrue(np.all(np.abs(roots) < 1.0))

    def test_degenerate_zero_energy(self):
        a, err, k = levinson_durbin(np.zeros(5), 4)
        self.assertEqual(err, 0.0)
        self.assertEqual(a[0], 1.0)
        self.assertTrue(np.all(a[1:] == 0))

    def test_clamped_reflection(self):
        # nearly-periodic frames push |k| toward 1; must stay clamped
        t = np.arange(4000) / 16000
        sine = np.sin(2 * np.pi * 200 * t) + 1e-7
        frames = frame_signal(sine, 16000)
        self.assertGreaterEqual(frames.shape[0], 5)
        r = autocorrelation(frames[5], 12)
        a, err, k = levinson_durbin(r, 12)
        self.assertTrue(np.all(np.abs(k) <= 0.995 + 1e-9))
        self.assertTrue(np.all(np.isfinite(a)))

    def test_stabilize_shrinks_roots(self):
        a_unstable = np.array([1.0, -2.5, 1.8])  # roots outside unit circle
        a_fixed, was_fixed = stabilize_lpc(a_unstable, max_radius=0.99)
        self.assertTrue(was_fixed)
        self.assertTrue(np.all(np.abs(np.roots(a_fixed)) < 1.0))

    def test_pre_de_emphasis_roundtrip(self):
        x = np.random.default_rng(1).standard_normal(500) * 0.1
        y = de_emphasis(pre_emphasis(x, 0.97), 0.97)
        self.assertTrue(np.allclose(y, x, atol=1e-6))

    def test_default_order(self):
        self.assertEqual(lpc_order_default, 14)

    def test_frame_signal_short_input(self):
        y = frame_signal(np.zeros(50), 16000)  # shorter than 1 frame
        self.assertGreaterEqual(y.shape[0], 1)
        self.assertTrue(np.all(np.isfinite(y)))


class TestPitch(unittest.TestCase):
    def test_sine_150hz(self):
        sr = 16000
        t = np.arange(400) / sr
        f0_true = 150.0
        frame = np.hamming(400) * np.sin(2 * np.pi * f0_true * t)
        f0, score = estimate_f0_frame(frame, sr)
        self.assertLess(abs(f0 - f0_true), 6.0, f"f0={f0}")
        self.assertLess(score, 0.3)

    def test_sine_250hz(self):
        sr = 16000
        t = np.arange(400) / sr
        frame = np.hamming(400) * np.sin(2 * np.pi * 250.0 * t)
        f0, _ = estimate_f0_frame(frame, sr)
        self.assertLess(abs(f0 - 250.0), 10.0)

    def test_noise_is_unvoiced(self):
        sr = 16000
        frame = np.hamming(1600) * np.random.default_rng(3).standard_normal(1600)
        f0, score = estimate_f0_frame(frame, sr)
        # aperiodic noise -> deep/no CMNDF dip -> f0 0 and/or high score
        self.assertTrue(score > 0.5 or f0 == 0.0, f"f0={f0}, score={score}")

    def test_detect_vuv_gain_shapes(self):
        sr = 16000
        t = np.arange(3200) / sr
        voiced_sig = 0.3 * np.sin(2 * np.pi * 160 * t)
        noise = 0.02 * np.random.default_rng(4).standard_normal(3200)
        frames = frame_signal(np.concatenate([voiced_sig, noise]), sr)
        errs = np.full(frames.shape[0], 0.01)
        voiced, f0, gain = detect_vuv_and_gain(frames, errs, sr)
        self.assertEqual(f0.shape[0], frames.shape[0])
        self.assertTrue(voiced[:10].any())
        self.assertFalse(voiced[-10:].all())
        self.assertTrue(np.all(np.isfinite(f0)))
        self.assertTrue(np.all(np.isfinite(gain)))


class TestVocoder(unittest.TestCase):
    def test_synthesizes_finite(self):
        T = 40
        order = 14
        a = np.tile(np.array([1.0, -1.26, 0.81] + [0.0] * (order - 2)), (T, 1))
        f0 = np.full(T, 170.0)
        voiced = np.ones(T, dtype=bool)
        gain = np.full(T, 0.2)
        y = synthesize_from_params(a, f0, voiced, gain, sr=16000, seed=42)
        self.assertEqual(len(y), (T - 1) * 160 + 400)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertLessEqual(float(np.max(np.abs(y))), 1.0)

    def test_silence_outputs_zero(self):
        T = 10
        a = np.tile(np.eye(15)[0], (T, 1))
        y = synthesize_from_params(a, np.zeros(T), np.zeros(T, bool), np.zeros(T), sr=16000)
        self.assertAlmostEqual(float(np.max(np.abs(y))), 0.0, places=6)

    def test_pitch_rate_scaling(self):
        T = 20
        a = np.tile(np.eye(15)[0], (T, 1))
        f0 = np.full(T, 150.0)
        voiced = np.ones(T, bool)
        gain = np.full(T, 0.3)
        y1 = synthesize_from_params(a, f0, voiced, gain, pitch_scale=1.0, rate_scale=1.0)
        y2 = synthesize_from_params(a, f0, voiced, gain, pitch_scale=1.3, rate_scale=0.8)
        self.assertTrue(np.all(np.isfinite(y2)))
        self.assertNotEqual(len(y1), len(y2))  # rate scaling resamples the grid


class TestResynthesizeRoundTrip(unittest.TestCase):
    def test_analysis_synthesis_finite(self):
        from tts.resynthesize import analyze

        x = make_ar_signal(4000)
        params = analyze(x, 16000, order=14)
        T = params["lpc_coeffs"].shape[0]
        y = synthesize_from_params(params["lpc_coeffs"], params["f0"],
                                   params["voiced"], params["gain"], sr=16000)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertGreater(T, 10)


if __name__ == "__main__":
    unittest.main()
