"""Regression tests for the round-2 review fixes (blockers 1-11)."""

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tts.lpc_core import levinson_durbin, pre_emphasis, frame_signal  # noqa: E402
from tts.vocoder import synthesize_from_params  # noqa: E402


def _find_trial_wav() -> Path | None:
    """trial.wav may live in Final/ or its parent (project moved into Final/)."""
    for cand in (ROOT / "trial.wav", ROOT.parent / "trial.wav"):
        if cand.exists():
            return cand
    return None


class TestRecognizeNoNameError(unittest.TestCase):
    """`python -m asr.recognize --mode hmm|hybrid` must not crash with NameError."""

    def test_mode_hmm_runs(self):
        trial_wav = _find_trial_wav()
        if trial_wav is None or not (ROOT / "asr" / "models" / "hmm_map.pkl").exists():
            self.skipTest("trial.wav or asr/models/hmm_map.pkl not available")
        proc = subprocess.run(
            [sys.executable, "-m", "asr.recognize", "--wav", str(trial_wav), "--mode", "hmm", "--json"],
            capture_output=True, text=True, cwd=str(ROOT), timeout=120,
        )
        self.assertNotIn("NameError", proc.stderr, proc.stderr[-400:])
        self.assertEqual(proc.returncode, 0, proc.stderr[-400:])

    def test_mode_hybrid_runs(self):
        trial_wav = _find_trial_wav()
        models = ROOT / "asr" / "models"
        if (trial_wav is None or not (models / "hmm_map.pkl").exists()
                or not (models / "mlp_rescorer.pkl").exists()):
            self.skipTest("trial.wav or asr/models (hmm_map.pkl/mlp_rescorer.pkl) not available")
        proc = subprocess.run(
            [sys.executable, "-m", "asr.recognize", "--wav", str(trial_wav), "--mode", "hybrid", "--json"],
            capture_output=True, text=True, cwd=str(ROOT), timeout=120,
        )
        self.assertNotIn("NameError", proc.stderr, proc.stderr[-400:])
        self.assertEqual(proc.returncode, 0, proc.stderr[-400:])


class TestDictValidatorStrict(unittest.TestCase):
    """Validator must catch errors in the FIRST phone (tab lines) and (2)/(3) lines."""

    def _write(self, content: str) -> Path:
        import tempfile

        f = tempfile.NamedTemporaryFile("w", suffix=".dict", delete=False, encoding="utf-8")
        f.write(content)
        f.close()
        return Path(f.name)

    def setUp(self):
        from asr.build_lexicon_lm import get_model_dict_path, get_noise_phones, read_allowed_phones

        self.allowed = read_allowed_phones(get_model_dict_path()) | get_noise_phones()

    def test_first_phone_on_tab_line_caught(self):
        p = self._write("word1\tNGH AA N\n")
        with self.assertRaises(ValueError):
            from asr.build_lexicon_lm import validate_dict_phones

            validate_dict_phones(p, self.allowed)
        p.unlink()

    def test_alt_pronunciation_line_caught(self):
        p = self._write("word1\tK AO NG\nword1(2)\tNGH AA N\nword1(3)\tK OK\n")
        with self.assertRaises(ValueError):
            from asr.build_lexicon_lm import validate_dict_phones

            validate_dict_phones(p, self.allowed)
        p.unlink()

    def test_valid_dict_passes(self):
        p = self._write("word1\tK AO NG\nword1(2)\tK AW NG\n")
        from asr.build_lexicon_lm import validate_dict_phones

        self.assertEqual(validate_dict_phones(p, self.allowed), [])
        p.unlink()


class TestNormalizeTextForTTSRegressions(unittest.TestCase):
    def test_120_000_dong_no_ong(self):
        from common.vi_text import normalize_text_for_tts

        w = normalize_text_for_tts("Đã nhận được 120.000 đồng")
        self.assertNotIn("ồng", w)
        self.assertEqual(w[-1], "đồng")
        self.assertIn("nghìn", w)

    def test_5_trieu_dong_keeps_trieu_once(self):
        from common.vi_text import normalize_text_for_tts

        w = normalize_text_for_tts("5 triệu đồng")
        self.assertEqual(w, ["năm", "triệu", "đồng"])

    def test_1500000_00_vnd_no_khong_dong(self):
        from common.vi_text import normalize_text_for_tts

        w = normalize_text_for_tts("1,500,000.00 VND")
        self.assertNotIn("không", w)
        self.assertEqual(w[-1], "đồng")

    def test_1_2_trieu(self):
        from common.vi_text import normalize_text_for_tts

        self.assertEqual(
            normalize_text_for_tts("chuyển khoản 1.2 triệu"),
            ["chuyển", "khoản", "một", "triệu", "hai", "trăm", "nghìn", "đồng"],
        )


class TestAntiLeakageSplits(unittest.TestCase):
    """0 identical clean-word WAV bytes across train/val/test."""

    def test_no_hash_duplicates_across_splits(self):
        import hashlib

        man_path = ROOT / "data" / "speech_vi" / "manifest.json"
        if not man_path.exists():
            self.skipTest("dataset not built yet")
        man = __import__("json").loads(man_path.read_text(encoding="utf-8"))
        hashes: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
        for e in man["entries"]:
            if e["type"] != "word" or e["snr_db"] is not None:
                continue
            p = ROOT / "data" / "speech_vi" / e["path"]
            if not p.exists():
                continue
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            hashes[e["split"]].add(h)
        for a in ("train", "val", "test"):
            for b in ("train", "val", "test"):
                if a < b:
                    overlap = hashes[a] & hashes[b]
                    self.assertEqual(overlap, set(),
                                     f"{len(overlap)} identical clean word WAVs leaked between {a} and {b}")


class TestTrialParamsNotStale(unittest.TestCase):
    """trial_params.npz must match the CURRENT levinson_durbin (no stale artifacts)."""

    def test_npz_matches_current_code(self):
        from common.audio_io import load_audio

        npz_path = ROOT / "tts" / "outputs" / "trial_params.npz"
        trial_wav = _find_trial_wav()
        if not npz_path.exists() or trial_wav is None:
            self.skipTest("tts/outputs/trial_params.npz or trial.wav not available")
        data = np.load(npz_path)
        A_saved = data["lpc_coeffs"].astype(np.float64)
        order = int(data["order"])
        sig, sr = load_audio(trial_wav, 16000)
        x = sig - np.mean(sig)
        xp = pre_emphasis(x, 0.97)
        frames = frame_signal(xp, sr, 25.0, 10.0)
        r = autocorr(frames[10], order)
        a_now, _e, _k = levinson_durbin(r, order)
        from tts.lpc_core import stabilize_lpc

        a_now, _fixed = stabilize_lpc(a_now)
        diff = float(np.max(np.abs(A_saved[10] - a_now)))
        self.assertLess(diff, 0.05, f"trial_params.npz is STALE: max |diff| frame10 = {diff:.4f}")


def autocorr(frame: np.ndarray, order: int) -> np.ndarray:
    from tts.lpc_core import autocorrelation

    return autocorrelation(frame, order)


class TestCrossfadeRealAndVocoderWeights(unittest.TestCase):
    def test_concat_applies_real_fades(self):
        from tts.synthesize import _concat_unit_params

        # two 10-frame units with constant gain 1.0
        def unit(f0_val):
            return ("w", {
                "lpc": np.tile(np.eye(15)[0], (10, 1)),
                "f0": np.full(10, f0_val),
                "voiced": np.ones(10, dtype=bool),
                "gain": np.ones(10),
            })

        lpc, f0, voiced, gain, oov = _concat_unit_params([unit(150.0), unit(160.0)], None)
        self.assertEqual(oov, [])
        total = 10 + 4 + 10  # unit + PAUSE_FRAMES(4) + unit
        self.assertEqual(lpc.shape[0], total)
        # fade-in at unit 2 head: gain must DROP below 1.0 there (was a no-op before)
        u2_start = 14
        self.assertLess(float(gain[u2_start]), 1.0, "fade-in did not modify the boundary")
        # fade-out at unit 1 tail
        self.assertLess(float(gain[9]), 1.0, "fade-out did not modify the boundary")
        # interior of unit 1 stays untouched
        self.assertAlmostEqual(float(gain[4]), 1.0, places=9)

    def test_vocoder_fallback_does_not_pollute_weights(self):
        """A non-finite LPC row must add samples to y_ola, NEVER to w_ola."""
        T = 6
        a = np.tile(np.eye(15)[0], (T, 1))
        a[2] = np.full(15, np.nan)  # force the fallback branch
        f0 = np.full(T, 150.0)
        voiced = np.ones(T, bool)
        gain = np.full(T, 0.5)
        y = synthesize_from_params(a, f0, voiced, gain, sr=16000, seed=42)
        # division by w_ola must not produce huge spikes from polluted weights
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertLess(float(np.max(np.abs(y))), 5.0)


class TestOTPVietnameseDiacritics(unittest.TestCase):
    def test_ma_xac_thuc_dau(self):
        from soundbox.parser import parse_transfer

        p = parse_transfer("VCB: Mã xác thực của bạn là 123456")
        self.assertEqual(p.reason, "otp_message")
        self.assertFalse(p.is_transfer)


class TestNotifyOutgoingRejected(unittest.TestCase):
    def test_outgoing_not_announced(self):
        from fastapi.testclient import TestClient

        from soundbox.server import app

        client = TestClient(app)
        r = client.post("/api/notify", json={
            "text": "TCB: TK 1903xxxx GD: -300,000 VND CHUYEN KHOAN DEN NGUYEN D. SD: 1,000,000 VND",
            "announce_outgoing": False,
        })
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertFalse(body["accepted"])
        self.assertEqual(body["reason"], "outgoing_transfer")

    def test_otp_diacritic_not_accepted(self):
        from fastapi.testclient import TestClient

        from soundbox.server import app

        client = TestClient(app)
        r = client.post("/api/notify", json={"text": "VCB: Mã xác thực của bạn là 123456"})
        self.assertFalse(r.json()["accepted"])


if __name__ == "__main__":
    unittest.main()
