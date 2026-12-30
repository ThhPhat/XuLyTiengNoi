"""Tests for ASR components: phone validation, LM/JSGF files, WER/CER math, HMM/MLP smoke."""

import math
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys_ok = True
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))

from asr.build_lexicon_lm import (  # noqa: E402
    get_model_dict_path,
    get_noise_phones,
    read_allowed_phones,
    validate_dict_phones,
)
from asr.train_eval import cer, exact_match, levenshtein, wer  # noqa: E402

MODELS_DIR = ROOT / "asr" / "models"
DICT_EXISTS = (MODELS_DIR / "vi_bank_baseline.dict").exists()


class TestPhoneInventory(unittest.TestCase):
    def test_inventory_has_39(self):
        phones = read_allowed_phones(get_model_dict_path())
        expected = {
            "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER",
            "EY", "F", "G", "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW",
            "OY", "P", "R", "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
        }
        missing = expected - phones
        self.assertEqual(missing, set(), f"missing phones: {missing}")

    @unittest.skipUnless(DICT_EXISTS, "run python -m asr.build_lexicon_lm first")
    def test_baseline_dict_phones_valid(self):
        allowed = read_allowed_phones(get_model_dict_path()) | get_noise_phones()
        invalid = validate_dict_phones(MODELS_DIR / "vi_bank_baseline.dict", allowed)
        self.assertEqual(invalid, [])

    @unittest.skipUnless(DICT_EXISTS, "run python -m asr.build_lexicon_lm first")
    def test_adapted_dict_phones_valid(self):
        allowed = read_allowed_phones(get_model_dict_path()) | get_noise_phones()
        invalid = validate_dict_phones(MODELS_DIR / "vi_bank_adapted.dict", allowed)
        self.assertEqual(invalid, [])

    def test_validator_rejects_fake_phone(self):
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".dict", delete=False, encoding="utf-8") as f:
            f.write("fake\tNGH TR Đ\n")
            tmp = Path(f.name)
        allowed = read_allowed_phones(get_model_dict_path()) | get_noise_phones()
        with self.assertRaises(ValueError):
            validate_dict_phones(tmp, allowed)
        tmp.unlink()


@unittest.skipUnless(DICT_EXISTS, "run python -m asr.build_lexicon_lm first")
class TestLMAndJSGFFiles(unittest.TestCase):
    def test_baseline_lm_structure(self):
        text = (MODELS_DIR / "vi_bank_baseline.lm").read_text(encoding="utf-8")
        self.assertIn("\\data\\", text)
        self.assertIn("\\1-grams:", text)
        self.assertIn("\\end\\", text)

    def test_adapted_lm_structure(self):
        text = (MODELS_DIR / "vi_bank_adapted.lm").read_text(encoding="utf-8")
        self.assertIn("\\data\\", text)
        self.assertIn("ngram 2=", text)
        self.assertIn("\\2-grams:", text)

    def test_jsgf_header_and_words(self):
        text = (MODELS_DIR / "vi_bank.jsgf").read_text(encoding="utf-8")
        self.assertIn("#JSGF V1.0;", text)
        self.assertIn("grammar vi_bank;", text)
        for w in ("khong", "mot", "nhan", "chuyen"):
            self.assertIn(f"<w_{w}> = {w} ;", text)


class TestMetrics(unittest.TestCase):
    def test_wer_identical(self):
        self.assertEqual(wer(["a", "b"], ["a", "b"]), 0.0)

    def test_wer_substitution(self):
        self.assertAlmostEqual(wer(["a", "b"], ["a", "c"]), 0.5)

    def test_wer_insertion(self):
        self.assertAlmostEqual(wer(["a"], ["x", "a", "y"]), 2.0)

    def test_wer_empty_ref(self):
        self.assertEqual(wer([], []), 0.0)
        self.assertEqual(wer([], ["a"]), 1.0)

    def test_cer(self):
        self.assertAlmostEqual(cer("nghin", "nghin"), 0.0)
        self.assertAlmostEqual(cer("abc", "abd"), 1.0 / 3.0)

    def test_exact_match(self):
        self.assertEqual(exact_match(["x", "y"], ["x", "z"]), 0.5)

    def test_levenshtein_symmetric(self):
        self.assertEqual(levenshtein(["a", "b", "c"], ["a", "c"]), 1)
        # character-level distance kitten -> sitting = 3
        self.assertEqual(levenshtein(list("kitten"), list("sitting")), 3)


class TestHMMMLPSmoke(unittest.TestCase):
    """Tiny end-to-end smoke on synthetic 2-class data (no dataset needed)."""

    def test_bakis_train_and_score(self):
        from asr.hmm_map import make_bakis_hmm

        rng = np.random.default_rng(0)
        X = rng.standard_normal((120, 13))
        m = make_bakis_hmm(n_comp=3, n_features=13, seed=42)
        m.startprob_ = np.array([1.0, 0.0, 0.0])
        m.transmat_ = np.array([[0.6, 0.4, 0.0], [0.0, 0.6, 0.4], [0.0, 0.0, 1.0]])
        m.fit(X)
        score = m.score(X[:20])
        self.assertTrue(math.isfinite(score))

    def test_mlp_pipeline_trains(self):
        from asr.mlp_rescorer import make_mlp

        rng = np.random.default_rng(1)
        X = np.vstack([rng.standard_normal((40, 41)) + c for c in (0.0, 2.0)])
        y = np.array([0] * 40 + [1] * 40)
        pipe = make_mlp(42)
        pipe.fit(X, y)
        acc = pipe.score(X, y)
        self.assertGreaterEqual(acc, 0.75)


if __name__ == "__main__":
    unittest.main()
