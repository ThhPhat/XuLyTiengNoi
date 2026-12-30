"""Tests for common.vi_text: number-to-words edge cases + slug maps + TTS normalization."""

import unittest

from common.vi_text import (
    ASR_VOCAB,
    TTS_EXTRA_WORDS,
    normalize_text_for_tts,
    number_to_vietnamese_words,
    slug_for_word,
    word_for_slug,
)


class TestNumberToWords(unittest.TestCase):
    def check(self, n, expected):
        self.assertEqual(number_to_vietnamese_words(n), expected)

    def test_zero(self):
        self.check(0, ["không"])

    def test_ten(self):
        self.check(10, ["mười"])

    def test_eleven(self):
        self.check(11, ["mười", "một"])

    def test_fifteen(self):
        self.check(15, ["mười", "lăm"])

    def test_twenty(self):
        self.check(20, ["hai", "mươi"])

    def test_twenty_one(self):
        self.check(21, ["hai", "mươi", "mốt"])

    def test_twenty_four(self):
        self.check(24, ["hai", "mươi", "tư"])

    def test_twenty_five(self):
        self.check(25, ["hai", "mươi", "lăm"])

    def test_hundred(self):
        self.check(100, ["một", "trăm"])

    def test_101(self):
        self.check(101, ["một", "trăm", "lẻ", "một"])

    def test_105(self):
        self.check(105, ["một", "trăm", "lẻ", "năm"])

    def test_115(self):
        self.check(115, ["một", "trăm", "mười", "lăm"])

    def test_1000(self):
        self.check(1000, ["một", "nghìn"])

    def test_1005(self):
        self.check(1005, ["một", "nghìn", "không", "trăm", "lẻ", "năm"])

    def test_120000(self):
        self.check(120000, ["một", "trăm", "hai", "mươi", "nghìn"])

    def test_1005000(self):
        self.check(1005000, ["một", "triệu", "không", "trăm", "lẻ", "năm", "nghìn"])

    def test_15000000(self):
        self.check(15000000, ["mười", "lăm", "triệu"])

    def test_1250000000(self):
        self.check(1250000000, ["một", "tỷ", "hai", "trăm", "năm", "mươi", "triệu"])

    def test_negative(self):
        self.assertEqual(number_to_vietnamese_words(-25)[0], "âm")

    def test_out_of_range(self):
        with self.assertRaises(ValueError):
            number_to_vietnamese_words(10**12)


class TestSlugs(unittest.TestCase):
    def test_vocab_sizes(self):
        self.assertEqual(len(ASR_VOCAB), 25)
        self.assertEqual(len(TTS_EXTRA_WORDS), 36)

    def test_unique_slugs(self):
        slugs = list(ASR_VOCAB) + list(TTS_EXTRA_WORDS)
        self.assertEqual(len(slugs), len(set(s.lower() for s in slugs)))

    def test_slug_roundtrip(self):
        for slug, word in ASR_VOCAB.items():
            self.assertEqual(slug_for_word(word), slug)
            self.assertEqual(word_for_slug(slug), word)

    def test_unknown(self):
        self.assertIsNone(slug_for_word("xylophone"))
        self.assertIsNone(word_for_slug("zzz"))


class TestNormalizeTextForTTS(unittest.TestCase):
    def test_money_dot_format(self):
        self.assertEqual(
            normalize_text_for_tts("120.000đ"),
            ["một", "trăm", "hai", "mươi", "nghìn", "đồng"],
        )

    def test_money_commas_vnd(self):
        self.assertEqual(
            normalize_text_for_tts("1,500,000 VND"),
            ["một", "triệu", "năm", "trăm", "nghìn", "đồng"],
        )

    def test_50k(self):
        self.assertEqual(
            normalize_text_for_tts("50k"),
            ["năm", "mươi", "nghìn", "đồng"],
        )

    def test_bank_vcb(self):
        self.assertEqual(normalize_text_for_tts("VCB"), ["việt", "com", "bank"])

    def test_bank_momo(self):
        self.assertEqual(normalize_text_for_tts("MoMo"), ["mô", "mô"])

    def test_sentence_with_bank(self):
        words = normalize_text_for_tts("Đã nhận được 120.000đ từ VCB")
        self.assertEqual(words[:3], ["đã", "nhận", "được"])
        self.assertIn("việt", words)


if __name__ == "__main__":
    unittest.main()
