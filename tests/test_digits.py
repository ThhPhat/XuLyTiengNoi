import unittest
from unittest.mock import patch

import numpy as np

from asr.digits import transcribe


class DigitTests(unittest.TestCase):
    def setUp(self):
        self.model = dict(labels=["khong", "mot"], lengths=np.array([16, 16]),
                          means=np.array([[[-1.0]]*4, [[1.0]]*4]), scale=np.ones(1))

    def test_continuous_repeated_digits(self):
        frames = np.repeat([-1., 1., -1., -1., 1.], 16)[:, None]
        energy = np.tile(np.hanning(16) + .15, 5)
        with patch("asr.digits._features", return_value=[(frames, energy)]):
            result = transcribe(None, self.model)
        self.assertEqual(result["digits"], "01001")
        self.assertEqual(result["text"], "không một không không một")

    def test_silence_and_missing_model(self):
        for model in (None, self.model):
            with self.assertRaises(ValueError):
                transcribe(np.zeros(16000), model)
