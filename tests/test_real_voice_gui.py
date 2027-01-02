"""Tests for gui.py pure helpers + the real-voice 100% no-AI pipeline.

Covers plan_gui_realvoice.md 5.1: device blacklist/filter/default-pick,
resampling + recording validation, slug inference, anti-leakage import,
training readiness, strict no-AI build_from_dir + real-bank TTS, train_eval on
a digits-only temp dataset (no KeyError, protected dirs untouched), recognize
top_k for hmm/hybrid, and a headless Tk smoke test of SpeechLabGUI.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.audio_io import save_wav  # noqa: E402
from common.vi_text import ALL_WORDS, ASR_VOCAB, TTS_EXTRA_WORDS  # noqa: E402
from data.import_real_audio import (  # noqa: E402
    DIGIT_SLUGS,
    check_training_readiness,
    count_raw_samples,
    import_real_audio,
    infer_slug_from_path,
)

FAKE_HOSTAPIS = [{"name": "MME"}, {"name": "WASAPI"}, {"name": "DirectSound"}, {"name": "WDM-KS"}]
FAKE_DEVICES = [
    {"index": 0, "name": "Microsoft Sound Mapper - Input", "max_input_channels": 2,
     "default_samplerate": 44100.0, "hostapi": 0},
    {"index": 1, "name": "Stereo Mix (Realtek(R) Audio)", "max_input_channels": 2,
     "default_samplerate": 48000.0, "hostapi": 1},
    {"index": 2, "name": "Microphone Array (Realtek(R) Audio)", "max_input_channels": 4,
     "default_samplerate": 48000.0, "hostapi": 1},
    {"index": 3, "name": "Headset (NOBLE Falcon 2)", "max_input_channels": 1,
     "default_samplerate": 44100.0, "hostapi": 2},
    {"index": 5, "name": "Primary Sound Capture Driver", "max_input_channels": 2,
     "default_samplerate": 44100.0, "hostapi": 0},
    {"index": 6, "name": "Speakers (Realtek(R) Audio)", "max_input_channels": 0,
     "default_samplerate": 48000.0, "hostapi": 1},
    {"index": 7, "name": "Headset (@System32\\drivers\\bthhfenum.sys,#2;%1 Hands-Free%\r\n;(NOBLE Falcon 2))",
     "max_input_channels": 1, "default_samplerate": 16000.0, "hostapi": 3},
]


def _tone(path: Path, freq: float, seconds: float = 0.5, amp: float = 0.3,
          sr: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    sig = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    save_wav(path, sig, sr)
    return sig


class TestDeviceFilter(unittest.TestCase):
    def test_blacklist_names(self):
        import re

        from gui import INPUT_BLACKLIST, is_blacklisted_input_device

        banned = ["Stereo Mix (Realtek(R) Audio)", "PC Speaker", "Speakers (Realtek(R) Audio)",
                  "What U Hear", "Wave Out Mix", "Loopback (Realtek)", "Headphones (RIG 800)",
                  "Headset Earphone (Realtek(R) Audio)", "Speakers 2- USB Audio", "Output",
                  "Microsoft Sound Mapper - Input", "Primary Sound Capture Driver",
                  "Primary Sound Driver"]
        for name in banned:
            self.assertTrue(is_blacklisted_input_device(name), name)
        allowed = ["Microphone Array (Realtek(R) Audio)",
                   "Microphone (Realtek HD Audio Mic input)",
                   "Headset (NOBLE Falcon 2)", "Microphone (2- USB PnP Sound Device)",
                   "Headset (@System32\\drivers\\bthhfenum.sys,#2;%1 Hands-Free%\r\n;(NOBLE Falcon 2))"]
        for name in allowed:
            self.assertFalse(is_blacklisted_input_device(name), name)
        for trap in ("sound mapper", "primary sound capture", "primary sound driver"):
            self.assertIn(trap, INPUT_BLACKLIST)
        # "mic" substring must NOT match "microsoft" (word-boundary regex)
        self.assertIsNone(re.search(r"\bmic(?:rophone)?\b", "microsoft sound mapper - input"))
        self.assertIsNotNone(re.search(r"\bmic(?:rophone)?\b", "microphone array (realtek)"))
        self.assertIsNotNone(re.search(r"\bmic(?:rophone)?\b", "mic (usb)"))

    def test_list_input_devices_filters_and_labels(self):
        from gui import list_input_devices

        devices, fallback = list_input_devices(FAKE_DEVICES, FAKE_HOSTAPIS)
        self.assertFalse(fallback)
        self.assertEqual([d["index"] for d in devices], [2, 3, 7])  # mapper/mix/capture/0ch gone
        api_by_idx = {2: "WASAPI", 3: "DirectSound", 7: "WDM-KS"}
        for d in devices:
            self.assertEqual(set(d.keys()), {"index", "name", "hostapi", "sr", "channels", "label"})
            self.assertIn("Hz", d["label"])
            self.assertIn(api_by_idx[d["index"]], d["label"])
            # WDM-KS \r\n names are flattened into the label
            self.assertNotIn("\n", d["label"])
            self.assertNotIn("\r", d["label"])
            self.assertNotIn("  ", d["label"])
        wdm = next(d for d in devices if d["index"] == 7)
        self.assertIn("Hands-Free% ;(NOBLE Falcon 2))", wdm["label"])

    def test_fallback_when_all_blacklisted(self):
        from gui import list_input_devices

        all_bad = [FAKE_DEVICES[0], FAKE_DEVICES[1], FAKE_DEVICES[4]]
        devices, fallback = list_input_devices(all_bad, FAKE_HOSTAPIS)
        self.assertTrue(fallback)
        self.assertEqual(len(devices), 3)  # raw input list returned for manual pick

    def test_pick_default_never_hardcodes_blacklisted_index(self):
        from gui import list_input_devices, pick_default_input_device

        devices, _ = list_input_devices(FAKE_DEVICES, FAKE_HOSTAPIS)
        # default_idx=1 = Stereo Mix (filtered) -> must pick the real mic, NOT [0] or [5]
        picked = pick_default_input_device(devices, default_idx=1)
        self.assertEqual(picked["index"], 2)
        self.assertEqual(picked["name"], "Microphone Array (Realtek(R) Audio)")
        # an explicit valid default is honored (not hardcoded)
        self.assertEqual(pick_default_input_device(devices, default_idx=3)["index"], 3)
        # mapper/mix/capture/speaker indexes are never returned
        for bad in (0, 1, 5, 6):
            p = pick_default_input_device(devices, default_idx=bad)
            self.assertNotIn(p["index"], (0, 1, 5, 6))
        self.assertIsNone(pick_default_input_device([]))

    def test_pick_default_output_uses_query(self):
        import types

        from gui import pick_default_output_device

        class FakeSD:
            default = types.SimpleNamespace(device=(0, 2))

            @staticmethod
            def query_devices():
                return [{"max_output_channels": 0}, {"max_output_channels": 0},
                        {"max_output_channels": 2}]

        with mock.patch.dict(sys.modules, {"sounddevice": FakeSD}):
            self.assertEqual(pick_default_output_device(), 2)


class TestResampleAndValidate(unittest.TestCase):
    def test_resample_48k_stereo_to_16k_mono(self):
        from gui import resample_to_16k

        t = np.arange(4800) / 48000.0
        w = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        out = resample_to_16k(np.stack([w, w], axis=1), 48000)
        self.assertEqual(out.ndim, 1)
        self.assertEqual(out.size, 1600)
        self.assertLessEqual(float(np.max(np.abs(out))), 1.0)

    def test_resample_44100_mono_to_16k(self):
        from gui import resample_to_16k

        t = np.arange(4410) / 44100.0
        out = resample_to_16k((0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32), 44100)
        self.assertEqual(out.size, 1600)
        self.assertEqual(out.dtype, np.float32)

    def test_validate_ok(self):
        from gui import validate_recording_signal

        v = validate_recording_signal(_tone_path(220), 16000)
        self.assertTrue(v["ok"], v)
        self.assertIsNone(v["error"])

    def test_validate_rejects_bad_signals(self):
        from gui import validate_recording_signal

        silence = np.zeros(4800, np.float32)
        v = validate_recording_signal(silence, 16000)
        self.assertFalse(v["ok"])
        self.assertIn("im lặng", v["error"])
        v = validate_recording_signal(np.full(800, 0.2, np.float32), 16000)
        self.assertFalse(v["ok"])
        self.assertIn("quá ngắn", v["error"])
        v = validate_recording_signal(np.array([np.nan, np.inf] * 400, np.float32), 16000)
        self.assertFalse(v["ok"])
        self.assertIn("NaN", v["error"])
        clipped = np.clip(np.linspace(-2.0, 2.0, 8000), -1, 1).astype(np.float32)
        v = validate_recording_signal(clipped, 16000)
        self.assertTrue(v["ok"])
        self.assertTrue(any("clipping" in w for w in v["warnings"]))
        tiny = (0.002 * np.sin(2 * np.pi * 300 * np.arange(8000) / 16000)).astype(np.float32)
        v = validate_recording_signal(tiny, 16000)
        self.assertTrue(v["ok"])
        self.assertTrue(any("nhỏ" in w for w in v["warnings"]))


def _tone_path(freq: float, seconds: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * 16000)) / 16000
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class TestInferSlug(unittest.TestCase):
    def test_infer_slug_cases(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td)
            cases = {
                src / "khong" / "take1.wav": "khong",       # subfolder named by slug
                src / "muoi_10_01.wav": "muoi_10",          # longest prefix, not muoi
                src / "mot_sac_02.wav": "mot_sac",          # longest prefix, not mot
                src / "khong-take1.wav": "khong",
                src / "hai.wav": "hai",
                src / "rubbish123.wav": None,
            }
            for path, expected in cases.items():
                self.assertEqual(infer_slug_from_path(path, src), expected, path.name)


class TestRealVoiceFolderGuards(unittest.TestCase):
    """Regression guards for the 61 real-voice folders: `tu_from` must never
    collapse to `tu` under ASR_VOCAB, build_from_dir must load TTS_EXTRA_WORDS,
    and counters must ignore README.md."""

    def test_tu_from_never_collapses_to_tu(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td)
            nested = src / "tu_from" / "tu_from_01.wav"
            flat = src / "tu_from_01.wav"
            self.assertIsNone(infer_slug_from_path(nested, src, ASR_VOCAB))
            self.assertIsNone(infer_slug_from_path(flat, src, ASR_VOCAB))
            self.assertEqual(infer_slug_from_path(nested, src, ALL_WORDS), "tu_from")
            self.assertEqual(infer_slug_from_path(flat, src, ALL_WORDS), "tu_from")
            # plain `tu` stays resolvable inside ASR_VOCAB
            self.assertEqual(infer_slug_from_path(src / "tu" / "tu_01.wav", src, ASR_VOCAB), "tu")

    def test_build_from_dir_loads_tts_extra_and_skips_readme(self):
        from tts import build_unit_bank as bub

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "raw"
            (src / "tu_from").mkdir(parents=True)
            (src / "ty").mkdir(parents=True)
            (src / "viet").mkdir(parents=True)
            _tone(src / "tu_from" / "tu_from_01.wav", 190)
            _tone(src / "ty" / "ty_01.wav", 240)
            _tone(src / "viet" / "viet_01.wav", 260)
            (src / "README.md").write_text("not a wav", encoding="utf-8")
            out_npz = Path(td) / "bank.npz"

            meta = bub.build_from_dir(src, out_npz)

            self.assertEqual(set(meta["units"]), {"tu_from", "ty", "viet"})
            self.assertEqual(meta["units"]["tu_from"]["word"], "từ")
            self.assertEqual(meta["units"]["viet"]["word"], "việt")
            self.assertEqual(meta["missing_slugs"], sorted(set(ASR_VOCAB)))
            self.assertEqual(meta["missing_tts_extra_slugs"],
                             sorted(set(TTS_EXTRA_WORDS) - {"tu_from", "ty", "viet"}))

    def test_count_raw_samples_ignores_readme(self):
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td)
            (raw / "khong").mkdir()
            _tone(raw / "khong" / "khong_01.wav", 200)
            _tone(raw / "khong" / "khong_02.wav", 205)
            (raw / "khong" / "README.md").write_text("guide", encoding="utf-8")
            (raw / "README.md").write_text("guide", encoding="utf-8")
            self.assertEqual(count_raw_samples(raw), {"khong": 2})


class TestImportRealAudio(unittest.TestCase):
    def test_two_speakers_split_and_playback(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from soundbox import server
        from data.import_real_audio import SPEAKERS
        from common.vi_text import MINIMAL_VOICE_VOCAB
        from tts.build_unit_bank import build_from_dir

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw = root / "raw"
            bank = root / "banks" / "vi_lpc_bank.npz"
            for i, person in enumerate(SPEAKERS):
                for j, word in enumerate(MINIMAL_VOICE_VOCAB):
                    folder = raw / person / word
                    folder.mkdir(parents=True)
                    for k in range(3):
                        _tone(folder / f"{k}.wav", 120 + i * 100 + 3 * j + k)
            import_real_audio(raw, root, require_scope="minimal")
            entries = json.loads((root / "manifest.json").read_text("utf8"))["entries"]
            from asr.hmm_map import train_ubm_and_map
            model = train_ubm_and_map([e for e in entries if e["split"] == "train"], root)
            self.assertEqual(set(model.word_models), set(MINIMAL_VOICE_VOCAB))
            self.assertEqual(len({e["path"] for e in entries}), 132)
            self.assertEqual(len({(e["voice"], e["slug"], e["split"]) for e in entries}), 132)
            with self.assertRaises(ValueError):
                build_from_dir(raw, bank)
            with patch.object(server, "TTS_BANK", bank):
                client = TestClient(server.app)
                params = {"text": "Đã nhận 120.000 đồng", "rate": 1.2, "pitch_scale": 0.9}
                def play(person):
                    return client.get("/api/tts", params=dict(params, voice=person))
                audio = []
                for person in SPEAKERS:
                    self.assertEqual(play(person).status_code, 503)
                    build_from_dir(raw / person, bank.parent / person / bank.name)
                    response = play(person)
                    self.assertEqual(response.status_code, 200, response.content[:100])
                    self.assertTrue(response.content.startswith(b"RIFF"))
                    audio.append(response.content)
                self.assertNotEqual(*audio)
                self.assertEqual(play("../bad").status_code, 422)
                result = client.post("/api/notify", json=dict(params, voice=SPEAKERS[1],
                    text="VCB: TK +120,000 VND", force=True)).json()
                self.assertTrue(result["accepted"], result)
                self.assertEqual(client.get(result["event"]["audio_url"]).content, audio[1])
            last = raw / SPEAKERS[1] / "mot" / "0.wav"
            last.write_bytes((raw / SPEAKERS[0] / "mot" / "0.wav").read_bytes())
            with self.assertRaisesRegex(ValueError, "speaker_02"):
                import_real_audio(raw, root, require_scope="minimal")

    def test_import_dedup_splits_ascii_no_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            src.mkdir()
            _tone(src / "khong_01.wav", 200)
            _tone(src / "khong_02.wav", 300)
            _tone(src / "hai_01.wav", 250)
            (src / "khong_03.wav").write_bytes((src / "khong_01.wav").read_bytes())
            (src / "khong_04.wav").write_bytes((src / "khong_01.wav").read_bytes())
            (src / "rubbish.wav").write_bytes(b"definitely not a wav file")
            out = Path(td) / "real"

            summary = import_real_audio(src, out, copy_to_raw=True)

            self.assertEqual(summary["source"], "real_voice")
            self.assertEqual(summary["counts_by_slug"], {"hai": 1, "khong": 2})
            self.assertEqual(summary["splits"]["test_noisy"], 0)
            self.assertGreaterEqual(summary["duplicates_removed"], 2)
            self.assertGreaterEqual(len(summary["skipped"]), 3)  # 2 dups + 1 unreadable
            man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["source"], "real_voice")
            self.assertEqual(man["voices"], ["real_human"])
            by_split: dict[str, set] = {}
            for e in man["entries"]:
                by_split.setdefault(e["split"], set()).add(e["sha256"])
            for a in by_split:
                for b in by_split:
                    if a < b:
                        self.assertFalse(by_split[a] & by_split[b], f"leakage {a}/{b}")
            for e in man["entries"]:
                p = out / e["path"]
                self.assertTrue(str(p).isascii(), p)
                self.assertTrue(p.exists())
            raws = list((out / "raw").rglob("*.wav"))
            self.assertGreaterEqual(len(raws), 3)
            self.assertTrue(all(p.name.isascii() for p in raws))
            # split wavs rewritten on re-import, raw/ untouched
            n_raw_before = len(raws)
            import_real_audio(src, out, copy_to_raw=True)
            self.assertEqual(len(list((out / "raw").rglob("*.wav"))), n_raw_before)


class TestTrainingReadiness(unittest.TestCase):
    def test_digits_missing_listed(self):
        counts = {s: 3 for s in DIGIT_SLUGS}
        counts["nam"] = 1
        counts["chin"] = 0
        ready, missing, warns = check_training_readiness(counts, "digits", 3)
        self.assertFalse(ready)
        self.assertEqual({s: (h, n) for s, h, n in missing},
                         {"nam": (1, 3), "chin": (0, 3)})
        self.assertEqual(len(warns), 2)

    def test_digits_ready(self):
        ready, missing, _ = check_training_readiness({s: 3 for s in DIGIT_SLUGS}, "digits", 3)
        self.assertTrue(ready)
        self.assertEqual(missing, [])

    def test_all_scope_needs_25(self):
        ready, missing, _ = check_training_readiness({}, "all", 3)
        self.assertFalse(ready)
        self.assertEqual(len(missing), 25)

    def test_minimal_scope_needs_22(self):
        from common.vi_text import MINIMAL_VOICE_VOCAB

        ready, missing, _ = check_training_readiness({}, "minimal", 3)
        self.assertFalse(ready)
        self.assertEqual(len(missing), 22)
        self.assertEqual({s for s, _h, _n in missing}, set(MINIMAL_VOICE_VOCAB))
        # with all 22 minimal words filled it becomes ready
        ready2, missing2, _ = check_training_readiness(
            {s: 3 for s in MINIMAL_VOICE_VOCAB}, "minimal", 3)
        self.assertTrue(ready2)
        self.assertEqual(missing2, [])


class _NoAIEdgeTTS:
    def __getattr__(self, item: str):
        raise AssertionError(f"edge_tts.{item} accessed in --from-dir mode")


class TestBuildFromDirNoAI(unittest.TestCase):
    def test_build_from_dir_strict_no_ai_and_bank_usable(self):
        import data.build_dataset as bd
        from tts import build_unit_bank as bub
        from tts.synthesize import synthesize_vietnamese_text

        def _boom(*_a, **_k):
            raise AssertionError("formant_synthesize_words called in --from-dir mode")

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "raw"
            (src / "khong").mkdir(parents=True)
            (src / "hai").mkdir(parents=True)
            _tone(src / "khong" / "khong_take1.wav", 220)
            _tone(src / "khong" / "khong_take2.wav", 221)
            _tone(src / "hai" / "hai_take1.wav", 300)
            out_npz = Path(td) / "vi_lpc_bank_real.npz"

            with mock.patch.object(bd, "formant_synthesize_words", _boom), \
                 mock.patch.dict(sys.modules, {"edge_tts": _NoAIEdgeTTS()}):
                meta = bub.build_from_dir(src, out_npz)

            self.assertEqual(meta["source"], "real_voice")
            self.assertEqual(meta["n_units"], 2)
            self.assertEqual(meta["missing_slugs"], sorted(set(ASR_VOCAB) - {"khong", "hai"}))
            self.assertIsNone(meta["preferred_voice"])
            self.assertTrue(out_npz.exists())
            jmeta = json.loads(out_npz.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(jmeta["source"], "real_voice")
            with np.load(out_npz) as data:
                for key in ("khong", "khong__f0", "khong__voiced", "khong__gain",
                            "sr", "order", "hop_ms", "win_ms"):
                    self.assertIn(key, data.files)

            y, m = synthesize_vietnamese_text("hai hai", out_npz)
            self.assertEqual(m["source"], "real_voice")
            self.assertEqual(m["oov_words"], [])
            self.assertTrue(np.all(np.isfinite(y)))
            y2, m2 = synthesize_vietnamese_text("hai zzz qqq", out_npz)
            self.assertLessEqual({"zzz", "qqq"}, set(m2["oov_words"]))
            self.assertEqual(m2["units_used"], ["hai"])

    def test_build_from_dir_skips_near_silent_takes(self):
        from tts import build_unit_bank as bub

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "raw" / "ba"
            src.mkdir(parents=True)
            _tone(src / "ba_silent1.wav", 220, amp=0.0)
            _tone(src / "ba_silent2.wav", 300, amp=0.0)
            _tone(src / "ba_talk.wav", 250)
            out_npz = Path(td) / "bank.npz"
            meta = bub.build_from_dir(src, out_npz)
            self.assertEqual(meta["n_units"], 1)
            self.assertEqual(meta["units"]["ba"]["file"], "ba_talk.wav")
            self.assertEqual(meta["units"]["ba"]["takes"], 1)
            self.assertEqual(meta["missing_slugs"], sorted(set(ASR_VOCAB) - {"ba"}))

    def test_build_from_dir_raises_without_valid_wavs(self):
        from tts import build_unit_bank as bub

        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "empty"
            empty.mkdir()
            with self.assertRaises(ValueError):
                bub.build_from_dir(empty, Path(td) / "out.npz")
            self.assertFalse((Path(td) / "out.npz").exists())


class TestTrainEvalRealVoice(unittest.TestCase):
    def test_train_eval_digits_only_temp_dirs(self):
        from asr import train_eval
        from asr.build_lexicon_lm import build_all

        protected = [ROOT / "asr" / "models" / "hmm_map.pkl",
                     ROOT / "asr" / "models" / "mlp_rescorer.pkl",
                     ROOT / "data" / "speech_vi" / "manifest.json"]
        before = [p.stat().st_mtime_ns for p in protected if p.exists()]

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "raw"
            src.mkdir()
            for i, slug in enumerate(DIGIT_SLUGS):
                for take in range(3):
                    _tone(src / f"{slug}_{take:02d}.wav", 180 + 40 * i + 7 * take, 0.4)
            data_dir = Path(td) / "real"
            summary = import_real_audio(src, data_dir)
            self.assertEqual(summary["splits"]["train"], 10)

            models_dir = Path(td) / "models"
            reports_dir = Path(td) / "reports"
            build_all(data_dir, models_dir)
            self.assertTrue((models_dir / "vi_bank_baseline.dict").exists())

            train_eval.main(data_dir, models_dir, reports_dir, skip_trial=True)

            for fname in ("hmm_map.pkl", "mlp_rescorer.pkl", "decoder_config.json"):
                self.assertTrue((models_dir / fname).exists(), fname)
            metrics = json.loads((reports_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["_meta"]["data_source"], "real_voice")
            summary_md = (reports_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("real_voice", summary_md)
            self.assertIn("NOT retrained", summary_md)  # honest SphinxTrain note
            self.assertEqual(metrics["_meta"]["models_dir"], str(models_dir))

        after = [p.stat().st_mtime_ns for p in protected if p.exists()]
        self.assertEqual(before, after, "protected default artifacts were modified")


class TestRecognizeTopK(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wav = ROOT / "trial.wav"
        if not cls.wav.exists():
            cls.wav = ROOT.parent / "trial.wav"  # project moved into Final/
        cls.models = ROOT / "asr" / "models"
        if not cls.wav.exists() or not (cls.models / "hmm_map.pkl").exists():
            raise unittest.SkipTest("trial.wav / asr/models not built yet")

    def _check(self, out: dict, mode: str):
        for key in ("text", "score", "latency_ms", "mode", "top_k"):
            self.assertIn(key, out)
        self.assertEqual(out["mode"], mode)
        top = out["top_k"]
        self.assertTrue(1 <= len(top) <= 3)
        probs = [e["prob"] for e in top]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertLessEqual(sum(probs), 1.0 + 1e-3)
        self.assertGreater(probs[0], 0.0)
        for e in top:
            self.assertIn("slug", e)
            self.assertIn("word", e)
            self.assertIn("score", e)

    def test_hmm_top_k(self):
        from asr.recognize import recognize_hmm

        out = recognize_hmm(self.wav, self.models, top_k=3)
        self._check(out, "hmm")
        self.assertIn("prob_note", out)

    def test_hybrid_top_k(self):
        from asr.recognize import recognize_hybrid

        out = recognize_hybrid(self.wav, self.models, top_k=3)
        self._check(out, "hybrid")
        for key in ("raw_text", "corrected", "alpha"):
            self.assertIn(key, out)


class _FakeStream:
    """Records constructor kwargs; start() pushes one 1 s sine block to the callback."""

    instances: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _FakeStream.instances.append(self)

    def start(self):
        t = np.arange(16000) / 16000.0
        block = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32).reshape(-1, 1)
        self.kwargs["callback"](block, 16000, None, None)

    def stop(self):
        pass

    def close(self):
        pass


def _fake_sd_module():
    """MagicMock stands in for the sounddevice module (import machinery probes dunders)."""
    m = mock.MagicMock(name="sounddevice")
    m.InputStream = _FakeStream
    return m


def _safe_destroy(root) -> None:
    try:
        root.destroy()
    except Exception:
        pass


class TestHeadlessTkSmoke(unittest.TestCase):
    def _make_gui(self):
        try:
            import tkinter as tk

            root = tk.Tk()
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"Tk/display unavailable: {exc}")
        root.withdraw()
        self.addCleanup(_safe_destroy, root)
        from gui import SpeechLabGUI

        return SpeechLabGUI(root, auto_start_poll=False)

    def _tmpdir(self) -> Path:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        return tmp

    def test_gui_constructs_and_closes(self):
        from gui import SpeechLabGUI  # noqa: F401 (import must stay UI-free)

        g = self._make_gui()
        for attr in ("dev_combo", "model_combo", "mode_combo", "rec_btn", "btn_recognize",
                     "top3", "word_tree", "sample_btn", "log_text", "dur_var", "dur2_var",
                     "scope_var", "min_var", "ttsbank_var", "overwrite_var",
                     "_stream_lock", "_training"):
            self.assertTrue(hasattr(g, attr), attr)
        self.assertEqual(len(g._slugs), 22)  # default: MINIMAL_VOICE_VOCAB
        self.assertEqual(g._current_slug(), "khong")
        g._step_word(1)
        self.assertEqual(g._current_slug(), "mot")
        g._append_log("hello")
        g._on_close()

    def test_open_input_stream_passes_callback(self):
        from gui import _open_input_stream

        captured: list = []
        _FakeStream.instances = []
        with mock.patch.dict(sys.modules, {"sounddevice": _fake_sd_module()}):
            stream, sr, ch = _open_input_stream({"index": 7, "sr": 16000, "channels": 1},
                                                callback=lambda *a: captured.append(a))
            self.assertIsNot(_FakeStream.instances[0].kwargs["callback"], None)
            self.assertIs(_FakeStream.instances[0].kwargs["callback"], stream.kwargs["callback"])
            self.assertEqual((sr, ch), (16000, 1))
        self.assertEqual(captured, [])  # not started yet

    def test_record_worker_collects_chunks_via_callback(self):
        import gui

        g = self._make_gui()
        tmp = self._tmpdir()
        with mock.patch.object(gui, "TMP_DIR", tmp):
            _FakeStream.instances = []
            with mock.patch.dict(sys.modules, {"sounddevice": _fake_sd_module()}):
                g._record_worker({"index": 7, "sr": 16000, "channels": 1}, 0.5, "preview", None)
            self.assertEqual(len(_FakeStream.instances), 1)
            self.assertIsNotNone(_FakeStream.instances[0].kwargs["callback"])
            g._poll_queue()  # drain record_done / rec_state events
            self.assertIsNotNone(g._wav_sig)
            self.assertEqual(g._wav_sig.size, 8000)  # trim 1 s callback to the requested 0.5 s
            self.assertIn("0.5 giây", g.preview_time.get())
            self.assertTrue((tmp / "gui_preview.wav").exists())

    def test_trial_speaker_independent_of_capture(self):
        import gui

        g = self._make_gui()
        with mock.patch.object(g, "_bg", side_effect=lambda fn, *args: fn(*args)), \
                mock.patch("asr.trial.train_trial", return_value={"words": ["mot"], "trained": 3, "skipped": []}) as train:
            for i in (1, 0):
                person = gui.SPEAKERS[i]
                g._choose_voice(gui.SPEAKERS[1-i])
                g._show_page(1)
                g.trial_options[i].invoke()
                g._refresh_counts()
                g.trial_btn.invoke()
                self.assertTrue(all(b.instate(["disabled"]) for b in g.trial_options))
                train.assert_called_once_with(gui.RAW_DIR / person, gui.ROOT / "asr" / "models_trial" / person)
                train.reset_mock()
                g._poll_queue()
                self.assertEqual(g.model_var.get(), gui.TRIAL_NAMES[person])
                self.assertEqual(g.speaker_var.get(), gui.SPEAKERS[1-i])
                self.assertTrue(all(not b.instate(["disabled"]) for b in g.trial_options))

    def test_windows_live_inputs(self):
        import types

        g = self._make_gui()
        sc = mock.MagicMock()
        mix = types.SimpleNamespace(id="mix", name="Stereo Mix")
        mic = types.SimpleNamespace(id="usb", name="USB Mic")
        other = types.SimpleNamespace(id="other", name="USB Mic")
        sc.all_microphones.return_value = [mic, mix]
        sc.default_microphone.return_value = mix
        with mock.patch.dict(sys.modules, {"soundcard": sc}), mock.patch.object(sys, "platform", "win32"):
            g._refresh_devices()
            self.assertEqual(g._current_input_device()["endpoint"], "mix")
            self.assertIn("Mặc định Windows", g.dev_var.get())
            sc.default_microphone.return_value = mic
            g._refresh_devices()
            self.assertEqual(g._current_input_device()["endpoint"], "usb")
            sc.all_microphones.return_value = [mic, mix, other]
            g._refresh_devices()
            self.assertEqual(len(g.dev_combo["values"]), 3)
            g.dev_combo.current(2)
            g._choose_input()
            sc.all_microphones.return_value = [other, mic, mix]
            sc.default_microphone.return_value = mix
            g._refresh_devices()
            self.assertEqual(g._current_input_device()["endpoint"], "other")
            sc.all_microphones.return_value = [mic, mix]
            g._refresh_devices()
            self.assertEqual(g._current_input_device()["endpoint"], "mix")
            sc.all_microphones.return_value = []
            g._refresh_devices()
            self.assertFalse(g._current_input_device())
            self.assertFalse(g.dev_combo["values"])

    def test_capture_selected_windows_endpoint(self):
        g = self._make_gui()
        with mock.patch("gui.windows_recorder") as source:
            recorder = source.return_value.__enter__.return_value
            recorder.record.return_value = np.ones((1920, 2), dtype=np.float32) * .1
            g._record_worker({"endpoint": "usb"}, .2, "preview", None)
            source.assert_called_once_with("usb")
            self.assertEqual(recorder.record.call_count, 5)
            result = next(data for key, data in g._ui_queue.queue if key == "record_done")
            self.assertEqual(len(result["sig"]), 3200)

    def test_count_in_cancel_and_clocks(self):
        g = self._make_gui()
        g._capture_kind = "preview"
        g.count_in.set(True)
        g._on_rec_state(True)
        self.assertIn("3 giây", g.preview_time.get())
        self.assertEqual(str(g.dev_combo["state"]), "disabled")
        g._on_record_toggle()
        with mock.patch("gui._open_input_stream") as opened:
            g._record_worker({}, 2, "preview", None, count_in=True)
            g._poll_queue()
            opened.assert_not_called()
        self.assertFalse(g._recording)
        self.assertEqual(g.preview_time.get(), "Micro đang tắt")
        self.assertEqual(str(g.dev_combo["state"]), "readonly")
        g._on_level(("sample", "Còn 1.2 giây", True, .25))
        self.assertIn("1.2 giây", g.cue.get())
        self.assertEqual(g._levels[-1], .25)

    def test_stt_error_reenables_recognize_button(self):
        import gui

        g = self._make_gui()
        tmp = self._tmpdir()
        wav = tmp / "t.wav"
        _tone(wav, 220)
        empty_models = tmp / "models"
        empty_models.mkdir()
        with mock.patch.object(gui.messagebox, "showerror", lambda *a, **k: None):
            g.btn_recognize.config(state="disabled")
            g._stt_run(wav, "hmm", empty_models)      # error dict: hmm_map.pkl missing
            g._poll_queue()
            self.assertEqual(str(g.btn_recognize.cget("state")), "normal")
            g.btn_recognize.config(state="disabled")
            g._stt_run(wav, "adapted", empty_models)  # exception path: dict files missing
            g._poll_queue()
            self.assertEqual(str(g.btn_recognize.cget("state")), "normal")


if __name__ == "__main__":
    unittest.main()
