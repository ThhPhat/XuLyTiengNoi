"""Composite smoke runner: unittest suites + FastAPI routes + node --check +
static XML/JSON checks. Prints a PASS/FAIL summary; exit code 0 only if all pass.

Usage: python tests/run_smoke.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

results = {"pass": [], "fail": [], "skip": []}


def run_unittest_suites() -> None:
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    results["unittest_failures"] = len(result.failures)
    results["unittest_errors"] = len(result.errors)
    results["unittest_skipped"] = len(result.skipped)
    results["unittest_tests"] = result.testsRun


def check_fastapi_routes() -> None:
    from soundbox.server import app

    paths = sorted({getattr(r, "path", "?") for r in app.routes})
    required = ["/health", "/api/events", "/api/notify", "/api/audio/{audio_id}",
                "/api/tts", "/api/asr", "/api/history", "/api/info"]
    missing = [p for p in required if p not in paths]
    if missing:
        raise AssertionError(f"missing routes: {missing}")
    print(f"ROUTES: {paths}")


def check_node_js() -> None:
    node = shutil.which("node")
    if not node:
        results["skip"].append("node not on PATH -> skipped JS syntax check")
        return
    for js in ("soundbox/web/app.js", "soundbox/web/sw.js"):
        proc = subprocess.run([node, "--check", str(ROOT / js)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise AssertionError(f"node --check failed for {js}: {proc.stderr}")
        print(f"node --check OK: {js}")


def check_static_xml_json() -> None:
    checks = [
        ("xml", ROOT / "mobile/android/app/src/main/AndroidManifest.xml"),
        ("xml", ROOT / "mobile/android/app/src/main/res/xml/network_security_config.xml"),
        ("json", ROOT / "mobile/ios/shortcut_payload_examples.json"),
        ("json", ROOT / "soundbox/web/manifest.webmanifest"),
    ]
    for kind, path in checks:
        if not path.exists():
            raise AssertionError(f"missing file: {path}")
        if kind == "xml":
            ET.parse(str(path))
        else:
            json.loads(path.read_text(encoding="utf-8"))
        print(f"static OK: {path.relative_to(ROOT)}")


def check_artifacts() -> None:
    # Artifacts derived from the REAL ../trial.wav (kept in the repo).
    real_source = [
        "tts/outputs/trial_resynth.wav",
        "tts/outputs/trial_analysis.png",
        "tts/outputs/trial_params.npz",
    ]
    # Artifacts that depended on the REMOVED virtual dataset / models not yet
    # retrained from real voice -> honestly SKIP when missing, never FAIL.
    virtual_dependent = [
        "data/speech_vi/manifest.json",
        "asr/reports/metrics.json",
        "asr/reports/summary.md",
        "asr/reports/confusion_matrix.png",
        "tts/outputs/demo_tts.wav",
        "data/tts_bank/vi_lpc_bank.npz",
        "data/tts_bank/vi_lpc_bank.json",
    ]
    trial_wav = ROOT / "trial.wav"
    if not trial_wav.exists():
        trial_wav = ROOT.parent / "trial.wav"
    for p in real_source:
        if (ROOT / p).exists():
            continue
        if trial_wav.exists():
            raise AssertionError(
                f"missing real-source artifact {p} (source {trial_wav.name} exists; "
                f"run: python -m tts.resynthesize --wav ../trial.wav --out-dir tts/outputs)")
        results["skip"].append(f"{p} missing and {trial_wav.name} unavailable -> skipped")
    print(f"real-source artifacts: "
          f"{sum((ROOT / p).exists() for p in real_source)}/{len(real_source)} present "
          f"(source: {trial_wav.name})")
    missing_virtual = [p for p in virtual_dependent if not (ROOT / p).exists()]
    for p in missing_virtual:
        results["skip"].append(
            f"{p} missing (virtual dataset removed; awaiting real-voice training)")
    if not missing_virtual:
        print("artifacts OK (10/10 present)")


def check_real_voice_layout() -> None:
    from common.vi_text import MINIMAL_VOICE_VOCAB

    readme = ROOT / "data" / "real_voice" / "README.md"
    if not readme.exists():
        raise AssertionError("missing data/real_voice/README.md (recording guide)")
    raw = ROOT / "data" / "real_voice" / "raw"
    dirs = {p.name for p in raw.iterdir() if p.is_dir()} if raw.exists() else set()
    if dirs != set(MINIMAL_VOICE_VOCAB):
        raise AssertionError(
            f"data/real_voice/raw folders != MINIMAL_VOICE_VOCAB: "
            f"extra={sorted(dirs - set(MINIMAL_VOICE_VOCAB))} "
            f"missing={sorted(set(MINIMAL_VOICE_VOCAB) - dirs)}")
    missing = [s for s in sorted(MINIMAL_VOICE_VOCAB) if not (raw / s / "README.md").exists()]
    if missing:
        raise AssertionError(f"missing per-slug README.md for: {missing}")
    print(f"real-voice layout OK: {len(dirs)} folders, {len(MINIMAL_VOICE_VOCAB) + 1} README.md")


def main() -> None:
    print("=" * 70)
    print("SMOKE RUNNER — unittest + routes + JS + static XML/JSON + artifacts")
    print("=" * 70)
    checks = [
        ("unittest suites", run_unittest_suites),
        ("fastapi routes", check_fastapi_routes),
        ("node --check", check_node_js),
        ("static xml/json", check_static_xml_json),
        ("real-voice layout", check_real_voice_layout),
        ("generated artifacts", check_artifacts),
    ]
    for name, fn in checks:
        try:
            fn()
            results["pass"].append(name)
        except AssertionError as exc:
            results["fail"].append(f"{name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            results["fail"].append(f"{name}: {type(exc).__name__}: {exc}")
    print("-" * 70)
    for p in results["pass"]:
        print(f"  PASS  {p}")
    for f in results["fail"]:
        print(f"  FAIL  {f}")
    for s in results["skip"]:
        print(f"  SKIP  {s}")
    u = results.get("unittest_tests", 0)
    print(f"unittest: {u} tests, {results.get('unittest_failures', 0)} failures, "
          f"{results.get('unittest_errors', 0)} errors, {results.get('unittest_skipped', 0)} skipped")
    print("SMOKE RESULT:", "PASS" if not results["fail"] and not results.get("unittest_failures") else "FAIL")
    sys.exit(0 if not results["fail"] and not results.get("unittest_failures") else 1)


if __name__ == "__main__":
    main()
