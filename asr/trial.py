"""Train an isolated per-speaker HMM without touching the full training data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from asr.hmm_map import save_model, train_ubm_and_map
from data.import_real_audio import import_real_audio


def train_trial(source: Path, destination: Path) -> dict:
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        summary = import_real_audio(source, work)
        counts = summary["counts_by_slug"]
        eligible = {slug for slug, count in counts.items() if count >= 3}
        if not eligible:
            raise ValueError("Cần ít nhất 3 WAV hợp lệ, khác nhau cho cùng một từ của người đã chọn.")
        entries = json.loads((work / "manifest.json").read_text(encoding="utf-8"))["entries"]
        train = [e for e in entries if e["split"] == "train" and e["slug"] in eligible]
        model = train_ubm_and_map(train, work)
        destination.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination) as staging:
            staged = Path(staging) / "hmm_map.pkl"
            save_model(model, staged)
            staged.replace(destination / staged.name)
        return {"sequence": bool(model.digit_model), "words": model.word_list, "trained": len(train),
                "skipped": sorted(set(counts) - eligible)}
