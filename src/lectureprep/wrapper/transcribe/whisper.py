from pathlib import Path

from faster_whisper import WhisperModel

from lectureprep.wrapper.transcribe import Segment

_models: dict[str, WhisperModel] = {}


def transcribe(media: Path, model_size: str = "small") -> list[Segment]:
    if model_size not in _models:
        _models[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _ = _models[model_size].transcribe(str(media), beam_size=5)
    return [Segment(s.start, s.end, s.text.strip()) for s in segments]
