import hashlib
import json
import os
import threading
from pathlib import Path

from lectureprep import config

RESPONSES = config.CACHE / "responses"


def key(model: str, prompt: str, images: list[Path]) -> str:
    digest = hashlib.sha256(json.dumps([model, prompt]).encode())
    for image in images:
        digest.update(image.read_bytes())
    return digest.hexdigest()[:24]


def call(complete, client, prompt: str, images: list[Path], model: str) -> tuple[str, dict, bool]:
    # The same prompt, images and model never cost twice; a hit is marked so runs can say so.
    path = RESPONSES / f"{key(model, prompt, images)}.json"
    if path.exists():
        try:
            data = json.loads(path.read_text())
            return data["answer"], data["usage"], True
        except (json.JSONDecodeError, KeyError):
            pass  # a half-written file from a crash or two threads at once; call again
    answer, usage = complete(client, prompt, images, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written to a temporary name and renamed, so parallel workers never read a partial file.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps({"answer": answer, "usage": usage}, ensure_ascii=False))
    os.replace(tmp, path)
    return answer, usage, False
