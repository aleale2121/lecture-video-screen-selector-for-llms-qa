import threading
import time
from pathlib import Path

# GLM-OCR runs on this machine and takes one picture and a fixed task prompt, so the reader's
# own prompt is not sent and the reply is plain text and LaTeX, not the reader's JSON.
PLAIN_TEXT = True
TASK = "Text Recognition:"
MIN_WIDTH = 1920
_lock = threading.Lock()


def client():
    import torch
    from transformers import AutoProcessor, GlmOcrForConditionalGeneration

    from lectureprep import config

    name = config.MODEL_IDS["glm"]
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    model = GlmOcrForConditionalGeneration.from_pretrained(name, dtype=torch.float16)
    return AutoProcessor.from_pretrained(name), model.to(device).eval()


def complete(client, prompt: str, images: list[Path], model: str) -> tuple[str, dict]:
    import torch
    from PIL import Image

    processor, net = client
    picture = Image.open(images[0]).convert("RGB")
    if picture.width < MIN_WIDTH:
        # Small symbols are lost on a small frame; the same frame enlarged reads right.
        height = round(MIN_WIDTH * picture.height / picture.width)
        picture = picture.resize((MIN_WIDTH, height), Image.LANCZOS)
    content = [{"type": "image", "image": picture}, {"type": "text", "text": TASK}]
    started = time.time()
    # One generation at a time: the callers read several screens at once.
    with _lock:
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(net.device)  # fmt: skip
        inputs.pop("token_type_ids", None)
        with torch.no_grad():
            out = net.generate(**inputs, max_new_tokens=3000, do_sample=False)
    n_in = inputs["input_ids"].shape[1]
    text = processor.decode(out[0][n_in:], skip_special_tokens=True)
    return text, {
        "tokens_in": int(n_in),
        "tokens_out": int(out.shape[1] - n_in),
        "usd": 0.0,
        "seconds": round(time.time() - started, 2),
    }
