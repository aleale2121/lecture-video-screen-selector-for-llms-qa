import base64
import time
from pathlib import Path

from anthropic import Anthropic

from lectureprep import config


def client() -> Anthropic:
    return Anthropic(api_key=config.api_key("anthropic"))


def _image_part(path: Path) -> dict:
    data = base64.standard_b64encode(path.read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def complete(client, prompt: str, images: list[Path], model: str) -> tuple[str, dict]:
    content: list[dict] = [_image_part(image) for image in images]
    content.append({"type": "text", "text": prompt})
    started = time.time()
    # Sonnet 5.5 rejects any temperature but its default and always thinks first, so neither is
    # set; the thinking tokens are billed as output and counted so. No fallback model is
    # declared: a refusal must stay a refusal in the results, not another model's answer.
    response = client.messages.create(
        model=model, max_tokens=4096, messages=[{"role": "user", "content": content}]
    )
    seconds = time.time() - started
    text = "".join(block.text for block in response.content if block.type == "text")
    if response.stop_reason == "refusal":
        text = f"REFUSAL: {response.stop_details.category if response.stop_details else ''}"
    usage = response.usage
    price_in, price_out = config.PRICES[model]
    tokens_in = usage.input_tokens + (usage.cache_read_input_tokens or 0)
    return text, {
        "tokens_in": tokens_in,
        "tokens_out": usage.output_tokens,
        "usd": (tokens_in * price_in + usage.output_tokens * price_out) / 1e6,
        "seconds": round(seconds, 2),
    }
