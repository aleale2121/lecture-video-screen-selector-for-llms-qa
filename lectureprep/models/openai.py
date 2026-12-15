import base64
import time
from pathlib import Path

from lectureprep import config


def _image_part(path: Path) -> dict:
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def complete(client, prompt: str, images: list[Path], model: str) -> tuple[str, dict]:
    content: list[dict] = [{"type": "text", "text": prompt}]
    content += [_image_part(image) for image in images]
    started = time.time()
    # gpt-6-sol accepts no temperature but its default, so none is sent.
    response = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": content}]
    )
    seconds = time.time() - started
    usage = response.usage
    price_in, price_out = config.PRICES[model]
    return response.choices[0].message.content or "", {
        "tokens_in": usage.prompt_tokens,
        "tokens_out": usage.completion_tokens,
        "usd": (usage.prompt_tokens * price_in + usage.completion_tokens * price_out) / 1e6,
        "seconds": round(seconds, 2),
    }


def client():
    from openai import OpenAI

    return OpenAI(api_key=config.api_key("openai"))
