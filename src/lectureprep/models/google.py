import time
from pathlib import Path

from google import genai
from google.genai import errors, types

from lectureprep import config


def client() -> genai.Client:
    return genai.Client(api_key=config.api_key("google"))


def complete(client, prompt: str, images: list[Path], model: str) -> tuple[str, dict]:
    # A model id ending in "+high" reads frames and video at high media resolution; the suffix
    # also keeps those replies apart in the cache.
    model, _, option = model.partition("+")
    resolution = types.MediaResolution.MEDIA_RESOLUTION_HIGH if option == "high" else None
    parts: list = [prompt]
    for media in images:
        # The same slot carries frames for image-only models and a clip for Gemini.
        mime = "video/mp4" if media.suffix == ".mp4" else "image/jpeg"
        parts.append(types.Part.from_bytes(data=media.read_bytes(), mime_type=mime))
    started = time.time()
    for attempt in range(6):
        try:
            response = client.models.generate_content(
                model=model,
                contents=parts,
                config=types.GenerateContentConfig(temperature=0, media_resolution=resolution),
            )
            break
        except errors.ServerError:
            # 503 under load is common and short; wait longer each time before giving up.
            if attempt == 5:
                raise
            time.sleep(10 * (attempt + 1))
    seconds = time.time() - started
    usage = response.usage_metadata
    tokens_in = usage.prompt_token_count or 0
    # Thinking tokens are billed as output, so they count with the reply.
    tokens_out = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
    price_in, price_out = config.PRICES[model]
    return response.text or "", {
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "usd": (tokens_in * price_in + tokens_out * price_out) / 1e6,
        "seconds": round(seconds, 2),
    }
