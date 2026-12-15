import base64
import hashlib
import json
from pathlib import Path

from lectureprep import config

VERDICTS = ("yes", "partly", "no")
TYPES = ("equation", "table", "diagram", "prose")

PROMPT = """\
You help build a test set about lecture videos. A slide was on screen while the lecturer spoke \
the transcript below. Some slide lines were never spoken; these are the candidate lines.

Decide whether a question is worth asking about the candidate lines, meaning all of these hold:
- The answer is on the slide and cannot be worked out from the transcript alone, not even by \
paraphrase.
- The content is substantive: a formula, a result, a definition, a number, a mechanism, a \
relation in a table or diagram. Not a name, title, label, citation, affiliation or page number. \
In a diagram or chart the labels are how it carries its content: a question about what the \
picture shows, which parts connect, which groups are compared, what a panel measures, counts \
even though its answer is a label. A lone name or a colour key with no relation does not.
- The OCR text is clear enough that the answer key would be unambiguous.

Also classify the question by what its answer needs, not by what the slide shows: "equation" \
if the answer is a formula; "table" if it is a cell or row read against headers; "diagram" if it \
must be read from the picture itself, such as arrows, curves or parts; "prose" if it is a line of \
text, even on a slide that also has a chart. Say separately whether the slide has a figure.

Reply with JSON only:
{"verdict": "yes" | "partly" | "no", "reason": "<one sentence>", "question": "<one question a \
student could be asked, or empty>", "answer": "<the answer as written on the slide, or empty>", \
"content_type": "equation" | "table" | "diagram" | "prose", "has_figure": true | false}
"partly" means the transcript gives some of it, or the OCR is noisy but the slide is readable.

Content type guess: {content_type}

Slide text:
{slide_text}

Candidate lines (never spoken):
{targets}

Transcript around the slide:
{speech}
"""


PROMPT_SPEECH = """\
You help build a test set about lecture videos. A slide was on screen while the lecturer spoke \
the transcript below. The candidate lines are on the slide and were also spoken, word for word \
or nearly. These are check questions: a reader of the transcript alone should get them right.

Decide whether a question is worth asking about the candidate lines, meaning all of these hold:
- The transcript states the answer plainly, so a careful reader needs nothing from the slide.
- The content is substantive: a result, a definition, a number, a mechanism, a claim. Not a \
name, title, label, citation, affiliation or page number.
- The answer is short and checkable against the slide line.

Also classify the question by what its answer needs: "equation" if a formula; "table" if a cell \
or row read against headers; "diagram" if it must be read from the picture; "prose" if a line of \
text. Say separately whether the slide has a figure.

Reply with JSON only:
{"verdict": "yes" | "partly" | "no", "reason": "<one sentence>", "question": "<one question a \
student could be asked, or empty>", "answer": "<the answer as written on the slide, or empty>", \
"content_type": "equation" | "table" | "diagram" | "prose", "has_figure": true | false}
"partly" means the transcript gives it but loosely, or the slide line is longer than the answer.

Slide text:
{slide_text}

Candidate lines (also spoken):
{targets}

Transcript around the slide:
{speech}
"""

PROMPTS = {"shown_only": PROMPT, "speech_check": PROMPT_SPEECH}


def build_prompt(candidate: dict, kind: str = "shown_only") -> str:
    # The prompt holds a JSON example with braces, so str.format cannot be used.
    fields = {
        "content_type": candidate.get("content_type_guess", "unknown"),
        "slide_text": "\n".join(candidate["slide_text"]),
        "targets": "\n".join(candidate["target_lines"]),
        "speech": candidate["speech_window"],
    }
    text = PROMPTS[kind]
    for name, value in fields.items():
        text = text.replace("{" + name + "}", value)
    return text


def parse(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[1]
    data = json.loads(text)
    verdict = str(data.get("verdict", "")).lower()
    if verdict not in VERDICTS:
        raise ValueError(f"unknown verdict {verdict!r}")
    content_type = str(data.get("content_type", "")).lower()
    return {
        "verdict": verdict,
        "reason": str(data.get("reason", "")),
        "question": str(data.get("question", "")),
        "answer": str(data.get("answer", "")),
        "content_type": content_type if content_type in TYPES else "",
        "has_figure": bool(data.get("has_figure", False)),
    }


def _image_part(path: Path) -> dict:
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def messages(candidate: dict, image: Path | None = None, kind: str = "shown_only") -> list[dict]:
    content: list[dict] = [{"type": "text", "text": build_prompt(candidate, kind)}]
    if image is not None:
        content.append(_image_part(image))
    return [{"role": "user", "content": content}]


def cache_key(candidate: dict, model: str, with_image: bool, kind: str = "shown_only") -> str:
    raw = json.dumps([build_prompt(candidate, kind), model, with_image], ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def estimate_tokens(candidate: dict, with_image: bool, kind: str = "shown_only") -> int:
    # Four characters per token is close enough for a budget; an image is about 1,000 tokens.
    return len(build_prompt(candidate, kind)) // 4 + (1000 if with_image else 0)


def cost(tokens_in: int, tokens_out: int, model: str) -> float:
    price_in, price_out = config.PRICES[model]
    return (tokens_in * price_in + tokens_out * price_out) / 1e6


def draft(
    client,
    candidate: dict,
    model: str,
    image: Path | None = None,
    cache_dir: Path | None = None,
    kind: str = "shown_only",
) -> dict:
    cache_dir = cache_dir or config.CACHE / "judgements"
    path = cache_dir / f"{cache_key(candidate, model, image is not None, kind)}.json"
    if path.exists():
        return {**json.loads(path.read_text()), "cache_hit": True}
    tokens_in = tokens_out = 0
    parsed = None
    # A model now and then returns an empty or truncated reply; one retry usually fixes it.
    for attempt in range(2):
        response = client.chat.completions.create(
            model=model,
            messages=messages(candidate, image, kind),
            response_format={"type": "json_object"},
        )
        usage = response.usage
        tokens_in += usage.prompt_tokens
        tokens_out += usage.completion_tokens
        try:
            parsed = parse(response.choices[0].message.content or "")
            break
        except (ValueError, json.JSONDecodeError):
            if attempt == 1:
                parsed = {
                    "verdict": "no",
                    "reason": "no parseable reply from the model after two tries",
                    "question": "",
                    "answer": "",
                    "content_type": "",
                    "has_figure": False,
                    "parse_error": True,
                }
    result = {
        **parsed,
        "model": model,
        "with_image": image is not None,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "usd": cost(tokens_in, tokens_out, model),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False))
    return {**result, "cache_hit": False}
