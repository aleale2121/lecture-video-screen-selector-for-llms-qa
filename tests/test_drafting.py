import json
from types import SimpleNamespace

import pytest

from lectureprep.testset import drafting


def candidate(**extra) -> dict:
    return {
        "lecture_id": "NIH-1",
        "screen_index": 3,
        "content_type_guess": "equation",
        "slide_text": ["Random walk with a teleport", "Pr(g, s) = g s + (1 - g) Pr(g, s) W"],
        "target_lines": ["Pr(g, s) = g s + (1 - g) Pr(g, s) W"],
        "speech_window": "we have a random walk with a teleport back to that node",
        **extra,
    }


class FakeClient:
    def __init__(self, text: str):
        self.text = text
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.text))],
            usage=SimpleNamespace(prompt_tokens=400, completion_tokens=50),
        )


REPLY = json.dumps(
    {"verdict": "yes", "reason": "The formula is never read out.", "question": "q", "answer": "a"}
)


def test_prompt_holds_the_slide_the_targets_and_the_speech():
    prompt = drafting.build_prompt(candidate())
    assert "Random walk with a teleport" in prompt
    assert "Candidate lines (never spoken):\nPr(g, s)" in prompt
    assert "back to that node" in prompt


def test_parse_accepts_fenced_json_and_rejects_unknown_verdicts():
    assert drafting.parse(f"```json\n{REPLY}\n```")["verdict"] == "yes"
    with pytest.raises(ValueError):
        drafting.parse('{"verdict": "maybe"}')


def test_judge_calls_once_then_reads_the_cache(tmp_path):
    client = FakeClient(REPLY)
    first = drafting.draft(client, candidate(), "gpt-6-sol", cache_dir=tmp_path)
    second = drafting.draft(client, candidate(), "gpt-6-sol", cache_dir=tmp_path)
    assert client.calls == 1
    assert first["cache_hit"] is False and second["cache_hit"] is True
    assert first["usd"] == pytest.approx((400 * 2.0 + 50 * 10.0) / 1e6)
    # gpt-6-sol refuses any temperature but its default, so none is sent.
    assert "temperature" not in client.kwargs


def test_image_is_sent_as_a_second_part(tmp_path):
    image = tmp_path / "s.jpg"
    image.write_bytes(b"\xff\xd8jpeg")
    parts = drafting.messages(candidate(), image)[0]["content"]
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert drafting.cache_key(candidate(), "m", True) != drafting.cache_key(candidate(), "m", False)


def test_speech_prompt_says_the_lines_were_spoken_and_caches_apart():
    prompt = drafting.build_prompt(candidate(), "speech_check")
    assert "Candidate lines (also spoken):" in prompt
    assert drafting.cache_key(candidate(), "m", False, "speech_check") != drafting.cache_key(
        candidate(), "m", False
    )
