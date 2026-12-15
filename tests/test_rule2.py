import json

from lectureprep.harness import cache
from lectureprep.records import PreparedLine
from lectureprep.wrapper.rules import rule2


class Fake:
    # Replies by the prompt's first words; records the calls.
    def __init__(self, claims, usual):
        self.claims, self.usual, self.calls = claims, usual, 0

    def complete(self, client, prompt, images, model):
        self.calls += 1
        if prompt.startswith("Below is an answer"):
            return json.dumps({"claims": self.claims}), {
                "tokens_in": 1,
                "tokens_out": 1,
                "usd": 0.001,
            }
        claim = prompt.split("Lecture's claim: ")[1].strip()
        return json.dumps(self.usual[claim]), {"tokens_in": 1, "tokens_out": 1, "usd": 0.001}


def lines():
    return [
        PreparedLine("L", 60, 64, "speech", "the learning rate is 0.1 here"),
        PreparedLine("L", 55, 90, "screen", "learning rate = 0.01", screen_id="L_001"),
    ]


def test_off_switch_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "RESPONSES", tmp_path)
    fake = Fake([], {})
    result = rule2.apply(
        fake.complete, None, "m", "q", "The rate is 0.1 [00:01:00]", lines(), on=False
    )
    assert result.text == "The rate is 0.1 [00:01:00]" and fake.calls == 0 and not result.fired


def test_agreeing_claim_leaves_the_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "RESPONSES", tmp_path)
    claims = [{"claim": "The learning rate is 0.1", "type": "number", "timestamp": "00:01:00"}]
    fake = Fake(
        claims, {"The learning rate is 0.1": {"usual": "0.1 is common", "verdict": "AGREES"}}
    )
    result = rule2.apply(fake.complete, None, "m", "q", "The rate is 0.1 [00:01:00]", lines())
    assert result.text == "The rate is 0.1 [00:01:00]" and not result.fired
    assert result.usage["calls"] == 2 and result.claims[0].outcome == "unchanged"


def test_disagreement_shows_both_versions(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "RESPONSES", tmp_path)
    claims = [
        {
            "claim": "Gradient descent was invented in 1990",
            "type": "result",
            "timestamp": "00:05:00",
        }
    ]
    fake = Fake(
        claims,
        {claims[0]["claim"]: {"usual": "Cauchy proposed it in 1847", "verdict": "DISAGREES"}},
    )
    result = rule2.apply(
        fake.complete, None, "m", "q", "It was invented in 1990 [00:05:00]", lines()
    )
    assert result.fired and result.claims[0].outcome == "both_versions"
    assert "The usual version is: Cauchy proposed it in 1847" in result.text
    assert result.text.startswith("It was invented in 1990 [00:05:00]")


def test_caption_error_uses_the_screen_without_a_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "RESPONSES", tmp_path)
    # The transcript says 0.1, the screen says 0.01 and so does the usual version.
    claims = [{"claim": "The learning rate is 0.1", "type": "number", "timestamp": "00:01:00"}]
    usual = {"usual": "the learning rate is 0.01", "verdict": "DISAGREES", "confidence": 0.9}
    fake = Fake(claims, {claims[0]["claim"]: usual})
    result = rule2.apply(fake.complete, None, "m", "q", "The rate is 0.1 [00:01:00]", lines())
    assert not result.fired and result.claims[0].outcome == "caption_error"
    assert "Caption error" in result.text and "usual version" not in result.text


def test_hedged_disagreement_is_not_flagged(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "RESPONSES", tmp_path)
    claims = [
        {"claim": "NIEHS lists worker safety as a benefit", "type": "result", "timestamp": ""}
    ]
    usual = {
        "usual": "Worker safety is a long-term goal",
        "verdict": "DISAGREES",
        "confidence": 0.4,
    }
    fake = Fake(claims, {claims[0]["claim"]: usual})
    result = rule2.apply(
        fake.complete, None, "m", "q", "NIEHS lists worker safety [00:01:00]", lines()
    )
    assert not result.fired and result.claims[0].verdict == "UNSURE"


def test_general_words_do_not_make_a_caption_error():
    claim = rule2.Claim(
        "Disasters affect every sector",
        "result",
        "00:01:00",
        "Disasters affect some sectors",
        "DISAGREES",
    )
    text = [
        PreparedLine("L", 60, 64, "speech", "disasters affect every sector of the community"),
        PreparedLine("L", 55, 90, "screen", "Disasters affect some sectors", screen_id="L_001"),
    ]
    assert not rule2.screen_contradicts(claim, text)


def test_a_reply_with_more_than_the_object_still_parses():
    assert rule2._json('```json\n{"verdict": "AGREES"}\n```') == {"verdict": "AGREES"}
    assert rule2._json('{"usual": "5"}\n{"usual": "6"}') == {"usual": "5"}
    assert rule2._json('For \\frac{a}{b}: {"claims": []}') == {"claims": []}
    assert rule2._json("no object here") == {}
