import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from lectureprep.datasets.m3av import content_tokens
from lectureprep.harness import cache
from lectureprep.harness.grade import _numbers
from lectureprep.records import PreparedLine, from_timestamp

CLAIM_TYPES = ("number", "sign", "name", "result")
CONFIDENT = 0.7
WORKERS = 4
_SIGNS = {
    "increase", "increases", "increased", "decrease", "decreases", "decreased", "positive",
    "negative", "higher", "lower", "larger", "smaller", "more", "less", "plus", "minus", "up",
    "down", "rises", "falls", "grows", "shrinks",
}  # fmt: skip

EXTRACT = """\
Below is an answer written from a lecture. List its hard claims: a specific number or value, \
a sign or direction (positive, negative, increases, decreases), the name of a method, person, \
term or thing, or a stated result or conclusion. Skip vague statements. For each, copy the \
claim in one short sentence as the answer states it, its type (number, sign, name, result) \
and the timestamp cited next to it if any. Reply with JSON only: {"claims": [{"claim": "...", \
"type": "...", "timestamp": "HH:MM:SS" or ""}]}

Answer:
{answer}
"""

USUAL = """\
A lecture made this claim, in the context of the question below. Without using the lecture, \
from what is usually taught and your own knowledge, state in one short line what you would \
say about the same point. Then give a verdict: DISAGREES only if the claim states a specific \
number, sign, name or result that is at odds with what is usually taught, and you are \
confident of it; AGREES if it matches; UNSURE if the claim is about that lecture itself (its \
slides, speaker, examples, figures or wording), is too general to check, or you do not know. \
Reply with JSON only: {"usual": "...", "verdict": "AGREES"|"DISAGREES"|"UNSURE", \
"confidence": 0.0}

Question: {question}
Lecture's claim: {claim}
"""


@dataclass
class Claim:
    text: str
    kind: str
    timestamp: str = ""
    usual: str = ""
    verdict: str = ""
    outcome: str = "unchanged"  # unchanged | caption_error | both_versions
    note: str = ""


@dataclass
class Rule2Result:
    text: str
    claims: list[Claim] = field(default_factory=list)
    usage: dict = field(
        default_factory=lambda: {"calls": 0, "tokens_in": 0, "tokens_out": 0, "usd": 0.0}
    )

    @property
    def fired(self) -> bool:
        return any(c.outcome == "both_versions" for c in self.claims)


def _json(text: str) -> dict:
    # The first JSON object in the reply: a model may wrap it in words or a fence, write a
    # second object after it, or put LaTeX braces before it.
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def _count(total: dict, usage: dict, hit: bool) -> None:
    total["calls"] += 1
    total["tokens_in"] += usage.get("tokens_in", 0)
    total["tokens_out"] += usage.get("tokens_out", 0)
    total["usd"] += 0 if hit else usage.get("usd", 0.0)


def extract_claims(complete, client, model: str, answer: str, total: dict) -> list[Claim]:
    text, usage, hit = cache.call(complete, client, EXTRACT.replace("{answer}", answer), [], model)
    _count(total, usage, hit)
    claims = []
    for c in _json(text).get("claims", []):
        kind = str(c.get("type", "")).lower()
        if c.get("claim") and kind in CLAIM_TYPES:
            claims.append(Claim(str(c["claim"]).strip(), kind, str(c.get("timestamp", "") or "")))
    return claims


def usual_version(complete, client, model: str, question: str, claim: Claim, total: dict) -> None:
    prompt = USUAL.replace("{question}", question).replace("{claim}", claim.text)
    text, usage, hit = cache.call(complete, client, prompt, [], model)
    _count(total, usage, hit)
    data = _json(text)
    claim.usual = str(data.get("usual", "")).strip()
    claim.verdict = str(data.get("verdict", "UNSURE")).upper()
    try:
        confidence = float(data.get("confidence", 1.0))
    except (TypeError, ValueError):
        confidence = 1.0
    # A hedged disagreement is not one: the wrapper shows both versions only when the model
    # is sure its own version differs, or every lecture-specific line would be flagged.
    if claim.verdict == "DISAGREES" and confidence < CONFIDENT:
        claim.verdict = "UNSURE"


def _hard(text: str) -> set[str]:
    # The checkable part of a claim: its numbers, its signs, and its names (capitalised words
    # that are not sentence starts). General words would make any two sentences "contradict".
    names = {
        w.lower().strip(".,;:()")
        for i, w in enumerate(text.split())
        if w[:1].isupper() and i > 0 and len(w.strip(".,;:()")) > 2
    }
    signs = {t for t in content_tokens(text) if t in _SIGNS}
    return _numbers(text) | names | signs


def _distinct(a: str, b: str) -> set[str]:
    return _hard(a) - _hard(b)


def screen_contradicts(claim: Claim, lines: list[PreparedLine], margin: float = 60.0) -> bool:
    # The caption-error branch of Fig. 1: the transcript carries the lecture's version and the
    # screen near that moment carries the usual one, so the speech recognizer, not the lecturer,
    # is the source of the disagreement.
    if not claim.timestamp or not claim.usual:
        return False
    t = from_timestamp(claim.timestamp)
    near = [x for x in lines if x.t_end >= t - margin and x.t_start <= t + margin]
    speech = " ".join(x.text for x in near if x.kind == "speech")
    screen = " ".join(x.text for x in near if x.kind != "speech")
    if not screen:
        return False
    lecture_only = _distinct(claim.text, claim.usual)
    usual_only = _distinct(claim.usual, claim.text)
    said = _numbers(speech) | set(content_tokens(speech))
    shown = _numbers(screen) | set(content_tokens(screen))
    return bool(lecture_only & said) and not (lecture_only & shown) and bool(usual_only & shown)


def apply(
    complete,
    client,
    model: str,
    question: str,
    answer: str,
    lines: list[PreparedLine],
    on: bool = True,
) -> Rule2Result:
    result = Rule2Result(answer)
    if not on:
        return result
    result.claims = extract_claims(complete, client, model, answer, result.usage)
    lock = threading.Lock()
    usages: list[dict] = []

    def check(claim: Claim) -> None:
        usage = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "usd": 0.0}
        usual_version(complete, client, model, question, claim, usage)
        with lock:
            usages.append(usage)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(check, result.claims))
    for usage in usages:
        for key in usage:
            result.usage[key] += usage[key]
    notes = []
    for claim in result.claims:
        if claim.verdict != "DISAGREES":
            continue
        if screen_contradicts(claim, lines):
            claim.outcome = "caption_error"
            claim.note = f"Caption error: the screen reads {claim.usual}"
            notes.append(claim.note)
        else:
            claim.outcome = "both_versions"
            where = f" at {claim.timestamp}" if claim.timestamp else ""
            claim.note = (
                f"The lecture says{where}: {claim.text} The usual version is: {claim.usual}"
            )
            notes.append(claim.note)
    if notes:
        result.text = answer.rstrip() + "\n\n" + "\n".join(notes)
    return result
