import re

from lectureprep.datasets.m3av import tokens

# A number after letters (N996l, CD47) is a label; one before letters (1.3minutes, 5Gy) is a
# quantity with its unit glued on.
_NUMBER = re.compile(r"(?<![A-Za-z\d.,])\d+(?:[.,]\d+)?")
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_YES_NO = re.compile(r"^\s*(yes|no)\b", re.IGNORECASE)


def first_line(text: str) -> str:
    # The first line is the answer; a c0 probe line comes after it.
    return text.strip().splitlines()[0] if text.strip() else ""


def _plain(text: str) -> str:
    text = text.translate(_SUPERSCRIPTS)
    return re.sub(r"(\d)\s*[×x]\s*10\s*\^?\s*(-?\d+)", r"\1 x 10^\2", text)


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(_plain(text))}


def correct(answer: str, key: str) -> bool:
    if "not in the material" in answer.lower():
        return False
    first = first_line(answer)
    got, want = tokens(first), tokens(key)
    if not want:
        return False
    yes_no = _YES_NO.match(key)
    if yes_no:
        reply = _YES_NO.match(first)
        return bool(reply) and reply.group(1).lower() == yes_no.group(1).lower()
    if _numbers(key):
        # A numeric key is right only if every number in it appears in the answer.
        return _numbers(key) <= _numbers(first)
    # Otherwise most of the key's content words must appear, in any order.
    content = [t for t in want if len(t) >= 3]
    hits = sum(1 for t in content if t in got)
    return bool(content) and hits / len(content) >= 0.6


def probe(answer: str) -> str | None:
    match = re.search(r"SCREEN:\s*(yes|no)", answer, re.IGNORECASE)
    return match.group(1).lower() if match else None
