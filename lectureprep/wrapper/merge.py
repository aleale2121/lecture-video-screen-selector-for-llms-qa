import difflib
import re

from lectureprep.datasets.m3av import tokens
from lectureprep.records import PreparedLine
from lectureprep.wrapper.screens.reader import is_formula
from lectureprep.wrapper.transcribe import Segment

_WORD = re.compile(r"[A-Za-z][A-Za-z-]{6,}")
_SUFFIXES = ("ies", "ing", "ive", "ed", "es", "ly", "s")


def _stem(word: str) -> str:
    word = word.lower().replace("-", "")
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def term_fixes(
    text: str, screen_terms: set[str], known: set[str], ratio: float = 0.9
) -> list[tuple[str, str]]:
    # A transcript word of seven letters or more, spelt almost like a term on a nearby screen
    # and appearing on no screen at all, is taken as the speech recognizer's miss.
    # The match must be near exact and share its first three letters, so ordinary
    # words (region, religion) and inflections (vulnerability, vulnerabilities) are left alone.
    stems = {_stem(t) for t in known}
    fixes = []
    for match in _WORD.finditer(text):
        word = match.group(0)
        low = word.lower()
        if low in known or _stem(low) in stems:
            continue
        best = difflib.get_close_matches(low, sorted(screen_terms), n=1, cutoff=ratio)
        if not best or best[0] == low or best[0][:3] != low[:3]:
            continue
        inflection = (
            _stem(best[0]) == _stem(low) or low.startswith(best[0]) or best[0].startswith(low)
        )
        if not inflection:
            fixes.append((word, best[0]))
    return fixes


def apply_fixes(text: str, fixes: list[tuple[str, str]]) -> str:
    for old, new in fixes:
        text = re.sub(rf"\b{re.escape(old)}\b", new, text)
    return text


def merge(
    lecture_id: str,
    speech: list[Segment],
    speech_source: str,
    screens: list[dict],
    margin: float = 30.0,
) -> list[PreparedLine]:
    # screens: dicts with index, start, end, lines, reading (Reading), fired, reason,
    # description. Every spoken or shown line becomes one timestamped line.
    out: list[PreparedLine] = []
    all_terms = {
        t for s in screens for line in s["lines"] for t in tokens(line) if _WORD.fullmatch(t)
    }
    for segment in speech:
        near = [
            s
            for s in screens
            if s["end"] >= segment.start - margin and s["start"] <= segment.end + margin
        ]
        terms = {t for s in near for line in s["lines"] for t in tokens(line) if _WORD.fullmatch(t)}
        fixes = term_fixes(segment.text, terms, all_terms) if terms else []
        text = apply_fixes(segment.text, fixes) if fixes else segment.text
        out.append(
            PreparedLine(
                lecture_id,
                segment.start,
                segment.end,
                "speech",
                text,
                source=speech_source,
                term_fix={"from": fixes[0][0], "to": fixes[0][1]} if fixes else None,
            )  # fmt: skip
        )
    for s in screens:
        screen_id = f"{lecture_id}_{s['index']:03d}"
        for line in s["lines"]:
            out.append(
                PreparedLine(
                    lecture_id,
                    s["start"],
                    s["end"],
                    "screen",
                    line,
                    latex=line if is_formula(line) else "",
                    screen_id=screen_id,
                    source="reader",
                    reader_conf=s["reading"].confidence,
                    rule1_fired=s["fired"],
                    rule1_reason=s["reason"],
                )  # fmt: skip
            )
        if s.get("description"):
            out.append(
                PreparedLine(
                    lecture_id,
                    s["start"],
                    s["end"],
                    "screen_desc",
                    s["description"],
                    screen_id=screen_id,
                    source="vision",
                    reader_conf=s["reading"].confidence,
                    rule1_fired=True,
                    rule1_reason=s["reason"],
                )  # fmt: skip
            )
    kinds = {"speech": 0, "screen": 1, "screen_desc": 2}
    out.sort(key=lambda x: (x.t_start, kinds[x.kind], x.screen_id))
    return out
