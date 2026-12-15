import re

from lectureprep.datasets.m3av import content_tokens, guess_content_type, screen_type, tokens

_CITATION = re.compile(r"et al|https?:|www\.|@|©|\bdoi\b|\b(1[5-9]|20)\d\d\b", re.IGNORECASE)
_INSTITUTION = re.compile(
    r"\b(University|Institute|Department|Laboratory|College|Hospital|Journal|Proceedings|Conference)\b"
)
_CLOSING = re.compile(r"acknowledge?ment|thank you|thanks|references|bibliography", re.IGNORECASE)


def is_fragment(line: str) -> bool:
    text = line.strip()
    if not any(c.isalnum() for c in text):
        return True
    return len(text) <= 3 or (len(text.split()) == 1 and len(text) <= 4)


def is_reference(line: str) -> bool:
    return bool(_CITATION.search(line) or _INSTITUTION.search(line))


def _name_list(line: str) -> bool:
    words = [word for word in line.split() if word[0].isalpha()]
    return len(words) >= 4 and sum(word[0].isupper() for word in words) >= 0.7 * len(words)


def is_statement(line: str) -> bool:
    return len(content_tokens(line)) >= 5 and not is_reference(line) and not _name_list(line)


def usable_lines(lines: list[str], types: list[str]) -> list[str]:
    # A name, a label or a citation is never spoken either, but no question can be asked about it.
    return [
        line
        for line, kind in zip(lines, types, strict=True)
        if kind in ("equation", "code", "table") or is_statement(line)
    ]


def edge_screen(candidate: dict) -> bool:
    # The first screen is a title; the last ones are thanks, credits or references.
    if any(_CLOSING.search(line) for line in candidate["slide_text"][:3]):
        return True
    return not 0 < candidate["screen_index"] < candidate["n_screens"] - 1


def _key(line: str) -> str:
    return " ".join(tokens(line)) or line.strip().lower()


def _dedupe(lines: list[str]) -> list[str]:
    seen: set[str] = set()
    kept = []
    for line in lines:
        key = _key(line)
        if key not in seen:
            seen.add(key)
            kept.append(line)
    return kept


def _contained(inner: list[str], outer: list[str]) -> float:
    inner_keys = {_key(line) for line in inner if not is_fragment(line)}
    outer_keys = {_key(line) for line in outer if not is_fragment(line)}
    return len(inner_keys & outer_keys) / len(inner_keys) if inner_keys else 0.0


def clean_candidates(candidates: list[dict], build_overlap: float = 0.6) -> list[dict]:
    cleaned = []
    for candidate in candidates:
        if edge_screen(candidate):
            continue
        candidate = dict(candidate)
        candidate["slide_text"] = _dedupe(candidate["slide_text"])
        shown = [line for line in _dedupe(candidate["shown_only"]) if not is_fragment(line)]
        types = [guess_content_type(line) for line in shown]
        usable = usable_lines(shown, types)
        table = candidate.get("table_like", False)
        figure = candidate.get("figure_like", False)
        # A figure or table is kept for the image itself, even when its labels are all short.
        if not usable and not (shown and (table or figure)):
            continue
        candidate["shown_only"] = shown
        candidate["shown_only_types"] = types
        candidate["usable_lines"] = usable
        usable_types = [kind for line, kind in zip(shown, types, strict=True) if line in usable]
        candidate["content_type_guess"] = screen_type(usable_types or ["prose"], table, figure)
        candidate["low_overlap"] = [
            line for line in _dedupe(candidate["low_overlap"]) if not is_fragment(line)
        ]
        candidate["build_screens"] = []
        cleaned.append(candidate)
    return _merge_builds(cleaned, build_overlap)


def _merge_builds(candidates: list[dict], threshold: float) -> list[dict]:
    # Neighbouring screens that share most lines are one slide being built up; keep the fullest.
    merged: list[dict] = []
    for candidate in candidates:
        previous = merged[-1] if merged else None
        if (
            previous
            and previous["lecture_id"] == candidate["lecture_id"]
            and candidate["screen_index"] - previous["screen_index"] <= 2
        ):
            forward = _contained(previous["slide_text"], candidate["slide_text"])
            backward = _contained(candidate["slide_text"], previous["slide_text"])
            if max(forward, backward) >= threshold:
                fuller = len(candidate["slide_text"]) >= len(previous["slide_text"])
                keep, drop = (candidate, previous) if fuller else (previous, candidate)
                keep["build_screens"] = sorted(
                    set(previous["build_screens"] + candidate["build_screens"])
                    | {drop["screen_index"]}
                )
                merged[-1] = keep
                continue
        merged.append(candidate)
    return merged
