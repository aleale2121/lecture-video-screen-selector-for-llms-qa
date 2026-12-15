from lectureprep import config
from lectureprep.datasets.m3av import content_tokens, guess_content_type, tokens
from lectureprep.testset.cleaning import is_statement
from lectureprep.wrapper.screens.reader import Reading


def missing_lines(lines: list[str], speech: str) -> list[str]:
    # The 1.3 rule: a line is missing from the speech when none of its content words were said
    # around the screen. Only lines a student would need count: formulas, code, table rows,
    # statements; a name or a label alone does not send a screen to the image model.
    said = set(tokens(speech))
    missing = []
    for line in lines:
        kind = guess_content_type(line)
        if kind not in ("equation", "code", "table") and not is_statement(line):
            continue
        content = content_tokens(line)
        if content and not any(t in said for t in content):
            missing.append(line)
    return missing


def decide(
    reading: Reading,
    speech: str,
    reasons: tuple[str, ...] | None = None,
    conf_threshold: float | None = None,
) -> tuple[bool, str]:
    # Rule 1: the first reason in the list that holds fires it.
    reasons = reasons or config.WRAPPER["rule1_reasons"]
    threshold = (
        config.WRAPPER["reader_conf_threshold"] if conf_threshold is None else conf_threshold
    )
    checks = {
        "missing_from_speech": lambda: bool(missing_lines(reading.lines, speech)),
        "figure": lambda: reading.figure,
        "diagram": lambda: reading.diagram,
        "handwriting": lambda: reading.handwriting,
        "low_conf": lambda: reading.confidence < threshold,
    }
    for reason in reasons:
        if checks[reason]():
            return True, reason
    return False, "none"
