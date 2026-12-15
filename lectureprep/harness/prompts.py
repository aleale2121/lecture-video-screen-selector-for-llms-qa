ANSWER = """\
You are answering a question about one moment in a lecture video, using only the material \
given below. Answer in one short line: the value, formula, name or phrase asked for, with no \
explanation. If the material does not contain the answer, reply exactly: NOT IN THE MATERIAL.
"""

PROBE = """\
Then, on a second line, write SCREEN: yes if you would need to see the screen to answer with \
confidence, or SCREEN: no if the transcript is enough.
"""


def build(question: str, transcript: str | None, slide_text: str | None, probe: bool) -> str:
    parts = [ANSWER]
    if probe:
        parts.append(PROBE)
    if transcript is not None:
        parts.append(f"Transcript around the moment:\n{transcript}\n")
    if slide_text is not None:
        parts.append(f"Text typed from the screen at the moment:\n{slide_text}\n")
    parts.append(f"Question: {question}\nAnswer:")
    return "\n".join(parts)
